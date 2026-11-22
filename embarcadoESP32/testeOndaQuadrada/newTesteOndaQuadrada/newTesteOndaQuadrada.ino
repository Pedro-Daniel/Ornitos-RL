#include <Arduino.h>
#include <ESP32Servo.h>
#include <math.h>

Servo meuServo;

// --- PINAGEM E HARDWARE (AMBOS NO ADC1) ---
const int PINO_SERVO    = 14;      // Fio laranja do MG90S (PWM)
const int PINO_ADC_POT  = 34;      // 4º fio (SG - Cursor do potenciômetro) -> ADC1_CH6
const int PINO_ADC_GND  = 32;      // 5º fio (GND interno do potenciômetro) -> ADC1_CH4

// --- CONFIGURAÇÃO DO ENSAIO (500 Hz -> 2000 us por amostra) ---
const int FREQ_AMOSTRAGEM_HZ = 500;
const uint32_t PERIODO_AMOSTRAGEM_US = 1000000UL / FREQ_AMOSTRAGEM_HZ; // 2000 us (2.0 ms)
const int NUM_AMOSTRAS = 4000;                                         // 8.000 segundos totais
const float FREQ_ONDA_HZ = 0.25f;                                       // Onda quadrada de 0.5 Hz

// Limite da junta q5_tail no XML (40 graus = 0.6981 rad)
const float LIMITE_MAX_RAD = 45.0f * (PI / 180.0f);
float amplitude_frac = 1.0f;                                          // 1.0 = Grande sinal (±40 graus)

// Limites de pulso PWM (us)
const int PULSO_NEUTRO_US = 1500;
const int MEIA_FAIXA_US = 500;

// --- BUFFERS ESTÁTICOS NA MEMÓRIA RAM ---
uint32_t buf_tempo_us[NUM_AMOSTRAS];
int16_t  buf_cmd_us[NUM_AMOSTRAS];
uint16_t buf_adc_mv[NUM_AMOSTRAS];
uint16_t buf_gnd_mv[NUM_AMOSTRAS];

// --- VARIÁVEIS GLOBAIS DE CALIBRAÇÃO ---
float v_diff_neg_mv = 0.0f;
float v_diff_pos_mv = 0.0f;
float v_diff_centro_mv = 0.0f;      // Centro da diferença (V34 - V32) ~950 mV
float v_p34_centro_mv = 0.0f;       // Centro absoluto do pino 34 ~1550 mV (para o Sinal B Antigo)
float ganho_rad_por_mv = 0.0f;

inline int acao_para_pulso_us(float acao_norm) {
  return PULSO_NEUTRO_US + (int)roundf(acao_norm * MEIA_FAIXA_US);
}

// Média diferencial pura: calcula (V34 - V32) amostra a amostra
float ler_media_diff_mv(int n_leituras) {
  int64_t soma = 0;
  for (int i = 0; i < n_leituras; i++) {
    int v_pot = analogReadMilliVolts(PINO_ADC_POT);
    int v_gnd = analogReadMilliVolts(PINO_ADC_GND);
    soma += (v_pot - v_gnd);
    delay(2);
  }
  return (float)soma / (float)n_leituras;
}

// Média simples de um canal específico
float ler_media_pino_mv(int pino, int n_leituras) {
  uint64_t soma = 0;
  for (int i = 0; i < n_leituras; i++) {
    soma += analogReadMilliVolts(pino);
    delay(2);
  }
  return (float)soma / (float)n_leituras;
}

// -------------------------------------------------------------------------
// ETAPA 1: AUTO-CALIBRAÇÃO DIFERENCIAL PURA
// -------------------------------------------------------------------------
void calibrar_potenciometro() {
  float angulo_cal_rad = amplitude_frac * LIMITE_MAX_RAD;

  Serial.println("# [1/3] Iniciando Auto-Calibracao Diferencial...");
  Serial.flush();

  // 1. Posição Neutra (0 rad)
  meuServo.writeMicroseconds(acao_para_pulso_us(0.0f));
  delay(2000);
  v_diff_centro_mv = ler_media_diff_mv(200);
  v_p34_centro_mv  = ler_media_pino_mv(PINO_ADC_POT, 200);

  // 2. Posição Negativa (-amplitude_frac)
  meuServo.writeMicroseconds(acao_para_pulso_us(-amplitude_frac));
  delay(2000);
  v_diff_neg_mv = ler_media_diff_mv(200);

  // 3. Posição Positiva (+amplitude_frac)
  meuServo.writeMicroseconds(acao_para_pulso_us(+amplitude_frac));
  delay(2000);
  v_diff_pos_mv = ler_media_diff_mv(200);

  float delta_diff_mv = v_diff_pos_mv - v_diff_neg_mv;

  // Como Vdiff é em torno de 950 mV, o threshold seguro é 500 mV
  if (v_diff_centro_mv < 500.0f || fabsf(delta_diff_mv) < 100.0f) {
    Serial.println("# [ERRO CRITICO] Fonte de 5V desligada ou cabo solto!");
  } else {
    ganho_rad_por_mv = (2.0f * angulo_cal_rad) / delta_diff_mv;
    v_diff_centro_mv = 0.5f * (v_diff_pos_mv + v_diff_neg_mv);
  }

  Serial.printf("#   -> V_diff_neg (-%.4f rad): %.2f mV\n", angulo_cal_rad, v_diff_neg_mv);
  Serial.printf("#   -> V_diff_centro (0 rad) : %.2f mV\n", v_diff_centro_mv);
  Serial.printf("#   -> V_diff_pos (+%.4f rad): %.2f mV\n", angulo_cal_rad, v_diff_pos_mv);
  Serial.printf("#   -> Ganho Diferencial     : %.6f rad/mV\n", ganho_rad_por_mv);
  Serial.flush();

  // Retorna para o extremo negativo antes de iniciar a onda quadrada
  meuServo.writeMicroseconds(acao_para_pulso_us(-amplitude_frac));
  delay(1000);
}

// -------------------------------------------------------------------------
// ETAPA 2: EXECUÇÃO DETERMINÍSTICA EM TEMPO REAL (500 Hz)
// -------------------------------------------------------------------------
void executar_ensaio_tempo_real() {
  Serial.println("# [2/3] Executando Coleta a 500 Hz (Portas 34 e 32 simultaneas)...");
  Serial.flush();

  int ultimo_pulso_us = -1;
  uint32_t t0_us = micros();
  uint32_t proximo_passo_us = t0_us;

  for (int k = 0; k < NUM_AMOSTRAS; k++) {
    while ((int32_t)(micros() - proximo_passo_us) < 0) {
      // Espera ativa de alta precisão
    }
    uint32_t t_atual_us = micros() - t0_us;
    proximo_passo_us += PERIODO_AMOSTRAGEM_US;

    float t_seg = t_atual_us * 1e-6f;
    float sinal_quadrado = (sinf(2.0f * PI * FREQ_ONDA_HZ * t_seg) >= 0.0f) ? 1.0f : -1.0f;
    float acao_cmd = sinal_quadrado * amplitude_frac;
    int pulso_us = acao_para_pulso_us(acao_cmd);

    if (pulso_us != ultimo_pulso_us) {
      meuServo.writeMicroseconds(pulso_us);
      ultimo_pulso_us = pulso_us;
    }

    // Leitura síncrona dos dois canais
    uint16_t v_pot = (uint16_t)analogReadMilliVolts(PINO_ADC_POT);
    uint16_t v_gnd = (uint16_t)analogReadMilliVolts(PINO_ADC_GND);

    buf_tempo_us[k] = t_atual_us;
    buf_cmd_us[k]   = (int16_t)pulso_us;
    buf_adc_mv[k]   = v_pot;
    buf_gnd_mv[k]   = v_gnd;

    if ((k & 255) == 255) {
      vTaskDelay(1); // Alimenta o Watchdog sem quebrar o timing
    }
  }

  uint32_t duracao_total_us = buf_tempo_us[NUM_AMOSTRAS - 1] - buf_tempo_us[0];
  Serial.printf("#   -> Coleta finalizada! Duracao: %.3f s | Amostras: %d\n",
                duracao_total_us * 1e-6f, NUM_AMOSTRAS);
  Serial.flush();

  meuServo.writeMicroseconds(PULSO_NEUTRO_US);
}

// -------------------------------------------------------------------------
// ETAPA 3: DESPEJO CSV
// -------------------------------------------------------------------------
void imprimir_resultados_csv() {
  float angulo_cal_rad = amplitude_frac * LIMITE_MAX_RAD;

  Serial.println("# [3/3] Resumo dos Dados e Despejo CSV:");
  Serial.printf("#   -> V_diff_centro: %.2f mV | V_p34_centro: %.2f mV\n", v_diff_centro_mv, v_p34_centro_mv);

  Serial.println("INICIO_CSV");
  Serial.println("tempo_s,target_rad,actual_rad,actual_diff_rad,adc_mv,gnd_mv,pulso_us");

  for (int k = 0; k < NUM_AMOSTRAS; k++) {
    float t_s = buf_tempo_us[k] * 1e-6f;
    float acao_norm = (float)(buf_cmd_us[k] - PULSO_NEUTRO_US) / (float)MEIA_FAIXA_US;
    float target_rad = acao_norm * LIMITE_MAX_RAD;

    // 1. Sinal comum (apenas cursor do pino 34 referenciado ao centro do pino 34)
    float actual_rad = ((float)buf_adc_mv[k] - v_p34_centro_mv) * ganho_rad_por_mv;

    // 2. Sinal diferencial puro: (V34 - V32) menos o centro diferencial
    float v_diff_inst_mv = (float)buf_adc_mv[k] - (float)buf_gnd_mv[k];
    float actual_diff_rad = (v_diff_inst_mv - v_diff_centro_mv) * ganho_rad_por_mv;

    Serial.printf("%.6f,%.6f,%.6f,%.6f,%u,%u,%d\n",
                  t_s, target_rad, actual_rad, actual_diff_rad,
                  buf_adc_mv[k], buf_gnd_mv[k], buf_cmd_us[k]);
  }
  Serial.println("FIM_CSV");
  Serial.flush();
}

void setup() {
  Serial.begin(115200);
  delay(500);

  analogReadResolution(12);
  analogSetPinAttenuation(PINO_ADC_POT, ADC_11db);
  analogSetPinAttenuation(PINO_ADC_GND, ADC_11db);

  meuServo.attach(PINO_SERVO, 1000, 2000);
  meuServo.writeMicroseconds(PULSO_NEUTRO_US);

  Serial.println("\n# --- TESTE PRELIMINAR DE HARDWARE ---");
  Serial.printf("# Pino 34 (Cursor): %d mV\n", analogReadMilliVolts(PINO_ADC_POT));
  Serial.printf("# Pino 32 (GND Servo): %d mV\n", analogReadMilliVolts(PINO_ADC_GND));
  Serial.println("# Sistema pronto! Digite 'r' (ou 'g') + Enter para calibrar e iniciar.");
}

void loop() {
  if (Serial.available() > 0) {
    char c = tolower(Serial.read());
    if (c == 'r' || c  == 'g') {
      amplitude_frac = 1.0f;
      calibrar_potenciometro();
      executar_ensaio_tempo_real();
      imprimir_resultados_csv();
    } else if (c == 's') {
      amplitude_frac = 0.2f;
      calibrar_potenciometro();
      executar_ensaio_tempo_real();
      imprimir_resultados_csv();
    } else if (c == 'p') {
      imprimir_resultados_csv();
    }
  }
  vTaskDelay(pdMS_TO_TICKS(20));
}