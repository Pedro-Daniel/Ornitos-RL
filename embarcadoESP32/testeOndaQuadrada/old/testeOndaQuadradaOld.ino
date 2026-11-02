#include <Arduino.h>
#include <ESP32Servo.h>
#include <math.h>

Servo meuServo;

// --- PINAGEM E HARDWARE ---
const int PINO_SERVO = 14;         // Fio laranja do MG90S (PWM)
const int PINO_ADC_POT = 34;       // 4º fio vindo do ponto 'SG' do potenciômetro (ADC1_CH6)

// --- CONFIGURAÇÃO DO ENSAIO (500 Hz -> 2000 us exatos por amostra) ---
const int FREQ_AMOSTRAGEM_HZ = 500;
const uint32_t PERIODO_AMOSTRAGEM_US = 1000000UL / FREQ_AMOSTRAGEM_HZ; // 2000 us (2.0 ms)
const int NUM_AMOSTRAS = 2000;                                         // 4.000 segundos totais
const float FREQ_ONDA_HZ = 0.5f;                                       // Onda quadrada de 0.5 Hz

// Limite da junta q5_tail no XML (40 graus = 0.6981 rad) e fração de teste (0.2 = ±8 graus)
const float LIMITE_MAX_RAD = 40.0f * (PI / 180.0f);
float amplitude_frac = 0.2f;

// Limites de pulso PWM (us) equivalentes a [-1.0, +1.0]
const int PULSO_NEUTRO_US = 1500;
const int MEIA_FAIXA_US = 500;

// --- BUFFERS ESTÁTICOS NA RAM ---
uint32_t buf_tempo_us[NUM_AMOSTRAS];
int16_t  buf_cmd_us[NUM_AMOSTRAS];
uint16_t buf_adc_mv[NUM_AMOSTRAS];

// Variáveis globais de calibração (guardadas para exibição garantida no Python)
float v_neg_cal_mv = 0.0f;
float v_pos_cal_mv = 0.0f;
float tensao_neutro_mv = 0.0f;
float ganho_rad_por_mv = 0.0f;

inline int acao_para_pulso_us(float acao_norm) {
  return PULSO_NEUTRO_US + (int)roundf(acao_norm * MEIA_FAIXA_US);
}

// Média simples usada na calibração estática inicial
float ler_media_mv(int n_leituras) {
  uint64_t soma = 0;
  for (int i = 0; i < n_leituras; i++) {
    soma += analogReadMilliVolts(PINO_ADC_POT);
    delay(2);
  }
  return (float)soma / (float)n_leituras;
}

// -------------------------------------------------------------------------
// ETAPA 1: AUTO-CALIBRAÇÃO ESTÁTICA DO POTENCIÔMETRO (mV -> radianos)
// -------------------------------------------------------------------------
void calibrar_potenciometro() {
  float angulo_cal_rad = amplitude_frac * LIMITE_MAX_RAD;

  Serial.println("# [1/3] Iniciando Auto-Calibracao Estatica do Potenciometro...");
  Serial.flush();

  // 1. Posição Neutra (0 rad)
  meuServo.writeMicroseconds(acao_para_pulso_us(0.0f));
  delay(1200);
  tensao_neutro_mv = ler_media_mv(200);

  // 2. Posição Negativa (-amplitude_frac)
  meuServo.writeMicroseconds(acao_para_pulso_us(-amplitude_frac));
  delay(1200);
  v_neg_cal_mv = ler_media_mv(200);

  // 3. Posição Positiva (+amplitude_frac)
  meuServo.writeMicroseconds(acao_para_pulso_us(+amplitude_frac));
  delay(1200);
  v_pos_cal_mv = ler_media_mv(200);

  float delta_mv = v_pos_cal_mv - v_neg_cal_mv;

  if (tensao_neutro_mv < 1200.0f || fabsf(delta_mv) < 100.0f) {
  Serial.println("# [ERRO CRITICO] Fonte de 5V desligada ou cabo solto! (V_centro < 1.2V)");
  }
  else {
    ganho_rad_por_mv = (2.0f * angulo_cal_rad) / delta_mv;
    tensao_neutro_mv = 0.5f * (v_pos_cal_mv + v_neg_cal_mv);
  }

  Serial.printf("#   -> V_neg (-%.4f rad): %.2f mV\n", angulo_cal_rad, v_neg_cal_mv);
  Serial.printf("#   -> V_centro (0.0000 rad): %.2f mV\n", tensao_neutro_mv);
  Serial.printf("#   -> V_pos (+%.4f rad): %.2f mV\n", angulo_cal_rad, v_pos_cal_mv);
  Serial.printf("#   -> Ganho Calibrado: %.6f rad/mV (%.3f mV/grau)\n",
                ganho_rad_por_mv, (PI / 180.0f) / ganho_rad_por_mv);
  Serial.flush();

  // Posiciona no patamar negativo inicial (-amplitude_frac) antes de disparar o relógio
  meuServo.writeMicroseconds(acao_para_pulso_us(-amplitude_frac));
  delay(1000);
}

// -------------------------------------------------------------------------
// ETAPA 2: EXECUÇÃO DETERMINÍSTICA EM TEMPO REAL (2000 us VIA HARDWARE TIMER)
// -------------------------------------------------------------------------
void executar_ensaio_tempo_real() {
  Serial.println("# [2/3] Executando Onda Quadrada a 500 Hz (dt = 2.0 ms -> 4.0 s totais)...");
  Serial.flush();

  int ultimo_pulso_us = -1;
  uint32_t t0_us = micros();
  uint32_t proximo_passo_us = t0_us;

  for (int k = 0; k < NUM_AMOSTRAS; k++) {
    // Aguarda com precisão de microssegundos o fechamento exato de 2000 us (2 ms)
    while ((int32_t)(micros() - proximo_passo_us) < 0) {
      // Espera ativa determinística pelo timer de hardware de 1 MHz
    }
    uint32_t t_atual_us = micros() - t0_us;
    proximo_passo_us += PERIODO_AMOSTRAGEM_US;

    float t_seg = t_atual_us * 1e-6f;
    float sinal_quadrado = (sinf(2.0f * PI * FREQ_ONDA_HZ * t_seg) >= 0.0f) ? 1.0f : -1.0f;
    float acao_cmd = sinal_quadrado * amplitude_frac;
    int pulso_us = acao_para_pulso_us(acao_cmd);

    // Só escreve no periférico PWM quando a onda quadrada realmente inverte de lado
    if (pulso_us != ultimo_pulso_us) {
      meuServo.writeMicroseconds(pulso_us);
      ultimo_pulso_us = pulso_us;
    }

    // Leitura bruta e direta do ADC (sem filtro no ESP32)
    uint16_t leitura_mv = (uint16_t)analogReadMilliVolts(PINO_ADC_POT);

    buf_tempo_us[k] = t_atual_us;
    buf_cmd_us[k]   = (int16_t)pulso_us;
    buf_adc_mv[k]   = leitura_mv;

    // A cada 256 amostras (~0.5 s), cede 1 tick (1 ms) dentro da folga de 1.95 ms
    // para alimentar o Watchdog do FreeRTOS sem atrasar a marcação de 2.0 ms
    if ((k & 255) == 255) {
      vTaskDelay(1);
    }
  }

  uint32_t duracao_total_us = buf_tempo_us[NUM_AMOSTRAS - 1] - buf_tempo_us[0];
  float dt_medio_ms = (float)duracao_total_us / (float)(NUM_AMOSTRAS - 1) / 1000.0f;
  Serial.printf("#   -> Coleta finalizada! Duracao total: %.3f s | dt medio: %.3f ms\n",
                duracao_total_us * 1e-6f, dt_medio_ms);
  Serial.flush();

  meuServo.writeMicroseconds(PULSO_NEUTRO_US);
}

// -------------------------------------------------------------------------
// ETAPA 3: DESPEJO DA TABELA CSV PÓS-ENSAIO
// -------------------------------------------------------------------------
void imprimir_resultados_csv() {
  float angulo_cal_rad = amplitude_frac * LIMITE_MAX_RAD;

  // Reimprime o resumo com '#' logo antes do CSV para garantir que o Python sempre exiba
  Serial.println("# [3/3] Resumo da Calibracao e Despejo CSV:");
  Serial.printf("#   -> V_neg (-%.4f rad): %.2f mV\n", angulo_cal_rad, v_neg_cal_mv);
  Serial.printf("#   -> V_centro (0.0000 rad): %.2f mV\n", tensao_neutro_mv);
  Serial.printf("#   -> V_pos (+%.4f rad): %.2f mV\n", angulo_cal_rad, v_pos_cal_mv);
  Serial.printf("#   -> Ganho Calibrado: %.6f rad/mV\n", ganho_rad_por_mv);

  Serial.println("INICIO_CSV");
  Serial.println("tempo_s,target_rad,actual_rad,adc_mv,pulso_us");

  for (int k = 0; k < NUM_AMOSTRAS; k++) {
    float t_s = buf_tempo_us[k] * 1e-6f;
    float acao_norm = (float)(buf_cmd_us[k] - PULSO_NEUTRO_US) / (float)MEIA_FAIXA_US;
    float target_rad = acao_norm * LIMITE_MAX_RAD;
    float actual_rad = (buf_adc_mv[k] - tensao_neutro_mv) * ganho_rad_por_mv;

    Serial.printf("%.6f,%.6f,%.6f,%u,%d\n",
                  t_s, target_rad, actual_rad, buf_adc_mv[k], buf_cmd_us[k]);
  }
  Serial.println("FIM_CSV");
  Serial.flush();
}

void setup() {
  Serial.begin(115200);
  delay(500); // Delay curto para já estar pronto quando o Python abrir a porta COM
  analogReadResolution(12);
  analogSetPinAttenuation(PINO_ADC_POT, ADC_11db);

  meuServo.attach(PINO_SERVO, 1000, 2000);
  meuServo.writeMicroseconds(PULSO_NEUTRO_US);

  Serial.println("# Sistema pronto! Digite 'r' + Enter para calibrar e iniciar.");
}

void loop() {
  if (Serial.available() > 0) {
    char c = tolower(Serial.read());
    if (c == 'r') {
      calibrar_potenciometro();
      executar_ensaio_tempo_real();
      imprimir_resultados_csv();
    } else if (c == 'p') {
      imprimir_resultados_csv();
    } else if (c == 'g') {
      amplitude_frac = 1.0f;
      Serial.println("# Modo alterado para GRANDE SINAL (amplitude_frac = 1.0). Rodando...");
      calibrar_potenciometro();
      executar_ensaio_tempo_real();
      imprimir_resultados_csv();
    } else if (c == 's') {
      amplitude_frac = 0.2f;
      Serial.println("# Modo alterado para PEQUENO SINAL (amplitude_frac = 0.2). Rodando...");
      calibrar_potenciometro();
      executar_ensaio_tempo_real();
      imprimir_resultados_csv();
    }
  }
  vTaskDelay(pdMS_TO_TICKS(20));
}