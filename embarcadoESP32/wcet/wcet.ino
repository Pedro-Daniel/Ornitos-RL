#include <Arduino.h>
#include <math.h>
#include "driver/ledc.h"
#include "soc/ledc_reg.h"
#include "soc/soc.h"
#include <policy_pesos.h>
#include <sensores_voo.h>

// ==============================================================================
// CONFIGURAÇÕES DO ENSAIO DE WCET (1 CICLO = 100 AMOSTRAS A 50 Hz = 2,0 s)
// ==============================================================================
const int NUM_AMOSTRAS = 100;
const bool ENTRADAS_JA_NORMALIZADAS = false;

const int NUM_SERVOS = 3;
const int NUM_LEDS_PWM = 2;

const int pinosServos[NUM_SERVOS] = {14, 27, 26}; // Canais HS 0, 1, 2 (Timer 0 @ 50 Hz)
const int pinosLED[NUM_LEDS_PWM] = {25, 33};      // Canais HS 3, 4    (Timer 1 @ 5 kHz)

const uint32_t SERVO_FREQ_HZ = 50;
const uint32_t DUTY_MIN_US = 819;   // 1000 us em 14 bits
const uint32_t DUTY_MAX_US = 1638;  // 2000 us em 14 bits

// Endereços diretos dos registradores de hardware LEDC High-Speed (ESP32)
static const uint32_t HS_DUTY_REG[5] = {
  LEDC_HSCH0_DUTY_REG, LEDC_HSCH1_DUTY_REG, LEDC_HSCH2_DUTY_REG,
  LEDC_HSCH3_DUTY_REG, LEDC_HSCH4_DUTY_REG
};
static const uint32_t HS_CONF1_REG[5] = {
  LEDC_HSCH0_CONF1_REG, LEDC_HSCH1_CONF1_REG, LEDC_HSCH2_CONF1_REG,
  LEDC_HSCH3_CONF1_REG, LEDC_HSCH4_CONF1_REG
};
// CONF1: DUTY_START(bit31)=1 | DUTY_INC(bit30)=1 | DUTY_NUM(29:20)=1 | DUTY_CYCLE(19:10)=1 | SCALE=0
static const uint32_t CONF1_UPDATE_VAL = (1UL << 31) | (1UL << 30) | (1UL << 20) | (1UL << 10);

// ==============================================================================
// CONSTANTES DA REDE E NORMALIZAÇÃO
// ==============================================================================
const int LIM_HIST = 25;
const int NUM_SENSORES_FRAME = 18;
const int LIM_FUT = 30;
const int NUM_ENTRADAS = 540;
const int SIZE_REDE = 64;

const float INV_ESCALA_PQR = 1.0f / NORM_ESCALA_PQR;
const float INV_ESCALA_PITOT = 1.0f / NORM_ESCALA_PITOT;
const float INV_ESCALA_POS_FUTURA = 1.0f / NORM_ESCALA_POS_FUTURA;

const float INV_SEMIAMP_RAD[5] = {
  1.0f / 0.8726646f,
  1.0f / 0.6108652f,
  1.0f / 0.8726646f,
  1.0f / 0.6108652f,
  1.0f / 0.6981317f
};

volatile float accel_total_g = 1.0f;
volatile float roll_deg = 0.0f;
volatile float pitch_deg = 0.0f;

// ==============================================================================
// BUFFERS EM RAM PARA MEDIÇÃO DE WCET
// ==============================================================================
volatile float target_action[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

uint32_t tempos_ia_us[NUM_AMOSTRAS];
uint32_t tempos_ctrl_us[NUM_AMOSTRAS];
uint32_t tempos_seg_us[NUM_AMOSTRAS];
uint32_t tempos_s0_us[NUM_AMOSTRAS];
uint32_t tempos_s1_us[NUM_AMOSTRAS];
uint32_t tempos_s2_us[NUM_AMOSTRAS];
uint32_t tempos_led_us[NUM_AMOSTRAS];

volatile bool ia_concluida = false;
volatile bool ctrl_concluida = false;

// ==============================================================================
// NORMALIZAÇÃO DAS 540 ENTRADAS
// ==============================================================================
void normalizar_observacao(const float* obs_bruta, float* obs_norm) {
  if (ENTRADAS_JA_NORMALIZADAS) {
    memcpy(obs_norm, obs_bruta, NUM_ENTRADAS * sizeof(float));
    return;
  }

  for (int f = 0; f < LIM_HIST; f++) {
    int base = f * NUM_SENSORES_FRAME;

    for (int k = 0; k < 4; k++) obs_norm[base + k] = obs_bruta[base + k];
    for (int k = 0; k < 3; k++) obs_norm[base + 4 + k] = obs_bruta[base + 4 + k] * INV_ESCALA_PQR;
    for (int k = 0; k < 5; k++) obs_norm[base + 7 + k] = obs_bruta[base + 7 + k] * INV_SEMIAMP_RAD[k];
    obs_norm[base + 12] = (obs_bruta[base + 12] - NORM_OFFSET_PITOT) * INV_ESCALA_PITOT;
    for (int k = 0; k < 5; k++) obs_norm[base + 13 + k] = obs_bruta[base + 13 + k];
  }

  int offset_fut = LIM_HIST * NUM_SENSORES_FRAME;
  for (int i = 0; i < LIM_FUT * 3; i++) {
    obs_norm[offset_fut + i] = obs_bruta[offset_fut + i] * INV_ESCALA_POS_FUTURA;
  }
}

// ==============================================================================
// INFERÊNCIA MLP (540 -> 64 -> 64 -> 5)
// ==============================================================================
void inferir_acao(const float* obs_norm, float* saida_motores) {
  float ativacao_camada1[SIZE_REDE];
  float ativacao_camada2[SIZE_REDE];

  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_0_bias[i];
    for (int j = 0; j < NUM_ENTRADAS; j++) {
      soma += mlp_extractor_policy_net_0_weight[i][j] * obs_norm[j];
    }
    ativacao_camada1[i] = tanhf(soma);
  }

  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_2_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += mlp_extractor_policy_net_2_weight[i][j] * ativacao_camada1[j];
    }
    ativacao_camada2[i] = tanhf(soma);
  }

  for (int i = 0; i < 5; i++) {
    float soma = action_net_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += action_net_weight[i][j] * ativacao_camada2[j];
    }
    saida_motores[i] = constrain(soma, -1.0f, 1.0f);
  }
}

inline uint32_t acao_para_duty_servo(float acao) {
  float norm01 = (constrain(acao, -1.0f, 1.0f) + 1.0f) * 0.5f;
  return DUTY_MIN_US + (uint32_t)(norm01 * (DUTY_MAX_US - DUTY_MIN_US));
}

// Escrita direta em registrador (sem driver, sem bloqueio, < 1 us)
inline void escrever_pwm_registrador(int canal, uint32_t duty) {
  REG_WRITE(HS_DUTY_REG[canal], duty << 4);
  REG_WRITE(HS_CONF1_REG[canal], CONF1_UPDATE_VAL);
}

// ==============================================================================
// TASK 1 (CORE 0): INFERÊNCIA DA IA (50 Hz)
// ==============================================================================
void TaskInferenciaIA(void *pvParameters) {
  const TickType_t xPeriod = pdMS_TO_TICKS(20);
  TickType_t xLastWakeTime = xTaskGetTickCount();

  float obs_normalizada[NUM_ENTRADAS];
  float acao_ia[5];

  for (int idx = 0; idx < NUM_AMOSTRAS; idx++) {
    uint32_t t0 = micros();

    normalizar_observacao(sensores_voo[idx], obs_normalizada);
    inferir_acao(obs_normalizada, acao_ia);

    for (int i = 0; i < 5; i++) {
      target_action[i] = acao_ia[i];
    }

    tempos_ia_us[idx] = micros() - t0;
    vTaskDelayUntil(&xLastWakeTime, xPeriod);
  }

  ia_concluida = true;
  vTaskDelete(NULL);
}

// ==============================================================================
// TASK 2 (CORE 1): CONTROLE VIA REGISTRADOR DIRETO (50 Hz)
// ==============================================================================
void TaskControleSeguranca(void *pvParameters) {
  const TickType_t xPeriod = pdMS_TO_TICKS(20);
  TickType_t xLastWakeTime = xTaskGetTickCount();

  for (int idx = 0; idx < NUM_AMOSTRAS; idx++) {
    uint32_t t0 = micros();

    bool impacto = (accel_total_g >= 4.5f) &&
                   ((fabsf(roll_deg) > 75.0f) || (fabsf(pitch_deg) > 75.0f));
    uint32_t t1 = micros();

    if (!impacto) {
      escrever_pwm_registrador(0, acao_para_duty_servo(target_action[0]));
      uint32_t ts0 = micros();

      escrever_pwm_registrador(1, acao_para_duty_servo(target_action[1]));
      uint32_t ts1 = micros();

      escrever_pwm_registrador(2, acao_para_duty_servo(target_action[4]));
      uint32_t ts2 = micros();

      for (int i = 0; i < NUM_LEDS_PWM; i++) {
        float acao = constrain(target_action[NUM_SERVOS + i], -1.0f, 1.0f);
        escrever_pwm_registrador(NUM_SERVOS + i, (uint32_t)((acao + 1.0f) * 127.5f));
      }
      uint32_t t3 = micros();

      tempos_seg_us[idx] = t1 - t0;
      tempos_s0_us[idx]  = ts0 - t1;
      tempos_s1_us[idx]  = ts1 - ts0;
      tempos_s2_us[idx]  = ts2 - ts1;
      tempos_led_us[idx] = t3 - ts2;
      tempos_ctrl_us[idx] = t3 - t0;
    } else {
      tempos_seg_us[idx] = t1 - t0;
      tempos_s0_us[idx] = tempos_s1_us[idx] = tempos_s2_us[idx] = tempos_led_us[idx] = 0;
      tempos_ctrl_us[idx] = t1 - t0;
    }

    vTaskDelayUntil(&xLastWakeTime, xPeriod);
  }

  ctrl_concluida = true;
  vTaskDelete(NULL);
}

// ==============================================================================
// SETUP E IMPRESSÃO FINAL DOS RESULTADOS
// ==============================================================================
void setup() {
  Serial.begin(115200);
  delay(1500);

  // 1. Configura Timer 0 (50 Hz, 14 bits) e Timer 1 (5 kHz, 8 bits) no banco High-Speed
  ledc_timer_config_t timer_servo = {};
  timer_servo.speed_mode = LEDC_HIGH_SPEED_MODE;
  timer_servo.duty_resolution = LEDC_TIMER_14_BIT;
  timer_servo.timer_num = LEDC_TIMER_0;
  timer_servo.freq_hz = SERVO_FREQ_HZ;
  timer_servo.clk_cfg = LEDC_AUTO_CLK;
  ledc_timer_config(&timer_servo);

  ledc_timer_config_t timer_led = {};
  timer_led.speed_mode = LEDC_HIGH_SPEED_MODE;
  timer_led.duty_resolution = LEDC_TIMER_8_BIT;
  timer_led.timer_num = LEDC_TIMER_1;
  timer_led.freq_hz = 5000;
  timer_led.clk_cfg = LEDC_AUTO_CLK;
  ledc_timer_config(&timer_led);

  // 2. Mapeia os 3 servos nos canais HS 0..2 e os 2 LEDs nos canais HS 3..4
  uint32_t duty_neutro = (DUTY_MIN_US + DUTY_MAX_US) / 2;
  for (int i = 0; i < NUM_SERVOS; i++) {
    ledc_channel_config_t ch_servo = {};
    ch_servo.gpio_num = pinosServos[i];
    ch_servo.speed_mode = LEDC_HIGH_SPEED_MODE;
    ch_servo.channel = (ledc_channel_t)i;
    ch_servo.intr_type = LEDC_INTR_DISABLE;
    ch_servo.timer_sel = LEDC_TIMER_0;
    ch_servo.duty = duty_neutro;
    ch_servo.hpoint = 0;
    ledc_channel_config(&ch_servo);
  }

  for (int i = 0; i < NUM_LEDS_PWM; i++) {
    ledc_channel_config_t ch_led = {};
    ch_led.gpio_num = pinosLED[i];
    ch_led.speed_mode = LEDC_HIGH_SPEED_MODE;
    ch_led.channel = (ledc_channel_t)(NUM_SERVOS + i);
    ch_led.intr_type = LEDC_INTR_DISABLE;
    ch_led.timer_sel = LEDC_TIMER_1;
    ch_led.duty = 127;
    ch_led.hpoint = 0;
    ledc_channel_config(&ch_led);
  }

  Serial.println("Iniciando ciclo unico de 100 amostras (50 Hz - Registrador Direto)...");

  xTaskCreatePinnedToCore(TaskInferenciaIA, "Inferencia_IA", 16384, NULL, 1, NULL, 0);
  xTaskCreatePinnedToCore(TaskControleSeguranca, "Controle_Seg", 6144, NULL, 2, NULL, 1);
}

void loop() {
  if (ia_concluida && ctrl_concluida) {
    uint32_t duty_neutro = (DUTY_MIN_US + DUTY_MAX_US) / 2;
    for (int i = 0; i < NUM_SERVOS; i++) escrever_pwm_registrador(i, duty_neutro);
    for (int i = 0; i < NUM_LEDS_PWM; i++) escrever_pwm_registrador(NUM_SERVOS + i, 127);

    uint32_t wcet_ia = 0, wcet_ctrl = 0, wcet_seg = 0, wcet_s0 = 0, wcet_s1 = 0, wcet_s2 = 0, wcet_led = 0;
    uint64_t soma_ia = 0, soma_ctrl = 0;

    Serial.println("\nPrimeiras 5 amostras (idx,t_ctrl,seg,s0,s1,s2,led):");
    for (int i = 0; i < NUM_AMOSTRAS; i++) {
      if (tempos_ia_us[i] > wcet_ia) wcet_ia = tempos_ia_us[i];
      if (tempos_ctrl_us[i] > wcet_ctrl) wcet_ctrl = tempos_ctrl_us[i];
      if (tempos_seg_us[i] > wcet_seg) wcet_seg = tempos_seg_us[i];
      if (tempos_s0_us[i] > wcet_s0) wcet_s0 = tempos_s0_us[i];
      if (tempos_s1_us[i] > wcet_s1) wcet_s1 = tempos_s1_us[i];
      if (tempos_s2_us[i] > wcet_s2) wcet_s2 = tempos_s2_us[i];
      if (tempos_led_us[i] > wcet_led) wcet_led = tempos_led_us[i];
      soma_ia += tempos_ia_us[i];
      soma_ctrl += tempos_ctrl_us[i];

      if (i < 5) {
        Serial.printf("%d,%lu,%lu,%lu,%lu,%lu,%lu\n",
                      i,
                      (unsigned long)tempos_ctrl_us[i],
                      (unsigned long)tempos_seg_us[i],
                      (unsigned long)tempos_s0_us[i],
                      (unsigned long)tempos_s1_us[i],
                      (unsigned long)tempos_s2_us[i],
                      (unsigned long)tempos_led_us[i]);
      }
    }

    Serial.println("\n================ RESUMO WCET (Periodo = 20000 us) ================");
    Serial.printf("Core 0 (IA)       -> WCET: %lu us (%.3f ms) | Media: %.1f us | Uso CPU: %.2f%%\n",
                  (unsigned long)wcet_ia, wcet_ia / 1000.0f, (float)soma_ia / NUM_AMOSTRAS, (wcet_ia / 20000.0f) * 100.0f);
    Serial.printf("Core 1 (Controle) -> WCET: %lu us (%.3f ms) | Media: %.1f us | Uso CPU: %.2f%%\n",
                  (unsigned long)wcet_ctrl, wcet_ctrl / 1000.0f, (float)soma_ctrl / NUM_AMOSTRAS, (wcet_ctrl / 20000.0f) * 100.0f);
    Serial.printf("  Detalhe Core 1  -> Seg: %lu | S0: %lu | S1: %lu | S2: %lu | LEDs: %lu (us)\n",
                  (unsigned long)wcet_seg, (unsigned long)wcet_s0, (unsigned long)wcet_s1,
                  (unsigned long)wcet_s2, (unsigned long)wcet_led);
    Serial.println("==================================================================");

    vTaskDelay(portMAX_DELAY);
  }

  vTaskDelay(pdMS_TO_TICKS(50));
}