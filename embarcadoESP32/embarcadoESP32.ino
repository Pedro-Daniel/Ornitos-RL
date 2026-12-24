#include <Arduino.h>
#include <math.h>
#include <policy_pesos.h>
#include <sensores_voo.h>
#include <ESP32Servo.h>

// ==============================================================================
// CHAVES DE BANCADA (ALTERE CONFORME O HARDWARE DISPONÍVEL)
// ==============================================================================
const bool USAR_BOTAO = false;               // false = ignora botão e inicia direto em voo IA
const bool ENTRADAS_JA_NORMALIZADAS = false; // false = aplica normalização aqui no ESP32

// ==============================================================================
// MAPEAMENTO DE PINOS (3 SERVOS + 2 LEDS PWM + BOTÃO + LED DE STATUS)
// ==============================================================================
const int NUM_SERVOS = 3;
const int NUM_LEDS_PWM = 2;

// q1 (Flap Esq - MG95S), q2 (Pitch Esq - MG90S), q3 (Tail - MG90S)
const int pinosServos[NUM_SERVOS] = {14, 27, 26};
Servo servos[NUM_SERVOS];

// q4 (Pitch Dir) e q5 (Cauda) simulados por brilho PWM
const int pinosLED[NUM_LEDS_PWM] = {25, 33};

// Botão de lançamento (INPUT_PULLUP + capacitor 100nF para GND) e LED de status (GPIO 2 onboard)
const int pinoBotao = 18;
const int pinoLedStatus = 2;

const int freqPWM = 5000;
const int resolucaoPWM = 8;

// ==============================================================================
// CONSTANTES DE NORMALIZAÇÃO (IDÊNTICAS AO ConfigNormalizacao DE ambienteOrnitos2.py)
// ==============================================================================
const int LIM_HIST = 25;
const int NUM_SENSORES_FRAME = 18; // 4 quat + 3 pqr + 5 qj + 1 pitot + 5 ações
const int LIM_FUT = 30;
const int NUM_ENTRADAS = 540;      // (25 * 18) + (30 * 3)
const int SIZE_REDE = 64;

const float ESCALA_PQR = NORM_ESCALA_PQR;                // rad/s
const float OFFSET_PITOT = NORM_OFFSET_PITOT;            // m/s
const float ESCALA_PITOT = NORM_ESCALA_PITOT;            // m/s
const float ESCALA_POS_FUTURA = NORM_ESCALA_POS_FUTURA;  // m

// Semiamplitudes mecânicas em radianos: [50°, 35°, 50°, 35°, 40°]
const float SEMIAMP_RAD[5] = {0.8726646f, 0.6108652f, 0.8726646f, 0.6108652f, 0.6981317f};

// ==============================================================================
// MÁQUINA DE ESTADOS DE SEGURANÇA E LANÇAMENTO
// ==============================================================================
enum EstadoVoo {
  BOOT_CHECK,
  FAULT_LOCKED,
  IDLE,
  PRE_ARM,
  LAUNCH_TRIGGER,
  ACTIVE_FLIGHT,
  CRASH_LOCKED
};

volatile EstadoVoo estado_atual = BOOT_CHECK;
bool apos_crash = false;
bool pre_arm_pronto = false;
unsigned long t_inicio_estado_ms = 0;

// Valores simbólicos (futuramente alimentados pela porta UART2 / TELEM2 da Pixhawk 6C)
volatile float accel_total_g = 1.0f; // >= 4.5g indica impacto
volatile float roll_deg = 0.0f;      // > 75° indica tombamento/impacto
volatile float pitch_deg = 0.0f;     // > 75° indica mergulho/impacto

// ==============================================================================
// VARIÁVEIS DE COMUNICAÇÃO ENTRE NÚCLEOS (50Hz)
// ==============================================================================
TaskHandle_t TaskIA_Handle;
TaskHandle_t TaskControle_Handle;

volatile float target_action[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
volatile float tempo_inferencia_ms = 0.0f;

const int NUM_AMOSTRAS_TESTE = 100;
int indice_amostra_atual = 0;

// ==============================================================================
// NORMALIZAÇÃO DAS 540 ENTRADAS (ESPELHO DO _get_obs() DO PYTHON)
// ==============================================================================
void normalizar_observacao(const float* obs_bruta, float* obs_norm) {
  if (ENTRADAS_JA_NORMALIZADAS) {
    memcpy(obs_norm, obs_bruta, NUM_ENTRADAS * sizeof(float));
    return;
  }

  // 1. Histórico temporal: 25 frames x 18 variáveis (índices 0..449)
  for (int f = 0; f < LIM_HIST; f++) {
    int base = f * NUM_SENSORES_FRAME;

    // [0..3] Quatérnion (qw, qx, qy, qz): já é unitário
    for (int k = 0; k < 4; k++) {
      obs_norm[base + k] = obs_bruta[base + k];
    }

    // [4..6] Giroscópio (p, q, r) em rad/s
    for (int k = 0; k < 3; k++) {
      obs_norm[base + 4 + k] = obs_bruta[base + 4 + k] / ESCALA_PQR;
    }

    // [7..11] Posição angular das 5 juntas (qj) em rad
    for (int k = 0; k < 5; k++) {
      obs_norm[base + 7 + k] = obs_bruta[base + 7 + k] / SEMIAMP_RAD[k];
    }

    // [12] Velocidade aerodinâmica do Pitot (vx_ar) em m/s -> centrada em 0.0
    obs_norm[base + 12] = (obs_bruta[base + 12] - OFFSET_PITOT) / ESCALA_PITOT;

    // [13..17] Ações anteriores da política: já estão em [-1.0, 1.0]
    for (int k = 0; k < 5; k++) {
      obs_norm[base + 13 + k] = obs_bruta[base + 13 + k];
    }
  }

  // 2. Trajetória futura local: 30 pontos x 3 coordenadas (índices 450..539)
  int offset_fut = LIM_HIST * NUM_SENSORES_FRAME;
  for (int i = 0; i < LIM_FUT * 3; i++) {
    obs_norm[offset_fut + i] = obs_bruta[offset_fut + i] / ESCALA_POS_FUTURA;
  }
}

// ==============================================================================
// INFERÊNCIA DA REDE NEURAL MLP (540 -> 64 -> 64 -> 5)
// ==============================================================================
void inferir_acao(const float* obs_norm, float* saida_motores) {
  float ativacao_camada1[SIZE_REDE];
  float ativacao_camada2[SIZE_REDE];

  // Camada 1: Entrada (540) -> Oculta 1 (64)
  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_0_bias[i];
    for (int j = 0; j < NUM_ENTRADAS; j++) {
      soma += mlp_extractor_policy_net_0_weight[i][j] * obs_norm[j];
    }
    ativacao_camada1[i] = tanhf(soma);
  }

  // Camada 2: Oculta 1 (64) -> Oculta 2 (64)
  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_2_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += mlp_extractor_policy_net_2_weight[i][j] * ativacao_camada1[j];
    }
    ativacao_camada2[i] = tanhf(soma);
  }

  // Camada 3: Oculta 2 (64) -> Saída (5)
  for (int i = 0; i < 5; i++) {
    float soma = action_net_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += action_net_weight[i][j] * ativacao_camada2[j];
    }
    saida_motores[i] = constrain(soma, -1.0f, 1.0f);
  }
}

// ==============================================================================
// AUXILIARES DE HARDWARE (LIGAR / NEUTRO / CORTAR PWM NO CRASH)
// ==============================================================================
void habilitar_atuadores() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (!servos[i].attached()) {
      servos[i].attach(pinosServos[i], 1000, 2000);
    }
  }
  for (int i = 0; i < NUM_LEDS_PWM; i++) {
    ledcAttach(pinosLED[i], freqPWM, resolucaoPWM);
  }
}

void comandar_neutro() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (servos[i].attached()) {
      servos[i].write(90);
    }
  }
  for (int i = 0; i < NUM_LEDS_PWM; i++) {
    ledcWrite(pinosLED[i], 127);
  }
}

void cortar_pwm_crash() {
  // Desanexa os servos e força 0V / duty 0 no PWM para desenergizar os motores no impacto
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (servos[i].attached()) {
      servos[i].detach();
    }
    pinMode(pinosServos[i], OUTPUT);
    digitalWrite(pinosServos[i], LOW);
  }
  for (int i = 0; i < NUM_LEDS_PWM; i++) {
    ledcWrite(pinosLED[i], 0);
  }
}

bool detectar_impacto() {
  bool choque_g = (accel_total_g >= 4.5f);
  bool inclinacao_anormal = (fabsf(roll_deg) > 75.0f) || (fabsf(pitch_deg) > 75.0f);
  return choque_g && inclinacao_anormal;
}

// ==============================================================================
// TASK 1 (CORE 0): NORMALIZAÇÃO E INFERÊNCIA DA IA (50Hz / 20ms)
// ==============================================================================
void TaskInferenciaIA(void *pvParameters) {
  const TickType_t xPeriod = pdMS_TO_TICKS(20);
  TickType_t xLastWakeTime = xTaskGetTickCount();

  float obs_normalizada[NUM_ENTRADAS];
  float acao_ia[5];

  for (;;) {
    if (estado_atual == ACTIVE_FLIGHT) {
      const float* leitura_bruta = sensores_voo[indice_amostra_atual];

      unsigned long t_inicio = micros();
      normalizar_observacao(leitura_bruta, obs_normalizada);
      inferir_acao(obs_normalizada, acao_ia);
      tempo_inferencia_ms = (micros() - t_inicio) / 1000.0f;

      for (int i = 0; i < 5; i++) {
        target_action[i] = acao_ia[i];
      }

      indice_amostra_atual++;
      if (indice_amostra_atual >= NUM_AMOSTRAS_TESTE) {
        indice_amostra_atual = 0;
      }
    } else {
      for (int i = 0; i < 5; i++) {
        target_action[i] = 0.0f;
      }
    }

    vTaskDelayUntil(&xLastWakeTime, xPeriod);
  }
}

// ==============================================================================
// TASK 2 (CORE 1): MÁQUINA DE ESTADOS DO BOTÃO E ATUADORES (50Hz / 20ms)
// ==============================================================================
void TaskControleSeguranca(void *pvParameters) {
  const TickType_t xPeriod = pdMS_TO_TICKS(20);
  TickType_t xLastWakeTime = xTaskGetTickCount();

  for (;;) {
    unsigned long agora = millis();
    bool btn_pressionado = (digitalRead(pinoBotao) == LOW);

    if (!USAR_BOTAO) {
      if (estado_atual != ACTIVE_FLIGHT) {
        habilitar_atuadores();
        estado_atual = ACTIVE_FLIGHT;
      }
    } else {
      switch (estado_atual) {
        case BOOT_CHECK:
          if (btn_pressionado) {
            estado_atual = FAULT_LOCKED;
          } else {
            habilitar_atuadores();
            comandar_neutro();
            estado_atual = IDLE;
          }
          break;

        case FAULT_LOCKED:
          // Trava até o botão ser solto (pisca LED rápido indicando falha no boot)
          comandar_neutro();
          digitalWrite(pinoLedStatus, (agora / 100) % 2);
          if (!btn_pressionado) {
            habilitar_atuadores();
            estado_atual = IDLE;
          }
          break;

        case IDLE:
          comandar_neutro();
          digitalWrite(pinoLedStatus, LOW);
          if (btn_pressionado) {
            t_inicio_estado_ms = agora;
            pre_arm_pronto = false;
            estado_atual = PRE_ARM;
          }
          break;

        case PRE_ARM: {
          comandar_neutro();
          // 2.0s no primeiro voo; 1.5s após ocorrer CRASH_LOCKED
          unsigned long tempo_exigido_ms = apos_crash ? 1500UL : 2000UL;

          if (btn_pressionado) {
            if ((agora - t_inicio_estado_ms) >= tempo_exigido_ms) {
              pre_arm_pronto = true;
              digitalWrite(pinoLedStatus, HIGH); // LED aceso fixo = pronto para arremessar
            } else {
              digitalWrite(pinoLedStatus, (agora / 250) % 2); // Piscando enquanto carrega
            }
          } else {
            // Borda de descida (botão solto)
            if (pre_arm_pronto) {
              t_inicio_estado_ms = agora;
              estado_atual = LAUNCH_TRIGGER;
            } else {
              // Soltou antes do tempo -> aborta e volta para IDLE
              estado_atual = IDLE;
            }
          }
          break;
        }

        case LAUNCH_TRIGGER:
          // Aguarda 200ms de estabilização do arremesso com superfícies neutras
          comandar_neutro();
          digitalWrite(pinoLedStatus, HIGH);
          if ((agora - t_inicio_estado_ms) >= 200UL) {
            indice_amostra_atual = 0;
            estado_atual = ACTIVE_FLIGHT;
          }
          break;

        case ACTIVE_FLIGHT:
          digitalWrite(pinoLedStatus, HIGH);
          if (detectar_impacto()) {
            cortar_pwm_crash();
            apos_crash = true;
            estado_atual = CRASH_LOCKED;
          }
          break;

        case CRASH_LOCKED:
          // PWM zerado; aguarda botão solto para reiniciar ciclo completo (IDLE -> PRE_ARM 1.5s)
          digitalWrite(pinoLedStatus, (agora / 500) % 2);
          if (!btn_pressionado) {
            habilitar_atuadores();
            comandar_neutro();
            estado_atual = IDLE;
          }
          break;
      }
    }

    // Aplica comandos diretamente nos 3 servos e 2 LEDs PWM apenas durante ACTIVE_FLIGHT
    if (estado_atual == ACTIVE_FLIGHT) {
      for (int i = 0; i < NUM_SERVOS; i++) {
        if (i != 2){
          float acao = constrain(target_action[i], -1.0f, 1.0f);
          int angulo = (int)((acao + 1.0f) * 90.0f);
          servos[i].write(angulo);
        }
        else{
          float acao = constrain(target_action[4], -1.0f, 1.0f);
          int angulo = (int)((acao + 1.0f) * 90.0f);
          servos[i].write(angulo);
        }
      }
      for (int i = 0; i < NUM_LEDS_PWM; i++) {
        float acao = constrain(target_action[NUM_SERVOS + i], -1.0f, 1.0f);
        int pwm_val = (int)((acao + 1.0f) * 127.5f);
        ledcWrite(pinosLED[i], pwm_val);
      }
    }

    // Telemetria serial (5 ações + estado + tempo da IA em ms)
    // REMOVER QUANDO FOR RODAR NA PRÁTICA!
    // Serial.print(target_action[0]); Serial.print(",");
    // Serial.print(target_action[1]); Serial.print(",");
    // Serial.print(target_action[2]); Serial.print(",");
    // Serial.print(target_action[3]); Serial.print(",");
    // Serial.print(target_action[4]); Serial.print(",");
    // Serial.print((int)estado_atual); Serial.print(",");
    // Serial.println(tempo_inferencia_ms);

    vTaskDelayUntil(&xLastWakeTime, xPeriod);
  }
}

// ==============================================================================
// SETUP E INICIALIZAÇÃO
// ==============================================================================
void setup() {
  Serial.begin(115200);

  pinMode(pinoBotao, INPUT_PULLUP);
  pinMode(pinoLedStatus, OUTPUT);
  digitalWrite(pinoLedStatus, LOW);

  // Reserva timers para os 3 servos antes de anexar os LEDs PWM
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);

  delay(2000);

  habilitar_atuadores();
  comandar_neutro();

  // Task da IA delegada ao CORE 0
  xTaskCreatePinnedToCore(TaskInferenciaIA, "Inferencia_IA", 16384, NULL, 1, &TaskIA_Handle, 0);

  // Task de Segurança, Botão e Atuadores delegada ao CORE 1 (maior prioridade)
  xTaskCreatePinnedToCore(TaskControleSeguranca, "Controle_Seg", 6144, NULL, 2, &TaskControle_Handle, 1);
}

void loop() {
  vTaskDelay(portMAX_DELAY);
}