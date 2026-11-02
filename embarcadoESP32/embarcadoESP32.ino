#include <Arduino.h>
#include <math.h>
#include <policy_pesos.h>
#include <sensores_voo.h>
#include <ESP32Servo.h>

Servo meuServo;
const int pinoServo = 14; // Fio laranja do MG90S (Flap Esquerdo)

// Pinos para os 4 LEDs restantes (Simulando os motores q2 a q5)
const int pinosLED[4] = {27, 26, 25, 33}; 

const int freqPWM = 5000;
const int resolucaoPWM = 8; 

TaskHandle_t TaskIA_Handle;
TaskHandle_t TaskMotores_Handle;

// Variáveis de Comunicação
volatile float target_action[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; // Saída bruta e limitada da IA (50Hz)
float posicao_suave[5] = {0.0, 0.0, 0.0, 0.0, 0.0};          // Saída filtrada (250Hz)

volatile float tempo_inferencia_ms = 0.0; // Medidor de desempenho

// Filtro Passa-Baixa
const float freq_corte = 7.0;         
const float dt_motores = 1.0 / 250.0; 
float alpha_servo = 0.0; // Será calculado no setup() para evitar o bug do C++

const int NUM_AMOSTRAS_TESTE = 100;
int indice_amostra_atual = 0;

const int SIZE_REDE = 64;
const int NUM_ENTRADAS = 540;

float last_policy_action[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
const float limiter_deltas[5] = {0.26, 0.33428571, 0.26, 0.33428571, 0.2925};

// ---------------------------------------------------------
// FUNÇÃO PURA DA REDE NEURAL
// ---------------------------------------------------------
void inferir_acao(const float* obs_atual, float* saida_motores) {
  float ativacao_camada1[SIZE_REDE];
  float ativacao_camada2[SIZE_REDE];

  // Camada 1: Entrada (540) -> Oculta 1 (64)
  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_0_bias[i];
    for (int j = 0; j < NUM_ENTRADAS; j++) {
      soma += mlp_extractor_policy_net_0_weight[i][j] * obs_atual[j];
    }
    ativacao_camada1[i] = tanh(soma);
  }

  // Camada 2: Oculta 1 (64) -> Oculta 2 (64)
  for (int i = 0; i < SIZE_REDE; i++) {
    float soma = mlp_extractor_policy_net_2_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += mlp_extractor_policy_net_2_weight[i][j] * ativacao_camada1[j];
    }
    ativacao_camada2[i] = tanh(soma);
  }

  // Camada 3: Oculta 2 (64) -> Saída (2)
  for (int i = 0; i < 5; i++) {
    float soma = action_net_bias[i];
    for (int j = 0; j < SIZE_REDE; j++) {
      soma += action_net_weight[i][j] * ativacao_camada2[j];
    }
    saida_motores[i] = constrain(soma, -1.0f, 1.0f);
  }
}

// ---------------------------------------------------------
// TASK 1: INFERÊNCIA DA IA (50Hz / 20ms)
// ---------------------------------------------------------
void TaskInferenciaIA(void *pvParameters) {
  const TickType_t xPeriod = 20 / portTICK_PERIOD_MS; // porTICK_PERIOD_MS = 1ms -> periodTask = (20/1ms) = 0.02s -> freqTask = 1/0.02s = 50Hz
  TickType_t xLastWakeTime = xTaskGetTickCount();

  for (;;) {
    const float* leitura_frame_atual = sensores_voo[indice_amostra_atual];
    float acao_bruta[5];
    
    // --- CRONÔMETRO INICIADO ---
    unsigned long t_inicio = micros();
    
    inferir_acao(leitura_frame_atual, acao_bruta);
    
    // --- CRONÔMETRO PARADO ---
    tempo_inferencia_ms = (micros() - t_inicio) / 1000.0; // Converte para ms

    for(int i = 0; i < 5; i++) {
      float limite_inf = last_policy_action[i] - limiter_deltas[i];
      float limite_sup = last_policy_action[i] + limiter_deltas[i];
      float acao_limitada = constrain(acao_bruta[i], limite_inf, limite_sup);
      
      last_policy_action[i] = acao_limitada;
      target_action[i] = acao_limitada;
    }
    
    indice_amostra_atual++;
    if (indice_amostra_atual >= NUM_AMOSTRAS_TESTE) {
      indice_amostra_atual = 0;
    }

    // Aguarda o resto do ciclo de 20ms
    vTaskDelayUntil(&xLastWakeTime, xPeriod);

  }
}
// ---------------------------------------------------------
// TASK 2: FILTRO E ATUADORES (250Hz / 4ms)
// ---------------------------------------------------------
void TaskControleMotores(void *pvParameters) {
  const TickType_t xPeriod = 4 / portTICK_PERIOD_MS; // porTICK_PERIOD_MS = 1ms -> freq = 1/0.004s = 250Hz
  TickType_t xLastWakeTime = xTaskGetTickCount();

//  

  for (;;) {
    for(int i = 0; i < 5; i++) {
      // Aplica o Filtro Passa-Baixa
      posicao_suave[i] = (alpha_servo * target_action[i]) + ((1.0 - alpha_servo) * posicao_suave[i]);
      
      if (i == 0) {
        // Mapeia para o Servo (0 a 180 graus físicos)
        int angulo = (posicao_suave[0] + 1.0) * 90.0; 
        meuServo.write(angulo);
      } else {
        // Mapeia para os LEDs
        float acao_clipada = constrain(posicao_suave[i], -1.0, 1.0); 
        int pwm_val = (acao_clipada + 1.0) * 127.5; 
        ledcWrite(pinosLED[i - 1], pwm_val); 
      }
    }

    // Plota a curva suave (Não se coloca print em tarefa de tempo real)
    Serial.print(posicao_suave[0]); Serial.print(",");
    Serial.print(posicao_suave[1]); Serial.print(",");
    Serial.print(posicao_suave[2]); Serial.print(",");
    Serial.print(posicao_suave[3]); Serial.print(",");
    Serial.print(posicao_suave[4]); Serial.print(",");

    // A sexta linha no gráfico será o tempo de cálculo da IA em ms
    Serial.println(tempo_inferencia_ms);

    vTaskDelayUntil(&xLastWakeTime, xPeriod);
  }
}

// ---------------------------------------------------------
// SETUP E INICIALIZAÇÃO
// ---------------------------------------------------------
void setup() {
  Serial.begin(115200);

  // Calcula o alpha DEPOIS que o processador ligou
  alpha_servo = 1.0 - exp(-2.0 * PI * freq_corte * dt_motores);

  meuServo.attach(pinoServo, 1000, 2000);

  for(int i = 0; i < 4; i++) {
    ledcAttach(pinosLED[i], freqPWM, resolucaoPWM);
  }

  // O SEGREDO DO ESP32: Multiprocessamento Simétrico
  
  // Task da IA (Matemática Pesada) delegada ao CORE 0
  xTaskCreatePinnedToCore(TaskInferenciaIA, "Inferencia_IA", 15000, NULL, 1, &TaskIA_Handle, 0);
  
  // Task dos Motores e Filtro (Impressão Serial) delegada ao CORE 1
  xTaskCreatePinnedToCore(TaskControleMotores, "Controle_Motores", 5000, NULL, 2, &TaskMotores_Handle, 1);
}

void loop() {
  vTaskDelay(portMAX_DELAY); 
}