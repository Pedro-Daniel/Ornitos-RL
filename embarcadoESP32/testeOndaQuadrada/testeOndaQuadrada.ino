#include <ESP32Servo.h>

Servo meuServo;
const int PINO_SERVO = 14;         // Fio laranja do MG90S (PWM)
const int PINO_TRIGGER = 33;

// Limite da junta q5_tail no XML (40 graus = 0.6981 rad) e fração de teste (0.2 = ±8 graus)
const float LIMITE_MAX_RAD = 40.0f;
const float AMPLITUDE = 1.0f;

int MAX_ANGLE = LIMITE_MAX_RAD*AMPLITUDE;

void setup() {
  Serial.begin(115200);

  pinMode(PINO_TRIGGER, OUTPUT);
  digitalWrite(PINO_TRIGGER, LOW);

  meuServo.attach(PINO_SERVO);
  meuServo.write(90);

  delay(2000);

  Serial.println("# Sistema pronto! Servo no centro teórico.");
}

void loop() {
  digitalWrite(PINO_TRIGGER, HIGH);
  meuServo.write(90 + MAX_ANGLE);

  delay(1000);
  digitalWrite(PINO_TRIGGER, LOW);
  meuServo.write(90 - MAX_ANGLE);
  delay(1000);
}