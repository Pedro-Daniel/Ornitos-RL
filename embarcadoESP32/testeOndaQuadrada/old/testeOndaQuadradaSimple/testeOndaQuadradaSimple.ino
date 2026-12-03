#include <ESP32Servo.h>

Servo meuServo1;
const int PINO_SERVO1 = 14;         // Fio laranja do MG90S (PWM)
Servo meuServo2;
const int PINO_SERVO2 = 27;
Servo meuServo3;
const int PINO_SERVO3 = 26;

const int PINO_TRIGGER = 33;

// Limite da junta q5_tail no XML (40 graus = 0.6981 rad) e fração de teste (0.2 = ±8 graus)
const float LIMITE_MAX_RAD = 30.0f;
const float AMPLITUDE = 1.0f;

int MAX_ANGLE = LIMITE_MAX_RAD*AMPLITUDE;

void setup() {
  Serial.begin(115200);

  pinMode(PINO_TRIGGER, OUTPUT);
  digitalWrite(PINO_TRIGGER, LOW);

  meuServo1.attach(PINO_SERVO1);
  meuServo1.write(90);

  meuServo2.attach(PINO_SERVO2);
  meuServo2.write(90);

  meuServo3.attach(PINO_SERVO3);
  meuServo3.write(90);

  delay(2000);

  Serial.println("# Sistema pronto! Servo no centro teórico.");
}

void loop() {
  digitalWrite(PINO_TRIGGER, HIGH);
  meuServo1.write(90 + MAX_ANGLE);
  meuServo2.write(90 + MAX_ANGLE);
  meuServo3.write(90 + MAX_ANGLE);
  delay(1000);

  digitalWrite(PINO_TRIGGER, LOW);
  meuServo1.write(90 - MAX_ANGLE);
  meuServo2.write(90 - MAX_ANGLE);
  meuServo3.write(90 - MAX_ANGLE);
  delay(1000);
}