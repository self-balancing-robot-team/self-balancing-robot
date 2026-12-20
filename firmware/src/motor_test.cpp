// Motor test for the TB6612FNG (HW-166) — Day 4
// Type a letter in the serial monitor (115200 baud), then press Enter:
//   a = motor A (left):  forward 2 s, stop, backward 2 s, stop
//   b = motor B (right): forward 2 s, stop, backward 2 s, stop
//   d = deadband sweep on motor A: duty rises 0 -> 40 % in 1 % steps;
//       watch the wheel and note the duty when it first turns
//   e = same deadband sweep on motor B
//   v = print the supply voltage (GPIO34 divider)
//   s = STOP everything
// Safety: motors are off at start (STBY low). Any 's' stops at once.
#include <Arduino.h>

// --- pins (docs/interface.md) ---
const int STBY = 4;
const int PWMA = 25, AIN1 = 26, AIN2 = 27;   // motor A = left
const int PWMB = 13, BIN1 = 14, BIN2 = 23;   // motor B = right
const int VSENSE = 34;                       // 100k / 22k divider

const int PWM_FREQ = 20000;   // 20 kHz: silent
const int PWM_BITS = 10;      // duty 0..1023
const int CH_A = 0, CH_B = 1;

float supplyVolts() {
  uint32_t mv = 0;
  for (int i = 0; i < 16; i++) mv += analogReadMilliVolts(VSENSE);
  return (mv / 16.0f) / 1000.0f * (122.0f / 22.0f);
}

void pwmSetup() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PWMA, PWM_FREQ, PWM_BITS);
  ledcAttach(PWMB, PWM_FREQ, PWM_BITS);
#else
  ledcSetup(CH_A, PWM_FREQ, PWM_BITS); ledcAttachPin(PWMA, CH_A);
  ledcSetup(CH_B, PWM_FREQ, PWM_BITS); ledcAttachPin(PWMB, CH_B);
#endif
}

void pwmWrite(char m, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(m == 'A' ? PWMA : PWMB, duty);
#else
  ledcWrite(m == 'A' ? CH_A : CH_B, duty);
#endif
}

// u in [-1, 1]; positive = "forward" for that motor's wiring
void drive(char m, float u) {
  u = constrain(u, -1.0f, 1.0f);
  int in1 = (m == 'A') ? AIN1 : BIN1;
  int in2 = (m == 'A') ? AIN2 : BIN2;
  if (u > 0)      { digitalWrite(in1, HIGH); digitalWrite(in2, LOW); }
  else if (u < 0) { digitalWrite(in1, LOW);  digitalWrite(in2, HIGH); }
  else            { digitalWrite(in1, LOW);  digitalWrite(in2, LOW); }
  pwmWrite(m, (int)(fabsf(u) * 1023));
}

void stopAll() {
  drive('A', 0); drive('B', 0);
  digitalWrite(STBY, LOW);
  Serial.println(">> STOPPED (STBY low)");
}

// wait ms, but stop immediately if 's' arrives; returns false if stopped
bool waitOrStop(unsigned long ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < ms) {
    if (Serial.available()) {
      char c = Serial.read();
      if (c == 's' || c == 'S') { stopAll(); return false; }
    }
    delay(5);
  }
  return true;
}

void directionTest(char m) {
  const char *name = (m == 'A') ? "A (left)" : "B (right)";
  Serial.printf("Motor %s  supply %.2f V\n", name, supplyVolts());
  digitalWrite(STBY, HIGH);
  Serial.printf("  FORWARD at 50%%  -> note which way the shaft turns\n");
  drive(m, 0.5f);  if (!waitOrStop(2000)) return;
  drive(m, 0);     if (!waitOrStop(700)) return;
  Serial.printf("  BACKWARD at 50%% -> should be the opposite way\n");
  drive(m, -0.5f); if (!waitOrStop(2000)) return;
  stopAll();
}

void deadbandSweep(char m) {
  Serial.printf("Deadband sweep, motor %c. Watch the wheel. 's' stops.\n", m);
  float vs = supplyVolts();
  digitalWrite(STBY, HIGH);
  for (int pct = 0; pct <= 40; pct++) {
    drive(m, pct / 100.0f);
    Serial.printf("  duty %2d %%  ~ %.2f V at the motor\n", pct, vs * pct / 100.0f);
    if (!waitOrStop(500)) return;
  }
  stopAll();
  Serial.println("Note the FIRST duty where the wheel kept turning.");
}

void setup() {
  pinMode(STBY, OUTPUT); digitalWrite(STBY, LOW);   // motors off first
  pinMode(AIN1, OUTPUT); pinMode(AIN2, OUTPUT);
  pinMode(BIN1, OUTPUT); pinMode(BIN2, OUTPUT);
  pwmSetup();
  drive('A', 0); drive('B', 0);
  analogSetPinAttenuation(VSENSE, ADC_11db);
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== MOTOR TEST ===  a / b = direction, d / e = deadband, v = volts, s = stop");
  Serial.printf("Supply: %.2f V\n", supplyVolts());
}

void loop() {
  if (!Serial.available()) { delay(10); return; }
  char c = Serial.read();
  switch (c) {
    case 'a': case 'A': directionTest('A'); break;
    case 'b': case 'B': directionTest('B'); break;
    case 'd': case 'D': deadbandSweep('A'); break;
    case 'e': case 'E': deadbandSweep('B'); break;
    case 'v': case 'V': Serial.printf("Supply: %.2f V\n", supplyVolts()); break;
    case 's': case 'S': stopAll(); break;
    default: break;   // ignore Enter / newline
  }
}
