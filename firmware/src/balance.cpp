// Balance firmware v1 — tilt-only PD (no encoders)
// Upload with environment "balance". Serial monitor 115200.
//
// ROBOT MOUNTING ASSUMED (change the CONFIG block if yours differs):
//   IMU stuck flat on the plate near the bottom, chip side facing FRONT,
//   the board's printed X arrow pointing UP.
//
// Wi-Fi: the ESP32 makes its own network  SBR-ESP32 / balance123  (ESP32 = 192.168.4.1)
//   Telemetry: UDP broadcast to port 4210, format in docs/interface.md
//   Commands : UDP text to 192.168.4.1 port 4211
//       G,<Kp>,<Kd>,<offset_deg>   set gains       M,1 = arm   M,0 = stop
//
// Serial commands (type, then Enter) — same things without the dashboard:
//   g          arm: balancing starts once the robot is held within 5 deg of upright
//   s          STOP motors
//   p 12.5     set Kp            d 0.8   set Kd          o 1.5   set offset (deg)
//   c          toggle check print: acc_deg, gyro-integrated deg, theta deg (use to verify signs)
//   f          wheel direction test: both wheels "forward" for 1 s (lift the robot first!)
//   r          print settings and supply voltage
//   w          toggle raw axes print (g and deg/s) - used once after mounting the IMU
//
// Signs: theta > 0 when the TOP leans toward FRONT. u > 0 drives toward FRONT.
//        u = Kp*(theta - offset) + Kd*theta_dot   (theta in rad, u = volts/10)

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <math.h>

// ===================== CONFIG (edit after the checks) =====================
// IMU axes: index 0 = X, 1 = Y, 2 = Z
const int   ACC_UP_AXIS   = 0;   const float ACC_UP_SIGN  = +1.0f;  // axis pointing up
const int   ACC_FWD_AXIS  = 2;   const float ACC_FWD_SIGN = +1.0f;  // axis pointing FRONT
const int   GYRO_AXIS     = 1;   const float GYRO_SIGN    = -1.0f;  // axle axis; sign so forward tilt rate > 0

// Motors: +1 or -1 so that a positive command rolls the robot toward FRONT (set with 'f' test)
const float MOTOR_A_DIR = +1.0f;   // left  (AO1/AO2)
const float MOTOR_B_DIR = -1.0f;   // right (BO1/BO2), mounted mirrored
// Deadband in volts per motor (from motor_test: duty% x supply voltage)
const float V_DEADBAND_A = 0.5f;   // measured 20 Dec: starts at 5 % of 12.45 V = 0.62 V; use ~80 %
const float V_DEADBAND_B = 0.5f;   // measured 20 Dec: starts at 5 % of 12.45 V = 0.62 V; use ~80 %

float Kp = 10.0f;          // u per rad
float Kd = 0.6f;           // u per rad/s
float offsetDeg = 0.0f;    // balance point trim

const float ARM_WINDOW_DEG = 5.0f;    // start only when this close to upright
const float CUTOFF_DEG     = 35.0f;   // motors off beyond this
const float LOW_VOLTS      = 10.5f;
// =========================================================================

const int STBY = 4;
const int PWMA = 25, AIN1 = 26, AIN2 = 27;
const int PWMB = 13, BIN1 = 14, BIN2 = 23;
const int VSENSE = 34, LED_PIN = 2;
const int IMU_PWR = 32;   // IMU VCC can be wired here instead of 3V3
const int CH_A = 0, CH_B = 1;
const uint8_t MPU_ADDR = 0x68;

const uint32_t LOOP_US = 5000;           // 200 Hz
const float DT = LOOP_US / 1e6f;
const float ALPHA = 0.98f;
const float ACC_LSB = 16384.0f, GYRO_LSB_DPS = 65.5f;

enum Mode : uint8_t { MODE_OFF = 0, MODE_BAL = 1, MODE_CUTOFF = 2, MODE_LOWV = 3 };
Mode mode = MODE_OFF;
bool armed = false;
bool checkPrint = false;
bool rawPrint = false;   // 'w': raw axes, used once after mounting to set the CONFIG axes

float gyroBias = 0, thetaDeg = 0, gyroOnlyDeg = 0, rateDps = 0, accDegLast = 0;
float vSupply = 12.0f, uLast = 0;

WiFiUDP udp;
IPAddress bcast(192, 168, 4, 255);

struct __attribute__((packed)) Sample {
  uint32_t t_us; float theta, theta_dot, phi, phi_dot, u, v; uint8_t mode; uint8_t pad[3];
};
struct __attribute__((packed)) Packet {
  char s, b; uint8_t ver, count; uint16_t seq; Sample smp[10];
};
Packet pkt;
uint16_t seq = 0;

// ---------------- IMU ----------------
void writeReg(uint8_t r, uint8_t v) { Wire.beginTransmission(MPU_ADDR); Wire.write(r); Wire.write(v); Wire.endTransmission(); }
uint8_t readReg(uint8_t r) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(r); Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1); return Wire.read();
}
bool readImu(int16_t a[3], int16_t g[3]) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);
  if (Wire.available() < 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) { uint8_t hi = Wire.read(), lo = Wire.read(); v[i] = (int16_t)((hi << 8) | lo); }
  a[0] = v[0]; a[1] = v[1]; a[2] = v[2]; g[0] = v[4]; g[1] = v[5]; g[2] = v[6];
  return true;
}
float accAngleDeg(const int16_t a[3]) {
  float up = ACC_UP_SIGN * a[ACC_UP_AXIS];
  float fwd = ACC_FWD_SIGN * a[ACC_FWD_AXIS];
  // leaning toward FRONT makes gravity appear toward the back: fwd reads negative
  return atan2f(-fwd, up) * 180.0f / PI;
}

// ---------------- Motors ----------------
void pwmSetup() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PWMA, 20000, 10); ledcAttach(PWMB, 20000, 10);
#else
  ledcSetup(CH_A, 20000, 10); ledcAttachPin(PWMA, CH_A);
  ledcSetup(CH_B, 20000, 10); ledcAttachPin(PWMB, CH_B);
#endif
}
void pwmWrite(bool a, int duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(a ? PWMA : PWMB, duty);
#else
  ledcWrite(a ? CH_A : CH_B, duty);
#endif
}
// volts > 0 means "roll toward FRONT" after the direction constant
void driveMotor(bool isA, float volts) {
  float dir = isA ? MOTOR_A_DIR : MOTOR_B_DIR;
  float vdb = isA ? V_DEADBAND_A : V_DEADBAND_B;
  float v = dir * volts;
  if (fabsf(volts) > 0.05f) v += (v > 0 ? vdb : -vdb);   // deadband compensation
  else v = 0;
  float duty = constrain(fabsf(v) / max(vSupply, 6.0f), 0.0f, 1.0f);
  int in1 = isA ? AIN1 : BIN1, in2 = isA ? AIN2 : BIN2;
  digitalWrite(in1, v > 0 ? HIGH : LOW);
  digitalWrite(in2, v < 0 ? HIGH : LOW);
  pwmWrite(isA, (int)(duty * 1023));
}
void motorsOff() { driveMotor(true, 0); driveMotor(false, 0); digitalWrite(STBY, LOW); }
void motorsU(float u) {   // u in [-1,1], volts = 10u
  u = constrain(u, -1.0f, 1.0f);
  digitalWrite(STBY, HIGH);
  driveMotor(true, 10.0f * u); driveMotor(false, 10.0f * u);
}

float readSupply() {
  uint32_t mv = 0; for (int i = 0; i < 4; i++) mv += analogReadMilliVolts(VSENSE);
  return (mv / 4.0f) / 1000.0f * (122.0f / 22.0f);
}

// ---------------- Commands ----------------
void printSettings() {
  Serial.printf("# Kp=%.3f Kd=%.3f offset=%.2f deg | armed=%d mode=%u | supply %.2f V | theta %.2f deg\n",
                Kp, Kd, offsetDeg, armed, mode, vSupply, thetaDeg);
}
void stopNow(const char *why) { armed = false; mode = MODE_OFF; motorsOff(); Serial.printf("# STOP (%s)\n", why); }

void handleLine(String line) {
  line.trim(); if (line.length() == 0) return;
  char c = tolower(line[0]);
  float val = line.length() > 1 ? line.substring(1).toFloat() : NAN;
  switch (c) {
    case 'g': armed = true; Serial.println("# ARMED: hold the robot upright, it starts within 5 deg"); break;
    case 's': stopNow("serial"); break;
    case 'p': if (!isnan(val)) Kp = val; printSettings(); break;
    case 'd': if (!isnan(val)) Kd = val; printSettings(); break;
    case 'o': if (!isnan(val)) offsetDeg = val; printSettings(); break;
    case 'c': checkPrint = !checkPrint; Serial.println(checkPrint ? "acc_deg,gyro_only_deg,theta_deg" : "# check print off"); break;
    case 'r': printSettings(); break;
    case 'w': rawPrint = !rawPrint; Serial.println(rawPrint ? "ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps" : "# raw print off"); break;
    case 'f':
      if (armed) { Serial.println("# disarm first (s)"); break; }
      Serial.println("# both wheels FORWARD (toward FRONT) for 1 s");
      motorsU(0.3f); delay(1000); motorsOff(); break;
  }
}
void handleUdp() {
  int n = udp.parsePacket(); if (n <= 0) return;
  char buf[64]; int len = udp.read(buf, sizeof(buf) - 1); if (len <= 0) return; buf[len] = 0;
  if (buf[0] == 'G') {
    float kp, kd, off;
    if (sscanf(buf, "G,%f,%f,%f", &kp, &kd, &off) == 3) { Kp = kp; Kd = kd; offsetDeg = off; printSettings(); }
  } else if (buf[0] == 'M') {
    if (buf[2] == '1') { armed = true; Serial.println("# ARMED via UDP"); }
    else stopNow("udp");
  }
}

// ---------------- Setup / loop ----------------
void setup() {
  pinMode(STBY, OUTPUT); digitalWrite(STBY, LOW);
  pinMode(AIN1, OUTPUT); pinMode(AIN2, OUTPUT); pinMode(BIN1, OUTPUT); pinMode(BIN2, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pwmSetup(); motorsOff();
  analogSetPinAttenuation(VSENSE, ADC_11db);
  Serial.begin(115200); delay(300);
  Serial.println("\n=== BALANCE v1 ===");

  // IMU power from GPIO 32 (IMU draws ~4 mA; a GPIO can supply that). Harmless if IMU VCC is on 3V3.
  pinMode(IMU_PWR, OUTPUT); digitalWrite(IMU_PWR, HIGH); delay(100);
  Wire.begin(21, 22); Wire.setClock(400000);
  uint8_t who = readReg(0x75);
  Serial.printf("# WHO_AM_I 0x%02X\n", who);
  if (who == 0x00 || who == 0xFF) {
    Serial.println("# ERROR: IMU not found. Check SDA 21 / SCL 22 / 3V3 / GND.");
    while (true) { digitalWrite(LED_PIN, !digitalRead(LED_PIN)); delay(100); }
  }
  writeReg(0x6B, 0x00); delay(100);
  writeReg(0x1A, 0x03); writeReg(0x1B, 0x08); writeReg(0x1C, 0x00);

  Serial.println("# Calibrating gyro: keep the robot STILL for 2 s");
  digitalWrite(LED_PIN, HIGH);
  int16_t a[3], g[3]; long sum = 0; int good = 0;
  for (int i = 0; i < 400; i++) { if (readImu(a, g)) { sum += g[GYRO_AXIS]; good++; } delay(5); }
  gyroBias = good ? (float)sum / good : 0;
  digitalWrite(LED_PIN, LOW);
  readImu(a, g); thetaDeg = accAngleDeg(a); gyroOnlyDeg = thetaDeg;
  Serial.printf("# gyro bias %.1f counts, start theta %.2f deg\n", gyroBias, thetaDeg);

  WiFi.mode(WIFI_AP);
  WiFi.softAP("SBR-ESP32", "balance123");
  udp.begin(4211);
  Serial.printf("# Wi-Fi SBR-ESP32 up, ESP32 at %s\n", WiFi.softAPIP().toString().c_str());
  vSupply = readSupply();
  printSettings();
  Serial.println("# type g to arm, s to stop, c to check signs");
}

void loop() {
  static uint32_t next = micros();
  static int k = 0, vcount = 0, cprint = 0;
  static String line;

  while (Serial.available()) {
    char ch = Serial.read();
    // single-letter commands act at once (no Enter needed); p/d/o take a number, then Enter
    if (line.length() == 0 && strchr("gsScCrRfFGwW", ch)) { handleLine(String(ch)); continue; }
    if (ch == '\n' || ch == '\r') { handleLine(line); line = ""; } else line += ch;
  }

  if ((int32_t)(micros() - next) < 0) return;
  next += LOOP_US;
  if ((int32_t)(micros() - next) > (int32_t)(4 * LOOP_US)) next = micros();   // resync after a stall

  int16_t a[3], g[3];
  if (!readImu(a, g)) { stopNow("IMU read failed"); return; }
  accDegLast = accAngleDeg(a);
  rateDps = GYRO_SIGN * ((float)g[GYRO_AXIS] - gyroBias) / GYRO_LSB_DPS;
  gyroOnlyDeg += rateDps * DT;
  thetaDeg = ALPHA * (thetaDeg + rateDps * DT) + (1.0f - ALPHA) * accDegLast;

  if (++vcount >= 20) { vcount = 0; vSupply = 0.8f * vSupply + 0.2f * readSupply(); handleUdp(); }

  float th = (thetaDeg - offsetDeg) * PI / 180.0f;
  float thd = rateDps * PI / 180.0f;
  float u = 0;

  if (vSupply < LOW_VOLTS && vSupply > 3.0f) { mode = MODE_LOWV; armed = false; motorsOff(); }
  else if (mode == MODE_BAL) {
    if (fabsf(thetaDeg - offsetDeg) > CUTOFF_DEG) { mode = MODE_CUTOFF; armed = false; motorsOff(); Serial.println("# FELL: cutoff"); }
    else if (!armed) { mode = MODE_OFF; motorsOff(); }
    else { u = constrain(Kp * th + Kd * thd, -1.0f, 1.0f); motorsU(u); }
  } else {
    motorsOff();
    if (armed && fabsf(thetaDeg - offsetDeg) < ARM_WINDOW_DEG) { mode = MODE_BAL; Serial.println("# BALANCING"); }
    else if (mode != MODE_LOWV && mode != MODE_CUTOFF) mode = MODE_OFF;
    if (armed && mode == MODE_CUTOFF) mode = MODE_OFF;   // re-armed after a fall
  }
  uLast = u;

  Sample &s = pkt.smp[k];
  s.t_us = micros(); s.theta = th; s.theta_dot = thd; s.phi = 0; s.phi_dot = 0;
  s.u = u; s.v = vSupply; s.mode = mode; s.pad[0] = s.pad[1] = s.pad[2] = 0;
  if (++k >= 10) {
    k = 0; pkt.s = 'S'; pkt.b = 'B'; pkt.ver = 0; pkt.count = 10; pkt.seq = seq++;
    udp.beginPacket(bcast, 4210); udp.write((uint8_t *)&pkt, sizeof(pkt)); udp.endPacket();
  }

  static int rprint = 0;
  if (rawPrint && ++rprint >= 20) {   // 10 Hz
    rprint = 0;
    Serial.printf("%.2f,%.2f,%.2f,%.1f,%.1f,%.1f\n", a[0] / ACC_LSB, a[1] / ACC_LSB, a[2] / ACC_LSB,
                  g[0] / GYRO_LSB_DPS, g[1] / GYRO_LSB_DPS, g[2] / GYRO_LSB_DPS);
  }
  if (checkPrint && ++cprint >= 10) {   // 20 Hz
    cprint = 0;
    Serial.printf("%.2f,%.2f,%.2f\n", accDegLast, gyroOnlyDeg, thetaDeg);
  }
}
