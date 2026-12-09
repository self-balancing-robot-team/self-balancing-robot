// Day 2: gyro bias calibration + complementary filter for tilt angle
// Wiring (unchanged): VCC -> 3V3, GND -> GND, SDA -> GPIO21, SCL -> GPIO22
// Sensor: MPU6500 (WHO_AM_I 0x70), same registers as MPU6050 for accel/gyro
//
// Bench test orientation: board lying flat, tilt it like opening a book
// (rotation about the sensor's Y axis). Angle is 0 when flat.
//
// Serial output at 50 Hz (115200 baud):
//   t_ms,acc_deg,gyro_only_deg,theta_deg
//   acc_deg       angle from accelerometer only  (no drift, but noisy and
//                 fooled by shaking)
//   gyro_only_deg angle from integrating the gyro only (smooth, but drifts)
//   theta_deg     complementary filter = best of both. This is what the
//                 robot will use.

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

const uint8_t MPU_ADDR = 0x68;
const int LED_PIN = 2;

const uint32_t LOOP_PERIOD_US = 5000;     // 5 ms = 200 Hz (control-loop rate)
const float DT = LOOP_PERIOD_US / 1e6f;   // 0.005 s
const int PRINT_EVERY = 4;                // print every 4th loop = 50 Hz

const float ACC_LSB_PER_G = 16384.0f;     // +-2 g
const float GYRO_LSB_PER_DPS = 65.5f;     // +-500 deg/s

// Filter weight. Higher = trust gyro more.
// Time constant = ALPHA*DT/(1-ALPHA) = 0.98*0.005/0.02 = 0.245 s
const float ALPHA = 0.98f;

// If tilting the board makes acc_deg and gyro_only_deg move in OPPOSITE
// directions, change this to -1.0f.
const float GYRO_SIGN = 1.0f;

float gyroBiasY = 0;        // measured at startup, in raw counts
float theta = 0;            // filtered angle [deg]
float gyroOnly = 0;         // gyro-only angle [deg], for comparison

void writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  return Wire.read();
}

// Read ax, ay, az, gx, gy, gz (raw counts). Returns false on I2C error.
bool readImu(int16_t &ax, int16_t &ay, int16_t &az,
             int16_t &gx, int16_t &gy, int16_t &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);
  if (Wire.available() < 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();
    uint8_t lo = Wire.read();
    v[i] = (int16_t)((hi << 8) | lo);
  }
  ax = v[0]; ay = v[1]; az = v[2];   // v[3] = temperature, unused
  gx = v[4]; gy = v[5]; gz = v[6];
  return true;
}

// Angle from the accelerometer alone, in degrees.
// Rotating about +Y by angle a gives ax = -sin(a), az = cos(a).
float accAngleDeg(int16_t ax, int16_t az) {
  return atan2f(-(float)ax, (float)az) * 180.0f / PI;
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  delay(500);

  Wire.begin(21, 22);
  Wire.setClock(400000);

  uint8_t who = readReg(0x75);
  Serial.printf("# WHO_AM_I = 0x%02X\n", who);
  if (who == 0x00 || who == 0xFF) {
    Serial.println("# ERROR: no sensor found. Check wiring.");
    while (true) { digitalWrite(LED_PIN, !digitalRead(LED_PIN)); delay(100); }
  }

  writeReg(0x6B, 0x00);  // wake up
  delay(100);
  writeReg(0x1A, 0x03);  // digital low-pass ~44 Hz
  writeReg(0x1B, 0x08);  // gyro +-500 deg/s
  writeReg(0x1C, 0x00);  // accel +-2 g

  // ---- Gyro bias calibration: keep the board STILL for 2 seconds ----
  Serial.println("# Calibrating gyro, keep the board still");
  digitalWrite(LED_PIN, HIGH);          // LED on = calibrating
  const int N = 400;                    // 400 samples x 5 ms = 2 s
  long sum = 0;
  int good = 0;
  int16_t ax, ay, az, gx, gy, gz;
  for (int i = 0; i < N; i++) {
    if (readImu(ax, ay, az, gx, gy, gz)) { sum += gy; good++; }
    delay(5);
  }
  gyroBiasY = (good > 0) ? (float)sum / good : 0;
  digitalWrite(LED_PIN, LOW);
  Serial.printf("# Gyro Y bias = %.1f counts = %.3f deg/s\n",
                gyroBiasY, gyroBiasY / GYRO_LSB_PER_DPS);

  // Start both angles from the accelerometer so they begin at the true angle
  readImu(ax, ay, az, gx, gy, gz);
  theta = accAngleDeg(ax, az);
  gyroOnly = theta;

  Serial.println("t_ms,acc_deg,gyro_only_deg,theta_deg");
}

void loop() {
  static uint32_t nextLoop = micros();
  static int loopCount = 0;

  if ((int32_t)(micros() - nextLoop) < 0) return;   // wait for next 5 ms tick
  nextLoop += LOOP_PERIOD_US;

  int16_t ax, ay, az, gx, gy, gz;
  if (!readImu(ax, ay, az, gx, gy, gz)) return;

  float accDeg = accAngleDeg(ax, az);
  float rateDps = GYRO_SIGN * ((float)gy - gyroBiasY) / GYRO_LSB_PER_DPS;

  // Gyro-only: just integrate the rate. Watch this drift over time.
  gyroOnly += rateDps * DT;

  // Complementary filter:
  //   short term -> follow the gyro (smooth, fast)
  //   long term  -> pulled slowly toward the accelerometer (no drift)
  theta = ALPHA * (theta + rateDps * DT) + (1.0f - ALPHA) * accDeg;

  if (++loopCount >= PRINT_EVERY) {
    loopCount = 0;
    Serial.printf("%lu,%.2f,%.2f,%.2f\n",
                  (unsigned long)millis(), accDeg, gyroOnly, theta);
  }
}
