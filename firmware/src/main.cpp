// Day 1: MPU6050 raw readout + CSV logging at 100 Hz
// Wiring: VCC -> 3V3, GND -> GND, SDA -> GPIO21, SCL -> GPIO22
//
// Output (serial, 115200 baud), one line per sample:
//   t_us,ax,ay,az,gx,gy,gz
// Raw units: accel at +-2 g  -> 16384 counts = 1 g
//            gyro at +-500 dps -> 65.5 counts = 1 deg/s

#include <Arduino.h>
#include <Wire.h>

const uint8_t MPU_ADDR = 0x68;   // address when the AD0 pin is low (default)
const int LED_PIN = 2;           // onboard LED on most ESP32 dev boards
const uint32_t SAMPLE_PERIOD_US = 10000;  // 10 ms = 100 Hz

// Write one byte into an MPU6050 register
void writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// Read one byte from an MPU6050 register
uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);          // keep the bus, repeated start
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  return Wire.read();
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  delay(500);

  Wire.begin(21, 22);        // SDA, SCL
  Wire.setClock(400000);     // 400 kHz fast-mode I2C

  // Check the sensor answers. A genuine MPU6050 returns 0x68.
  uint8_t who = readReg(0x75);  // WHO_AM_I register
  Serial.printf("# WHO_AM_I = 0x%02X\n", who);
  if (who == 0x00 || who == 0xFF) {
    Serial.println("# ERROR: no sensor found. Check wiring and power.");
    while (true) {               // fast blink = error
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
      delay(100);
    }
  }
  if (who != 0x68) {
    Serial.println("# WARNING: not 0x68, may be a clone chip. Continuing, report this value.");
  }

  writeReg(0x6B, 0x00);  // PWR_MGMT_1: wake up (sensor starts asleep)
  delay(100);
  writeReg(0x1A, 0x03);  // CONFIG: digital low-pass filter ~44 Hz
  writeReg(0x1B, 0x08);  // GYRO_CONFIG: +-500 deg/s
  writeReg(0x1C, 0x00);  // ACCEL_CONFIG: +-2 g

  Serial.println("t_us,ax,ay,az,gx,gy,gz");   // CSV header
}

void loop() {
  static uint32_t nextSample = micros();
  static uint32_t lastBlink = 0;

  // Heartbeat: LED toggles every 500 ms so you can see the loop is alive
  if (millis() - lastBlink >= 500) {
    lastBlink = millis();
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }

  // Wait until it is time for the next sample (fixed 100 Hz rate)
  if ((int32_t)(micros() - nextSample) < 0) return;
  nextSample += SAMPLE_PERIOD_US;
  uint32_t t = micros();

  // Read 14 bytes starting at ACCEL_XOUT_H (0x3B):
  // ax, ay, az, temperature, gx, gy, gz  (each 16-bit, high byte first)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);
  if (Wire.available() < 14) {
    Serial.println("# read error");
    return;
  }
  int16_t v[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();   // read high byte first, then low byte
    uint8_t lo = Wire.read();   // (two separate lines: order is guaranteed)
    v[i] = (int16_t)((hi << 8) | lo);
  }
  // v[3] is temperature, skipped
  Serial.printf("%lu,%d,%d,%d,%d,%d,%d\n",
                (unsigned long)t, v[0], v[1], v[2], v[4], v[5], v[6]);
}
