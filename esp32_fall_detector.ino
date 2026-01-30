/*
  ESP32 Smart Health & Fall Detection System (FINAL REVERT - MAX30100)

  HARDWARE:
  - Sensor: MAX30100 (Reverted from MAX30102).
  - Buzzer: GPIO 25.

  LOGIC:
  - V6 "Physics Certainty" Fall Detection.
  - I2C Speed: 100kHz (Required for MAX30100).
*/

#include "MAX30100_PulseOximeter.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DallasTemperature.h>
#include <HTTPClient.h>
#include <MPU6050_tockn.h>
#include <OneWire.h>
#include <WiFi.h>
#include <Wire.h>
#include <math.h>

#include "model_weights.h"

/* ================= CONFIG ================= */
const char *ssid = "Redmi Note 10 Pro";
const char *password = "";
const char *apiKey = "iBcRpFhUxxNjVc2-r7hlk";
const char *eventName = "fall_detected";

#define I2C_SDA 21
#define I2C_SCL 22
#define ONE_WIRE_BUS 4
#define BUZZER_PIN 25 // Confirmed D25

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

// ML Configuration
#define SAMPLE_RATE_HZ 50
#define SAMPLE_INTERVAL_US (1000000 / SAMPLE_RATE_HZ)
#define WINDOW_SIZE 151

// THRESHOLDS (V6 Logic)
#define CONFIDENCE_THRESHOLD 0.85
#define TRIGGER_G 1.5
#define MIN_IMPACT_G 2.8
#define CERTAINTY_IMPACT_G 3.0
#define HARD_TILT_DEG 35.0
#define BED_CHAOS_THRESHOLD 0.6

/* ============ COOLDOWNS ============ */
const uint32_t COOLDOWN_FALL_MS = 15000;
const uint32_t COOLDOWN_HR_MS = 60000;
const uint32_t COOLDOWN_FEVER_MS = 120000;

/* ============ OBJECTS ============ */
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
MPU6050 mpu(Wire);
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature tempSensor(&oneWire);
PulseOximeter pox;

/* ============ GLOBALS ============ */
// Circular Buffer
float ax_buf[WINDOW_SIZE];
float ay_buf[WINDOW_SIZE];
float az_buf[WINDOW_SIZE];
int head_idx = 0;
bool buffer_filled = false;

// Health
bool heartSensorActive = false;
bool beatDetected = false;
float currentTemp = 0;
float avgBPM = 0;
float avgSpO2 = 0;

// System State
bool fallAlertActive = false;
unsigned long last_sample_us = 0;
unsigned long lastSensorRead = 0;
unsigned long lastDisplayUpdate = 0;
unsigned long lastFallNotify = 0;
unsigned long lastHrNotify = 0;
unsigned long lastFeverNotify = 0;
unsigned long lastGoodPoxMillis = 0;

/* ================= HELPER FUNCTIONS ================= */

float get_smv(float ax, float ay, float az) {
  return sqrt(ax * ax + ay * ay + az * az);
}

// Compute 'Chaos' (Axis Dominance)
float compute_axis_dominance(int head) {
  float sum_ax = 0, sum_ay = 0, sum_az = 0;
  float sq_ax = 0, sq_ay = 0, sq_az = 0;

  for (int i = 0; i < WINDOW_SIZE; i++) {
    int idx = (head + i) % WINDOW_SIZE;
    float x = ax_buf[idx];
    float y = ay_buf[idx];
    float z = az_buf[idx];
    sum_ax += x;
    sq_ax += x * x;
    sum_ay += y;
    sq_ay += y * y;
    sum_az += z;
    sq_az += z * z;
  }

  float var_x =
      (sq_ax / WINDOW_SIZE) - (sum_ax / WINDOW_SIZE) * (sum_ax / WINDOW_SIZE);
  float var_y =
      (sq_ay / WINDOW_SIZE) - (sum_ay / WINDOW_SIZE) * (sum_ay / WINDOW_SIZE);
  float var_z =
      (sq_az / WINDOW_SIZE) - (sum_az / WINDOW_SIZE) * (sum_az / WINDOW_SIZE);

  float total_var = var_x + var_y + var_z + 0.000001;
  float max_var = var_x;
  if (var_y > max_var)
    max_var = var_y;
  if (var_z > max_var)
    max_var = var_z;

  return max_var / total_var;
}

// Compute 28 Features
void compute_features_v3(int head, float *out_feats) {
  float lin_ax[WINDOW_SIZE], lin_ay[WINDOW_SIZE], lin_az[WINDOW_SIZE],
      lin_smv[WINDOW_SIZE];
  for (int i = 0; i < WINDOW_SIZE; i++) {
    int idx = (head + i) % WINDOW_SIZE;
    lin_ax[i] = ax_buf[idx];
    lin_ay[i] = ay_buf[idx];
    lin_az[i] = az_buf[idx];
    lin_smv[i] = get_smv(lin_ax[i], lin_ay[i], lin_az[i]);
  }

  float *signals[] = {lin_ax, lin_ay, lin_az, lin_smv};
  for (int s = 0; s < 4; s++) {
    float sum = 0, sum_sq = 0, min_v = 1000.0, max_v = -1000.0;
    float *sig = signals[s];
    for (int i = 0; i < WINDOW_SIZE; i++) {
      float v = sig[i];
      sum += v;
      sum_sq += v * v;
      if (v < min_v)
        min_v = v;
      if (v > max_v)
        max_v = v;
    }
    float mean = sum / WINDOW_SIZE;
    float var = (sum_sq / WINDOW_SIZE) - (mean * mean);
    float std = sqrt(var > 0 ? var : 0);
    float ene = sum_sq / WINDOW_SIZE;
    int zcr = 0;
    for (int i = 0; i < WINDOW_SIZE - 1; i++)
      if ((sig[i] - mean) * (sig[i + 1] - mean) < 0)
        zcr++;

    int base = s * 6;
    out_feats[base + 0] = mean;
    out_feats[base + 1] = std;
    out_feats[base + 2] = max_v;
    out_feats[base + 3] = min_v;
    out_feats[base + 4] = ene;
    out_feats[base + 5] = (float)zcr;
  }

  float peak_val = -1.0;
  int peak_idx = 0;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    if (lin_smv[i] > peak_val) {
      peak_val = lin_smv[i];
      peak_idx = i;
    }
  }

  if (peak_idx < 10)
    peak_idx = 10;
  if (peak_idx > WINDOW_SIZE - 10)
    peak_idx = WINDOW_SIZE - 10;
  float pre_E = 0;
  for (int i = 0; i < peak_idx; i++)
    pre_E += lin_smv[i] * lin_smv[i];
  float post_E = 0;
  for (int i = peak_idx; i < WINDOW_SIZE; i++)
    post_E += lin_smv[i] * lin_smv[i];
  float ratio = pre_E / (post_E + 0.000001);
  float p_sum = 0, p_sq = 0;
  int p_count = WINDOW_SIZE - peak_idx;
  for (int i = peak_idx; i < WINDOW_SIZE; i++) {
    p_sum += lin_smv[i];
    p_sq += lin_smv[i] * lin_smv[i];
  }
  float p_mean = p_sum / p_count;
  float p_var = (p_sq / p_count) - (p_mean * p_mean);

  float s_ax = 0, s_ay = 0, s_az = 0;
  for (int i = 0; i < 20; i++) {
    s_ax += lin_ax[i];
    s_ay += lin_ay[i];
    s_az += lin_az[i];
  }
  s_ax /= 20;
  s_ay /= 20;
  s_az /= 20;
  float e_ax = 0, e_ay = 0, e_az = 0;
  for (int i = WINDOW_SIZE - 20; i < WINDOW_SIZE; i++) {
    e_ax += lin_ax[i];
    e_ay += lin_ay[i];
    e_az += lin_az[i];
  }
  e_ax /= 20;
  e_ay /= 20;
  e_az /= 20;
  float dot = (s_ax * e_ax + s_ay * e_ay + s_az * e_az);
  float mag_s = sqrt(s_ax * s_ax + s_ay * s_ay + s_az * s_az);
  float mag_e = sqrt(e_ax * e_ax + e_ay * e_ay + e_az * e_az);
  float cosine = dot / ((mag_s * mag_e) + 0.000001);
  if (cosine > 1.0)
    cosine = 1.0;
  if (cosine < -1.0)
    cosine = -1.0;
  float tilt_deg = acos(cosine) * 57.2958;

  out_feats[24] = peak_val;
  out_feats[25] = ratio;
  out_feats[26] = p_var;
  out_feats[27] = tilt_deg;
}

// Sigmoid Fix
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

// ML Inference
float predict_fall_prob(float *feat_vec) {
  float scaled[N_FEATURES];
  for (int i = 0; i < N_FEATURES; i++)
    scaled[i] = (feat_vec[i] - SCALER_MEAN[i]) / SCALER_STD[i];

  float h1[LAYER_SIZES[1]];
  for (int i = 0; i < LAYER_SIZES[1]; i++) {
    h1[i] = FB1[i];
    for (int j = 0; j < LAYER_SIZES[0]; j++)
      h1[i] += scaled[j] * FW1[i][j];
    if (h1[i] < 0)
      h1[i] = 0;
  }
  float h2[LAYER_SIZES[2]];
  for (int i = 0; i < LAYER_SIZES[2]; i++) {
    h2[i] = FB2[i];
    for (int j = 0; j < LAYER_SIZES[1]; j++)
      h2[i] += h1[j] * FW2[i][j];
    if (h2[i] < 0)
      h2[i] = 0;
  }
  float logit = FB3[0];
  for (int j = 0; j < LAYER_SIZES[2]; j++)
    logit += h2[j] * FW3[0][j];
  return sigmoid(logit);
}

void sendSMSAlert(String msg) {
  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin("http://maker.ifttt.com/trigger/" + String(eventName) +
               "/with/key/" + String(apiKey) + "?value1=" + msg);
    http.GET();
    http.end();
  }
}

void onBeatDetected() { beatDetected = true; }

bool initMAX30100() {
  Serial.print("MAX30100 Init... ");
  if (pox.begin()) {
    Serial.println("SUCCESS");
    pox.setIRLedCurrent(MAX30100_LED_CURR_50MA);
    pox.setOnBeatDetectedCallback(onBeatDetected);
    return true;
  }
  Serial.println("FAILED (Check Wiring/I2C)");
  return false;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(100000); // 100kHz for MAX30100 stability

  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("Booting V9 (MAX30100)...");
  display.display();

  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, HIGH);
  delay(100);
  digitalWrite(BUZZER_PIN, LOW);

  WiFi.begin(ssid, password);
  unsigned long t = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t < 5000)
    delay(100);

  heartSensorActive = initMAX30100();
  tempSensor.begin();

  Serial.println("Init MPU...");
  mpu.begin();
  mpu.calcGyroOffsets(true);

  display.clearDisplay();
  display.setCursor(0, 0);
  display.println("System Active");
  display.display();
}

void loop() {
  unsigned long t_us = micros();
  // POX Update
  if (heartSensorActive)
    pox.update();
  mpu.update();

  if (t_us - last_sample_us >= SAMPLE_INTERVAL_US) {
    last_sample_us = t_us;

    float ax = mpu.getAccX();
    float ay = mpu.getAccY();
    float az = mpu.getAccZ();
    float smv = get_smv(ax, ay, az);

    ax_buf[head_idx] = ax;
    ay_buf[head_idx] = ay;
    az_buf[head_idx] = az;
    head_idx = (head_idx + 1) % WINDOW_SIZE;
    if (head_idx == 0)
      buffer_filled = true;

    // Debug Logic (V6)
    if (buffer_filled && smv > TRIGGER_G &&
        (millis() - lastFallNotify > COOLDOWN_FALL_MS)) {
      Serial.print("\nImpact detected: ");
      Serial.print(smv);
      Serial.println(" g");
      if (smv < MIN_IMPACT_G) {
        Serial.println("Action: IGNORED (Force < 2.8g)");
      } else {
        float feats[28];
        compute_features_v3(head_idx, feats);
        float peak_g = feats[24];
        float tilt = feats[27];
        float dominance = compute_axis_dominance(head_idx);

        Serial.print("Peak: ");
        Serial.print(peak_g);
        Serial.print(" Tilt: ");
        Serial.print(tilt);
        Serial.print(" Chaos: ");
        Serial.println(dominance);

        bool confirmed = false;

        // V6 GATES
        if (peak_g > CERTAINTY_IMPACT_G && tilt > HARD_TILT_DEG) {
          Serial.println("!!! FALL CONFIRMED (PHYSICS GATE 1) !!!");
          confirmed = true;
        } else if (peak_g > CERTAINTY_IMPACT_G &&
                   dominance < BED_CHAOS_THRESHOLD) {
          Serial.println("!!! FALL CONFIRMED (PHYSICS GATE 2) !!!");
          confirmed = true;
        } else if (tilt < 15.0) {
          Serial.println("Result: REJECTED (Tilt < 15 deg)");
        } else {
          float conf = predict_fall_prob(feats);
          Serial.print("ML Conf: ");
          Serial.println(conf * 100);
          if (conf > CONFIDENCE_THRESHOLD) {
            Serial.println("!!! FALL CONFIRMED (ML VERIFIED) !!!");
            confirmed = true;
          } else
            Serial.println("Result: REJECTED (ML Low Conf)");
        }

        if (confirmed) {
          fallAlertActive = true;
          sendSMSAlert("Fall Detected!");
          lastFallNotify = millis();
          digitalWrite(BUZZER_PIN, HIGH);
        }
      }
    }
  }

  // Buzzer & Display Logic
  if (fallAlertActive) {
    if (millis() - lastFallNotify > 10000) {
      fallAlertActive = false;
      digitalWrite(BUZZER_PIN, LOW);
    } else {
      if ((millis() / 200) % 2 == 0)
        digitalWrite(BUZZER_PIN, HIGH);
      else
        digitalWrite(BUZZER_PIN, LOW);
    }
  }

  if (millis() - lastSensorRead > 1000) {
    lastSensorRead = millis();
    tempSensor.requestTemperatures();
    currentTemp = tempSensor.getTempCByIndex(0);
    if (heartSensorActive) {
      float rB = pox.getHeartRate();
      float rS = pox.getSpO2();
      if (rB > 40 && rB < 180)
        avgBPM = (avgBPM == 0) ? rB : (avgBPM * 0.7 + rB * 0.3);
      if (rS > 80 && rS <= 100)
        avgSpO2 = (avgSpO2 == 0) ? rS : (avgSpO2 * 0.8 + rS * 0.2);
    }
    display.clearDisplay();
    if (fallAlertActive) {
      display.setTextSize(2);
      display.setCursor(0, 20);
      display.print("FALL!");
    } else {
      display.setTextSize(1);
      display.setCursor(0, 0);
      display.print("Temp: ");
      display.print(currentTemp, 1);
      display.setCursor(0, 16);
      display.print("HR: ");
      display.print((int)avgBPM);
      display.setCursor(64, 16);
      display.print("SpO2: ");
      display.print((int)avgSpO2);
    }
    display.display();
  }
}
