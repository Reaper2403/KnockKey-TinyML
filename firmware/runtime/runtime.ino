#include <Arduino_LSM9DS1.h>
#include <math.h>

#include "knockkey_game_model.h"

namespace {

constexpr int kLedRed = 22;
constexpr int kLedGreen = 23;
constexpr int kLedBlue = 24;
constexpr unsigned long kSamplePeriodUs = 10000UL;
constexpr unsigned long kQuietDecisionMs = 450UL;
constexpr unsigned long kHistoryMs = 3000UL;
constexpr unsigned long kBaseRefractoryMs = 120UL;
constexpr int kScoreWindow = 80;
constexpr int kMaxEvents = 12;
constexpr float kScoreFloor = 0.12f;

struct TapEvent {
  unsigned long t_ms;
  float score;
};

float scores[kScoreWindow];
TapEvent events[kMaxEvents];
int score_count = 0;
int score_head = 0;
int event_count = 0;
float acc_baseline = 1.0f;
float gyro_baseline = 0.0f;
float smooth_score = 0.0f;
float previous_score = 0.0f;
float previous_previous_score = 0.0f;
float reset_level = kScoreFloor;
unsigned long next_sample_us = 0;
unsigned long last_tap_ms = 0;
unsigned long pending_tap_ms = 0;
unsigned long refractory_ms = kBaseRefractoryMs;
unsigned long flash_until_ms = 0;
unsigned long power_until_ms = 0;
unsigned long last_led_toggle_ms = 0;
int reset_samples = 0;
bool armed = true;
bool pending_decision = false;
bool led_on = false;
bool flash_red = false;
bool flash_green = false;
bool flash_blue = false;

void setLed(bool red, bool green, bool blue) {
  // Nano 33 BLE Sense RGB LED is active-low.
  digitalWrite(kLedRed, red ? LOW : HIGH);
  digitalWrite(kLedGreen, green ? LOW : HIGH);
  digitalWrite(kLedBlue, blue ? LOW : HIGH);
}

void startFlash(bool red, bool green, bool blue, unsigned long duration_ms) {
  flash_red = red;
  flash_green = green;
  flash_blue = blue;
  flash_until_ms = millis() + duration_ms;
  last_led_toggle_ms = 0;
  led_on = false;
}

void updateLed() {
  const unsigned long now = millis();
  if (now < power_until_ms) {
    if (now - last_led_toggle_ms >= 65UL) {
      last_led_toggle_ms = now;
      led_on = !led_on;
      setLed(false, led_on, false);
    }
    return;
  }
  if (now < flash_until_ms) {
    if (now - last_led_toggle_ms >= 90UL) {
      last_led_toggle_ms = now;
      led_on = !led_on;
      setLed(led_on && flash_red, led_on && flash_green, led_on && flash_blue);
    }
    return;
  }
  if (led_on) led_on = false;
  setLed(false, false, false);
}

float medianScore() {
  if (!score_count) return 0.0f;
  float values[kScoreWindow];
  for (int i = 0; i < score_count; ++i) values[i] = scores[i];
  for (int i = 1; i < score_count; ++i) {
    const float value = values[i];
    int j = i - 1;
    while (j >= 0 && values[j] > value) {
      values[j + 1] = values[j];
      --j;
    }
    values[j + 1] = value;
  }
  return values[score_count / 2];
}

float madScore(float med) {
  if (!score_count) return 0.001f;
  float values[kScoreWindow];
  for (int i = 0; i < score_count; ++i) values[i] = fabsf(scores[i] - med);
  for (int i = 1; i < score_count; ++i) {
    const float value = values[i];
    int j = i - 1;
    while (j >= 0 && values[j] > value) {
      values[j + 1] = values[j];
      --j;
    }
    values[j + 1] = value;
  }
  return max(values[score_count / 2], 0.001f);
}

void pushScore(float value) {
  scores[score_head] = value;
  score_head = (score_head + 1) % kScoreWindow;
  if (score_count < kScoreWindow) ++score_count;
}

void addTap(unsigned long now, float score) {
  if (event_count < kMaxEvents) {
    events[event_count++] = {now, score};
  } else {
    for (int i = 1; i < kMaxEvents; ++i) events[i - 1] = events[i];
    events[kMaxEvents - 1] = {now, score};
  }
  last_tap_ms = now;
  pending_tap_ms = now;
  pending_decision = true;
  Serial.print("knock,t_ms=");
  Serial.print(now);
  Serial.print(",score=");
  Serial.println(score, 3);
}

bool buildFeatures(unsigned long now, float* output) {
  TapEvent local[5];
  int local_count = 0;
  const unsigned long start = now > kHistoryMs ? now - kHistoryMs : 0;
  for (int i = 0; i < event_count; ++i) {
    if (events[i].t_ms < start || events[i].t_ms > now) continue;
    if (local_count < 5) {
      local[local_count++] = events[i];
    } else {
      for (int j = 1; j < 5; ++j) local[j - 1] = local[j];
      local[4] = events[i];
    }
  }

  float gaps[4];
  int gap_count = 0;
  for (int i = 1; i < local_count; ++i) gaps[gap_count++] = (local[i].t_ms - local[i - 1].t_ms) / 1000.0f;
  float score_sum = 0.0f;
  float score_max = 0.0f;
  for (int i = 0; i < local_count; ++i) {
    score_sum += local[i].score;
    score_max = max(score_max, local[i].score);
  }
  const float score_mean = local_count ? score_sum / local_count : 0.0f;
  float score_variance = 0.0f;
  for (int i = 0; i < local_count; ++i) {
    const float delta = local[i].score - score_mean;
    score_variance += delta * delta;
  }
  const float score_std = local_count ? sqrtf(score_variance / local_count) : 0.0f;
  float gap_sum = 0.0f, gap_max = 0.0f;
  int quick = 0, long_gap = 0, very_long = 0;
  for (int i = 0; i < gap_count; ++i) {
    gap_sum += gaps[i];
    gap_max = max(gap_max, gaps[i]);
    if (gaps[i] >= 0.16f && gaps[i] <= 0.55f) ++quick;
    if (gaps[i] >= 0.60f && gaps[i] <= 1.40f) ++long_gap;
    if (gaps[i] > 1.40f) ++very_long;
  }
  const float gap_mean = gap_count ? gap_sum / gap_count : 0.0f;
  float gap_variance = 0.0f;
  for (int i = 0; i < gap_count; ++i) {
    const float delta = gaps[i] - gap_mean;
    gap_variance += delta * delta;
  }
  const float gap_std = gap_count ? sqrtf(gap_variance / gap_count) : 0.0f;

  int feature = 0;
  output[feature++] = local_count / 5.0f;
  output[feature++] = quick / 4.0f;
  output[feature++] = long_gap / 4.0f;
  output[feature++] = very_long / 4.0f;
  output[feature++] = min(score_max, 12.0f) / 12.0f;
  output[feature++] = min(score_mean, 12.0f) / 12.0f;
  output[feature++] = min(score_std, 6.0f) / 6.0f;
  for (int i = 0; i < 5; ++i) {
    const int index = i - (5 - local_count);
    output[feature++] = index >= 0 ? (local[index].t_ms - start) / 3000.0f : 0.0f;
  }
  for (int i = 0; i < 5; ++i) {
    const int index = i - (5 - local_count);
    output[feature++] = index >= 0 ? min(local[index].score, 12.0f) / 12.0f : 0.0f;
  }
  for (int i = 0; i < 4; ++i) {
    const int index = i - (4 - gap_count);
    output[feature++] = index >= 0 ? min(gaps[index], 2.0f) / 2.0f : 0.0f;
  }
  output[feature++] = min(gap_mean, 2.0f) / 2.0f;
  output[feature++] = min(gap_std, 1.0f);
  output[feature++] = min(gap_max, 2.0f) / 2.0f;
  return feature == kGameFeatureCount;
}

void runModel() {
  const unsigned long inference_start_us = micros();
  float raw[kGameFeatureCount];
  if (!buildFeatures(millis(), raw)) return;
  int8_t input[kGameFeatureCount];
  for (int i = 0; i < kGameFeatureCount; ++i) {
    const float normalized = (raw[i] - kGameFeatureMean[i]) / kGameFeatureStd[i];
    input[i] = static_cast<int8_t>(constrain(lroundf(normalized / kGameInputScale), -128, 127));
  }
  int32_t logits[kGameClassCount];
  int best = 0;
  for (int c = 0; c < kGameClassCount; ++c) {
    int32_t sum = kGameBiasInt32[c];
    for (int i = 0; i < kGameFeatureCount; ++i) sum += static_cast<int16_t>(input[i]) * kGameWeights[i][c];
    logits[c] = sum;
    if (logits[c] > logits[best]) best = c;
  }
  float exp_scores[kGameClassCount];
  float total = 0.0f;
  const float logit_scale = kGameInputScale * kGameWeightScale;
  for (int c = 0; c < kGameClassCount; ++c) {
    exp_scores[c] = expf((logits[c] - logits[best]) * logit_scale);
    total += exp_scores[c];
  }
  const float confidence = exp_scores[best] / total;
  const unsigned long inference_us = micros() - inference_start_us;
  Serial.print("result");
  for (int c = 0; c < kGameClassCount; ++c) {
    Serial.print(",");
    Serial.print(kGameLabels[c]);
    Serial.print("=");
    Serial.print(exp_scores[c] / total, 3);
  }
  Serial.print(",best=");
  Serial.print(kGameLabels[best]);
  Serial.print(",confidence=");
  Serial.println(confidence, 3);
  Serial.print("inference_us,");
  Serial.println(inference_us);
  Serial.print("action,");
  Serial.println(kGameLabels[best]);
  if (best == 0) startFlash(false, false, true, 180);
  if (best == 1) startFlash(false, false, true, 360);
  if (best == 2) startFlash(false, true, true, 600);
  if (best == 3) startFlash(false, true, false, 700);
  if (best == 4) startFlash(true, false, false, 180);
  // Start the next game control from a fresh tap sequence after an action.
  event_count = 0;
  refractory_ms = kBaseRefractoryMs;
  armed = true;
  reset_samples = 0;
}

unsigned long decisionDelayMs() {
  if (event_count <= 1) return 1250UL;
  if (event_count == 2) return 550UL;
  return 300UL;
}

void sampleOnce() {
  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) return;
  float ax, ay, az, gx, gy, gz;
  IMU.readAcceleration(ax, ay, az);
  IMU.readGyroscope(gx, gy, gz);
  const float acc = sqrtf(ax * ax + ay * ay + az * az);
  const float gyro = sqrtf(gx * gx + gy * gy + gz * gz);
  acc_baseline = 0.995f * acc_baseline + 0.005f * acc;
  gyro_baseline = 0.995f * gyro_baseline + 0.005f * gyro;
  const float raw = fabsf(acc - acc_baseline) * 14.0f + max(0.0f, gyro - gyro_baseline) / 12.0f;
  smooth_score = 0.62f * smooth_score + 0.38f * raw;
  pushScore(smooth_score);
  const float med = medianScore();
  const float threshold = max(kScoreFloor, med + 6.0f * madScore(med));
  const unsigned long now = millis();
  if (!armed) {
    if (smooth_score <= reset_level) {
      if (++reset_samples >= 4) armed = true;
    } else {
      reset_samples = 0;
    }
  }
  if (armed && score_count >= 30 && previous_score > threshold && previous_score >= previous_previous_score &&
      previous_score >= smooth_score && now - last_tap_ms >= refractory_ms) {
    addTap(now, previous_score);
    refractory_ms = kBaseRefractoryMs + min(100UL, static_cast<unsigned long>(previous_score * 35.0f));
    reset_level = max(kScoreFloor * 0.75f, previous_score * 0.30f);
    reset_samples = 0;
    armed = false;
  }
  previous_previous_score = previous_score;
  previous_score = smooth_score;
}

}  // namespace

void setup() {
  pinMode(kLedRed, OUTPUT); pinMode(kLedGreen, OUTPUT); pinMode(kLedBlue, OUTPUT);
  setLed(false, false, true);
  Serial.begin(115200);
  while (!Serial) {}
  if (!IMU.begin()) {
    setLed(true, false, false);
    Serial.println("error,imu_init_failed");
    while (true) {}
  }
  next_sample_us = micros();
  Serial.println("ready,knockkey_game_int8_power_capture_v3");
  Serial.println("model,int8_sequence_softmax_augmented,features=24,feature_parity=2,power_capture=3");
}

void loop() {
  while (Serial.available()) {
    const char command = Serial.read();
    if (command == 'p' || command == 'P') {
      power_until_ms = millis() + 5000UL;
      last_led_toggle_ms = 0;
      Serial.println("power_led,5000");
    } else if (command == 'b' || command == 'B') {
      const unsigned long now = millis();
      event_count = 3;
      events[0] = {now - 1000UL, 0.7f};
      events[1] = {now - 300UL, 0.6f};
      events[2] = {now, 0.8f};
      pending_decision = false;
      runModel();
    }
  }
  const long wait = static_cast<long>(next_sample_us - micros());
  if (wait <= 0) {
    next_sample_us += kSamplePeriodUs;
    sampleOnce();
  }
  if (pending_decision && millis() - pending_tap_ms >= decisionDelayMs()) {
    pending_decision = false;
    runModel();
  }
  updateLed();
}
