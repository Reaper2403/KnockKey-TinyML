#include <Arduino_LSM9DS1.h>

namespace {

// Three seconds contains the longest pattern (about 1.6 s) plus a quiet tail.
// That matches the rolling context used by the eventual on-device classifier.
constexpr unsigned long kCaptureMs = 3000UL;
constexpr unsigned long kCueMs = 700UL;
constexpr unsigned long kSamplePeriodUs = 10000UL;  // 100 Hz
constexpr int kLedRed = 22;
constexpr int kLedGreen = 23;
constexpr int kLedBlue = 24;

struct Label {
  char key;
  const char* name;
};

// These are deliberately rhythmically distinct game controls, not knock counts.
const Label kLabels[] = {
    {'1', "jump"},    // two taps, 180-550 ms apart
    {'2', "dash"},    // two taps, 650-1300 ms apart
    {'3', "shield"},  // three even taps, 200-650 ms apart
    {'4', "power"},   // tap, 650-1300 ms pause, then tap-tap
    {'5', "reject"},  // ordinary movement / unintended tap rhythms
};

enum CaptureState { kIdle, kCue, kRecording };

CaptureState state = kIdle;
const Label* current_label = nullptr;
unsigned long state_start_ms = 0;
unsigned long capture_start_ms = 0;
unsigned long next_sample_us = 0;
unsigned long sample_index = 0;
unsigned long capture_id = 0;
unsigned long tap_prompt_ms = 0;
bool tap_prompt_sent = false;

void setLed(bool red, bool green, bool blue) {
  // Nano 33 BLE Sense RGB LED is active-low.
  digitalWrite(kLedRed, red ? LOW : HIGH);
  digitalWrite(kLedGreen, green ? LOW : HIGH);
  digitalWrite(kLedBlue, blue ? LOW : HIGH);
}

const Label* findLabel(char key) {
  for (const auto& label : kLabels) {
    if (label.key == key) return &label;
  }
  return nullptr;
}

void printHelp() {
  Serial.println("# KnockKey gesture collector ready");
  Serial.println("# Keys: 1=jump 2=dash 3=shield 4=power 5=reject s=stop h=help");
  Serial.println("# Board gives a 0.7s blue cue, then records 3.0s while green LED is on.");
  Serial.println("# CSV: capture_id,label_key,label,sample_index,t_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps");
}

void stopCapture(const char* reason) {
  if (state == kIdle) return;
  Serial.print("# END capture=");
  Serial.print(capture_id);
  Serial.print(" label=");
  Serial.print(current_label->name);
  Serial.print(" samples=");
  Serial.print(sample_index);
  Serial.print(" reason=");
  Serial.println(reason);
  state = kIdle;
  current_label = nullptr;
  setLed(false, false, true);
}

void beginCapture(const Label& label) {
  current_label = &label;
  capture_id++;
  sample_index = 0;
  state = kCue;
  state_start_ms = millis();
  setLed(false, false, true);
  Serial.print("# CUE capture=");
  Serial.print(capture_id);
  Serial.print(" label=");
  Serial.print(label.name);
  Serial.println(" wait_for_green");
}

void startRecording() {
  state = kRecording;
  capture_start_ms = millis();
  next_sample_us = micros();
  // Move the visual cue within the capture for rolling-window training offsets.
  tap_prompt_ms = 150UL + ((capture_id * 137UL) % 401UL);
  tap_prompt_sent = false;
  setLed(false, true, false);
  Serial.print("# START capture=");
  Serial.print(capture_id);
  Serial.print(" label=");
  Serial.print(current_label->name);
  Serial.print(" duration_ms=");
  Serial.println(kCaptureMs);
}

void handleCommand(char command) {
  if (command == '\n' || command == '\r' || command == ' ') return;
  if (command == 's' || command == 'S') {
    stopCapture("manual_stop");
    return;
  }
  if (command == 'h' || command == 'H' || command == '?') {
    printHelp();
    return;
  }

  const Label* label = findLabel(command);
  if (label == nullptr) {
    Serial.print("# Unknown command: ");
    Serial.println(command);
    return;
  }
  if (state != kIdle) stopCapture("new_capture");
  beginCapture(*label);
}

void sampleAndPrint() {
  if (state == kCue) {
    if (millis() - state_start_ms >= kCueMs) startRecording();
    return;
  }
  if (state != kRecording) return;
  if (millis() - capture_start_ms >= kCaptureMs) {
    stopCapture("duration_complete");
    return;
  }

  if (!tap_prompt_sent && millis() - capture_start_ms >= tap_prompt_ms) {
    tap_prompt_sent = true;
    Serial.print("# TAP_NOW delay_ms=");
    Serial.println(tap_prompt_ms);
  }

  const long until_sample = static_cast<long>(next_sample_us - micros());
  if (until_sample > 0) return;
  next_sample_us += kSamplePeriodUs;
  if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) return;

  float ax, ay, az, gx, gy, gz;
  IMU.readAcceleration(ax, ay, az);
  IMU.readGyroscope(gx, gy, gz);
  Serial.print(capture_id);
  Serial.print(',');
  Serial.print(current_label->key);
  Serial.print(',');
  Serial.print(current_label->name);
  Serial.print(',');
  Serial.print(sample_index++);
  Serial.print(',');
  Serial.print(millis() - capture_start_ms);
  Serial.print(',');
  Serial.print(ax, 6);
  Serial.print(',');
  Serial.print(ay, 6);
  Serial.print(',');
  Serial.print(az, 6);
  Serial.print(',');
  Serial.print(gx, 6);
  Serial.print(',');
  Serial.print(gy, 6);
  Serial.print(',');
  Serial.println(gz, 6);
}

}  // namespace

void setup() {
  pinMode(kLedRed, OUTPUT);
  pinMode(kLedGreen, OUTPUT);
  pinMode(kLedBlue, OUTPUT);
  setLed(false, false, true);
  Serial.begin(115200);
  while (!Serial) {}
  if (!IMU.begin()) {
    setLed(true, false, false);
    Serial.println("# ERROR IMU initialization failed");
    while (true) {}
  }
  printHelp();
}

void loop() {
  while (Serial.available()) handleCommand(static_cast<char>(Serial.read()));
  sampleAndPrint();
}
