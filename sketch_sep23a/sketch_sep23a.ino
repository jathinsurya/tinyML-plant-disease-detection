/*
  TinyML Plant Disease Detection — ESP32-CAM Firmware (Basic Prototype)
  ----------------------------------------------------------------------
  What this does right now:
    1. Connects to Wi-Fi
    2. Initializes the OV2640 camera
    3. On a trigger (button press OR every N seconds), captures a JPEG image
    4. Uploads the image via HTTP POST (multipart/form-data) to the backend
    5. Backend returns JSON with disease + confidence -> printed to Serial

  This is the "fallback / hybrid" path from the project design: capture on
  ESP32-CAM, send to backend for inference. Once a quantized TFLite-Micro
  model is ready, edge inference gets added here BEFORE the upload step,
  and upload only happens when confidence is low (see comments below).

  Board: AI-Thinker ESP32-CAM
  Arduino IDE: Tools -> Board -> AI Thinker ESP32-CAM
  Required: esp32 board package installed, camera pins below match AI-Thinker.
*/

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>

// ------------------- CONFIG: EDIT THESE -------------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Your backend's IP address on the same network + port (see backend/app.py)
// Find your PC's IP with `ipconfig` (Windows) or `ifconfig`/`ip a` (Mac/Linux)
const char* SERVER_URL = "http://YOUR_PC_LAN_IP:5000/predict";

const char* PLANT_ID = "P001";

// Capture every CAPTURE_INTERVAL_MS milliseconds (basic prototype: timer-based)
const unsigned long CAPTURE_INTERVAL_MS = 15000; // 15 seconds

// Optional physical trigger button (GPIO 13 is free on most AI-Thinker boards)
#define USE_BUTTON_TRIGGER false
#define TRIGGER_PIN 13
// ------------------------------------------------------------

// AI-Thinker ESP32-CAM pin map
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

unsigned long lastCaptureTime = 0;

// ---------------- Status LED (onboard flash LED, GPIO 4) ----------------
#define FLASH_LED_PIN 4

void blinkLed(int times, int delayMs) {
  for (int i = 0; i < times; i++) {
    digitalWrite(FLASH_LED_PIN, HIGH);
    delay(delayMs);
    digitalWrite(FLASH_LED_PIN, LOW);
    delay(delayMs);
  }
}

bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  // Use smaller frame + lower quality if PSRAM isn't found (keeps upload fast/reliable)
  if (psramFound()) {
    config.frame_size = FRAMESIZE_SVGA;   // 800x600 — good balance for a leaf photo
    config.jpeg_quality = 12;             // lower number = higher quality
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_QVGA;   // 320x240 — fallback for no PSRAM
    config.jpeg_quality = 15;
    config.fb_count = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    return false;
  }
  return true;
}

void connectWiFi() {
  Serial.print("Connecting to Wi-Fi");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 40) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("Wi-Fi connected. IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println();
    Serial.println("Wi-Fi FAILED to connect. Will retry captures anyway (offline-first).");
  }
}

// Captures a frame and uploads it. Returns true on success.
bool captureAndUpload() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Camera capture failed");
    return false;
  }
  Serial.printf("Captured image: %d bytes\n", fb->len);

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("No Wi-Fi — skipping upload (offline-first: local-only for this basic prototype).");
    esp_camera_fb_return(fb);
    return false;
  }

  HTTPClient http;
  http.begin(SERVER_URL);

  // Build multipart/form-data body manually (keeps this sketch dependency-free)
  String boundary = "----ESP32CAMBoundary7MA4YWxk";
  String head = "--" + boundary + "\r\n";
  head += "Content-Disposition: form-data; name=\"plant_id\"\r\n\r\n";
  head += String(PLANT_ID) + "\r\n";
  head += "--" + boundary + "\r\n";
  head += "Content-Disposition: form-data; name=\"image\"; filename=\"leaf.jpg\"\r\n";
  head += "Content-Type: image/jpeg\r\n\r\n";

  String tail = "\r\n--" + boundary + "--\r\n";

  size_t totalLen = head.length() + fb->len + tail.length();

  http.addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);
  http.addHeader("Content-Length", String(totalLen));

  // Assemble into one buffer (fine for small SVGA/QVGA jpegs on ESP32-CAM)
  uint8_t* body = (uint8_t*)malloc(totalLen);
  if (!body) {
    Serial.println("Failed to allocate upload buffer");
    esp_camera_fb_return(fb);
    http.end();
    return false;
  }
  size_t pos = 0;
  memcpy(body + pos, head.c_str(), head.length()); pos += head.length();
  memcpy(body + pos, fb->buf, fb->len);            pos += fb->len;
  memcpy(body + pos, tail.c_str(), tail.length()); pos += tail.length();

  int httpCode = http.POST(body, totalLen);

  free(body);
  esp_camera_fb_return(fb);

  if (httpCode > 0) {
    String response = http.getString();
    Serial.printf("Upload OK (HTTP %d)\n", httpCode);
    Serial.println("Response: " + response);
    blinkLed(2, 100); // quick double-blink = success
  } else {
    Serial.printf("Upload FAILED, error: %s\n", http.errorToString(httpCode).c_str());
    blinkLed(1, 500); // one long-ish blink = failure
  }

  http.end();
  return httpCode > 0;
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.println("=== TinyML Plant Disease Detection — ESP32-CAM ===");

  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

#if USE_BUTTON_TRIGGER
  pinMode(TRIGGER_PIN, INPUT_PULLUP);
#endif

  if (!initCamera()) {
    Serial.println("FATAL: camera init failed. Check wiring/board selection. Halting.");
    while (true) delay(1000);
  }
  Serial.println("Camera initialized OK.");

  connectWiFi();

  lastCaptureTime = millis();
  Serial.println("Setup complete. Starting capture loop.");
}

void loop() {
#if USE_BUTTON_TRIGGER
  if (digitalRead(TRIGGER_PIN) == LOW) {
    Serial.println("Button trigger pressed.");
    captureAndUpload();
    delay(1000); // debounce
  }
#else
  if (millis() - lastCaptureTime >= CAPTURE_INTERVAL_MS) {
    lastCaptureTime = millis();
    Serial.println("Timer trigger fired.");
    captureAndUpload();
  }
#endif

  // Keep Wi-Fi alive; retry if dropped (offline-first behavior)
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  delay(100);
}
