/*
  TinyML Plant Disease Detection — ESP32-CAM Firmware (Basic Prototype)
  ----------------------------------------------------------------------
  What this does right now:
    1. Connects to Wi-Fi
    2. Initializes the OV2640 camera
    3. Stays IDLE — no timer, no button. It captures ONE JPEG only when the
       dashboard's "Capture from ESP32-CAM" button calls GET /capture
    4. Uploads that image via HTTP POST (multipart/form-data) to the backend
    5. Backend returns JSON with disease + confidence -> printed to Serial
       (the result is shown on the dashboard; there is no status LED)

  This is the "fallback / hybrid" path from the project design: capture on
  ESP32-CAM, send to backend for inference. Once a quantized TFLite-Micro
  model is ready, edge inference gets added here BEFORE the upload step,
  and upload only happens when confidence is low.

  Endpoints served by the ESP32 (port 80):
    GET /capture[?plant_id=P001]  -> capture one image and upload it
    GET /status                   -> {"online":true}

  Board: AI-Thinker ESP32-CAM
  Arduino IDE: Tools -> Board -> AI Thinker ESP32-CAM
  Required: esp32 board package installed, camera pins below match AI-Thinker.
*/

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <WebServer.h>

// ------------------- CONFIG: EDIT THESE -------------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Your backend's IP address on the same network + port (see backend/app.py)
// Find your PC's IP with `ipconfig` (Windows) or `ifconfig`/`ip a` (Mac/Linux)
const char* SERVER_URL = "http://YOUR_PC_LAN_IP:5000/predict";

// Used when the dashboard doesn't send a plant_id
const char* PLANT_ID = "P2";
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

// Onboard flash LED — kept OFF at all times (no LED indication in this build)
#define FLASH_LED_PIN 4

WebServer cameraServer(80);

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

  // A single frame buffer is enough for on-demand capture (nothing streams
  // in the background), and it keeps memory use low while idle.
  config.fb_count = 1;
  if (psramFound()) {
    config.frame_size = FRAMESIZE_SVGA;   // 800x600 — good balance for a leaf photo
    config.jpeg_quality = 12;             // lower number = higher quality
  } else {
    config.frame_size = FRAMESIZE_QVGA;   // 320x240 — fallback for no PSRAM
    config.jpeg_quality = 15;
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
    Serial.println("Wi-Fi FAILED to connect. Will keep retrying.");
  }
}

// Captures ONE fresh frame and uploads it. Returns true on success.
bool captureAndUpload(const String& plantId) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("No Wi-Fi — cannot upload, capture skipped.");
    return false;
  }

  // The driver may still hold a frame grabbed while the camera sat idle.
  // Throw it away so the uploaded image is taken *now*, at the click.
  camera_fb_t* stale = esp_camera_fb_get();
  if (stale) esp_camera_fb_return(stale);

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Camera capture failed");
    return false;
  }
  Serial.printf("Captured image: %d bytes\n", fb->len);

  HTTPClient http;
  http.begin(SERVER_URL);

  // Build multipart/form-data body manually (keeps this sketch dependency-free)
  String boundary = "----ESP32CAMBoundary7MA4YWxk";
  String head = "--" + boundary + "\r\n";
  head += "Content-Disposition: form-data; name=\"plant_id\"\r\n\r\n";
  head += plantId + "\r\n";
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

  bool ok = httpCode >= 200 && httpCode < 300;
  if (ok) {
    Serial.printf("Upload OK (HTTP %d)\n", httpCode);
    Serial.println("Response: " + http.getString());
  } else if (httpCode > 0) {
    Serial.printf("Backend rejected upload (HTTP %d): %s\n", httpCode, http.getString().c_str());
  } else {
    Serial.printf("Upload FAILED, error: %s\n", http.errorToString(httpCode).c_str());
  }

  http.end();
  return ok;
}

void sendCorsHeaders() {
  cameraServer.sendHeader("Access-Control-Allow-Origin", "*");
  cameraServer.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
}

// The ONLY place a capture happens: the dashboard's "Capture" button.
void handleCapture() {
  sendCorsHeaders();
  String plantId = cameraServer.hasArg("plant_id")
    ? cameraServer.arg("plant_id")
    : String(PLANT_ID);

  Serial.println("Web capture request received.");
  bool uploaded = captureAndUpload(plantId);
  if (uploaded) {
    cameraServer.send(200, "application/json", "{\"ok\":true,\"message\":\"Image captured and uploaded\"}");
  } else {
    cameraServer.send(503, "application/json", "{\"ok\":false,\"message\":\"Capture or upload failed\"}");
  }
  Serial.println("Back to idle.");
}

void handleCameraStatus() {
  sendCorsHeaders();
  cameraServer.send(200, "application/json", WiFi.status() == WL_CONNECTED
    ? "{\"online\":true}"
    : "{\"online\":false}");
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.println("=== TinyML Plant Disease Detection — ESP32-CAM ===");

  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

  if (!initCamera()) {
    Serial.println("FATAL: camera init failed. Check wiring/board selection. Halting.");
    while (true) delay(1000);
  }
  Serial.println("Camera initialized OK.");

  connectWiFi();

  cameraServer.on("/capture", HTTP_GET, handleCapture);
  cameraServer.on("/status", HTTP_GET, handleCameraStatus);
  cameraServer.begin();
  Serial.println("Setup complete. Camera is IDLE — waiting for a capture request from the dashboard.");
  Serial.print("Capture URL: http://");
  Serial.print(WiFi.localIP());
  Serial.println("/capture");
}

void loop() {
  // Only serve web requests — nothing is captured unless /capture is called.
  cameraServer.handleClient();

  // Keep Wi-Fi alive; reconnect if dropped (checked at most every 10 s)
  static unsigned long lastWifiCheck = 0;
  if (WiFi.status() != WL_CONNECTED && millis() - lastWifiCheck > 10000) {
    lastWifiCheck = millis();
    connectWiFi();
    Serial.print("Capture URL: http://");
    Serial.print(WiFi.localIP());
    Serial.println("/capture");
  }

  delay(10);
}
