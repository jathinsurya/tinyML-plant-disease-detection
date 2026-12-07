<div align="center">

# TinyML Plant Disease Detection

**Capture. Analyze. Diagnose. Protect.**

An end-to-end edge-to-cloud plant health prototype that combines an ESP32-CAM,
a quantized TensorFlow Lite model, a Flask REST API, and an interactive web dashboard.

[![Python](https://img.shields.io/badge/Python-3.9–3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask)](https://flask.palletsprojects.com/)
[![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-INT8-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![ESP32-CAM](https://img.shields.io/badge/ESP32-CAM-AI--Thinker-E7352C)](https://www.espressif.com/)

</div>

---

## What This Project Does

```mermaid
flowchart LR
    A[Leaf image] -->|USB dashboard upload| B[Flask API]
    C[ESP32-CAM] -->|HTTP multipart POST| B
    B --> D{INT8 TFLite model}
    D --> E[Disease + confidence]
    E --> F[Treatment and care lookup]
    F --> G[SQLite history]
    G --> H[Interactive dashboard]
```

The included dashboard supports light/dark themes, live backend status,
camera-triggered capture, image upload, prediction history, confidence
visualization, treatment guidance, and device/model status.

> **Current model scope:** Tomato — Healthy, Early Blight, Late Blight, and
> Leaf Mold. This is an academic prototype, not a professional diagnosis.

---

## Repository Layout

```text
tinyml-plant-disease-detection/
├── README.md
├── .gitignore
├── plant/
│   └── prototype/
│       ├── backend/
│       │   ├── app.py                 # Flask API and prediction workflow
│       │   ├── classifier.py          # TensorFlow Lite inference
│       │   ├── treatment_db.py        # Offline treatment guidance
│       │   ├── treatment_lookup.py    # Local-first lookup
│       │   ├── model/
│       │   │   └── plant_disease_int8.tflite
│       │   └── requirements.txt
│       ├── dashboard/
│       │   └── index.html             # Interactive browser dashboard
│       ├── esp32_firmware/
│       │   └── esp32_cam_capture.ino # Recommended ESP32-CAM sketch
│       ├── training/
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   ├── quantize.py
│       │   ├── prepare_dataset.py
│       │   └── requirements.txt
│       └── models/
│           ├── baseline/
│           ├── quantized/
│           └── experimental/
└── sketch_sep23a/
    └── sketch_sep23a.ino             # Alternate/earlier sketch
```

Datasets and Python virtual environments are intentionally excluded from this
repository. The trained model and result artifacts are included.

---

## Quick Start

### 1. Backend

Create a virtual environment outside the repository or in a location ignored
by Git:

```powershell
cd plant\prototype\backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000/status` and confirm that the server responds.

### 2. Dashboard

In a second terminal:

```powershell
cd plant\prototype\dashboard
python -m http.server 8080
```

Open **http://localhost:8080**.

You can:

1. Register a plant ID/species.
2. Upload a leaf image.
3. View the disease, confidence, treatment, and severity.
4. Browse prediction history.
5. Switch between overview, history, and comparison views.
6. Toggle light/dark mode.

### 3. ESP32-CAM

1. Open `plant\prototype\esp32_firmware\esp32_cam_capture.ino` in Arduino IDE.
2. Install the Espressif ESP32 board package.
3. Select **AI Thinker ESP32-CAM**.
4. Replace `YOUR_WIFI_SSID`, `YOUR_WIFI_PASSWORD`, and
   `http://YOUR_PC_LAN_IP:5000/predict` with your network settings.
5. Upload using an ESP32-CAM USB-to-TTL programmer.
6. Copy the ESP32 IP address shown in the Serial Monitor.
7. Set `ESP32_BASE` in `dashboard/index.html` to that IP.

Use **GPIO0 to GND** while resetting/programming, then disconnect GPIO0 before
normal operation.

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/status` | Backend and model availability |
| `POST` | `/predict` | Upload a leaf image for inference |
| `GET` | `/history` | Retrieve scan history |
| `GET` | `/latest` | Retrieve the latest prediction |
| `GET` | `/treatment?disease=...` | Look up treatment guidance |

Example status check:

```powershell
curl.exe http://127.0.0.1:5000/status
```

Example image prediction:

```powershell
curl.exe -F "plant_id=P001" -F "image=@C:\path\to\leaf.jpg" http://127.0.0.1:5000/predict
```

---

## Optional Training Workflow

Training requires Python 3.9–3.11 and a local dataset organized by class.
Dataset directories are not included.

```powershell
cd plant\prototype\training
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place downloaded images under `dataset\raw\<class_name>` and run:

```powershell
python prepare_dataset.py --raw_dir dataset/raw --out_dir dataset/split
python train.py --arch small_cnn --img_size 96 --epochs 15
python train.py --arch mobilenetv2 --img_size 96 --epochs 15
python evaluate.py --model_path ..\models\baseline\small_cnn_96.keras --img_size 96
python quantize.py --model_path ..\models\baseline\mobilenetv2_96.keras --img_size 96
```

Copy the generated INT8 model to
`plant\prototype\backend\model\plant_disease_int8.tflite` before restarting the
Flask server.

---

## Optional Telegram Alerts

Set environment variables before starting Flask:

```powershell
$env:TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN"
$env:TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"
python app.py
```

Only non-healthy predictions send notifications.

---

## Troubleshooting

| Issue | Resolution |
|---|---|
| Dashboard is offline | Start Flask on port 5000 and keep it running |
| ESP32 cannot connect | Confirm 2.4 GHz Wi-Fi, SSID, password, and signal strength |
| Upload is rejected | Use the PC LAN IP, not `127.0.0.1`, in the ESP32 sketch |
| Camera is unavailable | Check AI-Thinker pin mapping, USB-to-TTL wiring, and stable 5V power |
| Model is unavailable | Confirm `backend/model/plant_disease_int8.tflite` exists |
| TensorFlow install fails | Use Python 3.9–3.11; do not use the latest unsupported interpreter |

---

## Responsible Use

Predictions and treatment guidance are for learning and prototype demonstrations.
Agricultural decisions should be confirmed with a qualified agronomist or local
plant-health service. Chemical product names and dosages are intentionally not
reproduced here; always follow approved local guidance and product labels.
