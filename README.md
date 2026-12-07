<div align="center">

# 🌱 TinyML Plant Disease Detection & Monitoring Platform

**Capture. Classify. Track. Alert.**

An end-to-end edge-to-server plant health screening platform combining an **ESP32-CAM**, a **96 × 96 INT8 TensorFlow Lite** classifier, a **Flask REST API**, **SQLite scan history**, an **interactive web dashboard**, and **Telegram alerts**.

[![Python](https://img.shields.io/badge/Python-3.9–3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask)](https://flask.palletsprojects.com/)
[![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-INT8%20(2.65%20MB)-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![ESP32-CAM](https://img.shields.io/badge/ESP32--CAM-AI--Thinker-E7352C)](https://www.espressif.com/)
[![Model Scope](https://img.shields.io/badge/Scope-4%20Tomato%20Classes-2E7D32)](#supported-classes--model-scope)
[![Confidence Gate](https://img.shields.io/badge/Review%20Threshold-80%25-1565C0)](#prediction--confidence-pipeline)

[Architecture](#-system-architecture) · [Model Benchmarks](#-model-benchmarks--validation) · [Quick Start](#-quick-start) · [Interactive API](#-api-reference) · [Hardware Setup](#-esp32-cam-hardware--firmware) · [Team](#-project-team)

</div>

---

## 📌 Project Overview

Visually inspecting leaves for early signs of disease is slow, subjective, and hard to track over time. This platform turns isolated leaf snapshots into **longitudinal plant health records**:

1. **Dual Capture Modes:** Capture live JPEG leaf photos directly from an **ESP32-CAM** over Wi-Fi or upload images manually through the web dashboard.
2. **Backend TFLite Inference:** Offloads neural network execution to a **Flask backend** running an **INT8-quantized MobileNetV2** classifier (`96 × 96` RGB), keeping microcontroller firmware lightweight and reliable.
3. **Plant-Centric History:** Links every scan to a registered **Plant ID**, user-defined name, and species inside **SQLite**, enabling side-by-side image timelines.
4. **Confidence Safeguards & Alerts:** Flags predictions below an **80% confidence threshold** for manual review (with a direct Google search fallback) and dispatches **Telegram alerts** with leaf images and care guidance for non-healthy results.

> **Current Model Scope:** **Tomato** (`Healthy`, `Early Blight`, `Late Blight`, and `Leaf Mold`). This system is an academic screening prototype, not a clinical agronomic diagnosis.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Edge["1. Image Acquisition"]
        L[🌿 Leaf Sample] --> C[📷 ESP32-CAM\nesp32_cam_capture.ino]
        L --> U[💻 Browser Upload\ndashboard/index.html]
    end

    subgraph Server["2. Flask Inference & Logic (app.py)"]
        C -->|HTTP Multipart POST| API[Flask REST API]
        U -->|HTTP Multipart POST| API
        API --> PRE[Resize 96×96 RGB\n& Normalize]
        PRE --> TFL{INT8 TFLite Model\nclassifier.py}
        TFL --> GATE{Confidence ≥ 80%?}
        GATE -->|Yes| PASS[Confirmed Screen]
        GATE -->|No| FLAG[Flagged for Review +\nGoogle Search Link]
    end

    subgraph Storage["3. Persistence & Delivery"]
        PASS & FLAG --> DB[(SQLite DB +\nImage Store)]
        PASS & FLAG --> CARE[Local Care Lookup\ntreatment_db.py]
        DB & CARE --> UI[📊 Web Dashboard\nOverview · History · Compare]
        DB & CARE -->|Non-Healthy Only| TG[📲 Telegram Bot Alert\n+ Leaf Photo]
    end
```

### Why Inference Runs on Flask (Not On-Chip ESP32)
In the current firmware (`esp32_cam_capture.ino`), the ESP32-CAM handles **image capture and Wi-Fi HTTP transmission**, while TensorFlow Lite runs in the **Flask backend**:
* **Memory Budget:** The quantized INT8 MobileNetV2 model is **~2.65 MB**, exceeding a conservative **1 MB** flash allocation on the ESP32-CAM alongside Wi-Fi and camera frame buffers.
* **Hot-Swappable Models:** Updating or retraining `.tflite` weights requires zero hardware reflashing.

---

## 🌿 Supported Classes & Model Scope

| Class Label | Visual Symptoms Screened | Dataset Split (PlantVillage) | Alert Behavior |
| :--- | :--- | :---: | :--- |
| **Tomato — Healthy** | Uniform green foliage, intact margins, no lesions | 70% Train / 15% Val / 15% Test | Saved to history; Telegram skipped |
| **Tomato — Early Blight** | Dark concentric ring spots (*target-board* lesions) | 70% Train / 15% Val / 15% Test | Saved + Care Lookup + Telegram Alert |
| **Tomato — Late Blight** | Water-soaked dark blotches, pale leaf-edge halos | 70% Train / 15% Val / 15% Test | Saved + Care Lookup + Telegram Alert |
| **Tomato — Leaf Mold** | Pale yellow upper spots with olive-green undersides | 70% Train / 15% Val / 15% Test | Saved + Care Lookup + Telegram Alert |

> **Important Note on Confidence:** The percentage returned by `classifier.py` represents the **model's statistical certainty** in its predicted class—it does **not** measure disease severity or infection stage.

---

## 📊 Model Benchmarks & Validation

All primary models were trained on stratified PlantVillage Tomato subsets (`96 × 96` RGB) and evaluated on a held-out test set of **821 images** (with **PlantDoc** kept strictly separate for out-of-distribution testing).

### 1. Internal Held-Out Test Set (821 Images)

| Model Architecture | Precision | Input Size | Test Accuracy | Macro F1 | Deployment Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Small CNN (Baseline)** | Float32 | `96 × 96` | `42.63%` | — | Baseline reference only |
| **MobileNetV2 (Transfer Learning)** | Float32 | `96 × 96` | **`89.28%`** | **`87.26%`** | Pre-quantization checkpoint |
| **MobileNetV2 (Deployed TFLite)** | **INT8** | `96 × 96` | **`84.29%`** | — | **Active in `backend/model/`** |

<details>
<summary><strong>🔍 Click to inspect Key Evaluation Takeaways & External Validation (PlantDoc)</strong></summary>

<br>

* **Quantization Trade-off:** Post-training INT8 quantization reduced overall accuracy by **~4.99 percentage points** (`89.28% → 84.29%`) while compressing the model for fast CPU inference.
* **Per-Class Bottleneck:** **Early Blight recall was `65.33%`** on the internal test set, representing the primary sensitivity limitation.
* **External Validation (PlantDoc — 25 Unseen Field Images):**
  * **Overall External Accuracy:** **`60.00%`** (`15 / 25` correct)
  * **Late Blight:** `9 / 10` (`90.0%`)
  * **Early Blight:** `6 / 9` (`66.7%`)
  * **Leaf Mold:** `0 / 6` (`0.0%`) — highlights domain shift between controlled lab backgrounds and field lighting.
* **Multi-Species Experiment (Not Integrated):** A small exploratory test across Apple, Potato, and Pepper (`60` images total: `49` train / `11` test) scored **`9.1%` (`1 / 11`)** and was excluded from production.

</details>

---

## 📂 Repository Layout

```text
tinyml-plant-disease-detection/
├── README.md
├── .gitignore
├── plant/
│   └── prototype/
│       ├── backend/
│       │   ├── app.py                  # Flask REST API, SQLite persistence & Telegram trigger
│       │   ├── classifier.py           # 96×96 preprocessing, TFLite inference & 80% threshold
│       │   ├── treatment_db.py         # Offline care & prevention reference database
│       │   ├── treatment_lookup.py     # Local-first treatment resolver
│       │   ├── model/
│       │   │   └── plant_disease_int8.tflite
│       │   └── requirements.txt
│       ├── dashboard/
│       │   └── index.html              # Single-page interactive UI (Overview, History, Compare)
│       ├── esp32_firmware/
│       │   └── esp32_cam_capture.ino   # AI-Thinker ESP32-CAM Wi-Fi capture & POST sketch
│       ├── training/
│       │   ├── prepare_dataset.py      # Stratified 70/15/15 splitter
│       │   ├── train.py                # Small CNN & MobileNetV2 training pipeline
│       │   ├── evaluate.py             # Held-out test metrics & confusion analysis
│       │   ├── quantize.py             # Float32 → INT8 TFLite converter
│       │   └── requirements.txt
│       └── models/
│           ├── baseline/               # Float32 Keras checkpoints
│           ├── quantized/              # INT8 TFLite artifacts
│           └── experimental/           # Multi-species prototype artifacts
└── sketch_sep23a/
    └── sketch_sep23a.ino               # Earlier firmware iteration
```

---

## 🚀 Quick Start

### Step 1: Launch the Flask Inference Backend

```powershell
cd plant\prototype\backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Verify the server is live at **`[http://127.0.0.1:5000/status](http://127.0.0.1:5000/status)`**.

### Step 2: Launch the Interactive Web Dashboard

Open a second terminal:

```powershell
cd plant\prototype\dashboard
python -m http.server 8080
```

Navigate to **`http://localhost:8080`** to access:
* **Overview Tab:** Register plants, upload images, trigger remote ESP32-CAM captures, and check live API/model health.
* **History Tab:** Filter chronological scan records across all registered plants.
* **Plant Details & Compare:** Inspect individual plant timelines and compare leaf photos side by side.
* **Theme Toggle:** Switch seamlessly between Light and Dark modes.

---

## 📷 ESP32-CAM Hardware & Firmware

<details>
<summary><strong>🛠️ Click to expand ESP32-CAM Wiring, Flashing & Configuration Guide</strong></summary>

<br>

1. Open `plant\prototype\esp32_firmware\esp32_cam_capture.ino` in **Arduino IDE**.
2. Install the **Espressif ESP32** board package and select **AI Thinker ESP32-CAM**.
3. Update your network and backend target inside the sketch:
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   const char* serverUrl = "http://YOUR_PC_LAN_IP:5000/predict";
   ```
   *(Note: Use your PC's LAN IPv4 address such as `192.168.1.x`, never `127.0.0.1`.)*
4. **Flashing Mode:** Connect **GPIO 0 to GND** on the AI-Thinker board via your USB-to-TTL programmer (or ESP32-CAM-MB), press **RST**, and click **Upload**.
5. **Run Mode:** Disconnect **GPIO 0 from GND**, press **RST**, open the Serial Monitor (`115200 baud`), copy the printed ESP32 IP address, and paste it into `ESP32_BASE` inside `dashboard/index.html`.

</details>

---

## 🔌 API Reference

| Method | Endpoint | Description | Payload / Query |
| :--- | :--- | :--- | :--- |
| `GET` | `/status` | Check Flask server, TFLite model readiness, and configuration | None |
| `POST` | `/predict` | Run `96 × 96` INT8 inference, save record, and trigger alerts | `multipart/form-data`: `plant_id`, `image` |
| `GET` | `/history` | Retrieve chronological scan history for all or filtered plants | Optional query filters |
| `GET` | `/latest` | Fetch the most recent scan entry | None |
| `GET` | `/treatment` | Query local care and prevention guidance | `?disease=<class_name>` |

<details>
<summary><strong>🧪 Click to expand cURL Test Commands & Sample JSON Response</strong></summary>

<br>

**Check Backend Health:**
```powershell
curl.exe http://127.0.0.1:5000/status
```

**Submit a Leaf Image for Screening:**
```powershell
curl.exe -F "plant_id=P001" -F "image=@C:\path\to\tomato_leaf.jpg" http://127.0.0.1:5000/predict
```

**Sample Response Structure:**
```json
{
  "plant_id": "P001",
  "prediction": "Tomato___Early_blight",
  "confidence": 0.874,
  "review_status": "confirmed",
  "telegram_sent": true,
  "timestamp": "2026-12-07T21:15:00"
}
```

</details>

---

## 📲 Optional Telegram Notifications

Configure your bot credentials before starting `app.py` to receive automated alerts whenever a **non-healthy** condition or model-scope warning is detected:

```powershell
$env:TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN"
$env:TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"
python app.py
```

* **What is sent:** Plant ID, plant name, species, predicted condition, confidence score, timestamp, previous assessment, local care/prevention steps, plant history link, and the attached leaf image.
* **Noise Reduction:** `Healthy` predictions are logged to SQLite without triggering Telegram messages.

---

## 🏋️ Optional Model Training & Quantization Pipeline

<details>
<summary><strong>⚙️ Click to expand Full Retraining & INT8 Quantization Commands</strong></summary>

<br>

Datasets are excluded from Git. Place raw class folders under `plant\prototype\training\dataset\raw\<class_name>` and execute:

```powershell
cd plant\prototype\training
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Stratified 70% Train / 15% Validation / 15% Test split
python prepare_dataset.py --raw_dir dataset/raw --out_dir dataset/split

# 2. Train Baseline Small CNN & MobileNetV2 (96x96)
python train.py --arch small_cnn --img_size 96 --epochs 15
python train.py --arch mobilenetv2 --img_size 96 --epochs 15

# 3. Evaluate on held-out test set & export INT8 TFLite
python evaluate.py --model_path ..\models\baseline\mobilenetv2_96.keras --img_size 96
python quantize.py --model_path ..\models\baseline\mobilenetv2_96.keras --img_size 96
```

Copy the resulting `.tflite` artifact to `plant\prototype\backend\model\plant_disease_int8.tflite` and restart Flask.

</details>

---

## 🩺 Troubleshooting

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| **Dashboard shows Offline** | Flask server is not running on port `5000` | Start `python app.py` and keep the terminal active |
| **ESP32 fails to connect to Wi-Fi** | 5 GHz network or weak signal | Ensure a **2.4 GHz** Wi-Fi SSID and check serial logs |
| **ESP32 HTTP POST fails** | `127.0.0.1` used in firmware | Replace with your PC's actual **LAN IP** (`ipconfig`) |
| **Camera init failed on boot** | Incorrect board selection or power dip | Select **AI Thinker ESP32-CAM** and use a stable **5V** supply |
| **Model unavailable in `/status`** | Missing `.tflite` artifact | Verify `backend/model/plant_disease_int8.tflite` exists |
| **TensorFlow pip install error** | Unsupported Python version (`3.12+`) | Use **Python 3.9 – 3.11** |

---

## 👥 Project Team (Group 17)

| Member | Student ID | Primary Focus Areas |
| :--- | :---: | :--- |
| **K Jathin Surya** | `S20240010113` | ML Training, INT8 Quantization, Evaluation & System Integration |
| **Harshaveer** | `S20240010061` | Problem Formulation, Dataset Curation & Validation Analysis |
| **Bhavani Prasad** | `S20240010254` | ESP32-CAM Firmware, Flask API, SQLite & Dashboard Workflow |

---

## ⚠️ Responsible Use Disclaimer

Predictions and care recommendations generated by this platform are intended strictly for **academic learning, screening assistance, and prototype demonstration**. Always confirm agricultural treatment decisions with a qualified agronomist or local plant-health extension service, and follow approved local regulatory guidelines.
