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
