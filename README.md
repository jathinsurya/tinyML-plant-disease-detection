# 🌱 TinyML-Based Plant Disease Detection Using ESP32-CAM

> An Edge AI and IoT-based system for detecting plant diseases using a lightweight TinyML model and ESP32-CAM.

## 📌 Overview

Plant diseases can significantly affect crop health and productivity. Traditional disease identification often depends on manual inspection, which can be time-consuming and requires agricultural expertise.

This project explores a low-cost and lightweight plant disease detection system using an ESP32-CAM and TinyML. The ESP32-CAM captures images of plant leaves, while a compact AI model is optimized for deployment on resource-constrained edge hardware.

The primary goal is to perform disease detection as close to the plant as possible, reducing dependence on continuous cloud processing.

## 🎯 Objectives

- Develop a lightweight plant disease classification model.
- Optimize the model for resource-constrained edge devices.
- Deploy and test the TinyML model on ESP32-CAM.
- Capture plant leaf images using the onboard camera.
- Provide disease prediction with confidence information.
- Build an IoT-based monitoring dashboard.
- Maintain prediction history for plant health monitoring.
- Evaluate accuracy, model size, memory usage, and inference time.

## ✨ Key Features

### 🤖 TinyML Disease Detection
A lightweight machine learning model is trained to classify plant leaf diseases.

### 📷 ESP32-CAM Image Capture
ESP32-CAM is used to capture plant leaf images.

### ⚡ Edge Inference
The primary objective is to perform AI inference directly on the ESP32-CAM.

### 📉 Model Optimization
The model will be optimized using:
- Lightweight neural network architectures
- Model compression
- INT8 quantization

### 🎯 Confidence-Based Prediction
The system can use a confidence threshold to identify uncertain predictions and request another image when necessary.

### 📊 IoT Dashboard
Prediction results can be transmitted through Wi-Fi and displayed on a web dashboard.

### 📈 Disease History
Prediction results can be stored with timestamps to track plant health over time.

## 🏗️ System Architecture

```text
                 🌱 Plant Leaf
                      │
                      ▼
               ┌──────────────┐
               │  ESP32-CAM   │
               │ Image Capture│
               └──────┬───────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Image Processing │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ TinyML AI Model  │
             │  Edge Inference  │
             └────────┬─────────┘
                      │
                ┌─────┴─────┐
                ▼           ▼
           Disease      Confidence
           Class         Score
                └─────┬─────┘
                      │
                      ▼
              ┌───────────────┐
              │ IoT / Wi-Fi   │
              └───────┬───────┘
                      │
                      ▼
              ┌───────────────┐
              │ Web Dashboard │
              └───────┬───────┘
                      │
                      ▼
             📊 Health History
````

## 🔄 Project Workflow

```text
Dataset Collection
        ↓
Data Preprocessing
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Model Optimization
        ↓
INT8 Quantization
        ↓
ESP32-CAM Deployment
        ↓
Real-World Testing
        ↓
IoT Dashboard Integration
```

## 🧠 AI Model Development

The machine learning pipeline consists of:

1. Dataset collection
2. Image preprocessing
3. Dataset splitting
4. Lightweight model selection
5. Model training
6. Accuracy evaluation
7. Model optimization
8. Quantization
9. Edge deployment

The model will be evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

## ⚙️ TinyML Optimization

Standard deep learning models can be too large for microcontrollers.

Therefore, this project investigates lightweight model optimization.

```text
Original Model
      ↓
Lightweight Architecture
      ↓
Model Compression
      ↓
INT8 Quantization
      ↓
TinyML Model
      ↓
ESP32-CAM
```

### Evaluation

| Metric         | Before Optimization | After Optimization |
| -------------- | ------------------: | -----------------: |
| Accuracy       |                 TBD |                TBD |
| Model Size     |                 TBD |                TBD |
| RAM Usage      |                 TBD |                TBD |
| Flash Usage    |                 TBD |                TBD |
| Inference Time |                 TBD |                TBD |

> Results will be updated after implementation and testing.

## 📡 IoT Integration

The ESP32-CAM can communicate with the monitoring system through Wi-Fi.

```text
ESP32-CAM
    ↓
Wi-Fi
    ↓
IoT Backend
    ↓
Dashboard
```

The dashboard can display:

* Plant ID
* Disease detected
* Confidence score
* Date and time
* Previous predictions
* Plant health status

## 🎯 Confidence-Based Detection

To reduce unreliable predictions, the system can use a confidence threshold.

```text
              AI Prediction
                   ↓
             Confidence?
             /          \
           High          Low
            ↓             ↓
      Accept Result    Recapture Image
```

Example:

```text
Disease: Early Blight
Confidence: 94%

Status: High Confidence
```

For uncertain predictions:

```text
Confidence: 48%

Result uncertain.
Please capture another image.
```

## 📈 Plant Health History

Instead of detecting a disease only once, the system can maintain historical predictions.

Example:

```text
Plant ID: P001

Day 1  → Healthy
Day 4  → Healthy
Day 7  → Mild Disease
Day 10 → Moderate Disease
```

This allows the system to track changes in plant health over time.

## 🛠️ Hardware Requirements

### Primary Hardware

* ESP32-CAM
* USB-to-TTL programmer
* Plant leaves for testing

### Optional Hardware

* External power supply
* LED/light source for controlled image capture
* Additional sensors for future expansion

## 💻 Software Requirements

* Python
* TensorFlow / TensorFlow Lite
* OpenCV
* Arduino IDE or PlatformIO
* ESP32 development framework
* Web development framework
* MQTT (optional)
* Git & GitHub

## 📂 Project Structure

```text
tinyml-plant-disease-detection/
│
├── dataset/
│   └── README.md
│
├── training/
│   ├── train.py
│   ├── evaluate.py
│   └── preprocessing.py
│
├── models/
│   ├── baseline/
│   ├── optimized/
│   └── quantized/
│
├── esp32/
│   ├── camera/
│   ├── inference/
│   └── firmware/
│
├── dashboard/
│   ├── frontend/
│   └── backend/
│
├── results/
│   ├── metrics/
│   └── graphs/
│
├── docs/
│   └── architecture/
│
├── requirements.txt
└── README.md
```

## 🚧 Fallback Architecture

The primary objective is on-device TinyML inference.

However, the ESP32-CAM has limited memory and computational resources. If the optimized model cannot run reliably on the device, a hybrid architecture will be used.

```text
Plant Leaf
    ↓
ESP32-CAM
    ↓
Capture Image
    ↓
Wi-Fi
    ↓
Web Server
    ↓
AI Model
    ↓
Disease Prediction
    ↓
Dashboard
```

In this approach, the ESP32-CAM acts as the IoT image acquisition device while AI inference is performed on the server.

> Note: This fallback is not full TinyML edge inference. It is a practical alternative if hardware limitations prevent reliable on-device inference.

## 👥 Team Contributions

### Member 1 — AI Model Development

* Dataset preparation
* Image preprocessing
* Model training
* Model evaluation
* Model compression and quantization

### Member 2 — ESP32-CAM & TinyML

* ESP32-CAM setup
* Camera implementation
* TinyML model deployment
* Edge inference testing
* Memory and performance optimization

### Member 3 — IoT & Monitoring

* Wi-Fi/MQTT communication
* Backend development
* Web dashboard
* Prediction history
* Plant health monitoring

## 🗺️ Project Roadmap

* [ ] Select plant and disease dataset
* [ ] Prepare and preprocess dataset
* [ ] Train baseline model
* [ ] Select lightweight architecture
* [ ] Optimize model
* [ ] Apply INT8 quantization
* [ ] Test model memory requirements
* [ ] Deploy model on ESP32-CAM
* [ ] Test real-world images
* [ ] Implement confidence-based prediction
* [ ] Develop IoT dashboard
* [ ] Implement prediction history
* [ ] Evaluate complete system
* [ ] Implement fallback web-AI architecture if required

## 📊 Expected Outcome

The expected outcome is a low-cost plant disease detection system that:

* Uses ESP32-CAM for image acquisition.
* Uses a lightweight AI model.
* Attempts on-device TinyML inference.
* Provides disease predictions with confidence.
* Supports IoT-based monitoring.
* Maintains plant health history.
* Demonstrates the trade-off between AI accuracy and edge-device resource constraints.

## 🔬 Future Improvements

Possible future extensions include:

* Support for multiple crops
* Additional disease classes
* Disease severity estimation
* Environmental sensor integration
* Solar-powered deployment
* Low-power sleep modes
* Improved image-quality detection
* Mobile application
* Larger-scale field testing

## ⚠️ Current Status

This project is currently under development.

The final model, supported disease classes, accuracy, memory usage, inference time, and ESP32-CAM deployment results will be updated after implementation and testing.

## 📜 License

This project is developed for academic and educational purposes.

Add an appropriate open-source license when the project is ready for public release.

## 🌱 Project Vision

> Bringing lightweight AI closer to the plant — enabling affordable and accessible plant health monitoring on resource-constrained IoT devices.

```
```
