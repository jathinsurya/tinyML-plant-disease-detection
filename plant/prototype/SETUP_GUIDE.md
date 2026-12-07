# TinyML Plant Disease Detection — Complete Working Project

Everything needed to run this end to end: **model training**, **backend +
web dashboard**, and **ESP32-CAM camera firmware** — fully integrated and
tested together.

```
  PLANT LEAF
     |
     v
ESP32-CAM  --(Wi-Fi, HTTP POST image)-->  Flask Backend  --(classifier)-->
 (camera module)                        (web API)              |
                                                                 v
                                                    Treatment/Care lookup
                                                    (local DB, web fallback)
                                                                 |
                                                                 v
                                                    SQLite history storage
                                                                 |
                                                                 v
                                                    Dashboard (web UI, polls every 5s)
```

**Read this file top to bottom the first time** — it's the only instruction
set you need. The repository already includes a trained Tomato model; you
can run the backend and dashboard without retraining. Model training is an
optional separate workflow.

---

## Contents of this zip

```
prototype/
├── SETUP_GUIDE.md              # this file — start here
├── training/                   # MODEL TRAINING (Modules A, B, C, J)
│   ├── prepare_dataset.py      #   dataset -> train/val/test split
│   ├── train.py                #   trains small_cnn or mobilenetv2
│   ├── evaluate.py             #   accuracy/precision/recall/F1/confusion matrix
│   ├── quantize.py             #   INT8 TFLite conversion for ESP32-CAM
│   ├── make_synthetic_dataset.py  # optional: test the pipeline without real data
│   ├── config.py               #   shared class names / paths
│   └── requirements.txt
├── backend/                    # INTEGRATED WEB BACKEND (API + inference)
│   ├── app.py                  #   Flask API: /predict, /history, /latest, /treatment, /status
│   ├── classifier.py           #   loads the existing INT8 model; no fake predictions
│   ├── fallback.py             #   secondary-analysis stub (Module F)
│   ├── treatment_db.py         #   local treatment/care database (4 known diseases)
│   ├── treatment_lookup.py     #   local-first, web-fallback treatment lookup
│   ├── model/                  #   existing plant_disease_int8.tflite
│   └── requirements.txt
├── dashboard/                  # INTEGRATED WEB FRONTEND
│   └── index.html              #   single-file dashboard: prediction + treatment UI
└── esp32_firmware/              # CAMERA MODULE
    └── esp32_cam_capture.ino   #   Arduino sketch: capture + Wi-Fi upload
```

The backend and dashboard are **already integrated** — the dashboard calls
the backend's REST API directly (`fetch()` calls to `/predict`, `/history`,
`/latest`, `/treatment`, `/status`), no extra wiring needed. The ESP32-CAM
firmware POSTs to the same `/predict` endpoint the dashboard uses, so both
paths (manual upload and real camera) go through identical code.

---

## Step 0 — Train a real model (recommended, ~30–60 min with a real dataset)

The existing model is already present in `backend/model/`. You do not need
to retrain it to run the application. This optional section describes how to
reproduce or replace the model in a separate training workflow.

### 0.1 Get the dataset

Download PlantVillage (tomato subset) from either:
- https://www.kaggle.com/datasets/emmarex/plantdisease
- https://github.com/spMohanty/PlantVillage-Dataset

Unzip it into `training/dataset/raw/` so you have one folder per class:
```
training/dataset/raw/
    Tomato___healthy/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___Leaf_Mold/
```
If your downloaded folder names differ, edit `CLASS_MAP` at the top of
`training/prepare_dataset.py` to match.

### 0.2 Install training dependencies

```bash
cd training
pip install -r requirements.txt
```
(Uses `tensorflow-cpu` — no GPU required. If you have a working CUDA setup,
`pip install tensorflow` instead for faster training.)

### 0.3 Run the full training pipeline

```bash
# Split into train/val/test (70/15/15)
python prepare_dataset.py --raw_dir dataset/raw --out_dir dataset/split

# Train the baseline (small CNN, from scratch)
python train.py --arch small_cnn --img_size 128 --epochs 15

# Train the comparison model (MobileNetV2, transfer learning — usually more accurate)
python train.py --arch mobilenetv2 --img_size 128 --epochs 15

# Evaluate BOTH on the held-out test set (never seen during training)
python evaluate.py --model_path ../models/baseline/small_cnn_128.keras --img_size 128
python evaluate.py --model_path ../models/baseline/mobilenetv2_128.keras --img_size 128

# Quantize whichever performed better to INT8 for ESP32-CAM
python quantize.py --model_path ../models/baseline/mobilenetv2_128.keras --img_size 128
```

Try `--img_size 96` as well and compare accuracy vs. size vs. speed —
smaller input size means a smaller, faster model, which matters for
ESP32-CAM's limited RAM/Flash.

This produces:
| File | What it is |
|---|---|
| `models/baseline/<arch>_<size>.keras` | trained Keras model |
| `results/accuracy/<model>_metrics.json` | accuracy/precision/recall/F1 |
| `results/confusion_matrix/<model>_confusion_matrix.png` | confusion matrix plot |
| `models/quantized/<model>_int8.tflite` | **the file you deploy** |
| `results/benchmarks/<model>_quantization_report.json` | size before/after, compression ratio |

### 0.4 Plug the trained model into the backend

```bash
mkdir -p ../backend/model
cp ../models/quantized/mobilenetv2_128_int8.tflite ../backend/model/plant_disease_int8.tflite
```

Then open `backend/classifier.py` and set:
```python
MODEL_INPUT_SIZE = 128  # match whatever --img_size you trained with
```

That's it — the backend auto-detects the file on next startup. Nothing
else changes.

### (Optional) Smoke-test the training pipeline without a real dataset

If you want to verify everything runs on your machine before waiting on a
download:
```bash
cd training
python make_synthetic_dataset.py
python train.py --arch small_cnn --img_size 96 --epochs 3
python evaluate.py --model_path ../models/baseline/small_cnn_96.keras --img_size 96
python quantize.py --model_path ../models/baseline/small_cnn_96.keras --img_size 96
```
This uses generated placeholder images, not real leaves — just a plumbing check.

---

## Existing-model scope and small dataset samples

The deployed `backend/model/plant_disease_int8.tflite` model is a 96x96,
four-output Tomato classifier: Healthy, Early Blight, Late Blight, and Leaf
Mold. It does not identify Apple, Potato, or Pepper. To create a reproducible
25-image-per-class sample without training or changing model weights, run
from `training/`:

```powershell
..\..\..\.venv\Scripts\python.exe select_supported_samples.py
```

The script selects 20 images per class from PlantVillage's published train
manifest and 5 per class from its published, leaf-grouped test manifest.
Samples are stored separately under `dataset/selected_samples/PlantVillage/`,
with the source split recorded in `selection_manifest.csv`. PlantDoc is an
external dataset and must remain separate; its labels are not merged into
PlantVillage or used as model classes.

To download the PlantDoc test images with clearly matching Tomato disease
labels, then evaluate the existing model without training:

```powershell
python download_plantdoc_validation.py
python evaluate_plantdoc_external.py
```

The PlantDoc subset is stored under `dataset/external_validation/PlantDoc/`
and reported separately under `results/accuracy/`. Ambiguous labels (including
the generic `Tomato leaf` class) are excluded rather than mapped to `Healthy`.

## Step 1 — Run the backend (web API + inference)

```bash
cd backend
pip install -r requirements.txt
python app.py
```

You should see:
```
[classifier] Loaded real TFLite model from .../backend/model/plant_disease_int8.tflite
```
If the model is missing or fails to load, the backend logs the error and
rejects prediction requests instead of inventing outputs. You should also
see:
```
Starting server on http://0.0.0.0:5000 ...
```

Confirm it's alive:
```bash
curl http://127.0.0.1:5000/status
```

### Optional: Telegram disease notifications

The backend can notify you through Telegram whenever a prediction is not
`Healthy`. The ESP32-CAM does not need Telegram code; it continues uploading
images to the backend as usual.

1. In Telegram, open `@BotFather`, send `/newbot`, and copy the bot token.
2. Open the new bot and send it `/start`.
3. Open this URL in a browser, replacing `BOT_TOKEN`:
   ```text
   https://api.telegram.org/botBOT_TOKEN/getUpdates
   ```
   Copy the numeric `chat.id` from the response.
4. In PowerShell, from the `backend` folder, set the values and start Flask:
   ```powershell
   $env:TELEGRAM_BOT_TOKEN = "your-bot-token"
   $env:TELEGRAM_CHAT_ID = "your-chat-id"
   python app.py
   ```

Healthy results do not send a message. High-confidence diseases send an
alert; low-confidence diseases send a warning asking for another image.
Telegram failures are logged and do not prevent the prediction from being
saved or returned to the dashboard.

### Low-confidence Google search

When a prediction has low confidence, the dashboard provides a direct Google
search link for the registered species and the model's possible disease. It
opens only when clicked and requires no API key or backend search service.
Search results are general information, not a confirmed diagnosis.

**Find your computer's local IP** (needed later for the ESP32-CAM to reach it):
- Windows: `ipconfig` → look for IPv4 Address
- Mac/Linux: `ifconfig` or `ip a` → look for something like `192.168.x.x`

---

## Step 2 — Run the dashboard (web frontend)

No build step — just open the file:

```bash
open dashboard/index.html      # Mac
start dashboard/index.html     # Windows
```

Or serve it (avoids some browsers' local-file restrictions):
```bash
cd dashboard
python -m http.server 8080
# then open http://localhost:8080
```

The dashboard polls the backend every 5 seconds. If the backend is offline,
the status pill turns red and says "Backend Offline" — it won't crash.

**Without any hardware at all**, you can already demo the complete project:
use the dashboard's upload card to upload an image for a registered plant.
Predictions use the included model and apply only to its Tomato classes.

The **Device Status** card on the dashboard shows whether a real trained
model is loaded (`TFLite INT8`) or unavailable — this updates automatically.

---

## Treatment & Care suggestions (automatic — no setup needed)

Every prediction now comes with treatment/care information, shown in a
**Treatment & Care** card right under the current result on the dashboard:
cause, symptoms, organic/cultural treatment options, chemical treatment
classes, and prevention tips — plus a severity pill (None / Moderate /
High) and a disclaimer.

**How it decides what to show:**
1. **Local database first** (`backend/treatment_db.py`) — detailed,
   offline, instant. Covers all 4 classes the model predicts (Healthy,
   Early Blight, Late Blight, Leaf Mold).
2. **Web search fallback** (`backend/treatment_lookup.py`) — only triggers
   if a disease name isn't in the local database (e.g. an unfamiliar
   condition surfaced by the secondary-AI fallback path). This is
   currently a **stub** — see below to wire up a real search API.

The model's treatment lookup is based on its predicted class. If the
registered species differs from the model's Tomato scope, the dashboard and
Telegram notification still show that model-based guidance with a clear
scope warning. Apply Tomato-specific guidance only after confirming the
plant is actually a tomato.

**In the history table**, click **View** on any row to look up treatment
info for that row's disease on demand (calls `GET /treatment?disease=...`).

**Important — how to present this to evaluators:** this is general
agricultural information for an academic prototype, not a professional
diagnosis or prescription. Every response carries a disclaimer, and
chemical treatments are described as commonly-used *active ingredient
classes* (e.g. "copper-based fungicides"), not specific products or
dosages — actual product choice and dosage should follow the label and
local agricultural extension guidance. Say this explicitly during your demo.

**To wire up the web fallback for real** (optional): open
`backend/treatment_lookup.py` and implement `_web_fallback()` — the
docstring there explains exactly what to call and what shape to return.
Until then, an unrecognized disease name returns an honest
"no information available, consult a local extension office" response
rather than failing or making something up.

---

## Step 3 — Flash the ESP32-CAM (camera module — optional, needs hardware)

1. Open `esp32_firmware/esp32_cam_capture.ino` in Arduino IDE
2. Install the ESP32 board package if you haven't (Boards Manager → "esp32")
3. Tools → Board → **AI Thinker ESP32-CAM**
4. Edit these three lines near the top of the file:
   ```cpp
   const char* WIFI_SSID     = "YOUR_WIFI_SSID";
   const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
   const char* SERVER_URL    = "http://192.168.1.50:5000/predict"; // your PC's IP from Step 1
   ```
   `SERVER_URL` must use the computer's LAN IP, because the ESP32 uploads the
   image to the backend running on the computer.
   No extra wiring is needed — there is no status LED or button; results are
   shown on the dashboard only.
5. Connect the ESP32-CAM via USB-to-TTL programmer (GPIO0 to GND while resetting to enter flash mode)
6. Upload the sketch, then disconnect GPIO0 from GND and press reset
7. Open Serial Monitor at 115200 baud — you'll see Wi-Fi connect, then the
   camera will remain idle. It captures one image only when the dashboard's
   **Capture from ESP32-CAM** button calls the ESP32's `/capture` endpoint —
   there is no automatic/timed capture.

8. Copy the ESP32 IP printed in Serial Monitor into the dashboard's
   `ESP32_BASE` setting in `dashboard/index.html`, for example:
   ```js
   const ESP32_BASE = "http://192.168.1.75";
   ```
   Then click **Capture from ESP32-CAM**. The ESP32 captures one frame, sends it
   to the backend, and returns to idle. The result appears on the dashboard
   after the next refresh.

---

## Demo script (what to show evaluators, in order)

1. **Show the dashboard** — status pill green, Device Status card shows
   the real model and its Tomato-only scope.
2. **Test Upload a "healthy-looking" (green) leaf photo** → Healthy, high
   confidence, green "Accepted" badge.
3. **Test Upload a photo with more brown/discoloration** → a disease class;
   if confidence is low, the badge turns gold/red and an "Escalated" note
   appears with the secondary-analysis stub text (Modules E + F working live).
4. **Show the History table** — every prediction logged with timestamp,
   confidence, and which decision path it took.
5. **Show the Treatment & Care card** — point out cause, symptoms, organic
   vs. chemical treatment, prevention, and the severity pill. Click **View**
   on a history row to show the same lookup working on demand. Mention this
   is general information with a disclaimer, not a prescription (Modules F).
6. Point at the Source column showing `tinyml_model` and `/status`
   reporting `"using_real_model": true` — evidence that the stored result
   came from the trained model.
7. **If hardware is ready:** power on the ESP32-CAM, click **Capture from
   ESP32-CAM**, show one capture and upload in Serial Monitor, then point at the
   dashboard result driven by the actual camera.

---

## Honest status (say this explicitly to evaluators)

- ✅ Full pipeline wiring works end-to-end: capture → backend → confidence
  decision → fallback stub → treatment lookup → storage → dashboard.
- ✅ ESP32-CAM firmware captures real images and uploads them over Wi-Fi.
- ✅ Training pipeline (dataset split → train → evaluate → INT8 quantize) is
  built and tested; run it on the real PlantVillage dataset to get a real model.
- ✅ Treatment & care suggestions work for all 4 known disease classes via
  a local database — detailed, offline, instant.
- ⚠ The existing classifier supports Tomato only: Healthy, Early Blight,
  Late Blight, and Leaf Mold. Other registered species are recorded and
  their scans are marked with a model-scope warning; any shown care guidance
  comes from the Tomato model output and must only be used for tomato plants.
- ⚠ Fallback "secondary AI analysis" is currently a stub — wiring a real
  vision-AI API call is the next step.
- ⚠ Treatment lookup's web fallback (for diseases outside the local
  database) is currently a stub — say this explicitly if asked; the local
  database covers everything the model actually predicts, so this only
  matters if you extend the class list later.
- ⚠ Communication is HTTP, not yet MQTT (per the phased development plan,
  MQTT comes after the core pipeline is proven).

This matches the project's own recommended development order: working core
pipeline first, then model optimization, then IoT/protocol upgrades.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard shows "Backend Offline" | Make sure `python app.py` is running and reachable at `http://127.0.0.1:5000` |
| ESP32-CAM won't connect to Wi-Fi | Double-check SSID/password; ESP32-CAM only supports 2.4GHz networks, not 5GHz |
| ESP32-CAM uploads fail | Confirm `SERVER_URL` uses your PC's actual local IP, not `127.0.0.1` (that would point at the ESP32-CAM itself) |
| Dashboard cannot trigger ESP32-CAM | Confirm `ESP32_BASE` uses the ESP32 IP printed in Serial Monitor, and that the computer and ESP32 are on the same Wi-Fi network |
| `pip install` fails on tensorflow | Make sure you're using Python 3.9–3.11; TF wheels aren't always available for the very latest Python version |
| Quantized accuracy much worse than the original | Try more calibration samples (`--calibration_samples 300`) or a larger/more diverse training set |
| Camera init failed on ESP32-CAM | Check wiring/power (needs a stable 5V supply — USB alone from a laptop port is sometimes insufficient) and confirm board selection is AI-Thinker ESP32-CAM |
