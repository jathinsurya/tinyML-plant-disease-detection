"""
TinyML Plant Disease Detection — Backend (Basic Prototype)
-------------------------------------------------------------
What this does right now:
  1. Receives an uploaded leaf image from a registered plant.
  2. Runs the existing trained TFLite model; inference is disabled if it is unavailable.
  3. Applies the confidence-threshold decision (Module E from the design):
       - confidence >= THRESHOLD  -> accept prediction as-is
       - confidence <  THRESHOLD  -> mark as "low confidence", call the
         fallback secondary-analysis stub (Module F)
  4. Looks up treatment/care information for the predicted disease
     (treatment_lookup.py) — local database first, web fallback second
  5. Saves every prediction to SQLite (Module I — history)
  6. Serves a small REST API the dashboard (or curl/Postman) can call

  Swap-in point for the real model: classifier.py auto-detects a trained
  .tflite file — the rest of the pipeline (thresholding, storage, API)
  does not need to change.

Run:
    pip install -r requirements.txt
    python app.py
Server starts on http://0.0.0.0:5000
"""

import os
import sqlite3
import datetime
import re
import requests
from flask import Flask, request, jsonify, g, send_from_directory
from flask_cors import CORS

from classifier import (
    predict_with_species as classify_image,
    CONFIDENCE_THRESHOLD,
    is_using_real_model,
)
from fallback import run_fallback_analysis
from treatment_lookup import get_treatment_info

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "plant_health.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)  # allow the dashboard (served separately) to call this API
PLANT_ID_PATTERN = re.compile(r"^[A-Z0-9_-]{1,32}$")


def send_telegram_notification(
    plant_id, disease, confidence, status, treatment_info,
    previous_assessment="No previous assessment", filename=None,
    species_warning=None,
):
    """Notify the configured Telegram chat about a non-healthy result."""
    if disease == "Healthy" and not species_warning:
        print("[telegram] Skipping notification because the prediction is Healthy.")
        return

    # Read configuration when a prediction is sent so the running process
    # uses the current terminal configuration rather than stale import values.
    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not telegram_bot_token or not telegram_chat_id:
        print("[telegram] TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not set.")
        return

    print(f"[telegram] Sending {status} notification for {disease} to chat {telegram_chat_id}.")

    if status == "unsupported_species":
        title = "Plant model scope warning"
        instruction = "The treatment guidance is for Tomato model output; verify this is a tomato plant before applying it."
    elif status == "high_confidence":
        title = "Plant disease alert"
        instruction = "Please inspect the plant."
    else:
        title = "Possible plant disease"
        instruction = "Please capture another clear image."

    chemical_treatments = treatment_info.get("chemical_treatment", [])
    organic_treatments = treatment_info.get("organic_treatment", [])
    medicine_text = "\n".join(f"- {item}" for item in chemical_treatments[:3])
    organic_text = "\n".join(f"- {item}" for item in organic_treatments[:3])
    if not medicine_text:
        medicine_text = "No chemical treatment listed."
    if not organic_text:
        organic_text = "No organic treatment listed."

    db = get_db()
    plant = db.execute(
        "SELECT nickname, species FROM plants WHERE plant_id = ?", (plant_id,)
    ).fetchone()
    nickname = plant["nickname"] if plant and plant["nickname"] else "Not named"
    species = plant["species"] if plant and plant["species"] else "Unknown"
    public_url = os.getenv("APP_PUBLIC_URL", "http://127.0.0.1:5000").rstrip("/")
    history_url = f"{public_url}/plant/{plant_id}"
    upload_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prevention = "\n".join(
        f"- {item}" for item in treatment_info.get("prevention", [])[:5]
    ) or "No prevention guidance listed."
    sources = treatment_info.get("web_sources", [])
    sources_text = "\n".join(
        f"- {item['title']}: {item['url']}" for item in sources[:5]
    ) if sources else (
        "- ICAR: https://icar.gov.in/\n"
        "- ICAR-IARI: https://iari.res.in/\n"
        "- PlantVillage: https://plantvillage.psu.edu/"
    )

    if status == "low_confidence":
        medicine_text = "No definitive disease treatment advised; diagnosis requires confirmation."
        organic_text = "Recapture in better light and consult a local agricultural extension office."

    scope_warning = f"SCOPE WARNING: {species_warning}\n\n" if species_warning else ""
    message = (
        f"{title.upper()}\n\n"
        f"{scope_warning}"
        f"Plant ID: {plant_id}\n"
        f"Plant: {nickname}\n"
        f"Species: {species}\n\n"
        f"Current Prediction: {disease}\n"
        f"Confidence: {confidence:.1%}\n"
        f"Upload date and time: {upload_time}\n"
        f"Previous Assessment: {previous_assessment}\n"
        f"Current Assessment: {disease}\n"
        f"Image Comparison: Visual records stored; quantitative progression unavailable\n\n"
        f"SUGGESTED CARE:\n{organic_text}\n{medicine_text}\n\n"
        f"PREVENTION:\n{prevention}\n\n"
        f"RESEARCH SOURCES:\n{sources_text}\n\n"
        f"View Full Plant History:\n{history_url}\n"
        f"{instruction}"
    )

    try:
        if filename:
            photo_path = os.path.join(UPLOAD_DIR, filename)
            with open(photo_path, "rb") as photo_file:
                photo_response = requests.post(
                    f"https://api.telegram.org/bot{telegram_bot_token}/sendPhoto",
                    data={"chat_id": telegram_chat_id},
                    files={"photo": (filename, photo_file, "image/jpeg")},
                    timeout=10,
                )
            if not photo_response.ok:
                print(f"[telegram] Image attachment failed: {photo_response.text}")
        response = requests.post(
            f"https://api.telegram.org/bot{telegram_bot_token}/sendMessage",
            data={"chat_id": telegram_chat_id, "text": message},
            timeout=10,
        )
        if not response.ok:
            print(f"[telegram] API error {response.status_code}: {response.text}")
            return
        print("[telegram] Notification sent.")
    except requests.RequestException as error:
        print(f"[telegram] Notification failed: {error}")


# ---------------------------------------------------------------- DB setup

def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
    return db


@app.teardown_appcontext
def close_db(exception):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS plants (
            plant_id TEXT PRIMARY KEY,
            nickname TEXT,
            species TEXT NOT NULL,
            registered_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plant_id TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,          -- 'high_confidence' | 'low_confidence'
            source TEXT NOT NULL,          -- 'tinyml_model'
            image_path TEXT,
            timestamp TEXT NOT NULL
        )
    """)
    existing_columns = {
        row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
    }
    # Keep the existing database compatible while adding permanent plant metadata.
    for name, definition in (
        ("predicted_species", "TEXT"),
        ("model_version", "TEXT"),
        ("recommendation", "TEXT"),
        ("species_warning", "TEXT"),
    ):
        if name not in existing_columns:
            conn.execute(f"ALTER TABLE predictions ADD COLUMN {name} {definition}")

    for row in conn.execute(
        "SELECT DISTINCT plant_id FROM predictions"
    ).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO plants "
            "(plant_id, nickname, species, registered_at) VALUES (?, NULL, ?, ?)",
            (row["plant_id"], "Unspecified",
             datetime.datetime.now().isoformat(timespec="seconds")),
        )
    conn.commit()
    conn.close()


init_db()

# ------------------------------------------------------------- API routes

def generate_plant_id(db):
    row = db.execute(
        "SELECT plant_id FROM plants WHERE plant_id GLOB 'P[0-9]*' "
        "ORDER BY length(plant_id) DESC, plant_id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return "P1"
    digits = "".join(ch for ch in row["plant_id"] if ch.isdigit())
    return f"P{int(digits or 0) + 1}"


@app.route("/plants", methods=["GET"])
def plants():
    db = get_db()
    rows = db.execute(
        "SELECT p.*, "
        "(SELECT pr.image_path FROM predictions pr WHERE pr.plant_id = p.plant_id ORDER BY pr.id DESC LIMIT 1) AS latest_image, "
        "(SELECT pr.disease FROM predictions pr WHERE pr.plant_id = p.plant_id ORDER BY pr.id DESC LIMIT 1) AS latest_disease, "
        "(SELECT pr.confidence FROM predictions pr WHERE pr.plant_id = p.plant_id ORDER BY pr.id DESC LIMIT 1) AS latest_confidence, "
        "(SELECT pr.timestamp FROM predictions pr WHERE pr.plant_id = p.plant_id ORDER BY pr.id DESC LIMIT 1) AS last_upload, "
        "(SELECT pr.species_warning FROM predictions pr WHERE pr.plant_id = p.plant_id ORDER BY pr.id DESC LIMIT 1) AS latest_species_warning "
        "FROM plants p "
        "WHERE p.nickname IS NOT NULL AND trim(p.nickname) != '' "
        "AND lower(p.species) NOT IN ('unspecified', 'unknown') "
        "ORDER BY p.registered_at DESC"
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/plants", methods=["POST"])
def register_plant():
    data = request.get_json(silent=True) or {}
    species = str(data.get("species", "")).strip()
    nickname = str(data.get("nickname", "")).strip()
    if not species or species.lower() in ("unspecified", "unknown"):
        return jsonify({"error": "plant species is required"}), 400
    if not nickname:
        return jsonify({"error": "plant name is required"}), 400

    db = get_db()
    plant_id = str(data.get("plant_id") or "").strip().upper()
    if plant_id:
        if not PLANT_ID_PATTERN.fullmatch(plant_id):
            return jsonify({"error": "plant ID may contain only letters, numbers, _ and -"}), 400
        existing = db.execute(
            "SELECT plant_id FROM plants WHERE plant_id = ?", (plant_id,)
        ).fetchone()
        if existing:
            return jsonify({"error": f"plant ID {plant_id} is already registered"}), 409
    else:
        plant_id = generate_plant_id(db)

    db.execute(
        "INSERT INTO plants (plant_id, nickname, species, registered_at) VALUES (?, ?, ?, ?)",
        (plant_id, nickname, species, datetime.datetime.now().isoformat(timespec="seconds")),
    )
    db.commit()
    return jsonify({
        "plant_id": plant_id,
        "nickname": nickname,
        "species": species,
        "registered_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }), 201


@app.route("/plants/<plant_id>", methods=["GET"])
def plant_detail(plant_id):
    db = get_db()
    plant = db.execute(
        "SELECT * FROM plants WHERE plant_id = ?", (plant_id,)
    ).fetchone()
    if not plant:
        return jsonify({"error": "plant not found"}), 404
    records = db.execute(
        "SELECT * FROM predictions WHERE plant_id = ? ORDER BY id ASC",
        (plant_id,),
    ).fetchall()
    history = [dict(r) for r in records]
    latest = history[-1] if history else None
    previous = history[-2] if len(history) >= 2 else None
    comparison = None
    if latest and previous:
        comparison = {
            "previous_image": previous["image_path"],
            "current_image": latest["image_path"],
            "previous_timestamp": previous["timestamp"],
            "current_timestamp": latest["timestamp"],
            "previous_disease": previous["disease"],
            "current_disease": latest["disease"],
            "species_warning": latest["species_warning"],
            "disease_changed": previous["disease"] != latest["disease"],
            "visual_comparison_only": True,
            "progression_note": "Visual image comparison only. Quantitative lesion progression is unavailable.",
        }
    return jsonify({
        "plant": dict(plant),
        "latest": latest,
        "history": history,
        "comparison": comparison,
    })

@app.route("/predict", methods=["POST"])
def predict():
    """
    Main endpoint. Accepts multipart/form-data:
      - image: the leaf photo (required)
      - plant_id: a registered plant ID (required)

    Returns JSON:
      {
        "plant_id": "P001",
        "disease": "Early Blight",
        "confidence": 0.93,
        "status": "high_confidence",
        "source": "tinyml_model",
        "timestamp": "...",
        "secondary_analysis": null | { ... },
        "treatment": {
            "source": "local_database",
            "severity": "moderate",
            "cause": "...",
            "symptoms": "...",
            "organic_treatment": [...],
            "chemical_treatment": [...],
            "prevention": [...],
            "disclaimer": "..."
        }
      }
    """
    if "image" not in request.files:
        return jsonify({"error": "no image file provided (expected field 'image')"}), 400

    image_file = request.files["image"]
    plant_id = str(request.form.get("plant_id", "")).strip().upper()
    if not plant_id:
        return jsonify({"error": "registered plant_id is required"}), 400
    if not PLANT_ID_PATTERN.fullmatch(plant_id):
        return jsonify({"error": "invalid plant_id"}), 400
    if not is_using_real_model():
        return jsonify({
            "error": "trained TFLite model is unavailable; prediction was not run"
        }), 503
    db = get_db()
    plant = db.execute(
        "SELECT * FROM plants WHERE plant_id = ?", (plant_id,)
    ).fetchone()
    if (
        not plant
        or not plant["nickname"]
        or plant["species"].lower() in ("unspecified", "unknown")
    ):
        return jsonify({"error": "plant_id is not registered; register the plant first"}), 404

    previous_row = db.execute(
        "SELECT disease FROM predictions WHERE plant_id = ? ORDER BY id DESC LIMIT 1",
        (plant_id,),
    ).fetchone()
    previous_assessment = previous_row["disease"] if previous_row else "No previous assessment"

    # Save the image for the history/gallery
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{plant_id}_{timestamp}.jpg"
    save_path = os.path.join(UPLOAD_DIR, filename)
    image_file.save(save_path)

    # --- Run the existing TFLite model ---
    predicted_species, disease, confidence = classify_image(save_path)
    print(f"[predict] plant={plant_id} disease={disease} confidence={confidence:.1%}")

    registered_species = plant["species"]
    species_matches = (
        predicted_species is not None
        and predicted_species.casefold() == registered_species.casefold()
    )
    if not species_matches:
        status = "unsupported_species"
        source = "tinyml_model"
        secondary_result = None
        if predicted_species:
            species_warning = (
                f"The model identified a {predicted_species} class, but this plant "
                f"is registered as {registered_species}. This result is not a diagnosis "
                f"for the registered plant."
            )
        else:
            species_warning = "Model species could not be determined; this is not a confirmed diagnosis."
        treatment_info = get_treatment_info(disease)
    elif confidence >= CONFIDENCE_THRESHOLD:
        status = "high_confidence"
        source = "tinyml_model"
        secondary_result = None
        species_warning = None
        treatment_info = get_treatment_info(disease)
    else:
        status = "low_confidence"
        source = "tinyml_model"
        # Escalate to fallback (Module F) — stubbed for now, see fallback.py
        secondary_result = run_fallback_analysis(save_path, disease)
        species_warning = None
        treatment_info = get_treatment_info(disease)

    record_timestamp = datetime.datetime.now().isoformat(timespec="seconds")

    db.execute(
        "INSERT INTO predictions "
        "(plant_id, disease, confidence, status, source, image_path, timestamp, "
        "predicted_species, model_version, recommendation, species_warning) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            plant_id, disease, confidence, status, source, filename,
            record_timestamp, predicted_species,
            "plant_disease_int8.tflite",
            " ".join(treatment_info.get("organic_treatment", [])[:2]),
            species_warning,
        ),
    )
    db.commit()

    send_telegram_notification(
        plant_id, disease, confidence, status, treatment_info,
        previous_assessment, filename, species_warning,
    )

    return jsonify({
        "plant_id": plant_id,
        "plant_nickname": plant["nickname"],
        "registered_species": registered_species,
        "predicted_species": predicted_species,
        "species_warning": species_warning,
        "disease": disease,
        "confidence": round(confidence, 3),
        "status": status,
        "source": source,
        "timestamp": record_timestamp,
        "secondary_analysis": secondary_result,
        "treatment": treatment_info,
    })


@app.route("/history", methods=["GET"])
def history():
    """Returns prediction history, optionally filtered by plant_id."""
    plant_id = request.args.get("plant_id")
    db = get_db()
    if plant_id:
        rows = db.execute(
            "SELECT * FROM predictions WHERE plant_id = ? ORDER BY id DESC LIMIT 50",
            (plant_id,),
        ).fetchall()
    else:
        rows = db.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 50"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/latest", methods=["GET"])
def latest():
    """
    Returns the single most recent prediction (for the dashboard's
    'current status' card), including a freshly-computed treatment lookup —
    computed here (not just returned once by /predict) so it survives the
    dashboard's periodic polling/refresh, not just the initial upload response.
    """
    plant_id = request.args.get("plant_id")
    db = get_db()
    if plant_id:
        row = db.execute(
            "SELECT * FROM predictions WHERE plant_id = ? ORDER BY id DESC LIMIT 1",
            (plant_id,),
        ).fetchone()
    else:
        row = db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 1").fetchone()

    if not row:
        return jsonify({})

    result = dict(row)
    result["treatment"] = get_treatment_info(result["disease"])
    return jsonify(result)


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    """Serves saved leaf images so the dashboard can display them."""
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/treatment", methods=["GET"])
def treatment():
    """
    Standalone treatment lookup, e.g. GET /treatment?disease=Early%20Blight
    Lets the dashboard fetch treatment info for any history row on demand,
    without needing a fresh prediction.
    """
    disease = request.args.get("disease")
    if not disease:
        return jsonify({"error": "missing 'disease' query parameter"}), 400
    return jsonify(get_treatment_info(disease))


@app.route("/plant/<plant_id>", methods=["GET"])
def serve_plant_detail(plant_id):
    dashboard_dir = os.path.join(os.path.dirname(BASE_DIR), "dashboard")
    return send_from_directory(dashboard_dir, "index.html")


@app.route("/status", methods=["GET"])
def status():
    """Simple health check the dashboard can poll to show device/backend online status."""
    return jsonify({
        "backend": "online",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "using_real_model": is_using_real_model(),
        "supported_plant_species": ["Tomato"] if is_using_real_model() else [],
        "supported_diseases": ["Healthy", "Early Blight", "Late Blight", "Leaf Mold"]
        if is_using_real_model() else [],
        "model_error": None if is_using_real_model() else "Trained TFLite model unavailable",
    })


if __name__ == "__main__":
    init_db()
    print(f"Database ready at {DB_PATH}")
    print(f"Uploads folder: {UPLOAD_DIR}")
    print("Starting server on http://0.0.0.0:5000 ...")
    app.run(host="0.0.0.0", port=5000, debug=False)
