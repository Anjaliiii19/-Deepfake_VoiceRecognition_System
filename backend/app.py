"""
app.py
------
Flask backend for the Deepfake Voice Detection System.

Endpoints:
  GET  /          → serves frontend/index.html
  POST /predict   → accepts audio file, returns JSON prediction
  GET  /health    → health check

Run:
    pip install flask flask-cors joblib librosa soundfile scikit-learn numpy
    python app.py
"""

import os
import logging
import joblib
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from utils import process_audio_file, AudioTooShortError, UnsupportedFormatError

# ── Setup ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger(__name__)

BASE_DIR     = os.path.dirname(__file__)
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
MODEL_PATH   = os.path.join(BASE_DIR, "model.pkl")

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}
MAX_FILE_MB        = 20
LABELS             = {0: "Human", 1: "AI"}

# ── Flask app ──────────────────────────────────────────────
app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024

# ── Load model ─────────────────────────────────────────────
model = None

def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        log.warning(
            "model.pkl not found. Run 'python train_model.py' first. "
            "Predictions will fail until the model is available."
        )
        return
    try:
        model = joblib.load(MODEL_PATH)
        log.info(f"Model loaded from {MODEL_PATH}")
    except Exception as e:
        log.error(f"Failed to load model: {e}")


# ── Helper ─────────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Routes ─────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    # ── Validate request ──────────────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    f = request.files["file"]

    if f.filename == "" or not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    if not allowed_file(f.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 415

    if model is None:
        return jsonify({
            "error": "Model not loaded. Run 'python train_model.py' first."
        }), 503

    # ── Read bytes ────────────────────────────────────────
    file_bytes = f.read()
    log.info(f"Received: {f.filename!r}  ({len(file_bytes)/1024:.1f} KB)")

    # ── Extract features ──────────────────────────────────
    try:
        features = process_audio_file(file_bytes, f.filename)
    except AudioTooShortError as e:
        return jsonify({"error": str(e)}), 422
    except UnsupportedFormatError as e:
        return jsonify({"error": str(e)}), 415
    except Exception as e:
        log.exception("Feature extraction failed")
        return jsonify({"error": f"Audio processing error: {e}"}), 500

    # ── Predict ───────────────────────────────────────────
    try:
        X        = features.reshape(1, -1)
        pred_idx = int(model.predict(X)[0])
        proba    = model.predict_proba(X)[0]
        confidence = float(proba[pred_idx])
        prediction = LABELS[pred_idx]

        log.info(f"Result: {prediction}  ({confidence*100:.1f}%)")
        return jsonify({
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "probabilities": {
                "Human": round(float(proba[0]), 4),
                "AI":    round(float(proba[1]), 4),
            },
        })
    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": f"Prediction error: {e}"}), 500


@app.errorhandler(413)
def file_too_large(_):
    return jsonify({"error": f"File too large. Max size: {MAX_FILE_MB} MB"}), 413


# ── Entry point ────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    log.info(f"Starting server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
