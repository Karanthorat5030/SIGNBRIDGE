import sqlite3
import uuid
import time
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from flask import (
    Flask, render_template, request, jsonify,
    g, make_response
)

from inference.predictor import Predictor
from inference.word_predictor import WordPredictor


# ---------------- CONFIG ----------------

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "signbridge.db"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

VALID_MODES = ("alphabet", "number", "word")
VALID_SOURCES = ("webcam", "upload")

_alphabet_model = None
_word_model = None

alphabet_lock = threading.RLock()
word_lock = threading.RLock()


# ---------------- MODEL LOADERS ----------------

def alphabet_model():
    global _alphabet_model

    with alphabet_lock:
        if _alphabet_model is None:
            _alphabet_model = Predictor(
                folder=str(BASE_DIR / "models")
            )

        return _alphabet_model


def word_model():
    global _word_model

    with word_lock:
        if _word_model is None:
            _word_model = WordPredictor(
                model_path=str(
                    BASE_DIR / "models" / "word_model.pth"
                )
            )

        return _word_model


# ---------------- DATABASE ----------------

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                confidence REAL DEFAULT 0,
                ts DATETIME DEFAULT CURRENT_TIMESTAMP,
                ms REAL DEFAULT 0,
                source TEXT DEFAULT 'webcam',
                session TEXT,
                mode TEXT DEFAULT 'alphabet'
            )
        """)

        columns = [
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        ]

        if "mode" not in columns:
            conn.execute("""
                ALTER TABLE predictions
                ADD COLUMN mode TEXT DEFAULT 'alphabet'
            """)

        conn.commit()


init_db()


# ---------------- SESSION ----------------

@app.before_request
def before_request():
    g.sid = request.cookies.get("sid") or uuid.uuid4().hex


@app.after_request
def after_request(response):
    response.set_cookie(
        "sid",
        g.sid,
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        samesite="Lax"
    )
    return response


# ---------------- HELPERS ----------------

def image_from_request():
    if "image" not in request.files:
        raise ValueError("Image file missing")

    file = request.files["image"]

    if not file or not file.filename:
        raise ValueError("Invalid image")

    try:
        image = Image.open(file.stream).convert("RGB")
        image = np.array(image)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    except Exception:
        raise ValueError("Unable to read image")


def get_classes(mode):
    if mode == "word":
        return word_model().classes

    model = alphabet_model()

    if mode == "number":
        return model.number_classes

    return model.alphabet_classes


# ---------------- DASHBOARD ----------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------- HEALTH ----------------

@app.route("/api/health")
def health():

    result = {
        "status": "online",
        "alphabet": False,
        "number": False,
        "word": False,
        "device": "Unknown",
        "classes": {}
    }

    try:
        model = alphabet_model()

        result["alphabet"] = True
        result["number"] = True
        result["device"] = str(model.device)

        result["classes"]["alphabet"] = len(
            model.alphabet_classes
        )

        result["classes"]["number"] = len(
            model.number_classes
        )

    except Exception as e:
        result["alphabet_error"] = str(e)

    try:
        model = word_model()

        result["word"] = True
        result["classes"]["word"] = len(model.classes)

    except Exception as e:
        result["word_error"] = str(e)

    result["status"] = (
        "online"
        if result["alphabet"] and result["number"]
        else "degraded"
    )

    return jsonify(result)


# ---------------- PREDICTION ----------------

@app.route("/api/predict", methods=["POST"])
def predict():

    start = time.perf_counter()

    mode = request.form.get("mode", "alphabet")
    source = request.form.get("source", "webcam")

    if mode not in VALID_MODES:
        return jsonify({
            "error": "Invalid prediction mode"
        }), 400

    if source not in VALID_SOURCES:
        return jsonify({
            "error": "Invalid source"
        }), 400

    if mode == "word" and source == "upload":
        return jsonify({
            "error": "Word mode currently supports webcam only"
        }), 400

    try:
        frame = image_from_request()

        if mode in ("alphabet", "number"):

            model = alphabet_model()

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = model.predict(
                Image.fromarray(rgb),
                crop=(source == "webcam"),
                mode=mode
            )

        else:

            with word_lock:
                result = word_model().predict(
                    frame,
                    session_id=g.sid
                )

        elapsed = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        result["mode"] = mode
        result["source"] = source
        result["ms"] = elapsed

        return jsonify(result)

    except Exception as e:
        app.logger.exception("Prediction error")

        return jsonify({
            "error": str(e),
            "ready": False
        }), 500


# ---------------- LIVE 3D LANDMARKS ----------------

@app.route("/api/landmarks", methods=["POST"])
def landmarks():

    try:
        frame = image_from_request()

        with word_lock:
            result = word_model().get_landmarks(frame)

        return jsonify(result)

    except Exception as e:
        app.logger.exception("Landmark detection error")

        return jsonify({
            "success": False,
            "hands_detected": 0,
            "hands": [],
            "error": str(e)
        }), 500


# ---------------- RESET WORD ----------------

@app.route("/api/reset-word", methods=["POST"])
def reset_word():

    try:
        with word_lock:
            word_model().reset(g.sid)

        return jsonify({
            "success": True,
            "message": "Word sequence reset"
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ---------------- CONFIRM PREDICTION ----------------

@app.route("/api/confirm", methods=["POST"])
def confirm():

    data = request.get_json(silent=True) or {}

    label = str(data.get("label", "")).strip()
    mode = data.get("mode", "alphabet")
    source = data.get("source", "webcam")

    try:
        confidence = float(data.get("confidence", 0))
        ms = float(data.get("ms", 0))
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid numeric values"}), 400

    if not label:
        return jsonify({"error": "Label required"}), 400

    if mode not in VALID_MODES or source not in VALID_SOURCES:
        return jsonify({"error": "Invalid mode or source"}), 400

    if not 0 <= confidence <= 1 or ms < 0:
        return jsonify({"error": "Invalid confidence or time"}), 400

    try:
        classes = get_classes(mode)

        if label not in classes:
            return jsonify({
                "error": "Label does not belong to selected model"
            }), 400

        with get_db() as conn:
            conn.execute("""
                INSERT INTO predictions
                (label, confidence, ms, source, session, mode)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                label,
                confidence,
                ms,
                source,
                g.sid,
                mode
            ))
            conn.commit()

        return jsonify({"success": True})

    except Exception as e:
        app.logger.exception("Confirmation error")

        return jsonify({
            "error": str(e)
        }), 500


# ---------------- STATISTICS ----------------

@app.route("/api/stats")
def stats():

    with get_db() as conn:

        total = conn.execute("""
            SELECT COUNT(*) AS total
            FROM predictions
            WHERE session=?
        """, (g.sid,)).fetchone()["total"]

        avg = conn.execute("""
            SELECT AVG(ms) AS avg
            FROM predictions
            WHERE session=?
        """, (g.sid,)).fetchone()["avg"]

        top = conn.execute("""
            SELECT label, COUNT(*) AS count
            FROM predictions
            WHERE session=?
            GROUP BY label
            ORDER BY count DESC
            LIMIT 10
        """, (g.sid,)).fetchall()

        modes = conn.execute("""
            SELECT mode, COUNT(*) AS count
            FROM predictions
            WHERE session=?
            GROUP BY mode
        """, (g.sid,)).fetchall()

        sources = conn.execute("""
            SELECT source, COUNT(*) AS count
            FROM predictions
            WHERE session=?
            GROUP BY source
        """, (g.sid,)).fetchall()

    return jsonify({
        "total": total,
        "average_ms": round(avg or 0, 2),
        "top_labels": [
            dict(row) for row in top
        ],
        "modes": [
            dict(row) for row in modes
        ],
        "sources": [
            dict(row) for row in sources
        ]
    })


# ---------------- HISTORY ----------------

@app.route("/api/history")
def history():

    try:
        limit = int(request.args.get("limit", 50))
        limit = max(1, min(limit, 100))
    except ValueError:
        limit = 50

    with get_db() as conn:

        rows = conn.execute("""
            SELECT id, label, confidence, ts, ms, source, mode
            FROM predictions
            WHERE session=?
            ORDER BY id DESC
            LIMIT ?
        """, (g.sid, limit)).fetchall()

    return jsonify([
        dict(row) for row in rows
    ])


# ---------------- RUN ----------------

if __name__ == "__main__":

    print("\n" + "=" * 45)
    print("       SIGNBRIDGE AI DASHBOARD")
    print("=" * 45)
    print("URL: http://127.0.0.1:5000")
    print("=" * 45 + "\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )