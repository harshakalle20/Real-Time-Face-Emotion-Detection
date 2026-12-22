import csv
import os
import re
import secrets
import sqlite3
import sys
from threading import Lock
from uuid import uuid4
from urllib.parse import urlsplit

import cv2
import numpy as np
from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash

from src.config import (
    CASCADE_PATH,
    EMOTIONS,
    EMOTION_EMOJIS,
    FEEDBACK_DIR,
    LOG_FILE,
    MODEL_H5_PATH,
    MODEL_ONNX_PATH,
    MODEL_TFLITE_PATH,
    UPLOAD_FOLDER,
)
from src.preprocess import extract_faces_from_frame
from src.utils import log_emotion


def _default_database_path():
    if sys.platform == "win32":
        data_dir = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
    elif sys.platform == "darwin":
        data_dir = os.path.expanduser("~/Library/Application Support")
    else:
        data_dir = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(data_dir, "EmotionAI", "users.sqlite3")


app = Flask(__name__)
app.secret_key = (
    os.environ.get("EMOTION_AI_SECRET_KEY")
    or os.environ.get("FLASK_SECRET_KEY")
    or os.urandom(32)
)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    DATABASE=os.environ.get("EMOTION_AI_DATABASE") or _default_database_path(),
)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FEEDBACK_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

_PROTECTED_PATHS = {
    "/live",
    "/upload",
    "/dashboard",
    "/about",
    "/predict_frame",
    "/save_feedback",
}
_USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_]{3,32}\Z")


def _connect_database():
    database_path = app.config["DATABASE"]
    if database_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(database_path)), exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL
        )
        """
    )
    return connection


def _csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def _safe_next(value):
    if not value:
        return None
    parsed = urlsplit(value)
    if (
        parsed.scheme
        or parsed.netloc
        or not parsed.path.startswith("/")
        or parsed.path.startswith("//")
        or "\\" in parsed.path
        or any(ord(char) < 32 for char in value)
    ):
        return None
    return value


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": _csrf_token}


@app.before_request
def protect_requests():
    if request.path in _PROTECTED_PATHS and not session.get("username"):
        destination = request.full_path if request.query_string else request.path
        return redirect(url_for("login", next=destination))

    if request.method == "POST":
        submitted_token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
        stored_token = session.get("_csrf_token", "")
        if not stored_token or not submitted_token or not secrets.compare_digest(
            stored_token, submitted_token
        ):
            if request.path in {"/predict_frame", "/save_feedback"}:
                return jsonify({"error": "Your session token expired. Refresh and try again."}), 400
            if request.path == "/upload":
                return render_template(
                    "upload.html", error="Your session token expired. Refresh and try again."
                ), 400
            if request.path == "/login":
                return render_template(
                    "login.html",
                    error="Your session token expired. Refresh and try again.",
                    next_url=_safe_next(request.form.get("next")),
                ), 400
            if request.path == "/signup":
                return render_template(
                    "signup.html",
                    error="Your session token expired. Refresh and try again.",
                    next_url=_safe_next(request.form.get("next")),
                ), 400
            abort(400, description="Your session token expired. Refresh and try again.")


def _artifact_exists(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


predictor = None
_predictor_lock = Lock()
keras_model = None
_gradcam_functions = None
_gradcam_lock = Lock()


def _emotion_model_exists():
    return any(
        _artifact_exists(path)
        for path in (MODEL_ONNX_PATH, MODEL_TFLITE_PATH, MODEL_H5_PATH)
    )


def _get_predictor():
    global predictor
    if predictor is None:
        with _predictor_lock:
            if predictor is None:
                from src.predict_engine import EmotionPredictor

                predictor = EmotionPredictor(use_tflite=True)
    return predictor


def _get_gradcam_components():
    global keras_model, _gradcam_functions
    if not _artifact_exists(MODEL_H5_PATH):
        return None

    with _gradcam_lock:
        if keras_model is None:
            from src.gradcam import make_gradcam_heatmap, overlay_gradcam
            from tensorflow.keras.models import load_model

            keras_model = load_model(MODEL_H5_PATH)
            _gradcam_functions = (make_gradcam_heatmap, overlay_gradcam)
    return keras_model, _gradcam_functions


def _decode_image(file_storage):
    data = file_storage.read()
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def _inference_unavailable():
    missing = []
    if not _emotion_model_exists():
        missing.append(
            "the pretrained emotion model. Download it with "
            "`.venv311\\Scripts\\python.exe -m src.setup_pretrained_model`"
        )
    if not _artifact_exists(CASCADE_PATH):
        missing.append(
            "the face-detection cascade (run "
            "`.venv311\\Scripts\\python.exe -m src.setup_models`)"
        )
    if missing:
        return "Live analysis is unavailable because it needs " + "; ".join(missing) + "."
    return None


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    if request.path == "/predict_frame":
        return jsonify({"error": "Image exceeds the 10 MB limit."}), 413
    if request.path == "/save_feedback":
        return jsonify({"error": "Image exceeds the 10 MB limit."}), 413
    return render_template("upload.html", error="Image exceeds the 10 MB limit."), 413


@app.route("/")
def index():
    return render_template("home.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    next_url = _safe_next(request.values.get("next")) or url_for("index")
    if request.method == "GET":
        if session.get("username"):
            return redirect(next_url)
        return render_template("login.html", next_url=next_url)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    connection = _connect_database()
    try:
        user = connection.execute(
            "SELECT username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    finally:
        connection.close()

    if user is None or not check_password_hash(user["password_hash"], password):
        return render_template(
            "login.html",
            error="Invalid username or password.",
            username=username,
            next_url=next_url,
        ), 401

    session.clear()
    session["username"] = user["username"]
    _csrf_token()
    return redirect(next_url)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    next_url = _safe_next(request.values.get("next")) or url_for("index")
    if request.method == "GET":
        if session.get("username"):
            return redirect(next_url)
        return render_template("signup.html", next_url=next_url)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    if not _USERNAME_PATTERN.fullmatch(username):
        return render_template(
            "signup.html",
            error="Username must be 3–32 characters using letters, numbers, or underscores.",
            username=username,
            next_url=next_url,
        ), 400
    if len(password) < 8 or len(password) > 128:
        return render_template(
            "signup.html",
            error="Password must be between 8 and 128 characters.",
            username=username,
            next_url=next_url,
        ), 400

    connection = _connect_database()
    try:
        connection.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, generate_password_hash(password)),
        )
        connection.commit()
    except sqlite3.IntegrityError:
        return render_template(
            "signup.html",
            error="That username is already in use.",
            username=username,
            next_url=next_url,
        ), 409
    finally:
        connection.close()

    session.clear()
    session["username"] = username
    _csrf_token()
    return redirect(next_url)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    _csrf_token()
    return redirect(url_for("index"))


@app.route("/live")
def live():
    return render_template("index.html", inference_error=_inference_unavailable())


@app.route("/dashboard")
def dashboard():
    stats = {emotion: 0 for emotion in EMOTIONS}
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", newline="", encoding="utf-8") as log_file:
            for row in csv.DictReader(log_file):
                emotion = row.get("Emotion")
                if emotion in stats:
                    stats[emotion] += 1
    return render_template("dashboard.html", stats=stats)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("image")
    if file is None or not file.filename:
        return render_template("upload.html", error="Choose an image to upload."), 400

    image = _decode_image(file)
    if image is None:
        return render_template("upload.html", error="The uploaded file is not a valid image."), 400

    unavailable = _inference_unavailable()
    if unavailable:
        return render_template("upload.html", error=unavailable), 503

    try:
        faces_data = extract_faces_from_frame(image)
    except RuntimeError as error:
        return render_template("upload.html", error=str(error)), 503

    if not faces_data:
        return render_template("upload.html", error="No face detected.")

    processed_face, face_box = max(
        faces_data, key=lambda face: face[1][2] * face[1][3]
    )
    emotion, confidence, _probabilities = _get_predictor().predict(
        processed_face, threshold=0.3
    )

    image_name = f"upload_{uuid4().hex}.jpg"
    image_path = os.path.join(UPLOAD_FOLDER, image_name)
    if not cv2.imwrite(image_path, image):
        raise OSError(f"Could not save uploaded image: {image_path}")

    heatmap_url = None
    gradcam_components = _get_gradcam_components()
    if gradcam_components is not None:
        gradcam_model, (make_gradcam_heatmap, overlay_gradcam) = gradcam_components
        heatmap = make_gradcam_heatmap(processed_face, gradcam_model)
        heatmap_name = f"gradcam_{uuid4().hex}.jpg"
        heatmap_path = os.path.join(UPLOAD_FOLDER, heatmap_name)
        overlay_gradcam(image_path, heatmap, heatmap_path, face_box)
        heatmap_url = url_for("static", filename=f"uploads/{heatmap_name}")

    log_emotion(emotion, confidence * 100)
    return render_template(
        "upload.html",
        image_url=url_for("static", filename=f"uploads/{image_name}"),
        heatmap_url=heatmap_url,
        emotion=emotion,
        emotion_emoji=EMOTION_EMOJIS.get(emotion, EMOTION_EMOJIS["Uncertain"]),
        confidence=round(confidence * 100, 2),
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    file = request.files.get("frame")
    if file is None:
        return jsonify({"error": "No frame was provided."}), 400

    frame = _decode_image(file)
    if frame is None:
        return jsonify({"error": "The uploaded frame is not a valid image."}), 400

    unavailable = _inference_unavailable()
    if unavailable:
        return jsonify({"error": unavailable}), 503

    try:
        faces_data = extract_faces_from_frame(frame)
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 503

    if not faces_data:
        return jsonify({"emotion": None, "confidence": None, "probabilities": []})

    processed_face, _face_box = max(
        faces_data, key=lambda face: face[1][2] * face[1][3]
    )
    emotion, confidence, probabilities = _get_predictor().predict(
        processed_face, threshold=0.45
    )
    log_emotion(emotion, confidence * 100)
    return jsonify(
        {
            "emotion": emotion,
            "confidence": confidence * 100,
            "probabilities": probabilities,
        }
    )


@app.route("/save_feedback", methods=["POST"])
def save_feedback():
    image_file = request.files.get("image")
    correct_label = request.form.get("label")
    if correct_label not in EMOTIONS:
        return jsonify({"error": "A valid emotion label is required."}), 400
    if image_file is None:
        return jsonify({"error": "No image was provided."}), 400

    image = _decode_image(image_file)
    if image is None:
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    feedback_dir = os.path.join(FEEDBACK_DIR, correct_label)
    os.makedirs(feedback_dir, exist_ok=True)
    feedback_path = os.path.join(feedback_dir, f"feedback_{uuid4().hex}.jpg")
    if not cv2.imwrite(feedback_path, image):
        raise OSError(f"Could not save feedback image: {feedback_path}")
    return jsonify({"status": "success"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
