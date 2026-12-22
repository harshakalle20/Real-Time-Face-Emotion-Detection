import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE_DIR, "data", "raw", "fer2013.csv")
FEEDBACK_DIR = os.path.join(BASE_DIR, "data", "feedback")

MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_H5_PATH = os.path.join(MODELS_DIR, "best_model.h5")
MODEL_TFLITE_PATH = os.path.join(MODELS_DIR, "emotion_model.tflite")
MODEL_ONNX_PATH = os.path.join(MODELS_DIR, "vit_face_expression.onnx")
CASCADE_PATH = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR = os.path.join(OUTPUTS_DIR, "plots")
LOG_FILE = os.path.join(OUTPUTS_DIR, "emotion_log.csv")

IMG_SIZE = 48
NUM_CLASSES = 7
BATCH_SIZE = 64
EPOCHS = 50

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
EMOTION_EMOJIS = {
    "Angry": "😠",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Sad": "😢",
    "Surprise": "😮",
    "Neutral": "😐",
    "Uncertain": "🤔",
}