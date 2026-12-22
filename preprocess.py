import numpy as np
import cv2
from src.config import IMG_SIZE, CASCADE_PATH

face_cascade = None


def _get_face_cascade():
    global face_cascade
    if face_cascade is None:
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "The installed OpenCV package does not include CascadeClassifier. "
                "Install the project's pinned dependencies."
            )
        face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if face_cascade.empty():
            face_cascade = None
            raise RuntimeError(
                "The face-detection cascade is missing or invalid. "
                "Run src/setup_models.py to download it."
            )
    return face_cascade

def get_train_generator():
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode='nearest'
    )

def preprocess_face(roi_gray):
    roi = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE))
    roi = roi.astype('float32') / 255.0
    return np.expand_dims(roi, axis=(0, -1))

def extract_faces_from_frame(frame):
    if frame is None or frame.size == 0:
        return []

    cascade = _get_face_cascade()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    processed_faces = []
    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        processed = preprocess_face(roi)
        processed_faces.append((processed, (x, y, w, h)))
    return processed_faces