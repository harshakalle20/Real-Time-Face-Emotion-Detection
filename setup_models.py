import os
import urllib.request
import cv2
from src.config import MODELS_DIR, CASCADE_PATH

CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)

def setup_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    open(os.path.join(MODELS_DIR, ".gitkeep"), "a").close()

    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "The installed OpenCV package does not include CascadeClassifier. "
            "Install the project's pinned dependencies."
        )

    cascade_exists = (
        os.path.isfile(CASCADE_PATH) and os.path.getsize(CASCADE_PATH) > 0
    )
    cascade = cv2.CascadeClassifier(CASCADE_PATH) if cascade_exists else None
    if cascade is None or cascade.empty():
        print("Downloading Haar cascade...")
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_PATH)
        cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if cascade.empty():
            raise RuntimeError("Downloaded Haar cascade is invalid.")
        print(f"Saved: {CASCADE_PATH}")
    else:
        print("Haar cascade already exists.")

    print("Face-detection model ready. Train the emotion model before running inference.")

if __name__ == "__main__":
    setup_models()