import csv
import os
from datetime import datetime
from src.config import LOG_FILE

def log_emotion(emotion, confidence):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Emotion", "Confidence"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), emotion, round(confidence, 2)])