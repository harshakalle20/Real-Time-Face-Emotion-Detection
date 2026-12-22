import os
from src.config import DATA_CSV, FEEDBACK_DIR, EMOTIONS


def setup_data():
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)

    for emotion in EMOTIONS:
        os.makedirs(os.path.join(FEEDBACK_DIR, emotion), exist_ok=True)

    gitkeep = os.path.join(os.path.dirname(DATA_CSV), ".gitkeep")
    open(gitkeep, "a").close()
    for emotion in EMOTIONS:
        open(os.path.join(FEEDBACK_DIR, emotion, ".gitkeep"), "a").close()

    if not os.path.isfile(DATA_CSV) or os.path.getsize(DATA_CSV) == 0:
        print(f"Real FER2013 data is not installed. Add the CSV at: {DATA_CSV}")
    else:
        print(f"FER2013 data found: {DATA_CSV}")

    print("data/ folder structure ready.")

if __name__ == "__main__":
    setup_data()