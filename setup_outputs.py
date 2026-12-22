import os
import csv
from src.config import OUTPUTS_DIR, PLOTS_DIR, LOG_FILE

def setup_outputs():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    open(os.path.join(OUTPUTS_DIR, ".gitkeep"), "a").close()
    open(os.path.join(PLOTS_DIR, ".gitkeep"), "a").close()

    # Create empty log CSV with header (if not present)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["Timestamp", "Emotion", "Confidence"])
        print(f"Log file created: {LOG_FILE}")

    print("outputs/ folder ready.")

if __name__ == "__main__":
    setup_outputs()