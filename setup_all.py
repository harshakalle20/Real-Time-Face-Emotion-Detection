from src.setup_data import setup_data
from src.setup_models import setup_models
from src.setup_outputs import setup_outputs

if __name__ == "__main__":
    setup_data()
    setup_models()
    setup_outputs()
    print("\nProject folders and supporting files are ready.")