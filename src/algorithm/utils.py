import pickle
from pathlib import Path

def save_model(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as file:
        pickle.dump(model, file)


def load_model(filepath):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {filepath}")

    with open(filepath, "rb") as file:
        return pickle.load(file)