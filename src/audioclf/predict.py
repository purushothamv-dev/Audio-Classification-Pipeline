"""Classify a single WAV file with a saved model."""
    
import joblib

from .audio import read_wav
from .config import Config
from .features import extract_features


def predict_file(model_path, wav_path, cfg: Config = Config()) -> dict:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    x = read_wav(wav_path, cfg.sample_rate)
    proba = model.predict_proba([extract_features(x, cfg)])[0]
    classes = list(model.classes_)
    best = int(proba.argmax())
    return {
        "file": str(wav_path),
        "label": str(classes[best]),
        "confidence": round(float(proba[best]), 4),
        "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, proba)},
    }
