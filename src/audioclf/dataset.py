"""Turn a folder of labelled WAV files into a feature matrix."""

from pathlib import Path
  
import numpy as np

from .audio import read_wav
from .config import LABELS, Config
from .features import extract_features


def build_dataset(root, cfg: Config = Config()):
    """Expects root/<label>/*.wav with labels from LABELS. Returns X, y and file paths."""
    root = Path(root)
    X, y, files = [], [], []
    for label in LABELS:
        folder = root / label
        if not folder.is_dir():
            raise ValueError(f"Missing class folder: {folder}")
        for path in sorted(folder.glob("*.wav")):
            X.append(extract_features(read_wav(path, cfg.sample_rate), cfg))
            y.append(label)
            files.append(str(path))
    if not X:
        raise ValueError(f"No WAV files found under {root}")
    return np.vstack(X), np.array(y), files
