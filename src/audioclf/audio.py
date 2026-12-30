"""WAV reading and writing (16-bit PCM, standard library only)."""
   
import wave
from pathlib import Path

import numpy as np


def write_wav(path, x: np.ndarray, sample_rate: int) -> Path:
    pcm = (np.clip(np.asarray(x, dtype=np.float64), -1, 1) * 32767).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return path


def read_wav(path, target_rate: int) -> np.ndarray:
    """Read a 16-bit PCM WAV as mono float32 in [-1, 1], resampled to target_rate if needed."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported: {path}")
        channels, rate = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != target_rate:
        t_old = np.arange(len(data)) / rate
        t_new = np.arange(int(len(data) * target_rate / rate)) / target_rate
        data = np.interp(t_new, t_old, data).astype(np.float32)
    return data
