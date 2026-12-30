"""Labelled synthetic sounds for demos and tests. Each label has a distinct structure."""
   
import numpy as np

from .audio import write_wav
from .config import LABELS, Config


def _coloured_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    spectrum = np.fft.rfft(rng.normal(0, 1, n))
    freqs = np.fft.rfftfreq(n)
    scale = 1.0 / np.maximum(freqs, 1.0 / n) ** beta
    return np.fft.irfft(spectrum * scale, n)


def generate_sound(label: str, rng: np.random.Generator, sample_rate: int = 16000,
                   duration: float = 1.0) -> np.ndarray:
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    if label == "tone":
        f0 = rng.uniform(200, 1500)
        x = np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(4 * np.pi * f0 * t) + 0.25 * np.sin(6 * np.pi * f0 * t)
    elif label == "chirp":
        f0, f1 = rng.uniform(200, 800), rng.uniform(1500, 4000)
        if rng.random() < 0.5:
            f0, f1 = f1, f0
        x = np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * duration)))
    elif label == "noise":
        x = _coloured_noise(n, rng.uniform(0.0, 1.5), rng)
    elif label == "clicks":
        x = np.zeros(n)
        burst = np.exp(-np.arange(200) / 30.0)
        for pos in rng.integers(0, n - 200, int(rng.integers(3, 12))):
            x[pos:pos + 200] += rng.normal(0, 1, 200) * burst
    elif label == "modulated":
        carrier = rng.uniform(300, 900)
        rate = rng.uniform(3, 6)
        x = np.sin(2 * np.pi * carrier * t) * (0.5 + 0.5 * np.sin(2 * np.pi * rate * t))
    else:
        raise ValueError(f"Unknown label: {label}")

    snr_db = rng.uniform(-5, 15)  # harder than clean audio; clips range from noisy to moderately clean
    signal_power = np.mean(x ** 2) + 1e-12
    noise = rng.normal(0, 1, n)
    noise *= np.sqrt(signal_power / (10 ** (snr_db / 10))) / (np.std(noise) + 1e-12)
    x = x + noise
    return 0.8 * x / (np.max(np.abs(x)) + 1e-12)


def generate_dataset(root, per_class: int = 100, cfg: Config = Config(), seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    for label in LABELS:
        for i in range(per_class):
            x = generate_sound(label, rng, cfg.sample_rate)
            write_wav(f"{root}/{label}/{label}_{i:04d}.wav", x, cfg.sample_rate)
