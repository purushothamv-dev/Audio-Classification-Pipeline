"""Audio features built from scratch with NumPy: log-mel energies, MFCCs and spectral descriptors."""
   
import numpy as np

from .config import Config


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    edges = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(sample_rate / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * edges / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            fb[m - 1, k] = (k - left) / max(centre - left, 1)
        for k in range(centre, right):
            fb[m - 1, k] = (right - k) / max(right - centre, 1)
    return fb


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    m = np.cos(np.pi / n_in * (n + 0.5) * k) * np.sqrt(2.0 / n_in)
    m[0] /= np.sqrt(2.0)
    return m


def _frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return x[idx]


def extract_features(x: np.ndarray, cfg: Config = Config()) -> np.ndarray:
    """One fixed-length feature vector per clip: mean and std of each frame-level descriptor."""
    raw = _frames(np.asarray(x, dtype=np.float64), cfg.n_fft, cfg.hop)
    window = np.hanning(cfg.n_fft)
    spec = np.fft.rfft(raw * window, axis=1)
    power = (np.abs(spec) ** 2) / cfg.n_fft
    freqs = np.fft.rfftfreq(cfg.n_fft, 1.0 / cfg.sample_rate)

    fb = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels)
    log_mel = np.log(power @ fb.T + 1e-10)
    mfcc = log_mel @ dct_matrix(cfg.n_mfcc, cfg.n_mels).T

    total = power.sum(axis=1) + 1e-10
    centroid = (power * freqs).sum(axis=1) / total
    cumulative = np.cumsum(power, axis=1)
    rolloff = freqs[(cumulative >= 0.85 * cumulative[:, -1:]).argmax(axis=1)]
    flatness = np.exp(np.log(power + 1e-10).mean(axis=1)) / (power.mean(axis=1) + 1e-10)
    zcr = (np.diff(np.sign(raw), axis=1) != 0).mean(axis=1)
    rms = np.sqrt((raw ** 2).mean(axis=1))

    descriptors = [centroid, rolloff, flatness, zcr, rms]
    parts = [log_mel.mean(axis=0), log_mel.std(axis=0), mfcc.mean(axis=0), mfcc.std(axis=0)]
    parts += [np.array([d.mean(), d.std()]) for d in descriptors]
    return np.concatenate(parts)
