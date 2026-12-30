"""Labels and audio feature settings."""
  
from dataclasses import dataclass
from pathlib import Path

LABELS = ("tone", "chirp", "noise", "clicks", "modulated")


@dataclass(frozen=True)
class Config:
    sample_rate: int = 16000
    n_fft: int = 512
    hop: int = 160
    n_mels: int = 40
    n_mfcc: int = 13
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    artifacts_dir: Path = Path("artifacts")
