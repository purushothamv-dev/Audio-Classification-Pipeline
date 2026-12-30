import json
from dataclasses import replace
  
import numpy as np
import pytest

from audioclf.audio import read_wav, write_wav
from audioclf.cli import main
from audioclf.config import LABELS, Config
from audioclf.dataset import build_dataset
from audioclf.features import dct_matrix, extract_features, mel_filterbank
from audioclf.predict import predict_file
from audioclf.synthetic import generate_dataset, generate_sound
from audioclf.train import train_and_save


@pytest.fixture
def cfg(tmp_path):
    return replace(Config(), cv_folds=3, artifacts_dir=tmp_path / "artifacts")


def test_wav_round_trip(tmp_path):
    x = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.5
    path = write_wav(tmp_path / "a.wav", x, 16000)
    y = read_wav(path, 16000)
    assert len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-3


def test_read_wav_resamples(tmp_path):
    x = np.zeros(8000)
    path = write_wav(tmp_path / "b.wav", x, 8000)
    assert len(read_wav(path, 16000)) == 16000


def test_mel_filterbank_and_dct_shapes():
    fb = mel_filterbank(16000, 512, 40)
    assert fb.shape == (40, 257)
    assert (fb >= 0).all() and (fb <= 1).all()
    assert dct_matrix(13, 40).shape == (13, 40)


def test_features_fixed_length_and_finite(cfg):
    rng = np.random.default_rng(0)
    a = extract_features(generate_sound("tone", rng), cfg)
    b = extract_features(generate_sound("noise", rng), cfg)
    assert a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_noise_is_flatter_than_tone(cfg):
    rng = np.random.default_rng(1)
    flatness_idx = 2 * cfg.n_mels + 2 * cfg.n_mfcc  # first descriptor block after mel and MFCC stats
    tone = extract_features(generate_sound("tone", rng), cfg)
    noise = extract_features(generate_sound("noise", rng), cfg)
    assert noise[flatness_idx + 4] > tone[flatness_idx + 4]


def test_generate_sound_rejects_unknown_label():
    with pytest.raises(ValueError):
        generate_sound("bells", np.random.default_rng(0))


def test_dataset_requires_class_folders(tmp_path, cfg):
    (tmp_path / "tone").mkdir()
    with pytest.raises(ValueError, match="Missing class folder"):
        build_dataset(tmp_path, cfg)


def test_train_and_predict_end_to_end(tmp_path, cfg):
    data = tmp_path / "dataset"
    generate_dataset(data, per_class=30, cfg=cfg, seed=3)
    summary = train_and_save(data, cfg)

    assert summary["best_model"] in {"logistic_regression", "svm_rbf", "random_forest"}
    assert summary["test"]["accuracy"] > 0.7
    art = cfg.artifacts_dir
    for name in ("model.joblib", "metrics.json", "confusion_matrix.png", "errors.csv"):
        assert (art / name).exists(), name
    assert json.loads((art / "metrics.json").read_text())["best_model"] == summary["best_model"]

    clip = data / "chirp" / sorted(p.name for p in (data / "chirp").iterdir())[0]
    result = predict_file(art / "model.joblib", clip, cfg)
    assert result["label"] in LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=0.01)


def test_cli_generate_train_predict(tmp_path):
    data = tmp_path / "dataset"
    assert main(["generate-data", "--per-class", "10", "--out", str(data)]) == 0
    art = tmp_path / "art"
    assert main(["train", "--data", str(data), "--artifacts", str(art)]) == 0
    clip = data / "tone" / "tone_0000.wav"
    assert main(["predict", "--model", str(art / "model.joblib"), "--audio", str(clip)]) == 0
