# Audio-Classification-Pipeline

Classifies short WAV clips into sound types. Features are built from scratch with NumPy: log-mel energies, MFCCs and spectral descriptors. Three scikit-learn classifiers are compared with cross-validation, and the best is saved. A synthetic generator makes labelled clips, so the project runs without a download.
   
## Sound classes

| Label | What it is |
| --- | --- |
| `tone` | Pitched tone with harmonics |
| `chirp` | Frequency sweep, rising or falling |
| `noise` | Coloured noise (white to pink-like) |
| `clicks` | Short bursts at random times |
| `modulated` | Carrier with a slow 3–6 Hz rhythm, like a pulsed sound |

Every clip gets background noise at a random 10–30 dB signal-to-noise ratio.

## Pipeline

1. **Read** 16-bit mono WAV files, resampling to 16 kHz if needed.
2. **Frame** the signal into 32 ms windows with 10 ms hops.
3. **Features** per clip (mean and standard deviation over time):
   - 40 log-mel band energies
   - 13 MFCCs
   - spectral centroid, rolloff, flatness, zero-crossing rate and RMS
4. **Classify** with logistic regression, RBF support-vector machine and random forest. The best model by cross-validated macro F1 is refit on the training split.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

audioclf generate-data --per-class 100 --out dataset
audioclf train --data dataset --artifacts artifacts
audioclf predict --audio dataset/chirp/chirp_0000.wav
pytest -q
```

Training writes `model.joblib`, `metrics.json`, `confusion_matrix.png` and `errors.csv` to the artifacts folder.

## Using your own sounds

Put WAV files (16-bit PCM) in one folder per class, using the labels above, then run `audioclf train --data your_folder`. Labels outside this list are rejected, so for other sounds change `LABELS` in `config.py`.

## Limits

- The clips are synthetic. On the default generator, all three models reach 100% test accuracy. That shows the pipeline works, but the classes are far apart, so the score doesn't predict accuracy on real recordings. Retrain on your own labelled clips before relying on the results.
- Feature extraction runs in Python loops over the filterbank. It's fast enough for thousands of short clips.

## Project layout

```
src/audioclf/
  config.py     # Labels and feature settings
  audio.py      # WAV reading and writing
  features.py   # Mel filterbank, MFCC, spectral features
  synthetic.py  # Labelled clip generator
  dataset.py    # Folder to feature matrix
  train.py      # Model comparison, saving, metrics
  predict.py    # Single-file classification
  cli.py        # Command-line interface
tests/          # pytest suite
.github/workflows/ci.yml
Dockerfile
```

## Docker

```bash
docker build -t audioclf .
docker run --rm -v "$PWD/dataset:/app/dataset" audioclf train --data /app/dataset
```

## License

MIT. Add a `LICENSE` file before publishing.
