# Measured results and verification status

All numbers below were **measured** by the code in this repository (nothing is typed in by hand; they are stored inside the checkpoints
and in `checkpoints/*_test_metrics.json`). **All of them are on SYNTHETIC data** (computer fonts + distortions), because MNIST / EMNIST / IAM
could not be downloaded in the build environment (no internet). They show the pipeline works; they say **nothing** about real handwriting.

| Model | Params | Trained on | Epochs | Test set (held-out, synthetic) | Result |
|---|---|---|---|---|---|
| `DigitCNN` | 468,010 | 8,000 synthetic digits | 8 | 1,500 | accuracy **99.87 %**, macro-F1 0.9987 |
| `CharCNN` (62 classes) | 331,294 | 15,000 synthetic chars | 10 | 3,000 | accuracy **95.07 %**, macro-F1 0.9500 |
| `CRNN` CNN+BiLSTM+CTC | 726,076 | 3,000 synthetic text lines | 24 | 400 lines (greedy) | CER **0.23 %**, WER **1.02 %**, exact-line accuracy 97.5 % |
| `CRNN`, re-evaluated with beam search 8 on a *fresh* synthetic set (seed 999) | | | | 300 lines | CER 0.26 %, WER 1.17 %, exact-line accuracy 96.7 % |

Notes
* The synthetic digit task is easy (validation accuracy was already 100 % after epoch 1); the figure is not informative about difficulty.
* The character model confuses visually ambiguous classes such as `O`/`0`, `l`/`I`/`1` - expected, and also a real issue for human handwriting.
* End-to-end check: on a rotated, unevenly lit synthetic page with 3 lines the app found all 3 lines, measured the 1.5 deg skew and read
  `Hello world 2026 / the guick river, please / Thank you very much!` - one real error (`quick` -> `guick`).
* Training curves: `checkpoints/*_curves.png`; per-epoch history: `checkpoints/*_history.json`.

## Test-suite
`python -m pytest` -> **67 passed** (about 20 s on one CPU core, Python 3.12, Linux, PyTorch 2.15 CPU).
Covers: image processing (load/save, grayscale, denoise, threshold, deskew, resize, line + glyph segmentation, quality), model initialisation and
forward shapes, CTC loss, model save/load round-trip and error handling, dataset loaders (synthetic; MNIST/EMNIST/IAM parsers on *fabricated* files),
CTC greedy + beam decoding, text <-> index conversion, CER/WER known values, SQLite history, GUI-independent recognition (untrained models are used only
to test plumbing; one test measures the shipped text model on synthetic pages), training (learning, checkpoints, resume, stop, CTC), and a GUI smoke
suite (all pages open, recognise -> correct -> export, batch, history, models, settings, short training run) run under a virtual X display (Xvfb).
GUI tests are skipped automatically when no display exists.

## What was and was not verified
Verified in the build environment: everything listed above, plus a visual check of the Dashboard, Recognize, Models, Training and Settings pages.

**Not verified** (could not be done there):
* Anything on **real handwriting** or the real **MNIST / EMNIST / IAM** files (loaders are tested on fabricated files in the correct format only).
* `scripts/download_datasets.py` against the live servers (only the "no consent -> no download" path was run).
* **Camera capture** (no camera) - the window and its "camera not available" message are implemented but untested.
* **GPU / CUDA** training (no GPU); the device-selection code falls back to CPU when CUDA is missing.
* **Windows** and macOS (developed and tested on Linux). The code uses `pathlib` and avoids OS-specific calls, but please report problems.
* The light theme was exercised by the settings test but not visually reviewed.
