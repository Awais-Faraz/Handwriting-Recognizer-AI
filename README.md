# Handwriting Recognizer AI

A desktop application and deep-learning toolkit (PyTorch + OpenCV + CustomTkinter) that converts handwritten
**digits, letters and full text lines** in images into editable digital text.

> ## Read this first - what is and is not included
> * **Real datasets are NOT included and were NOT downloaded.** MNIST / EMNIST / IAM loaders and training code are
>   implemented, but they could not be run on real data while this project was built (no internet access).
> * The bundled checkpoints in `checkpoints/` were trained **only on synthetic data** (computer fonts, distorted).
>   They demonstrate that the whole pipeline works, and read clean printed-style text well. **They are not expected to
>   read real human handwriting well.** To get a genuine handwriting recogniser, train on MNIST / EMNIST / IAM
>   (see `docs/DATASETS.md` and `docs/TRAINING.md`).
> * Every accuracy number in this repository is a measured result and is labelled with the data it was measured on.
>   See `docs/RESULTS.md`.

## Features
| Area | What is implemented |
|---|---|
| Models (PyTorch) | `DigitCNN`, `CharCNN` (residual, 62 classes), `CRNN` = CNN + BiLSTM + CTC |
| Decoding | Greedy CTC and prefix **beam search**, per-character confidence |
| Preprocessing (OpenCV) | load, grayscale, shadow/background removal, denoise, CLAHE enhancement, Otsu/adaptive threshold, deskew, resize, line segmentation, glyph segmentation, image-quality check |
| Datasets | MNIST + EMNIST (IDX loaders), IAM (line level), built-in synthetic generator |
| Training | train/validation/test split, AdamW + cosine schedule, checkpoints (`best` + `last`), **resume**, curves, CER / WER, CPU & GPU |
| GUI | Dashboard, Recognize (upload / camera / preview / preprocessing steps / editor), Batch, History, Model Information, Training Dashboard (live curves), Settings, dark & light themes |
| Extras | confidence indicators (low-confidence characters highlighted), quality warnings, user corrections stored as labelled samples, SQLite history, TXT / CSV export, checkpoint import / activate / delete |

## Installation (Windows PowerShell)
Requires Python 3.10+ (developed on 3.12) with Tk (included in the standard python.org installer).
```powershell
cd Handwriting_Recognizer_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python main.py`
(Linux may need `sudo apt install python3-tk`).

For an NVIDIA GPU install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> instead of the default wheel;
the app selects the GPU automatically (Settings -> Compute device).

## Quick tour
1. `python main.py` -> open **Recognize** -> *Upload Image* and pick `assets/sample_images/demo_text_page.png` -> *Recognize*.
2. Edit the text (orange characters had low confidence), *Copy Text*, *Download TXT*, or *Save Correction*.
3. **Batch Recognition**: add many images / a folder, run, export TXT or CSV.
4. **Training Dashboard**: train on synthetic data in minutes, or on real datasets once you have set them up.

## Command line
```powershell
python scripts/generate_demo_data.py                      # regenerate demo images
python scripts/train_digit.py --epochs 8                  # synthetic digits
python scripts/train_text.py  --epochs 24 --batch-size 16 --lr 2e-3 --train-samples 3000
python scripts/train_text.py  --source iam --epochs 60    # real data once IAM is set up
python scripts/train_text.py  --epochs 24 --resume checkpoints/text_crnn_synthetic_last.pt --time-budget 600
python scripts/evaluate_model.py checkpoints/text_crnn_synthetic_best.pt --beam 10
python scripts/download_datasets.py --mnist --yes         # optional, asks for explicit consent
python -m pytest                                          # run the test-suite
```

## Project structure
```
Handwriting_Recognizer_AI/
├── main.py                     launch the GUI
├── requirements.txt / requirements-dev.txt
├── pytest.ini  .gitignore  LICENSE
├── config/default_settings.json  reference copy of the default settings
├── handwriting_ai/
│   ├── config.py               paths + persistent Settings
│   ├── utils/                  device selection, logging, errors
│   ├── preprocessing/          image_ops, quality, segmentation, pipeline   (OpenCV)
│   ├── data/                   charset/codec, synthetic, idx_loader (MNIST/EMNIST), iam_loader, datasets
│   ├── models/                 digit_cnn, char_cnn, crnn, factory, checkpoint
│   ├── decoding/               greedy + beam-search CTC
│   ├── training/               trainer (engine), runner, plots, cli
│   ├── evaluation/             metrics (CER/WER), evaluate
│   ├── recognition/            engine (GUI-independent)
│   ├── database/               SQLite history
│   └── gui/                    app, camera, widgets, pages/*
├── scripts/                    train*, evaluate_model, download_datasets, generate_demo_data, export_checkpoint
├── tests/                      pytest suite
├── docs/                       ARCHITECTURE, DATASETS, TRAINING, USER_GUIDE, RESULTS
├── assets/sample_images/       synthetic demo images + ground_truth.txt
├── checkpoints/                demo checkpoints (synthetic-trained), curves, measured metrics
└── data/                       put datasets here (see docs/DATASETS.md)
```
Runtime data (history DB, settings, exports, corrections, logs) is written to `user_data/`.

## Known limitations
* Real-handwriting accuracy has **not** been measured (no real dataset was available when this was built).
* Line segmentation is classical (projection profile): touching / strongly overlapping lines and heavy skew within a line are not handled.
* Digit / Character modes expect **separated** glyphs (connected-component segmentation); cursive writing needs the Text-lines mode and an IAM-trained model.
* Text-line charset: letters, digits, space and `. , ' - ! ? : ; " ( ) &` - no accented characters.
* The camera window, GPU training, the dataset downloader and Windows were not testable in the build sandbox (see `docs/RESULTS.md` -> "What was and was not verified").
