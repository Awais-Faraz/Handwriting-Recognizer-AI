# Datasets

No dataset is downloaded automatically. Everything below is opt-in.

## 1. Synthetic demo data (built in, no download)
`handwriting_ai/data/synthetic.py` renders characters and text lines with DejaVu fonts (shipped with matplotlib) and applies
elastic distortion, slant, rotation, stroke-width change, blur and noise. It exists to test the code end-to-end.
**It is not handwriting.** Put extra `.ttf` files in `data/fonts/` to diversify it (still not handwriting).

## 2. MNIST - isolated digits 0-9 (NOT sentences)
MNIST only contains single digits (60 000 train / 10 000 test, 28x28). It cannot teach a model to read sentences.
Needed files in `data/mnist/` (`.gz` or uncompressed):
`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`.
Get them from <http://yann.lecun.com/exdb/mnist/> or run `python scripts/download_datasets.py --mnist --yes`.
Then: `python scripts/train_digit.py --source mnist --epochs 10`.

## 3. EMNIST - letters and digits
Download the "EMNIST" archive from <https://www.nist.gov/itl/products-and-services/emnist-dataset> (`gzip.zip`, ~560 MB).
Extract the *byclass* files into `data/emnist/`:
`emnist-byclass-train-images-idx3-ubyte(.gz)`, `emnist-byclass-train-labels-idx1-ubyte(.gz)` and the two `test` files.
(Or `python scripts/download_datasets.py --emnist --yes`.) The loader fixes EMNIST's transposed orientation; the class order
0-9, A-Z, a-z matches `CHAR_CLASSES`. Then: `python scripts/train_char.py --source emnist --epochs 10`.

## 4. IAM Handwriting Database - full text lines
Requires free registration: <https://fki.tic.unibe.ch/databases/iam-handwriting-database>. Download `lines.tgz` and `ascii.tgz`
and extract so that these exist:
```
data/iam/ascii/lines.txt
data/iam/lines/a01/a01-000u/a01-000u-00.png
```
Lines flagged `err` are skipped. Train/val/test is a deterministic 80/10/10 split **by form** (so one page never spans two splits);
this is *not* the official IAM split, so numbers are not directly comparable with published results.
Then: `python scripts/train_text.py --source iam --epochs 60 --batch-size 16`.
