# Training

All three models use the same engine (`handwriting_ai/training/trainer.py`): AdamW, cosine learning-rate schedule, gradient
clipping, per-epoch validation, `*_best.pt` (best validation score) and `*_last.pt` (for resuming), curves PNG, history JSON.
After training, the **best** checkpoint is evaluated once on an untouched **test** split and the numbers are written into the
checkpoint (`metrics`) and `*_test_metrics.json`. Nothing is estimated or hard-coded.

| Task | Model | Loss | Selection metric |
|---|---|---|---|
| digit | `DigitCNN` | cross-entropy | validation accuracy |
| char | `CharCNN` | cross-entropy | validation accuracy |
| text | `CRNN` (CNN+BiLSTM+CTC, 726k params in the shipped config) | CTC | validation CER (WER also logged) |

## Commands
```powershell
python scripts/train_digit.py --epochs 8 --train-samples 8000
python scripts/train_char.py  --epochs 10 --train-samples 15000
python scripts/train_text.py  --epochs 24 --batch-size 16 --lr 2e-3 --train-samples 3000
```
Add `--source mnist|emnist|iam` for real data, `--device cpu|cuda|auto`, `--max-train-samples N` to cap real datasets.

### Resume / time budget
`--time-budget SECONDS` stops cleanly after that time (the unfinished epoch is discarded). Continue with the **same** `--epochs`:
```powershell
python scripts/train_text.py --epochs 24 --batch-size 16 --lr 2e-3 --train-samples 3000 --resume checkpoints/text_crnn_synthetic_last.pt
```
Model, optimiser, scheduler, history and epoch counter are restored. Use the same data arguments so the data matches.

### Reproducing the shipped demo checkpoints
Exactly the three commands above (seed 42), on 1 CPU core: ~1 min (digit), ~5 min (char), ~20 min (text).
Training resumed several times because of a 5-minute-per-command limit in the build environment; resume was verified to work.

## From the GUI
*Training Dashboard* -> choose model/dataset/epochs -> *Start training*. Curves update every epoch; *Stop* ends after the current batch;
*Resume last run* continues. New checkpoints appear in *Model Information* and the engine reloads automatically.

## Tips for real handwriting
* IAM: expect to need many more epochs and a larger model (`--base 32 --rnn-hidden 256`) than the demo; a GPU is strongly recommended.
* Use *Save Correction* in the app to collect your own labelled line images in `user_data/corrections/` (labels.csv) for fine-tuning.
