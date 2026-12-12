# User guide

**Recognize** - *Upload Image* or *Camera*; choose **Text lines** (sentences), **Digits** or **Characters**; adjust preprocessing if the
photo is difficult (shadows, noise, skew); *Preview steps* shows each stage (use the drop-down on the "Processed" tab). *Recognize* then
shows the detected lines, a confidence bar, quality warnings and editable text. Orange letters had low confidence. *Save Correction* stores
your fixed text in the history and saves the line crops with your labels to `user_data/corrections/` for later fine-tuning.

**Batch Recognition** - add images or a folder, choose a mode, *Run Batch*. A broken file is reported and skipped. Export TXT or CSV.

**History** - search, edit/correct, copy, re-open the image, delete, export all as CSV.

**Model Information** - all checkpoints with parameters and measured metrics; *Use for recognition* pins one, *Auto* picks the newest best checkpoint;
import a `.pt` file or delete one. A warning is shown for models trained on synthetic data.

**Training Dashboard** - see `docs/TRAINING.md`.

**Settings** - theme (dark/light/system), device, preprocessing defaults, beam search, low-confidence threshold, history, camera index.

Tips for good results: photograph the page flat and well lit, fill the frame, use dark ink on plain paper, one script style per image.
