# Architecture

```
image ──► preprocessing ──► line segmentation ──► per-line recogniser ──► text + confidence
 (path/array)  (OpenCV)        (projection profile)   text:  CRNN + CTC decode
                                                      digit/char: glyph segmentation + CNN
```
* **GUI-independent core**: `recognition.RecognitionEngine` takes an image and returns a `RecognitionResult`
  (text, confidence, per-line boxes and character confidences, quality report, preprocessing steps, warnings).
  The GUI only calls this; the tests exercise it without any window.
* **Convention**: after preprocessing, ink is bright (255) on a dark background (0) like MNIST. Text lines are cropped to the ink and
  resized to height 32; glyphs are normalised MNIST-style (fit 20x20, centred by mass in 28x28). Training data uses the same functions,
  so training and inference see the same kind of input.
* **Models**
  * `DigitCNN`: 2 conv blocks (2x conv-BN-ReLU, pool, dropout) -> MLP -> 10 classes.
  * `CharCNN`: stem + 3 residual stages + global average pooling -> 62 classes (0-9, A-Z, a-z).
  * `CRNN`: 4 conv stages reduce a `1x32xW` image to a `T = W/4` feature sequence -> 2-layer BiLSTM -> linear -> log-softmax; trained with CTC (blank = 0).
* **Decoding**: greedy (arg-max, collapse repeats, drop blanks) or prefix beam search. Confidence = mean over characters of the peak
  probability among the frames that emitted the character (greedy) / posterior of the best prefix spread per character (beam).
* **Checkpoints** are single `.pt` files with weights, architecture config, charset, metrics and metadata (including whether the training data was synthetic).
  They load with `torch.load(weights_only=True)`.
* **Threading**: recognition, batch runs and training execute in worker threads; results return to Tk through queues polled with `after()`.
* **Persistence**: `user_data/settings.json`, `user_data/history.db` (SQLite), `user_data/corrections/`, `user_data/exports/`, `user_data/logs/`.
  Set the `HWR_HOME` environment variable to relocate all data (the tests do this).
