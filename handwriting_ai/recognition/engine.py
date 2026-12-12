"""GUI-independent recognition engine: image in -> text (with confidence) out."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from handwriting_ai.config import PATHS, Settings
from handwriting_ai.data.charset import CharCodec
from handwriting_ai.decoding import beam_search_decode, greedy_decode
from handwriting_ai.models.checkpoint import CheckpointInfo, list_checkpoints, load_checkpoint
from handwriting_ai.preprocessing import (PreprocessOptions, PreprocessResult, load_image, prepare_glyph,
                                          prepare_line, preprocess_image, segment_glyphs, segment_lines, word_gaps)
from handwriting_ai.utils.device import get_device
from handwriting_ai.utils.errors import ModelNotAvailableError

log = logging.getLogger(__name__)

MODES = {"text": "text", "digit": "digit", "character": "char"}      # UI mode -> model task


@dataclass
class LineResult:
    text: str
    confidence: float
    char_confidences: list[float]
    bbox: tuple[int, int, int, int]


@dataclass
class RecognitionResult:
    mode: str
    text: str
    confidence: float
    lines: list[LineResult]
    preprocess: PreprocessResult
    model_name: str
    elapsed_ms: float
    warnings: list[str] = field(default_factory=list)

    @property
    def quality(self):
        return self.preprocess.quality


class RecognitionEngine:
    def __init__(self, settings: Settings | None = None, checkpoint_dir: str | Path | None = None):
        self.settings = settings or Settings.load()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else PATHS.checkpoints_dir
        self.device = get_device(self.settings.device)
        self._models: dict[str, tuple[torch.nn.Module, dict, str]] = {}

    # ------------------------------------------------------------------ models
    def available(self, task: str) -> list[CheckpointInfo]:
        return list_checkpoints(self.checkpoint_dir, task)

    def _select(self, task: str) -> Path:
        chosen = self.settings.active_checkpoint(task)
        if chosen and (self.checkpoint_dir / chosen).exists():
            return self.checkpoint_dir / chosen
        infos = [i for i in self.available(task) if i.name.endswith("_best.pt")] or self.available(task)
        if not infos:
            raise ModelNotAvailableError(
                f"No trained '{task}' model found in '{self.checkpoint_dir}'. Train one with "
                f"scripts/train_{task}.py or from the Training page, or copy a checkpoint into that folder.")
        return infos[0].path

    def get_model(self, task: str):
        path = self._select(task)
        cached = self._models.get(task)
        if cached and cached[2] == str(path):
            return cached[0], cached[1], path.name
        model, ckpt = load_checkpoint(path, self.device)
        self._models[task] = (model, ckpt, str(path))
        return model, ckpt, path.name

    def reload(self) -> None:
        self._models.clear()
        self.device = get_device(self.settings.device)

    # ------------------------------------------------------------------ recognition
    @torch.no_grad()
    def _recognize_glyph_line(self, ink_line: np.ndarray, task: str):
        model, ckpt, _ = self.get_model(task)
        charset = ckpt["charset"]
        boxes = segment_glyphs(ink_line)
        if not boxes:
            return "", 0.0, []
        batch = np.stack([prepare_glyph(b.crop(ink_line)) for b in boxes])[:, None]
        probs = torch.softmax(model(torch.from_numpy(batch).to(self.device)), dim=1).cpu().numpy()
        idx, conf = probs.argmax(1), probs.max(1)
        spaces = word_gaps(boxes)
        text = "".join((" " if sp else "") + charset[i] for i, sp in zip(idx, spaces))
        aligned: list[float] = []                       # one confidence per character of `text`
        for c, sp in zip(conf, spaces):
            aligned += ([1.0] if sp else []) + [float(c)]
        return text, float(conf.mean()), aligned

    @torch.no_grad()
    def _recognize_text_line(self, ink_line: np.ndarray):
        model, ckpt, _ = self.get_model("text")
        codec = CharCodec(ckpt["charset"])
        img = prepare_line(ink_line)
        w = img.shape[1]
        w4 = ((w + 3) // 4) * 4
        x = np.zeros((1, 1, img.shape[0], w4), np.float32)
        x[0, 0, :, :w] = img
        lp = model(torch.from_numpy(x).to(self.device))[:max(1, w // 4), 0].cpu().numpy()
        if self.settings.use_beam_search:
            res = beam_search_decode(lp, codec, self.settings.beam_width)
        else:
            res = greedy_decode(lp, codec)
        return res.text, res.confidence, res.char_confidences

    def recognize(self, image: np.ndarray | str | Path, mode: str = "text",
                  options: PreprocessOptions | None = None) -> RecognitionResult:
        """Recognise handwriting in an image (path or BGR/gray array).

        mode: 'text' (sentences / lines), 'digit' (digit strings) or 'character' (letters+digits).
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Use one of {list(MODES)}")
        t0 = time.time()
        task = MODES[mode]
        _, _, model_name = self.get_model(task)           # fail early with a friendly message
        img = load_image(image) if isinstance(image, (str, Path)) else image
        pre = preprocess_image(img, options or PreprocessOptions.from_settings(self.settings))
        warnings = list(pre.quality.warnings)
        boxes = segment_lines(pre.ink)
        lines: list[LineResult] = []
        for b in boxes:
            crop = b.crop(pre.ink)
            if mode == "text":
                text, conf, cc = self._recognize_text_line(crop)
            else:
                text, conf, cc = self._recognize_glyph_line(crop, task)
            if text.strip():
                lines.append(LineResult(text, conf, cc, b.as_tuple()))
        if not lines:
            warnings.append("No handwriting could be recognised in this image.")
        text = "\n".join(l.text for l in lines)
        conf = float(np.mean([l.confidence for l in lines])) if lines else 0.0
        if lines and conf < self.settings.low_confidence_threshold:
            warnings.append(f"Low confidence ({conf:.0%}) - please review the text carefully.")
        return RecognitionResult(mode, text, conf, lines, pre, model_name, (time.time() - t0) * 1000, warnings)

    def recognize_batch(self, paths: list[str | Path], mode: str = "text",
                        progress: Callable[[int, int, str, RecognitionResult | Exception], None] | None = None,
                        options: PreprocessOptions | None = None) -> list[tuple[Path, RecognitionResult | Exception]]:
        """Recognise many images; one broken file never stops the batch."""
        out = []
        for i, p in enumerate(paths, 1):
            try:
                r: RecognitionResult | Exception = self.recognize(p, mode, options)
            except Exception as exc:
                log.warning("Batch item failed (%s): %s", p, exc)
                r = exc
            out.append((Path(p), r))
            if progress:
                progress(i, len(paths), str(p), r)
        return out
