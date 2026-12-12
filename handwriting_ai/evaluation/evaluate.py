"""Model evaluation on a held-out data loader. Everything returned is *measured*, never estimated."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from handwriting_ai.data.charset import CharCodec
from handwriting_ai.decoding import decode_batch
from handwriting_ai.models.crnn import CRNN

from .metrics import cer, sequence_accuracy, wer


@torch.no_grad()
def evaluate_classifier(model: nn.Module, loader, device, class_names: str | None = None) -> dict:
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    total_loss, n = 0.0, 0
    preds, trues = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += float(crit(logits, y))
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(y.cpu().numpy())
        n += len(y)
    preds = np.concatenate(preds) if preds else np.zeros(0, int)
    trues = np.concatenate(trues) if trues else np.zeros(0, int)
    acc = float((preds == trues).mean()) if n else 0.0
    out = {"loss": total_loss / max(n, 1), "accuracy": acc, "num_samples": int(n)}
    if n:
        from sklearn.metrics import confusion_matrix, f1_score
        labels = list(range(len(class_names))) if class_names else None
        out["macro_f1"] = float(f1_score(trues, preds, average="macro", labels=labels, zero_division=0))
        out["confusion_matrix"] = confusion_matrix(trues, preds, labels=labels).tolist()
    return out


@torch.no_grad()
def evaluate_ctc(model: CRNN, loader, codec: CharCodec, device, beam_width: int = 0,
                 max_examples: int = 8) -> dict:
    """Loss-free decoding evaluation: CER, WER and exact-line accuracy."""
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    examples = []
    for images, widths, _, _, texts in loader:
        out = model(images.to(device))
        lengths = CRNN.output_lengths(widths)
        for res, ref in zip(decode_batch(out, lengths, codec, beam_width), texts):
            refs.append(ref)
            hyps.append(res.text)
            if len(examples) < max_examples:
                examples.append({"reference": ref, "prediction": res.text, "confidence": round(res.confidence, 4)})
    return {"cer": cer(refs, hyps), "wer": wer(refs, hyps), "line_accuracy": sequence_accuracy(refs, hyps),
            "num_samples": len(refs), "decoder": f"beam({beam_width})" if beam_width > 1 else "greedy",
            "examples": examples}
