"""Error metrics: edit distance, Character Error Rate (CER), Word Error Rate (WER), accuracy."""
from __future__ import annotations

from typing import Sequence


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance (insert / delete / substitute, all cost 1) between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level CER = total character edits / total reference characters."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    total = sum(len(r) for r in references)
    if total == 0:
        return 0.0 if all(len(h) == 0 for h in hypotheses) else 1.0
    return sum(edit_distance(r, h) for r, h in zip(references, hypotheses)) / total


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level WER = total word edits / total reference words."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    ref_words = [r.split() for r in references]
    hyp_words = [h.split() for h in hypotheses]
    total = sum(len(r) for r in ref_words)
    if total == 0:
        return 0.0 if all(len(h) == 0 for h in hyp_words) else 1.0
    return sum(edit_distance(r, h) for r, h in zip(ref_words, hyp_words)) / total


def sequence_accuracy(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Fraction of lines recognised perfectly."""
    if not references:
        return 0.0
    return sum(r == h for r, h in zip(references, hypotheses)) / len(references)
