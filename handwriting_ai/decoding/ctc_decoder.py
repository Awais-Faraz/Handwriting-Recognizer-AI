"""CTC decoding: greedy (best path) and prefix beam search.

Both decoders work on per-frame probabilities / log-probabilities of shape (T, C),
where class 0 is the CTC blank.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from handwriting_ai.data.charset import CharCodec


@dataclass
class DecodeResult:
    text: str
    confidence: float                       # mean per-character confidence (0..1)
    char_confidences: list[float] = field(default_factory=list)


def _to_probs(x, is_log: bool) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.exp(arr) if is_log else arr


def greedy_decode(frame_probs, codec: CharCodec, is_log: bool = True) -> DecodeResult:
    """Best-path decoding: arg-max per frame, collapse repeats, remove blanks.

    Confidence of a character = highest probability among the frames that emitted it.
    """
    p = _to_probs(frame_probs, is_log)
    best = p.argmax(axis=1)
    best_p = p.max(axis=1)
    chars: list[int] = []
    confs: list[float] = []
    prev = codec.BLANK
    for idx, pr in zip(best, best_p):
        if idx != codec.BLANK:
            if idx == prev:                       # same char continues -> keep best probability
                confs[-1] = max(confs[-1], float(pr))
            else:
                chars.append(int(idx))
                confs.append(float(pr))
        prev = idx
    text = codec.decode(chars)
    conf = float(np.mean(confs)) if confs else 0.0
    return DecodeResult(text, conf, confs)


def beam_search_decode(frame_probs, codec: CharCodec, beam_width: int = 10, is_log: bool = True,
                       prune: float = 1e-4, max_candidates: int = 12) -> DecodeResult:
    """CTC prefix beam search (no language model).

    Keeps the `beam_width` most probable label prefixes; probabilities of all alignments that
    collapse to the same prefix are summed. Returns the best prefix. The confidence is the
    posterior of that prefix, spread geometrically over its characters so that it is comparable
    to the greedy per-character confidence.
    """
    p = _to_probs(frame_probs, is_log)
    T, C = p.shape
    blank = codec.BLANK
    # beams: prefix(tuple) -> [p_blank, p_non_blank]
    beams: dict[tuple, list[float]] = {(): [1.0, 0.0]}

    for t in range(T):
        row = p[t]
        cand = np.where(row >= prune)[0]
        if len(cand) > max_candidates:
            cand = cand[np.argsort(row[cand])[-max_candidates:]]
        nxt: dict[tuple, list[float]] = {}

        def add(prefix, pb, pnb):
            cur = nxt.setdefault(prefix, [0.0, 0.0])
            cur[0] += pb
            cur[1] += pnb

        for prefix, (pb, pnb) in beams.items():
            total = pb + pnb
            # extend with blank
            add(prefix, total * row[blank], 0.0)
            for c in cand:
                if c == blank:
                    continue
                pc = row[c]
                if prefix and prefix[-1] == c:
                    # repeat char: stays same prefix (no blank in between) ...
                    add(prefix, 0.0, pnb * pc)
                    # ... or becomes a new double letter (blank in between)
                    add(prefix + (int(c),), 0.0, pb * pc)
                else:
                    add(prefix + (int(c),), 0.0, total * pc)
        beams = dict(sorted(nxt.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:beam_width])

    best_prefix, (pb, pnb) = max(beams.items(), key=lambda kv: kv[1][0] + kv[1][1])
    post = float(min(1.0, pb + pnb))
    n = len(best_prefix)
    per_char = float(post ** (1.0 / n)) if n else 0.0
    return DecodeResult(codec.decode(best_prefix), per_char, [per_char] * n)


def decode_batch(log_probs, lengths, codec: CharCodec, beam_width: int = 0) -> list[DecodeResult]:
    """Decode a (T, B, C) network output. beam_width <= 1 -> greedy decoding."""
    arr = log_probs.detach().cpu().numpy() if hasattr(log_probs, "detach") else np.asarray(log_probs)
    results = []
    for b in range(arr.shape[1]):
        t = int(lengths[b]) if lengths is not None else arr.shape[0]
        frames = arr[:t, b, :]
        results.append(beam_search_decode(frames, codec, beam_width) if beam_width > 1
                       else greedy_decode(frames, codec))
    return results
