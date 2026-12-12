import numpy as np
import pytest

from handwriting_ai.data.charset import CharCodec
from handwriting_ai.decoding import beam_search_decode, decode_batch, greedy_decode
from handwriting_ai.evaluation import cer, edit_distance, sequence_accuracy, wer

codec = CharCodec("abc ")        # indices: blank=0, a=1, b=2, c=3, ' '=4


def frames(seq, conf=0.9):
    """Build (T, C) probabilities whose arg-max path is `seq` (0 = blank)."""
    C = codec.num_classes
    p = np.full((len(seq), C), (1 - conf) / (C - 1))
    for t, s in enumerate(seq):
        p[t, s] = conf
    return p


def test_greedy_collapses_repeats_and_blanks():
    assert greedy_decode(frames([1, 1, 0, 1, 2, 2, 0, 0, 3]), codec, is_log=False).text == "aabc"
    assert greedy_decode(frames([0, 0, 0]), codec, is_log=False).text == ""
    assert greedy_decode(frames([0, 0, 0]), codec, is_log=False).confidence == 0.0


def test_greedy_confidence_and_log_input():
    r = greedy_decode(np.log(frames([1, 2], 0.8)), codec, is_log=True)
    assert r.text == "ab" and r.confidence == pytest.approx(0.8) and len(r.char_confidences) == 2


def test_beam_matches_greedy_on_clear_input():
    f = frames([1, 1, 0, 1, 2, 0, 3, 3], 0.95)
    assert beam_search_decode(f, codec, 8, is_log=False).text == greedy_decode(f, codec, is_log=False).text == "aabc"


def test_beam_can_beat_greedy():
    # frame 0: blank 0.4 vs a 0.35 / b 0.25 ... summing alignments makes "a" the better label
    p = np.array([[0.40, 0.35, 0.25, 0, 0], [0.40, 0.35, 0.25, 0, 0]])
    p = p / p.sum(1, keepdims=True)
    assert greedy_decode(p, codec, is_log=False).text == ""
    assert beam_search_decode(p, codec, 10, is_log=False).text == "a"


def test_beam_handles_double_letters():
    assert beam_search_decode(frames([1, 0, 1]), codec, 10, is_log=False).text == "aa"


def test_decode_batch_respects_lengths():
    import torch
    lp = torch.log(torch.tensor(np.stack([frames([1, 2, 3, 3]), frames([3, 3, 2, 1])], 1), dtype=torch.float32))
    res = decode_batch(lp, torch.tensor([4, 2]), codec)
    assert [r.text for r in res] == ["abc", "c"]
    assert decode_batch(lp, None, codec, beam_width=5)[0].text == "abc"


def test_edit_distance_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3 and edit_distance("abc", "abc") == 0


def test_cer_wer_known_values():
    assert cer(["hello world"], ["hallo world"]) == pytest.approx(1 / 11)
    assert wer(["the cat sat"], ["the bat sat"]) == pytest.approx(1 / 3)
    assert wer(["the cat sat"], ["the cat"]) == pytest.approx(1 / 3)
    assert cer(["ab", "cd"], ["ab", "xx"]) == pytest.approx(2 / 4)           # corpus level
    assert cer([""], [""]) == 0.0 and cer([""], ["a"]) == 1.0
    assert sequence_accuracy(["a", "b"], ["a", "x"]) == 0.5
    with pytest.raises(ValueError):
        cer(["a"], [])
