"""Character sets and the text <-> index codec used by CTC models."""
from __future__ import annotations

import string

DIGITS = string.digits
UPPER = string.ascii_uppercase
LOWER = string.ascii_lowercase

#: Class order of the EMNIST "byclass" split: 0-9, A-Z, a-z (62 classes).
CHAR_CLASSES = DIGITS + UPPER + LOWER
DIGIT_CLASSES = DIGITS

#: Characters the text-line (CRNN) model can output. Index 0 is reserved for the CTC blank.
TEXT_CHARSET = " " + DIGITS + UPPER + LOWER + ".,'-!?:;\"()&"


class CharCodec:
    """Maps text to label indices and back. Index 0 is the CTC blank."""

    BLANK = 0

    def __init__(self, charset: str = TEXT_CHARSET):
        if len(set(charset)) != len(charset):
            raise ValueError("charset contains duplicate characters")
        self.charset = charset
        self._c2i = {c: i + 1 for i, c in enumerate(charset)}

    @property
    def num_classes(self) -> int:
        """Number of network outputs (characters + blank)."""
        return len(self.charset) + 1

    def supports(self, text: str) -> bool:
        return all(c in self._c2i for c in text)

    def clean(self, text: str) -> str:
        """Drop characters that are not part of the charset."""
        return "".join(c for c in text if c in self._c2i)

    def encode(self, text: str, strict: bool = False) -> list[int]:
        if strict and not self.supports(text):
            bad = sorted({c for c in text if c not in self._c2i})
            raise ValueError(f"Unsupported characters in label: {bad}")
        return [self._c2i[c] for c in text if c in self._c2i]

    def decode(self, indices) -> str:
        """Plain index -> text conversion (blanks are skipped, repeats are NOT collapsed)."""
        return "".join(self.charset[i - 1] for i in indices if 0 < i <= len(self.charset))
