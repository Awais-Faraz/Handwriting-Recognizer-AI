#!/usr/bin/env python
"""Create synthetic demo images (assets/sample_images). They are rendered from computer fonts - NOT real handwriting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.data import synthetic  # noqa: E402
from handwriting_ai.preprocessing import save_image  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "assets" / "sample_images"
PAGES = {
    "demo_text_page.png": (["Hello world 2026", "the quick river, please", "Thank you very much!"], dict(seed=3)),
    "demo_text_page2.png": (["Good morning everyone.", "Write a letter today", "Call 555 0199 now"], dict(seed=8, rotate=-2.0)),
    "demo_digits.png": (["4096 1234", "8675309"], dict(seed=5, size=(560, 260))),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    truth = []
    for name, (lines, kw) in PAGES.items():
        save_image(OUT / name, synthetic.render_page(lines, **kw))
        truth.append(f"[{name}]\n" + "\n".join(lines))
    (OUT / "ground_truth.txt").write_text("\n\n".join(truth) + "\n", encoding="utf-8")
    print(f"Wrote {len(PAGES)} images to {OUT}")
