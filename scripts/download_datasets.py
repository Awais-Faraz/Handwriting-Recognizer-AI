#!/usr/bin/env python
"""Optional, consent-based dataset downloader (MNIST and EMNIST only).

Nothing is downloaded unless you pass --yes. IAM cannot be downloaded automatically (registration required).
NOTE: written without internet access in the development sandbox - the URLs below are the public mirrors used by
common libraries, but this script itself was NOT executed against them. If a URL has moved, download the files
manually (see docs/DATASETS.md).
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwriting_ai.config import PATHS  # noqa: E402

MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
EMNIST_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"


def fetch(url: str, dst: Path) -> None:
    print(f"  downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mnist", action="store_true", help="MNIST digits (~11 MB)")
    ap.add_argument("--emnist", action="store_true", help="EMNIST archive (~560 MB download, byclass split is extracted)")
    ap.add_argument("--yes", action="store_true", help="I understand and agree to download these datasets")
    a = ap.parse_args()
    if not (a.mnist or a.emnist):
        ap.print_help()
        return 0
    print("Planned downloads:")
    if a.mnist:
        print(f"  MNIST  ~11 MB  from {MNIST_BASE}")
    if a.emnist:
        print(f"  EMNIST ~560 MB from {EMNIST_URL}")
    if not a.yes:
        print("\nNothing downloaded. Re-run with --yes to proceed.")
        return 0
    try:
        if a.mnist:
            d = PATHS.data_dir / "mnist"
            d.mkdir(parents=True, exist_ok=True)
            for f in MNIST_FILES:
                fetch(MNIST_BASE + f, d / f)
        if a.emnist:
            d = PATHS.data_dir / "emnist"
            d.mkdir(parents=True, exist_ok=True)
            z = d / "gzip.zip"
            fetch(EMNIST_URL, z)
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if "byclass" in n and n.endswith(".gz"):
                        (d / Path(n).name).write_bytes(zf.read(n))
            z.unlink()
    except Exception as exc:
        print(f"\nDownload failed: {exc}\nPlease download manually - see docs/DATASETS.md")
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
