"""Central configuration: filesystem paths and persistent user settings."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _root() -> Path:
    """Project home. Can be redirected with the HWR_HOME environment variable
    (used by the test-suite so tests never touch the real user data)."""
    env = os.environ.get("HWR_HOME")
    return Path(env).expanduser().resolve() if env else PROJECT_ROOT


class Paths:
    """Resolves all important directories lazily so HWR_HOME is respected."""

    @property
    def root(self) -> Path:
        return _root()

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def checkpoints_dir(self) -> Path:
        return self.root / "checkpoints"

    @property
    def user_dir(self) -> Path:
        return self.root / "user_data"

    @property
    def db_path(self) -> Path:
        return self.user_dir / "history.db"

    @property
    def settings_path(self) -> Path:
        return self.user_dir / "settings.json"

    @property
    def exports_dir(self) -> Path:
        return self.user_dir / "exports"

    @property
    def corrections_dir(self) -> Path:
        return self.user_dir / "corrections"

    @property
    def runs_dir(self) -> Path:
        return self.user_dir / "training_runs"

    @property
    def logs_dir(self) -> Path:
        return self.user_dir / "logs"

    @property
    def assets_dir(self) -> Path:
        return PROJECT_ROOT / "assets"

    def ensure(self) -> None:
        for p in (self.data_dir, self.checkpoints_dir, self.user_dir, self.exports_dir,
                  self.corrections_dir, self.runs_dir, self.logs_dir):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()


@dataclass
class Settings:
    """User-editable settings, persisted as JSON in user_data/settings.json."""

    theme: str = "dark"                 # dark | light | system
    device: str = "auto"                # auto | cpu | cuda
    # preprocessing defaults
    denoise: bool = True
    enhance: bool = True
    remove_background: bool = True
    binarization: str = "otsu"          # otsu | adaptive | none
    deskew: bool = True
    # decoding
    use_beam_search: bool = False
    beam_width: int = 10
    low_confidence_threshold: float = 0.60
    # app behaviour
    save_history: bool = True
    camera_index: int = 0
    default_mode: str = "text"          # text | digit | character
    # checkpoint file names chosen by the user ("" = automatically use best available)
    active_digit_checkpoint: str = ""
    active_char_checkpoint: str = ""
    active_text_checkpoint: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or PATHS.settings_path
        s = cls()
        try:
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                valid = {f.name for f in fields(cls)}
                for k, v in data.items():
                    if k in valid:
                        setattr(s, k, v)
        except (OSError, json.JSONDecodeError):
            pass  # corrupt settings file -> fall back to defaults
        return s

    def save(self, path: Path | None = None) -> None:
        path = path or PATHS.settings_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def active_checkpoint(self, task: str) -> str:
        return getattr(self, f"active_{task}_checkpoint", "")

    def set_active_checkpoint(self, task: str, name: str) -> None:
        setattr(self, f"active_{task}_checkpoint", name)
