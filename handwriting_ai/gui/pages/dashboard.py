"""Dashboard: overview, model status, quick actions, recent activity."""
from __future__ import annotations

import customtkinter as ctk

from handwriting_ai import __app_name__
from handwriting_ai.models.factory import TASK_LABELS

from ..widgets import Card, StatCard, heading, confidence_color


class DashboardPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="c")
        heading(self, f"Welcome to {__app_name__}", "Read handwritten digits, letters and full sentences from images.") \
            .grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 12))
        self.cards = {
            "total": StatCard(self, "Recognitions"), "conf": StatCard(self, "Average confidence"),
            "corr": StatCard(self, "Corrected by you"), "dev": StatCard(self, "Compute device"),
        }
        for i, c in enumerate(self.cards.values()):
            c.grid(row=1, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0), pady=(0, 12))

        self.banner = ctk.CTkLabel(self, text="", wraplength=1000, justify="left", anchor="w", corner_radius=8,
                                   fg_color=("#fef3c7", "#4a3b12"), text_color=("#78350f", "#fde68a"), padx=14, pady=10)
        self.banner.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(0, 12))

        models = Card(self)
        models.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(models, text="Active models", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 6))
        self.model_labels: dict[str, ctk.CTkLabel] = {}
        for task, label in TASK_LABELS.items():
            ctk.CTkLabel(models, text=label, anchor="w", font=ctk.CTkFont(weight="bold")).pack(fill="x", padx=16)
            lb = ctk.CTkLabel(models, text="-", anchor="w", justify="left", wraplength=430, text_color=("gray35", "gray70"))
            lb.pack(fill="x", padx=16, pady=(0, 8))
            self.model_labels[task] = lb

        right = Card(self)
        right.grid(row=3, column=2, columnspan=2, sticky="nsew")
        ctk.CTkLabel(right, text="Quick actions", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 6))
        for text, page in (("Recognize an image", "recognize"), ("Batch recognition", "batch"),
                           ("Recognition history", "history"), ("Train a model", "training")):
            ctk.CTkButton(right, text=text, anchor="w", height=34, command=lambda p=page: app.show_page(p)).pack(fill="x", padx=16, pady=3)
        ctk.CTkLabel(right, text="Recent recognitions", font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 4))
        self.recent = ctk.CTkLabel(right, text="", anchor="w", justify="left", wraplength=430, text_color=("gray35", "gray70"))
        self.recent.pack(fill="x", padx=16, pady=(0, 14))
        self.grid_rowconfigure(3, weight=1)

    def on_show(self) -> None:
        st = self.app.db.stats()
        self.cards["total"].set(str(st["total"]))
        avg = st["avg_confidence"]
        self.cards["conf"].set(f"{avg:.0%}" if st["total"] else "-", confidence_color(avg) if st["total"] else None)
        self.cards["corr"].set(str(st["corrected"]))
        self.cards["dev"].set("GPU" if self.app.engine.device.type == "cuda" else "CPU")
        synthetic_only = False
        for task, lb in self.model_labels.items():
            try:
                infos = self.app.engine.available(task)
                if not infos:
                    lb.configure(text="No model found - train one on the Training page.", text_color="#ef4444")
                    continue
                model, ckpt, name = self.app.engine.get_model(task)
                info = next(i for i in infos if i.name == name)
                metric = ", ".join(f"{k}={v:.3f}" for k, v in info.metrics.items() if k.startswith("test_") and isinstance(v, float)
                                   and k in ("test_acc", "test_cer", "test_wer"))
                lb.configure(text=f"{name}  |  data: {info.data_source}  |  {metric or 'no test metrics'}",
                             text_color=("gray35", "gray70"))
                synthetic_only |= bool(info.meta.get("synthetic"))
            except Exception as exc:
                lb.configure(text=f"Could not load model: {exc}", text_color="#ef4444")
        self.banner.configure(text=("Note: at least one active model was trained on SYNTHETIC (font-based) demo data. "
                                    "It will read clean printed-style text but is not expected to read real handwriting well. "
                                    "Train with MNIST / EMNIST / IAM (see docs/DATASETS.md) for real handwriting.")
                              if synthetic_only else "")
        if not synthetic_only:
            self.banner.grid_remove()
        else:
            self.banner.grid()
        rec = self.app.db.list(limit=4)
        self.recent.configure(text="\n".join(f"- {r.created_at[5:16]}  [{r.mode}]  {r.final_text.splitlines()[0][:60] if r.final_text else ''}"
                                             for r in rec) or "Nothing yet - recognize your first image!")
