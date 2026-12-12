"""Training dashboard: configure, start / stop, live curves."""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from tkinter import messagebox

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from handwriting_ai.config import PATHS
from handwriting_ai.data.idx_loader import emnist_available, mnist_available
from handwriting_ai.data.iam_loader import iam_available
from handwriting_ai.training.plots import build_history_figure
from handwriting_ai.training.runner import SOURCES, run_training
from handwriting_ai.training.trainer import TrainConfig

from ..widgets import Card, heading

TASKS = {"Digits (CNN)": "digit", "Characters (CNN)": "char", "Text lines (CNN+BiLSTM+CTC)": "text"}
DEFAULTS = {"digit": (6, 64, "1e-3", 6000), "char": (8, 64, "1e-3", 12000), "text": (15, 16, "2e-3", 3000)}


class TrainingPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.canvas = None
        self.history: dict = {}
        self.last_ckpt = ""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        heading(self, "Training Dashboard", "Train models on synthetic demo data or on real datasets (MNIST, EMNIST, IAM).") \
            .grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        form = Card(self)
        form.grid(row=1, column=0, sticky="ns", padx=(0, 10))
        self._form(form)
        right = Card(self)
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=3)
        right.grid_rowconfigure(3, weight=2)
        self.plot_frame = ctk.CTkFrame(right, fg_color="transparent")
        self.plot_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 4))
        self.progress = ctk.CTkProgressBar(right)
        self.progress.set(0)
        self.progress.grid(row=1, column=0, sticky="ew", padx=16, pady=4)
        self.lbl = ctk.CTkLabel(right, text="Idle.", anchor="w")
        self.lbl.grid(row=2, column=0, sticky="ew", padx=16)
        self.log = ctk.CTkTextbox(right, font=ctk.CTkFont(family="Courier", size=12), wrap="word")
        self.log.grid(row=3, column=0, sticky="nsew", padx=16, pady=(4, 14))
        self._redraw_plot()

    def _form(self, f) -> None:
        def row(label, widget):
            ctk.CTkLabel(f, text=label, anchor="w").pack(fill="x", padx=16, pady=(8, 0))
            widget.pack(fill="x", padx=16)
        self.task_v = ctk.StringVar(value="Digits (CNN)")
        row("Model", ctk.CTkOptionMenu(f, values=list(TASKS), variable=self.task_v, command=self._task_changed))
        self.src_v = ctk.StringVar(value="synthetic")
        self.src_menu = ctk.CTkOptionMenu(f, values=list(SOURCES["digit"]), variable=self.src_v, command=lambda _: self._src_hint())
        row("Dataset", self.src_menu)
        self.hint = ctk.CTkLabel(f, text="", wraplength=240, justify="left", font=ctk.CTkFont(size=11), text_color=("gray35", "gray70"))
        self.hint.pack(fill="x", padx=16)
        self.entries = {}
        for key, label in (("epochs", "Epochs"), ("batch", "Batch size"), ("lr", "Learning rate"), ("samples", "Synthetic training samples")):
            e = ctk.CTkEntry(f)
            row(label, e)
            self.entries[key] = e
        self.dev_v = ctk.StringVar(value=self.app.settings.device)
        row("Device", ctk.CTkOptionMenu(f, values=["auto", "cpu", "cuda"], variable=self.dev_v))
        self.btn_start = ctk.CTkButton(f, text="Start training", fg_color="#16a34a", hover_color="#15803d", command=self.start)
        self.btn_start.pack(fill="x", padx=16, pady=(16, 4))
        self.btn_resume = ctk.CTkButton(f, text="Resume last run", fg_color="#475569", command=lambda: self.start(resume=True))
        self.btn_resume.pack(fill="x", padx=16, pady=4)
        self.btn_stop = ctk.CTkButton(f, text="Stop", fg_color="#b91c1c", hover_color="#991b1b", state="disabled", command=self.stop)
        self.btn_stop.pack(fill="x", padx=16, pady=(4, 16))
        self._task_changed("Digits (CNN)")

    def _task_changed(self, label: str) -> None:
        task = TASKS[label]
        self.src_menu.configure(values=list(SOURCES[task]))
        self.src_v.set("synthetic")
        ep, bs, lr, n = DEFAULTS[task]
        for k, v in zip(("epochs", "batch", "lr", "samples"), (ep, bs, lr, n)):
            self.entries[k].delete(0, "end")
            self.entries[k].insert(0, str(v))
        self._src_hint()

    def _src_hint(self) -> None:
        s = self.src_v.get()
        ok = {"synthetic": True, "mnist": mnist_available(), "emnist": emnist_available(), "iam": iam_available()}[s]
        txt = {"synthetic": "Generated on the fly - no download. NOT real handwriting; for testing the pipeline.",
               "mnist": "Real digits. Needs data/mnist/ (see docs/DATASETS.md).",
               "emnist": "Real letters+digits. Needs data/emnist/ (see docs/DATASETS.md).",
               "iam": "Real sentences. Needs data/iam/ (registration required, see docs/DATASETS.md)."}[s]
        self.hint.configure(text=txt + ("" if ok else "\nDataset NOT found."), text_color=("gray35", "gray70") if ok else "#ef4444")

    # ------------------------------------------------------------------
    def _config(self, resume: bool) -> TrainConfig:
        task = TASKS[self.task_v.get()]
        try:
            epochs, bs, lr, n = (int(self.entries["epochs"].get()), int(self.entries["batch"].get()),
                                 float(self.entries["lr"].get()), int(self.entries["samples"].get()))
            if min(epochs, bs, n) < 1 or lr <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("Epochs, batch size and samples must be positive whole numbers and the learning rate a positive number.")
        cfg = TrainConfig(task=task, data_source=self.src_v.get(), epochs=epochs, batch_size=bs, lr=lr, device=self.dev_v.get(),
                          train_samples=n, val_samples=max(200, n // 6),
                          model_config={"base": 16, "rnn_hidden": 96} if task == "text" else {})
        if resume:
            if not self.last_ckpt or not Path(self.last_ckpt).exists():
                raise ValueError("There is no previous run to resume in this session.")
            cfg.resume = self.last_ckpt
            cfg.run_name = Path(self.last_ckpt).stem.removesuffix("_last")
        else:
            cfg.run_name = f"{task}_{cfg.data_source}_gui_{time.strftime('%m%d_%H%M')}"
        return cfg

    def start(self, resume: bool = False) -> None:
        if self.thread and self.thread.is_alive():
            return
        try:
            cfg = self._config(resume)
        except ValueError as exc:
            messagebox.showwarning("Training", str(exc), parent=self)
            return
        self.stop_event.clear()
        self.history = {}
        self.log.delete("1.0", "end")
        self._log(f"Starting {cfg.task} training on '{cfg.data_source}' data, {cfg.epochs} epochs ({cfg.device}).")
        self.btn_start.configure(state="disabled")
        self.btn_resume.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.progress.set(0)
        self.lbl.configure(text="Preparing data...")

        def work():
            try:
                res = run_training(cfg, progress=lambda info: self.q.put(("epoch", info)), stop_event=self.stop_event)
                self.q.put(("done", res))
            except Exception as exc:
                self.q.put(("error", exc))

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.after(200, self._poll)

    def stop(self) -> None:
        self.stop_event.set()
        self.lbl.configure(text="Stopping after the current batch...")

    def _poll(self) -> None:
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "epoch":
                    self.history = val["history"]
                    self.progress.set(val["epoch"] / val["epochs"])
                    m = ", ".join(f"{k}={v:.4f}" for k, v in val["metrics"].items())
                    self.lbl.configure(text=f"Epoch {val['epoch']}/{val['epochs']}  ({val['epoch_seconds']:.0f}s)")
                    self._log(f"epoch {val['epoch']}/{val['epochs']}: {m}" + ("   * best" if val["improved"] else ""))
                    self._redraw_plot()
                elif kind == "done":
                    self._finished(val)
                    return
                elif kind == "error":
                    self._reset_buttons()
                    self.lbl.configure(text="Training failed.")
                    self._log(f"ERROR: {val}")
                    self.app.show_error(val, "Training could not start")
                    return
        except queue.Empty:
            pass
        if self.thread and self.thread.is_alive():
            self.after(300, self._poll)
        else:
            self._reset_buttons()

    def _finished(self, res: dict) -> None:
        self._reset_buttons()
        self.last_ckpt = res.get("last_checkpoint", "")
        self.lbl.configure(text="Stopped." if res["stopped_early"] else "Training finished.")
        if res.get("test_metrics"):
            self._log("TEST (measured on held-out data): " + ", ".join(f"{k}={v:.4f}" for k, v in res["test_metrics"].items()))
        self._log(f"Checkpoint: {res.get('best_checkpoint') or res.get('last_checkpoint')}")
        self.app.engine.reload()

    def _reset_buttons(self) -> None:
        self.btn_start.configure(state="normal")
        self.btn_resume.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _log(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _redraw_plot(self) -> None:
        fig = build_history_figure(self.history, TASKS[self.task_v.get()], dark=self.app.is_dark, figsize=(7, 3.1))
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def on_show(self) -> None:
        self._src_hint()
