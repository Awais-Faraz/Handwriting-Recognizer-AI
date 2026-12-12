"""Model information and checkpoint management."""
from __future__ import annotations

import shutil
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from handwriting_ai.models import TASK_LABELS, checkpoint_info
from handwriting_ai.utils.device import device_summary
from handwriting_ai.utils.errors import ModelNotAvailableError

from ..widgets import Card, heading, tree_with_scroll


class ModelsPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.infos = {}
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        heading(self, "Model Information", "Manage checkpoints and choose which model is used for each task.") \
            .grid(row=0, column=0, sticky="w", pady=(0, 10))
        self.lbl_dev = ctk.CTkLabel(self, text="", anchor="w", text_color=("gray35", "gray70"))
        self.lbl_dev.grid(row=1, column=0, sticky="w", pady=(0, 6))
        card = Card(self)
        card.grid(row=2, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=2)
        card.grid_rowconfigure(2, weight=1)
        frame, self.tree = tree_with_scroll(card, [("task", "Task", 90), ("file", "Checkpoint", 240), ("active", "Active", 55),
                                                   ("params", "Params", 80), ("epoch", "Best ep.", 60), ("data", "Trained on", 90),
                                                   ("metrics", "Measured metrics", 300)], 8)
        frame.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 8))
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", padx=14)
        ctk.CTkButton(row, text="Use for recognition", width=150, command=self.activate).pack(side="left")
        ctk.CTkButton(row, text="Auto (best available)", width=150, fg_color="#475569", command=self.auto).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Import checkpoint...", width=150, fg_color="#475569", command=self.import_ckpt).pack(side="left")
        ctk.CTkButton(row, text="Refresh", width=80, fg_color="gray40", command=self.on_show).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Delete", width=80, fg_color="#b91c1c", hover_color="#991b1b", command=self.delete).pack(side="right")
        self.details = ctk.CTkTextbox(card, wrap="word", font=ctk.CTkFont(family="Courier", size=12))
        self.details.grid(row=2, column=0, sticky="nsew", padx=14, pady=14)

    def on_show(self) -> None:
        self.lbl_dev.configure(text=f"Compute device: {device_summary()}  (setting: {self.app.settings.device})")
        self.tree.delete(*self.tree.get_children())
        self.infos = {}
        try:
            from handwriting_ai.models import list_checkpoints
            for info in list_checkpoints(self.app.engine.checkpoint_dir):
                self.infos[info.name] = info
                active = self.app.settings.active_checkpoint(info.task) == info.name
                m = "  ".join(f"{k}={v:.4f}" for k, v in info.metrics.items() if isinstance(v, float)
                              and k in ("val_acc", "test_acc", "val_cer", "test_cer", "test_wer"))
                self.tree.insert("", "end", iid=info.name, values=(info.task, info.name, "yes" if active else "", f"{info.params:,}",
                                                                   info.epoch, info.data_source, m))
        except Exception as exc:
            self.app.show_error(exc)
        if not self.infos:
            self.details.delete("1.0", "end")
            self.details.insert("1.0", "No checkpoints found. Train a model on the Training page or import a .pt file.")

    def _current(self):
        sel = self.tree.selection()
        return self.infos.get(sel[0]) if sel else None

    def on_select(self, _=None) -> None:
        i = self._current()
        if not i:
            return
        lines = [f"{TASK_LABELS.get(i.task, i.task)}", f"file        : {i.name}", f"architecture: {i.model_type} {i.model_config}",
                 f"parameters  : {i.params:,}", f"file size   : {i.size_kb:,.0f} KB", f"created     : {i.created}",
                 f"epochs      : {i.epoch}", f"charset     : {len(i.charset)} symbols", f"trained on  : {i.data_source}"]
        if i.meta.get("synthetic"):
            lines += ["", "WARNING: " + str(i.meta.get("note", "Trained on synthetic data."))]
        lines += ["", "Measured metrics:"] + [f"  {k:<14} {v:.4f}" for k, v in i.metrics.items() if isinstance(v, float)]
        for k in ("train_samples", "val_samples", "test_samples", "device"):
            if k in i.meta:
                lines.append(f"  {k:<14} {i.meta[k]}")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", "\n".join(lines))

    def activate(self) -> None:
        i = self._current()
        if not i:
            messagebox.showinfo("Models", "Select a checkpoint first.", parent=self)
            return
        self.app.settings.set_active_checkpoint(i.task, i.name)
        self.app.settings.save()
        self.app.engine.reload()
        self.on_show()
        self.app.set_status(f"Using {i.name}")

    def auto(self) -> None:
        i = self._current()
        if i:
            self.app.settings.set_active_checkpoint(i.task, "")
            self.app.settings.save()
            self.app.engine.reload()
            self.on_show()

    def import_ckpt(self, path: str | None = None) -> None:
        path = path or filedialog.askopenfilename(parent=self, title="Select a checkpoint (.pt)", filetypes=[("PyTorch checkpoint", "*.pt")])
        if not path:
            return
        try:
            checkpoint_info(path)                          # validate before copying
        except ModelNotAvailableError as exc:
            self.app.show_error(exc, "Invalid checkpoint")
            return
        dst = self.app.engine.checkpoint_dir / Path(path).name
        if dst.resolve() != Path(path).resolve():
            shutil.copy2(path, dst)
        self.on_show()

    def delete(self) -> None:
        i = self._current()
        if i and messagebox.askyesno("Delete checkpoint", f"Permanently delete {i.name}?", parent=self):
            i.path.unlink(missing_ok=True)
            if self.app.settings.active_checkpoint(i.task) == i.name:
                self.app.settings.set_active_checkpoint(i.task, "")
                self.app.settings.save()
            self.app.engine.reload()
            self.on_show()
