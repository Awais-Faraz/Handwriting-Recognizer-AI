"""Batch recognition of many images."""
from __future__ import annotations

import csv
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from handwriting_ai.config import PATHS
from handwriting_ai.preprocessing import SUPPORTED_EXTENSIONS

from ..widgets import Card, heading, tree_with_scroll
from .recognize import MODE_LABELS


class BatchPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.files: list[Path] = []
        self.results: dict[str, tuple[str, float]] = {}
        self.busy = False
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        heading(self, "Batch Recognition", "Recognize many images in one go and export all results.").grid(row=0, column=0, sticky="w", pady=(0, 10))
        bar = Card(self)
        bar.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkButton(bar, text="Add Images", width=110, command=self.add_files).pack(side="left", padx=(14, 6), pady=12)
        ctk.CTkButton(bar, text="Add Folder", width=100, command=self.add_folder).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Clear", width=70, fg_color="gray40", command=self.clear).pack(side="left", padx=6)
        self.mode = ctk.StringVar(value="Text lines")
        ctk.CTkOptionMenu(bar, values=list(MODE_LABELS), variable=self.mode, width=120).pack(side="left", padx=14)
        self.btn_run = ctk.CTkButton(bar, text="Run Batch", fg_color="#16a34a", hover_color="#15803d", command=self.run)
        self.btn_run.pack(side="left", padx=6)
        ctk.CTkButton(bar, text="Export CSV", width=100, fg_color="#475569", command=self.export_csv).pack(side="right", padx=(6, 14))
        ctk.CTkButton(bar, text="Export TXT", width=100, fg_color="#475569", command=self.export_txt).pack(side="right")
        card = Card(self)
        card.grid(row=2, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=1)
        frame, self.tree = tree_with_scroll(card, [("file", "File", 260), ("status", "Status", 90), ("conf", "Confidence", 90),
                                                   ("text", "Recognized text", 600)], 14)
        frame.grid(row=0, column=0, sticky="nsew", padx=14, pady=14)
        self.progress = ctk.CTkProgressBar(card)
        self.progress.set(0)
        self.progress.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 6))
        self.lbl = ctk.CTkLabel(card, text="Add some images to begin.", anchor="w")
        self.lbl.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))

    def add_paths(self, paths) -> None:
        known = set(self.files)
        for p in map(Path, paths):
            if p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in known:
                self.files.append(p)
                known.add(p)
                self.tree.insert("", "end", iid=str(p), values=(p.name, "queued", "", ""))
        self.lbl.configure(text=f"{len(self.files)} image(s) queued.")

    def add_files(self) -> None:
        paths = filedialog.askopenfilenames(parent=self, title="Select images",
                                            filetypes=[("Images", " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS))])
        self.add_paths(paths)

    def add_folder(self) -> None:
        d = filedialog.askdirectory(parent=self, title="Select a folder with images")
        if d:
            self.add_paths(sorted(Path(d).iterdir()))

    def clear(self) -> None:
        if self.busy:
            return
        self.files.clear()
        self.results.clear()
        self.tree.delete(*self.tree.get_children())
        self.progress.set(0)
        self.lbl.configure(text="Add some images to begin.")

    def run(self) -> None:
        if self.busy:
            return
        if not self.files:
            messagebox.showinfo("Batch", "Please add at least one image first.", parent=self)
            return
        self.busy = True
        self.btn_run.configure(state="disabled", text="Running...")
        mode = MODE_LABELS[self.mode.get()]
        files = list(self.files)
        import queue
        q: queue.Queue = queue.Queue()

        def cb(i, n, path, res):
            q.put((i, n, path, res))

        self.app.async_runner.run(lambda: self.app.engine.recognize_batch(files, mode, cb),
                                  lambda _: self._finish(), lambda e: (self._finish(), self.app.show_error(e)))
        self._pump(q, mode)

    def _pump(self, q, mode: str) -> None:
        import queue
        try:
            while True:
                i, n, path, res = q.get_nowait()
                if isinstance(res, Exception):
                    self.tree.item(path, values=(Path(path).name, "failed", "", str(res)))
                else:
                    self.results[path] = (res.text, res.confidence)
                    self.tree.item(path, values=(Path(path).name, "done", f"{res.confidence:.0%}", res.text.replace("\n", " / ")))
                    if self.app.settings.save_history and res.text:
                        self.app.db.add(image_path=path, mode=res.mode, text=res.text, confidence=res.confidence,
                                        quality_score=res.quality.score, num_lines=len(res.lines),
                                        model_name=res.model_name, elapsed_ms=res.elapsed_ms)
                self.progress.set(i / n)
                self.lbl.configure(text=f"Processed {i} of {n}")
        except queue.Empty:
            pass
        if self.busy:
            self.after(100, lambda: self._pump(q, mode))

    def _finish(self) -> None:
        self.busy = False
        self.btn_run.configure(state="normal", text="Run Batch")
        self.lbl.configure(text=f"Finished: {len(self.results)} of {len(self.files)} image(s) recognized.")

    def export_txt(self, path: str | None = None) -> None:
        if not self.results:
            messagebox.showinfo("Export", "No results to export yet.", parent=self)
            return
        path = path or filedialog.asksaveasfilename(parent=self, defaultextension=".txt", initialdir=str(PATHS.exports_dir),
                                                    initialfile="batch_results.txt", filetypes=[("Text file", "*.txt")])
        if path:
            Path(path).write_text("\n\n".join(f"=== {Path(p).name} ===\n{t}" for p, (t, _) in self.results.items()) + "\n",
                                  encoding="utf-8")

    def export_csv(self, path: str | None = None) -> None:
        if not self.results:
            messagebox.showinfo("Export", "No results to export yet.", parent=self)
            return
        path = path or filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialdir=str(PATHS.exports_dir),
                                                    initialfile="batch_results.csv", filetypes=[("CSV", "*.csv")])
        if path:
            with open(path, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "confidence", "text"])
                for p, (t, c) in self.results.items():
                    w.writerow([p, f"{c:.4f}", t])
