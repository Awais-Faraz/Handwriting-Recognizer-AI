"""Recognition history with search, correction, export."""
from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from handwriting_ai.config import PATHS

from ..widgets import Card, heading, tree_with_scroll


class HistoryPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.selected: int | None = None
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(2, weight=1)
        heading(self, "Recognition History", "Every recognition is stored locally in a SQLite database.") \
            .grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.search = ctk.CTkEntry(bar, placeholder_text="Search text or file name...", width=320)
        self.search.pack(side="left")
        self.search.bind("<Return>", lambda e: self.refresh())
        ctk.CTkButton(bar, text="Search", width=80, command=self.refresh).pack(side="left", padx=8)
        ctk.CTkButton(bar, text="Clear all", width=80, fg_color="#b91c1c", hover_color="#991b1b", command=self.clear_all).pack(side="right")
        ctk.CTkButton(bar, text="Export CSV", width=100, fg_color="#475569", command=self.export_csv).pack(side="right", padx=8)
        left = Card(self)
        left.grid(row=2, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        frame, self.tree = tree_with_scroll(left, [("id", "#", 45), ("date", "Date", 130), ("mode", "Mode", 70),
                                                   ("conf", "Conf.", 60), ("text", "Text", 300)], 16)
        frame.grid(sticky="nsew", padx=12, pady=12)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        right = Card(self)
        right.grid(row=2, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(2, weight=1)
        self.lbl_meta = ctk.CTkLabel(right, text="Select an entry.", anchor="w", justify="left", wraplength=380,
                                     text_color=("gray35", "gray70"))
        self.lbl_meta.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 4))
        ctk.CTkLabel(right, text="Text (edit to correct)", anchor="w", font=ctk.CTkFont(weight="bold")).grid(row=1, column=0, sticky="w", padx=14)
        self.editor = ctk.CTkTextbox(right, wrap="word", font=ctk.CTkFont(size=14))
        self.editor.grid(row=2, column=0, sticky="nsew", padx=14, pady=6)
        row = ctk.CTkFrame(right, fg_color="transparent")
        row.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 14))
        ctk.CTkButton(row, text="Save correction", width=120, fg_color="#7c3aed", command=self.save_correction).pack(side="left")
        ctk.CTkButton(row, text="Copy", width=60, command=self.copy).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Open image", width=90, fg_color="#475569", command=self.open_image).pack(side="left")
        ctk.CTkButton(row, text="Delete", width=70, fg_color="#b91c1c", hover_color="#991b1b", command=self.delete).pack(side="right")

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for r in self.app.db.list(self.search.get().strip(), limit=500):
            mark = " (edited)" if r.corrected_text is not None else ""
            self.tree.insert("", "end", iid=str(r.id), values=(r.id, r.created_at, r.mode, f"{r.confidence:.0%}",
                                                               r.final_text.replace("\n", " / ")[:120] + mark))

    def on_select(self, _=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        r = self.app.db.get(int(sel[0]))
        if not r:
            return
        self.selected = r.id
        self.lbl_meta.configure(text=f"#{r.id}  |  {r.created_at}\n{Path(r.image_path).name or '(no file)'}\n"
                                     f"mode: {r.mode} | confidence {r.confidence:.0%} | quality {r.quality_score}/100 | "
                                     f"{r.num_lines} line(s) | model {r.model_name}")
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", r.final_text)

    def save_correction(self) -> None:
        if self.selected is None:
            return
        self.app.db.update_correction(self.selected, self.editor.get("1.0", "end").rstrip("\n"))
        self.refresh()
        self.app.set_status("Correction saved")

    def copy(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.editor.get("1.0", "end").rstrip("\n"))

    def open_image(self) -> None:
        if self.selected is None:
            return
        r = self.app.db.get(self.selected)
        if r and r.image_path and Path(r.image_path).exists():
            self.app.open_in_recognize(r.image_path)
        else:
            messagebox.showinfo("Open image", "The original image file no longer exists.", parent=self)

    def delete(self) -> None:
        if self.selected is not None and messagebox.askyesno("Delete", "Delete this history entry?", parent=self):
            self.app.db.delete(self.selected)
            self.selected = None
            self.editor.delete("1.0", "end")
            self.refresh()

    def clear_all(self) -> None:
        if messagebox.askyesno("Clear history", "Delete ALL history entries? This cannot be undone.", parent=self):
            self.app.db.clear()
            self.refresh()

    def export_csv(self, path: str | None = None) -> None:
        path = path or filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialdir=str(PATHS.exports_dir),
                                                    initialfile="history.csv", filetypes=[("CSV", "*.csv")])
        if path:
            self.app.db.export_csv(path)
            self.app.set_status(f"Exported {Path(path).name}")
