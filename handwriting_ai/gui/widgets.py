"""Small reusable GUI helpers."""
from __future__ import annotations

import queue
import threading
from tkinter import ttk
from typing import Callable

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from handwriting_ai.preprocessing.image_ops import ensure_bgr, fit_to_box

ACCENT = "#3b82f6"
GOOD, WARN, BAD = "#22c55e", "#f59e0b", "#ef4444"


def to_ctk_image(arr: np.ndarray, max_w: int, max_h: int) -> ctk.CTkImage:
    """numpy image (gray or BGR) -> CTkImage scaled down to fit the box."""
    arr = fit_to_box(ensure_bgr(arr), max_w, max_h)
    pil = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    return ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)


def confidence_color(conf: float) -> str:
    return GOOD if conf >= 0.85 else WARN if conf >= 0.6 else BAD


def quality_color(level: str) -> str:
    return {"good": GOOD, "fair": WARN}.get(level, BAD)


class Card(ctk.CTkFrame):
    def __init__(self, master, **kw):
        kw.setdefault("corner_radius", 12)
        super().__init__(master, **kw)


class StatCard(Card):
    def __init__(self, master, title: str, value: str = "-", color: str | None = None):
        super().__init__(master)
        self.title = ctk.CTkLabel(self, text=title, font=ctk.CTkFont(size=12), text_color=("gray35", "gray70"))
        self.title.pack(anchor="w", padx=16, pady=(12, 0))
        self.value = ctk.CTkLabel(self, text=value, font=ctk.CTkFont(size=26, weight="bold"),
                                  text_color=color or ("gray10", "gray95"))
        self.value.pack(anchor="w", padx=16, pady=(0, 12))

    def set(self, value: str, color: str | None = None) -> None:
        self.value.configure(text=value)
        if color:
            self.value.configure(text_color=color)


def heading(master, text: str, sub: str = "") -> ctk.CTkFrame:
    f = ctk.CTkFrame(master, fg_color="transparent")
    ctk.CTkLabel(f, text=text, font=ctk.CTkFont(size=24, weight="bold")).pack(anchor="w")
    if sub:
        ctk.CTkLabel(f, text=sub, text_color=("gray35", "gray70")).pack(anchor="w")
    return f


def style_treeview(dark: bool) -> None:
    st = ttk.Style()
    st.theme_use("clam")
    bg, fg, sel, head = ("#2b2f3b", "#e6e8ef", "#3b82f6", "#1f2330") if dark else ("#ffffff", "#1f2330", "#3b82f6", "#e5e7eb")
    st.configure("HWR.Treeview", background=bg, foreground=fg, fieldbackground=bg, borderwidth=0, rowheight=28,
                 font=("TkDefaultFont", 10))
    st.configure("HWR.Treeview.Heading", background=head, foreground=fg, relief="flat", font=("TkDefaultFont", 10, "bold"))
    st.map("HWR.Treeview", background=[("selected", sel)], foreground=[("selected", "#ffffff")])


def make_tree(master, columns: list[tuple[str, str, int]], height: int = 10) -> ttk.Treeview:
    """columns: (id, heading, width)."""
    tree = ttk.Treeview(master, columns=[c[0] for c in columns], show="headings", height=height,
                        style="HWR.Treeview", selectmode="browse")
    for cid, head, w in columns:
        tree.heading(cid, text=head)
        tree.column(cid, width=w, anchor="w")
    return tree


def tree_with_scroll(master, columns, height=10) -> tuple[ctk.CTkFrame, ttk.Treeview]:
    frame = ctk.CTkFrame(master, fg_color="transparent")
    tree = make_tree(frame, columns, height)
    sb = ctk.CTkScrollbar(frame, command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    return frame, tree


class AsyncRunner:
    """Run a function in a worker thread and deliver the result on the Tk main thread."""

    def __init__(self, tk_widget):
        self.w = tk_widget

    def run(self, fn: Callable, on_done: Callable, on_error: Callable | None = None) -> None:
        q: queue.Queue = queue.Queue()

        def work():
            try:
                q.put(("ok", fn()))
            except Exception as exc:          # delivered to the GUI thread
                q.put(("err", exc))

        threading.Thread(target=work, daemon=True).start()

        def poll():
            try:
                kind, val = q.get_nowait()
            except queue.Empty:
                self.w.after(60, poll)
                return
            if kind == "ok":
                on_done(val)
            elif on_error:
                on_error(val)

        self.w.after(60, poll)
