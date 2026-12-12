"""Recognize page: upload / camera -> preview -> preprocessing -> recognition -> edit / copy / save."""
from __future__ import annotations

import csv
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np

from handwriting_ai.config import PATHS
from handwriting_ai.preprocessing import (PreprocessOptions, SUPPORTED_EXTENSIONS, load_image, preprocess_image,
                                          save_image)
from handwriting_ai.recognition.engine import RecognitionResult

from ..camera import CameraWindow
from ..widgets import Card, confidence_color, heading, quality_color, to_ctk_image

IMG_W, IMG_H = 640, 330
MODE_LABELS = {"Text lines": "text", "Digits": "digit", "Characters": "character"}


class RecognizePage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.path: str | None = None
        self.image: np.ndarray | None = None
        self.result: RecognitionResult | None = None
        self.pre = None
        self.record_id: int | None = None
        self.busy = False
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)
        heading(self, "Recognize Handwriting", "Open a photo or scan, choose what to read, and press Recognize.") \
            .grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        self._build_left()
        self._build_right()

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> None:
        left = Card(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        top = ctk.CTkFrame(left, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 6))
        ctk.CTkButton(top, text="Upload Image", width=120, command=self.choose_file).pack(side="left")
        ctk.CTkButton(top, text="Camera", width=90, fg_color="#475569", hover_color="#334155",
                      command=self.open_camera).pack(side="left", padx=8)
        self.mode_var = ctk.StringVar(value=next(k for k, v in MODE_LABELS.items() if v == self.app.settings.default_mode))
        ctk.CTkSegmentedButton(top, values=list(MODE_LABELS), variable=self.mode_var).pack(side="left", padx=8)
        self.btn_recognize = ctk.CTkButton(top, text="Recognize", width=130, fg_color="#16a34a", hover_color="#15803d",
                                           font=ctk.CTkFont(weight="bold"), command=self.recognize)
        self.btn_recognize.pack(side="right")

        opts = ctk.CTkFrame(left, fg_color="transparent")
        opts.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 6))
        s = self.app.settings
        self.v_bg = ctk.BooleanVar(value=s.remove_background)
        self.v_dn = ctk.BooleanVar(value=s.denoise)
        self.v_en = ctk.BooleanVar(value=s.enhance)
        self.v_ds = ctk.BooleanVar(value=s.deskew)
        for text, var in (("Remove shadows", self.v_bg), ("Denoise", self.v_dn), ("Enhance", self.v_en), ("Deskew", self.v_ds)):
            ctk.CTkCheckBox(opts, text=text, variable=var, width=20, checkbox_width=18, checkbox_height=18) \
                .pack(side="left", padx=(0, 12))
        self.v_bin = ctk.StringVar(value=s.binarization)
        ctk.CTkOptionMenu(opts, values=["otsu", "adaptive", "none"], variable=self.v_bin, width=100).pack(side="left")
        ctk.CTkButton(opts, text="Preview steps", width=120, fg_color="#475569", hover_color="#334155",
                      command=self.preview_preprocessing).pack(side="right")

        self.tabs = ctk.CTkTabview(left)
        self.tabs.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 14))
        self.img_labels: dict[str, ctk.CTkLabel] = {}
        for name in ("Original", "Processed", "Detected lines"):
            tab = self.tabs.add(name)
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)
            lab = ctk.CTkLabel(tab, text="No image yet.\nUse 'Upload Image' or 'Camera'." if name == "Original" else "")
            lab.grid(row=0, column=0, sticky="nsew")
            self.img_labels[name] = lab
        self.step_var = ctk.StringVar(value="final")
        self.step_menu = ctk.CTkOptionMenu(self.tabs.tab("Processed"), values=["final"], variable=self.step_var,
                                           width=170, command=lambda _: self._show_step())
        self.step_menu.grid(row=1, column=0, sticky="e", pady=(4, 0))

    def _build_right(self) -> None:
        right = Card(self)
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(5, weight=1)
        self.lbl_file = ctk.CTkLabel(right, text="No image loaded", anchor="w", text_color=("gray35", "gray70"))
        self.lbl_file.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 0))
        self.lbl_quality = ctk.CTkLabel(right, text="Image quality: -", anchor="w", justify="left", wraplength=420)
        self.lbl_quality.grid(row=1, column=0, sticky="ew", padx=16, pady=(8, 0))
        conf = ctk.CTkFrame(right, fg_color="transparent")
        conf.grid(row=2, column=0, sticky="ew", padx=16, pady=(8, 0))
        conf.grid_columnconfigure(0, weight=1)
        self.conf_bar = ctk.CTkProgressBar(conf)
        self.conf_bar.set(0)
        self.conf_bar.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.lbl_conf = ctk.CTkLabel(conf, text="Confidence: -", width=130, anchor="e")
        self.lbl_conf.grid(row=0, column=1)
        self.lbl_warn = ctk.CTkLabel(right, text="", anchor="w", justify="left", wraplength=420, text_color="#f59e0b")
        self.lbl_warn.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 0))
        ctk.CTkLabel(right, text="Recognized text (editable - orange = low confidence)", anchor="w",
                     font=ctk.CTkFont(weight="bold")).grid(row=4, column=0, sticky="sw", padx=16, pady=(8, 0))
        self.editor = ctk.CTkTextbox(right, wrap="word", font=ctk.CTkFont(size=15))
        self.editor.grid(row=5, column=0, sticky="nsew", padx=16, pady=(6, 8))
        self.editor.tag_config("low", foreground="#f59e0b")
        btns = ctk.CTkFrame(right, fg_color="transparent")
        btns.grid(row=6, column=0, sticky="ew", padx=16, pady=(0, 6))
        ctk.CTkButton(btns, text="Copy Text", width=100, command=self.copy_text).pack(side="left")
        ctk.CTkButton(btns, text="Download TXT", width=110, command=self.save_txt).pack(side="left", padx=6)
        ctk.CTkButton(btns, text="Save Correction", width=120, fg_color="#7c3aed", hover_color="#6d28d9",
                      command=self.save_correction).pack(side="left")
        ctk.CTkButton(btns, text="Clear", width=60, fg_color="gray40", command=self.clear_text).pack(side="right")
        self.lbl_info = ctk.CTkLabel(right, text="", anchor="w", text_color=("gray35", "gray70"), wraplength=420,
                                     justify="left")
        self.lbl_info.grid(row=7, column=0, sticky="ew", padx=16, pady=(0, 12))

    # ------------------------------------------------------------------ loading images
    def on_show(self) -> None:
        pass

    def choose_file(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)
        path = filedialog.askopenfilename(parent=self, title="Select a handwritten image",
                                          filetypes=[("Images", exts), ("All files", "*.*")])
        if path:
            self.load_path(path)

    def open_camera(self) -> None:
        CameraWindow(self.app, self.app.settings.camera_index, self.load_path)

    def load_path(self, path: str) -> None:
        try:
            img = load_image(path)
        except Exception as exc:
            self.app.show_error(exc, "Cannot open image")
            return
        self.path, self.image = str(path), img
        self.result, self.pre, self.record_id = None, None, None
        self.lbl_file.configure(text=f"{Path(path).name}   ({img.shape[1]}x{img.shape[0]} px)")
        self._set_image("Original", img)
        for n in ("Processed", "Detected lines"):
            self.img_labels[n].configure(image=None, text="Press 'Preview preprocessing' or 'Recognize'.")
        self.clear_text()
        self.conf_bar.set(0)
        self.lbl_conf.configure(text="Confidence: -")
        self.lbl_warn.configure(text="")
        self.preview_preprocessing(quiet=True)
        self.tabs.set("Original")

    def _set_image(self, tab: str, arr: np.ndarray) -> None:
        w = max(self.tabs.winfo_width() - 40, 300) if self.tabs.winfo_width() > 50 else IMG_W
        h = max(self.tabs.winfo_height() - 90, 150) if self.tabs.winfo_height() > 50 else IMG_H
        img = to_ctk_image(arr, w, h)
        self.img_labels[tab].configure(image=img, text="")
        self.img_labels[tab].image = img

    # ------------------------------------------------------------------ preprocessing
    def options(self) -> PreprocessOptions:
        return PreprocessOptions(denoise=self.v_dn.get(), enhance=self.v_en.get(), remove_background=self.v_bg.get(),
                                 binarization=self.v_bin.get(), deskew=self.v_ds.get())

    def preview_preprocessing(self, quiet: bool = False) -> None:
        if self.image is None:
            if not quiet:
                messagebox.showinfo("Preprocessing", "Please open an image first.", parent=self)
            return
        try:
            self.pre = preprocess_image(self.image, self.options())
        except Exception as exc:
            self.app.show_error(exc, "Preprocessing failed")
            return
        self._show_preprocess(self.pre)
        self.tabs.set("Processed")

    def _show_preprocess(self, pre) -> None:
        names = ["final"] + list(pre.steps.keys())
        self.step_menu.configure(values=names)
        self.step_var.set("final")
        self._show_step()
        q = pre.quality
        self.lbl_quality.configure(text=q.summary() + (f"\nSkew corrected: {pre.skew_angle:+.1f} deg" if pre.skew_angle else ""),
                                   text_color=quality_color(q.level))

    def _show_step(self) -> None:
        if self.pre is None:
            return
        name = self.step_var.get()
        self._set_image("Processed", self.pre.ink if name == "final" else self.pre.steps[name])

    # ------------------------------------------------------------------ recognition
    def recognize(self) -> None:
        if self.busy:
            return
        if self.image is None:
            messagebox.showinfo("Recognize", "Please open an image or capture one with the camera first.", parent=self)
            return
        mode = MODE_LABELS[self.mode_var.get()]
        opts, img, path = self.options(), self.image, self.path
        self.busy = True
        self.btn_recognize.configure(state="disabled", text="Recognizing...")
        self.app.set_status("Recognizing...")
        self.app.async_runner.run(lambda: self.app.engine.recognize(img, mode, opts),
                                  lambda r: self._done(r, path), self._failed)

    def _failed(self, exc) -> None:
        self.busy = False
        self.btn_recognize.configure(state="normal", text="Recognize")
        self.app.set_status("")
        self.app.show_error(exc, "Recognition failed")

    def _done(self, res: RecognitionResult, path: str | None) -> None:
        self.busy = False
        self.btn_recognize.configure(state="normal", text="Recognize")
        self.app.set_status(f"Done in {res.elapsed_ms:.0f} ms")
        self.result, self.pre = res, res.preprocess
        self._show_preprocess(res.preprocess)
        boxed = cv2.cvtColor(res.preprocess.ink, cv2.COLOR_GRAY2BGR)
        for i, ln in enumerate(res.lines, 1):
            x0, y0, x1, y1 = ln.bbox
            cv2.rectangle(boxed, (x0, y0), (x1, y1), (0, 200, 90), 2)
            cv2.putText(boxed, str(i), (x0 + 3, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        self._set_image("Detected lines", boxed)
        self._fill_editor(res)
        self.conf_bar.set(res.confidence)
        self.conf_bar.configure(progress_color=confidence_color(res.confidence))
        self.lbl_conf.configure(text=f"Confidence: {res.confidence:.0%}", text_color=confidence_color(res.confidence))
        self.lbl_warn.configure(text="\n".join(w for w in res.warnings if w not in res.quality.warnings))
        self.lbl_info.configure(text=f"{len(res.lines)} line(s) | model: {res.model_name} | {res.elapsed_ms:.0f} ms")
        self.tabs.set("Detected lines")
        self.record_id = None
        if self.app.settings.save_history and res.text:
            self.record_id = self.app.db.add(image_path=path or "", mode=res.mode, text=res.text,
                                             confidence=res.confidence, quality_score=res.quality.score,
                                             num_lines=len(res.lines), model_name=res.model_name,
                                             elapsed_ms=res.elapsed_ms)

    def _fill_editor(self, res: RecognitionResult) -> None:
        self.editor.delete("1.0", "end")
        thr = self.app.settings.low_confidence_threshold
        for li, ln in enumerate(res.lines):
            for ci, ch in enumerate(ln.text):
                c = ln.char_confidences[ci] if ci < len(ln.char_confidences) else 1.0
                self.editor.insert("end", ch, "low" if (c < thr and ch.strip()) else ())
            if li < len(res.lines) - 1:
                self.editor.insert("end", "\n")

    # ------------------------------------------------------------------ text actions
    def text(self) -> str:
        return self.editor.get("1.0", "end").rstrip("\n")

    def clear_text(self) -> None:
        self.editor.delete("1.0", "end")

    def copy_text(self) -> None:
        t = self.text()
        if not t:
            messagebox.showinfo("Copy", "There is no text to copy.", parent=self)
            return
        self.clipboard_clear()
        self.clipboard_append(t)
        self.app.set_status("Text copied to clipboard")

    def save_txt(self, path: str | None = None) -> str | None:
        t = self.text()
        if not t:
            messagebox.showinfo("Download", "There is no text to save.", parent=self)
            return None
        path = path or filedialog.asksaveasfilename(parent=self, defaultextension=".txt", filetypes=[("Text file", "*.txt")],
                                                    initialdir=str(PATHS.exports_dir), initialfile="recognized_text.txt")
        if not path:
            return None
        try:
            Path(path).write_text(t + "\n", encoding="utf-8")
        except OSError as exc:
            self.app.show_error(exc, "Could not save file")
            return None
        self.app.set_status(f"Saved {Path(path).name}")
        return path

    def save_correction(self) -> None:
        """Store the user's corrected text in the history and as a labelled sample for future fine-tuning."""
        t = self.text()
        if self.result is None or not t:
            messagebox.showinfo("Correction", "Recognize an image first, then edit the text.", parent=self)
            return
        if self.record_id is not None:
            self.app.db.update_correction(self.record_id, t)
        d = PATHS.corrections_dir
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        new_lines = t.split("\n")
        rows = []
        if len(new_lines) == len(self.result.lines):
            for i, (ln, txt) in enumerate(zip(self.result.lines, new_lines)):
                crop = ln.bbox
                f = d / f"{stamp}_{i}.png"
                save_image(f, self.result.preprocess.ink[crop[1]:crop[3], crop[0]:crop[2]])
                rows.append((f.name, txt))
        else:
            f = d / f"{stamp}.png"
            save_image(f, self.result.preprocess.ink)
            rows.append((f.name, t))
        new_file = not (d / "labels.csv").exists()
        with open(d / "labels.csv", "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["image", "text", "mode"])
            for name, txt in rows:
                w.writerow([name, txt, self.result.mode])
        self.app.set_status("Correction saved")
        messagebox.showinfo("Correction saved", f"Your correction was saved to the history and {len(rows)} labelled "
                                                f"sample(s) were stored in:\n{d}", parent=self)
