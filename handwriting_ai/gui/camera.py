"""Camera capture window (OpenCV VideoCapture)."""
from __future__ import annotations

import time
from tkinter import messagebox
from typing import Callable

import customtkinter as ctk
import cv2
import numpy as np

from handwriting_ai.config import PATHS
from handwriting_ai.preprocessing.image_ops import save_image

from .widgets import to_ctk_image


class CameraWindow(ctk.CTkToplevel):
    def __init__(self, master, camera_index: int, on_capture: Callable[[str], None]):
        super().__init__(master)
        self.title("Camera Capture")
        self.geometry("720x600")
        self.on_capture = on_capture
        self.frame: np.ndarray | None = None
        self.cap = cv2.VideoCapture(camera_index)
        self.running = False
        self.preview = ctk.CTkLabel(self, text="Opening camera...", width=680, height=480)
        self.preview.pack(padx=16, pady=16, expand=True, fill="both")
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(pady=(0, 16))
        self.btn = ctk.CTkButton(row, text="Capture", command=self.capture, state="disabled")
        self.btn.pack(side="left", padx=6)
        ctk.CTkButton(row, text="Close", fg_color="gray40", command=self.close).pack(side="left", padx=6)
        ctk.CTkLabel(self, text="Tip: place the paper flat, use good light and fill the frame with the writing.",
                     text_color=("gray35", "gray70")).pack(pady=(0, 10))
        self.protocol("WM_DELETE_WINDOW", self.close)
        if not self.cap.isOpened():
            self.preview.configure(text=f"Camera {camera_index} is not available.\n"
                                        "Check that it is connected and not used by another program, "
                                        "or change the camera index in Settings.")
            return
        self.running = True
        self.btn.configure(state="normal")
        self.after(30, self._tick)

    def _tick(self) -> None:
        if not self.running:
            return
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            img = to_ctk_image(frame, 680, 480)
            self.preview.configure(image=img, text="")
            self.preview.image = img
        self.after(33, self._tick)

    def capture(self) -> None:
        if self.frame is None:
            messagebox.showwarning("Camera", "No frame received yet.", parent=self)
            return
        d = PATHS.user_dir / "captures"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
        save_image(path, self.frame)
        self.close()
        self.on_capture(str(path))

    def close(self) -> None:
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.destroy()
