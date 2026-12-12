"""Settings page."""
from __future__ import annotations

import customtkinter as ctk

from handwriting_ai.config import Settings

from ..widgets import Card, heading


class SettingsPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.grid_columnconfigure(0, weight=1)
        heading(self, "Settings", "Preferences are stored in user_data/settings.json.").grid(row=0, column=0, sticky="w", pady=(0, 10))
        card = Card(self)
        card.grid(row=1, column=0, sticky="nsew")
        card.grid_columnconfigure((0, 1), weight=1)
        s = app.settings
        self.v = {
            "theme": ctk.StringVar(value=s.theme), "device": ctk.StringVar(value=s.device),
            "binarization": ctk.StringVar(value=s.binarization), "default_mode": ctk.StringVar(value=s.default_mode),
            "denoise": ctk.BooleanVar(value=s.denoise), "enhance": ctk.BooleanVar(value=s.enhance),
            "remove_background": ctk.BooleanVar(value=s.remove_background), "deskew": ctk.BooleanVar(value=s.deskew),
            "use_beam_search": ctk.BooleanVar(value=s.use_beam_search), "save_history": ctk.BooleanVar(value=s.save_history),
        }
        r = 0

        def title(text):
            nonlocal r
            ctk.CTkLabel(card, text=text, font=ctk.CTkFont(size=15, weight="bold")).grid(row=r, column=0, columnspan=2, sticky="w", padx=20, pady=(16, 4))
            r += 1

        def line(label, widget):
            nonlocal r
            ctk.CTkLabel(card, text=label, anchor="w").grid(row=r, column=0, sticky="w", padx=20, pady=4)
            widget.grid(row=r, column=1, sticky="w", padx=20, pady=4)
            r += 1

        title("Appearance & hardware")
        line("Theme", ctk.CTkOptionMenu(card, values=["dark", "light", "system"], variable=self.v["theme"], width=160))
        line("Compute device", ctk.CTkOptionMenu(card, values=["auto", "cpu", "cuda"], variable=self.v["device"], width=160))
        title("Preprocessing defaults")
        for key, label in (("remove_background", "Remove shadows / uneven light"), ("denoise", "Denoise"), ("enhance", "Enhance contrast"), ("deskew", "Deskew")):
            line(label, ctk.CTkSwitch(card, text="", variable=self.v[key]))
        line("Binarization", ctk.CTkOptionMenu(card, values=["otsu", "adaptive", "none"], variable=self.v["binarization"], width=160))
        title("Recognition")
        line("Default mode", ctk.CTkOptionMenu(card, values=["text", "digit", "character"], variable=self.v["default_mode"], width=160))
        line("Beam search decoding (slower, text only)", ctk.CTkSwitch(card, text="", variable=self.v["use_beam_search"]))
        self.beam = ctk.CTkEntry(card, width=80)
        self.beam.insert(0, str(s.beam_width))
        line("Beam width", self.beam)
        self.thr = ctk.CTkSlider(card, from_=0.2, to=0.95, width=200)
        self.thr.set(s.low_confidence_threshold)
        line("Low-confidence threshold", self.thr)
        line("Save recognitions to history", ctk.CTkSwitch(card, text="", variable=self.v["save_history"]))
        self.cam = ctk.CTkEntry(card, width=80)
        self.cam.insert(0, str(s.camera_index))
        line("Camera index", self.cam)
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid(row=r, column=0, columnspan=2, sticky="w", padx=20, pady=18)
        ctk.CTkButton(row, text="Save settings", command=self.save).pack(side="left")
        ctk.CTkButton(row, text="Reset to defaults", fg_color="gray40", command=self.reset).pack(side="left", padx=8)
        self.msg = ctk.CTkLabel(row, text="")
        self.msg.pack(side="left", padx=12)

    def save(self) -> None:
        s = self.app.settings
        try:
            s.beam_width = max(2, int(self.beam.get()))
            s.camera_index = max(0, int(self.cam.get()))
        except ValueError:
            self.msg.configure(text="Beam width and camera index must be whole numbers.", text_color="#ef4444")
            return
        for k, var in self.v.items():
            setattr(s, k, var.get())
        s.low_confidence_threshold = round(float(self.thr.get()), 2)
        s.save()
        self.app.apply_theme()
        self.app.engine.reload()
        self.msg.configure(text="Saved.", text_color="#22c55e")

    def reset(self) -> None:
        d = Settings()
        for k, var in self.v.items():
            var.set(getattr(d, k))
        self.beam.delete(0, "end"); self.beam.insert(0, str(d.beam_width))
        self.cam.delete(0, "end"); self.cam.insert(0, str(d.camera_index))
        self.thr.set(d.low_confidence_threshold)
        self.msg.configure(text="Defaults restored - press Save to apply.", text_color="#f59e0b")
