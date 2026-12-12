"""Main application window."""
from __future__ import annotations

import logging
import traceback
from tkinter import messagebox

import customtkinter as ctk

from handwriting_ai import __app_name__, __version__
from handwriting_ai.config import PATHS, Settings
from handwriting_ai.database import HistoryDB
from handwriting_ai.recognition import RecognitionEngine

from .pages.batch import BatchPage
from .pages.dashboard import DashboardPage
from .pages.history import HistoryPage
from .pages.models_page import ModelsPage
from .pages.recognize import RecognizePage
from .pages.settings_page import SettingsPage
from .pages.training import TrainingPage
from .widgets import AsyncRunner, style_treeview

log = logging.getLogger(__name__)

NAV = [("dashboard", "Dashboard", DashboardPage), ("recognize", "Recognize", RecognizePage),
       ("batch", "Batch Recognition", BatchPage), ("history", "History", HistoryPage),
       ("models", "Model Information", ModelsPage), ("training", "Training Dashboard", TrainingPage),
       ("settings", "Settings", SettingsPage)]


class App(ctk.CTk):
    def __init__(self, settings: Settings | None = None, engine: RecognitionEngine | None = None,
                 db: HistoryDB | None = None):
        PATHS.ensure()
        self.settings = settings or Settings.load()
        ctk.set_appearance_mode(self.settings.theme)
        ctk.set_default_color_theme("blue")
        super().__init__()
        self.title(f"{__app_name__}")
        self.geometry("1320x820")
        self.minsize(1120, 720)
        self.engine = engine or RecognitionEngine(self.settings)
        self.db = db or HistoryDB()
        self.async_runner = AsyncRunner(self)
        self.apply_theme()

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=(0, 14), pady=14)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)
        self.pages: dict[str, ctk.CTkFrame] = {}
        for key, _, cls in NAV:
            page = cls(self.content, self)
            page.grid(row=0, column=0, sticky="nsew")
            self.pages[key] = page
        self.current = ""
        self.show_page("dashboard")
        self.report_callback_exception = self._on_tk_error

    # ------------------------------------------------------------------ helpers
    def apply_theme(self) -> None:
        ctk.set_appearance_mode(self.settings.theme)
        style_treeview(ctk.get_appearance_mode() == "Dark")

    @property
    def is_dark(self) -> bool:
        return ctk.get_appearance_mode() == "Dark"

    def _build_sidebar(self) -> None:
        sb = ctk.CTkFrame(self, width=220, corner_radius=0)
        sb.grid(row=0, column=0, sticky="nsw")
        sb.grid_propagate(False)
        ctk.CTkLabel(sb, text="Handwriting\nRecognizer AI", font=ctk.CTkFont(size=20, weight="bold"),
                     justify="left").pack(anchor="w", padx=20, pady=(24, 4))
        ctk.CTkLabel(sb, text=f"v{__version__}  -  PyTorch", text_color=("gray35", "gray65")).pack(anchor="w", padx=20)
        ctk.CTkFrame(sb, height=1, fg_color=("gray75", "gray30")).pack(fill="x", padx=16, pady=16)
        self.nav_buttons: dict[str, ctk.CTkButton] = {}
        for key, label, _ in NAV:
            b = ctk.CTkButton(sb, text=label, anchor="w", height=38, corner_radius=8, fg_color="transparent",
                              text_color=("gray10", "gray90"), hover_color=("gray80", "gray28"),
                              command=lambda k=key: self.show_page(k))
            b.pack(fill="x", padx=12, pady=2)
            self.nav_buttons[key] = b
        self.status = ctk.CTkLabel(sb, text="", wraplength=190, justify="left", text_color=("gray35", "gray65"),
                                   font=ctk.CTkFont(size=11))
        self.status.pack(side="bottom", anchor="w", padx=16, pady=14)

    def show_page(self, key: str) -> None:
        for k, b in self.nav_buttons.items():
            b.configure(fg_color=("#3b82f6", "#2563eb") if k == key else "transparent",
                        text_color="white" if k == key else ("gray10", "gray90"))
        page = self.pages[key]
        page.tkraise()
        self.current = key
        if hasattr(page, "on_show"):
            page.on_show()

    def set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def show_error(self, exc: BaseException | str, title: str = "Something went wrong") -> None:
        msg = str(exc)
        if not isinstance(exc, str):
            log.error("GUI error: %s", "".join(traceback.format_exception(exc)))
        messagebox.showerror(title, msg, parent=self)

    def _on_tk_error(self, exc_type, exc, tb) -> None:
        log.error("Unhandled GUI exception", exc_info=(exc_type, exc, tb))
        self.show_error(exc)

    def open_in_recognize(self, path: str) -> None:
        self.show_page("recognize")
        self.pages["recognize"].load_path(path)


def run() -> None:
    from handwriting_ai.utils.logging_utils import setup_logging
    setup_logging()
    App().mainloop()
