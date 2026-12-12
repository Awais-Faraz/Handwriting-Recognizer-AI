"""Training curves (matplotlib). Uses the object-oriented API so no GUI backend is needed."""
from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure


def build_history_figure(history: dict, task: str = "digit", dark: bool = False, figsize=(8, 3.2)) -> Figure:
    """Two panels: loss (train / val) and the task metric (accuracy, or CER/WER for text)."""
    fig = Figure(figsize=figsize, dpi=100)
    bg, fg, grid = ("#1f2330", "#e6e8ef", "#3a4054") if dark else ("#ffffff", "#222222", "#dddddd")
    fig.patch.set_facecolor(bg)
    ax1, ax2 = fig.subplots(1, 2)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg, labelsize=8)
        for s in ax.spines.values():
            s.set_color(grid)
        ax.grid(True, color=grid, linewidth=0.6)
        ax.xaxis.label.set_color(fg)
        ax.yaxis.label.set_color(fg)
        ax.title.set_color(fg)
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    ax1.set_title("Loss", fontsize=10)
    ax1.set_xlabel("epoch", fontsize=8)
    if epochs:
        ax1.plot(epochs, history["train_loss"], "-o", ms=3, color="#4c9aff", label="train")
        if history.get("val_loss"):
            ax1.plot(epochs[:len(history["val_loss"])], history["val_loss"], "-o", ms=3, color="#ff8a4c", label="validation")
        leg = ax1.legend(fontsize=8, facecolor=bg, edgecolor=grid)
        for t in leg.get_texts():
            t.set_color(fg)
    if task == "text":
        ax2.set_title("Error rates (validation)", fontsize=10)
        if history.get("val_cer"):
            ax2.plot(epochs[:len(history["val_cer"])], [v * 100 for v in history["val_cer"]], "-o", ms=3, color="#ff5c8a", label="CER %")
        if history.get("val_wer"):
            ax2.plot(epochs[:len(history["val_wer"])], [v * 100 for v in history["val_wer"]], "-o", ms=3, color="#b48cff", label="WER %")
        ax2.set_xlabel("epoch", fontsize=8)
        if history.get("val_cer"):
            leg = ax2.legend(fontsize=8, facecolor=bg, edgecolor=grid)
            for t in leg.get_texts():
                t.set_color(fg)
    else:
        ax2.set_title("Accuracy", fontsize=10)
        if history.get("train_acc"):
            ax2.plot(epochs[:len(history["train_acc"])], [v * 100 for v in history["train_acc"]], "-o", ms=3, color="#4c9aff", label="train %")
        if history.get("val_acc"):
            ax2.plot(epochs[:len(history["val_acc"])], [v * 100 for v in history["val_acc"]], "-o", ms=3, color="#3ddc97", label="validation %")
        ax2.set_xlabel("epoch", fontsize=8)
        if history.get("val_acc"):
            leg = ax2.legend(fontsize=8, facecolor=bg, edgecolor=grid)
            for t in leg.get_texts():
                t.set_color(fg)
    fig.tight_layout()
    return fig


def save_history_plot(history: dict, path: str | Path, task: str = "digit") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = build_history_figure(history, task)
    fig.savefig(path)
    return path
