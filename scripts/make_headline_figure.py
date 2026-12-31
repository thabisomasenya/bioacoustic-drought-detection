"""Headline README figure: pooled out-of-fold ROC-AUC with plant-level 95% intervals.

Reads artifacts/comparison/cv_comparison.csv, so it needs no audio and no TensorFlow.
Run from the repository root: python scripts/make_headline_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SOURCE = Path("artifacts/comparison/cv_comparison.csv")
TARGET = Path("artifacts/comparison/headline_auc.png")
LABELS = {
    "cnn1d_aug": "1D CNN on raw sound\n+ noise training",
    "cnn1d_noaug": "1D CNN on raw sound",
    "cnn2d_mel_aug": "2D CNN on spectrogram\n+ noise training",
    "lstm_mel_aug": "LSTM on spectrogram\n+ noise training",
}
INK, MUTED, GRID, ACCENT, SURFACE = "#0b0b0b", "#6b6a66", "#e4e3df", "#2a78d6", "#ffffff"


def main() -> None:
    cv = pd.read_csv(SOURCE, index_col=0).loc[list(LABELS)]
    fig, ax = plt.subplots(figsize=(9, 4.3), dpi=160, facecolor=SURFACE)
    for y, (name, row) in enumerate(cv.iloc[::-1].iterrows()):
        colour = ACCENT if name == "cnn1d_aug" else MUTED
        low, mid, high = row["oof_roc_auc_ci_low"], row["oof_roc_auc"], row["oof_roc_auc_ci_high"]
        ax.plot([low, high], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.scatter(mid, y, s=80, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(high + 0.008, y, f"{mid:.2f}  ({low:.2f}–{high:.2f})", va="center", color=INK, fontsize=10)
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.text(0.505, len(cv) - 0.42, "guessing", color=MUTED, fontsize=9.5, va="center")
    ax.set_yticks(range(len(cv)), [LABELS[n] for n in cv.index[::-1]], fontsize=10, color=INK)
    ax.set_xlim(0.48, 0.95)
    ax.set_ylim(-0.5, len(cv) - 0.2)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("ROC-AUC on plants the model never trained on (95% interval)", color=MUTED, fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Every model beats guessing, but their intervals overlap", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(TARGET, facecolor=SURFACE)


if __name__ == "__main__":
    main()
