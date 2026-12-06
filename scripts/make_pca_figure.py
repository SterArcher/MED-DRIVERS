"""Article figure: PCA biplot of the exploratory cross-correlation screen.

Reads the loadings and scores written by notebooks/03_1_cross_correlation.ipynb (section 8, PCA)
and redraws them for publication: one panel, readable names, colour plus marker shape per group.
Nothing is recomputed.

Run from the repository root:  python scripts/make_pca_figure.py
Writes outputs/figures_extra/Figure_PCA_biplot.png (300 dpi) and .pdf.
Panel a: stream loadings; panel b: exposure scores (same axes, so directions can be compared).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "outputs/03_1_cross_correlation"
OUT = ROOT / "outputs/figures_extra"

INK, GREY, GRID = "#1f1f1d", "#8a8984", "#e4e3df"
# Group colours of notebook 03_1, plus a marker per group so groups do not rely on colour alone
GROUPS = {
    "respiratory infection": ("#eb6834", "o"),
    "weather": ("#2a78d6", "s"),
    "warnings": ("#eda100", "^"),
    "air quality": ("#1baf7a", "D"),
    "pollen": ("#6250d6", "v"),
    "other": ("#8a8984", "P"),
}
# Unit names as in the manuscript's unit table (KPP = Trauma, Enota za bolezni = High acuity diseases,
# INP = Medicine, HP = Fast track); Medical = High acuity diseases + Medicine
STREAMS = {"all": "All arrivals", "injury": "Trauma", "medical": "Medical",
           "disease": "High acuity diseases", "inp": "Medicine", "fasttrack": "Fast track"}
# Exposures labelled in the figure (the most extreme scores), with readable names and label offsets (points)
LABELS = {
    "det_flu": ("Influenza detections", (6, 0)),
    "flu_index": ("Influenza index", (5, 4)),
    "ari_rate": ("ARI rate", (2, 9)),
    "det_sars": ("SARS-CoV-2 detections", (-4, -10)),
    "ili_rate": ("ILI rate", (5, 0)),
    "sunshine": ("Sunshine", (5, 0)),
    "ma_warn_wind": ("Wind warning", (5, 2)),
    "temp_mean": ("Mean temperature", (5, -3)),
    "precip": ("Precipitation", (5, -4)),
    "cloud": ("Cloud cover", (-5, 0)),
    "wx_storm": ("Storm", (-5, 0)),
}

plt.rcParams.update({"font.size": 8.5, "font.family": "sans-serif", "axes.spines.top": False,
                     "axes.spines.right": False})


def main():
    load = pd.read_csv(IN / "ccf_pca_loadings.csv", index_col=0)
    scores = pd.read_csv(IN / "ccf_pca_scores.csv", index_col=0)
    ve = load["variance explained"]
    L = load.loc[["PC1", "PC2"], list(STREAMS)].T          # streams × PC
    xlab, ylab = f"PC1 ({ve['PC1']:.1%} of variance)", f"PC2 ({ve['PC2']:.1%} of variance)"

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 5.8), gridspec_kw={"width_ratios": [1, 2.2]})
    for ax in (axa, axb):
        ax.axhline(0, color=GREY, lw=0.6, zorder=1)
        ax.axvline(0, color=GREY, lw=0.6, zorder=1)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_aspect("equal")
        ax.set_anchor("N")            # top-align the panels so the a and b titles share one line
        ax.set_xlabel(xlab)
    axa.set_ylabel(ylab)

    # (a) Loadings: one arrow per arrival stream
    axa.set_xlim(-0.2, 1.1)
    axa.set_ylim(-0.55, 0.85)
    for st, (x, y) in L.iterrows():
        axa.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=9,
                                                          shrinkA=0, shrinkB=0), zorder=5)
        axa.annotate(STREAMS[st], (x, y), xytext=(5, 0), textcoords="offset points", fontsize=8,
                     color=INK, ha="left", va="center", zorder=6)
    axa.set_title("a  Arrival streams (loadings)", loc="left", fontsize=10, fontweight="bold")

    # (b) Scores: one point per exposure
    axb.set_xlim(-0.26, 0.47)
    axb.set_ylim(-0.46, 0.3)
    for g, (col, mk) in GROUPS.items():
        sel = scores[scores["group"] == g]
        axb.scatter(sel["PC1"], sel["PC2"], s=30, marker=mk, color=col, edgecolor="white", lw=0.5,
                    label=f"{g[0].upper()}{g[1:]} ({len(sel)})", zorder=3)
    for c, (name, (dx, dy)) in LABELS.items():
        x, y = scores.loc[c, ["PC1", "PC2"]]
        axb.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color="#3d3d3a",
                     ha="left" if dx >= 0 else "right", va="center", zorder=4)
    axb.set_title("b  Exposures (scores)", loc="left", fontsize=10, fontweight="bold")
    # What the directions mean, read off the loadings in (a): PC1 loads positively on every stream,
    # PC2 contrasts trauma (positive) with the medical streams (negative)
    axb.set_xlabel(f"{xlab}   →  higher correlation with all streams")
    axb.set_ylabel(f"←  more with medical streams     {ylab}     more with trauma  →")
    axb.legend(title="Exposure group (n)", loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=7.8, title_fontsize=7.8,
               handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3, alignment="left")

    fig.tight_layout(w_pad=2.5)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure_PCA_biplot.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "Figure_PCA_biplot.png")


if __name__ == "__main__":
    main()
