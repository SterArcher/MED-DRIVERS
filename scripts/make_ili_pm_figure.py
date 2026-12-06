"""Main-text figures: ILI, PM10 and PM2.5 and (1) medical arrivals, (2) trauma arrivals (negative control).

Redraws the cumulative exposure-response of the linear DLNM models of notebooks/03_2_dlnm.ipynb: one panel per
exposure, all panels of both figures on the same relative-risk axis so medical and trauma can be compared.
The models are linear in the exposure, so the cumulative curve is the reported contrast scaled along the exposure
axis: log RR(x) = log RR_contrast * (z(x) - z_ref) / (z_contrast - z_ref), and the CI scales the same way
(z = log(1 + x) for ILI, x for PM). This reproduces the curves in dose_response.csv to < 0.001 and also gives the
ILI -> trauma curve, which the notebook does not save. Nothing is refitted.

One figure, two rows:
  top (a-c)     medical arrivals, primary models (primary_results.csv): sqrt(kappa)-widened 95% CI, calibrated Holm p
  bottom (d-f)  trauma arrivals (KPP), negative-control outcome (negative_controls.csv): nominal 95% CI, nominal p

Grey dashed: exploratory natural spline (notebook §14, dose_response.csv).

Run from the repository root:  python scripts/make_ili_pm_figure.py
Writes outputs/figures_extra/Figure_ILI_PM_medical_trauma.png (300 dpi) and .pdf.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "outputs/03_2_dlnm"
OUT = ROOT / "outputs/figures_extra"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GREY, GRID, HIST = "#1f1f1d", "#52514e", "#8a8984", "#e4e3df", "#dcdbd6"
BLUE, BLUE_BAND = "#2a78d6", "#cfe0f6"
YLIM = (0.80, 1.36)  # shared by every panel of both figures, log scale
YTICKS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]

plt.rcParams.update({
    "font.size": 8.5, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})

# key, title, panel column, x label, contrast label, lags, medical curve name (dose_response.csv)
EXPOSURES = [
    ("ILI", "Influenza-like illness", "ili_rate", "ILI consultation rate per 100,000 (log scale)",
     "10th → 90th percentile", "0–14", "ILI → medical"),
    ("PM10", "PM10", "pm10", "PM10 (µg/m³)", "per 10 µg/m³", "0–3", "PM10 → medical"),
    ("PM25", "PM2.5", "pm25", "PM2.5 (µg/m³)", "per 10 µg/m³", "0–3", "PM2.5 → medical"),
]

curves = pd.read_csv(IN / "dose_response.csv")
primary = pd.read_csv(IN / "primary_results.csv", index_col=0)
negctl = pd.read_csv(IN / "negative_controls.csv", index_col=0)
panel = pd.read_parquet(ROOT / "data/processed/daily_panel.parquet")
if "date" in panel.columns:
    panel = panel.set_index("date")
panel = panel[panel["his_gap"] != 1]


def percentiles(key, col, med_lin):
    """10th and 90th percentile of the exposure on the model's days (as in the notebook)."""
    if key == "ILI":
        # ILI starts in June 2022, so percentiles over all panel days differ slightly. The model is linear on
        # log(1 + x) with p10 = 0, so its 90th percentile follows exactly from the fitted slope and the Table 2 RR.
        ref = med_lin[med_lin["exposure_value"] > 1].iloc[0]
        slope = np.log(ref["RR"]) / np.log1p(ref["exposure_value"])
        return 0.0, float(np.expm1(np.log(primary.loc[key, "RR"]) / slope))
    p10, p90 = np.percentile(panel[col].dropna(), [10, 90])
    return float(p10), float(p90)


def linear_curve(key, est, grid, p10, p90):
    """Cumulative RR and CI along the grid, scaled from the reported contrast (see module docstring)."""
    if key == "ILI":
        f = (np.log1p(grid) - np.log1p(p10)) / (np.log1p(p90) - np.log1p(p10))
    else:
        f = (grid - p10) / 10.0
    rr = np.exp(np.log(est["RR"]) * f)
    a, b = np.exp(np.log(est["lo"]) * f), np.exp(np.log(est["hi"]) * f)
    return rr, np.minimum(a, b), np.maximum(a, b)


def draw_row(axes, outcome, letters, bottom):
    for ax, (key, title, col, xlabel, contrast, lags, med_curve), letter in zip(axes, EXPOSURES, letters):
        med_lin = curves[(curves["curve"] == med_curve) & (curves["model"] == "linear")].sort_values("exposure_value")
        grid = med_lin["exposure_value"].to_numpy()
        p10, p90 = percentiles(key, col, med_lin)
        if outcome == "medical":
            est = primary.loc[key]
            p_text = f"Holm-adjusted p = {est['p calibrated, Holm']:.2f}"
            spline_curve = med_curve
        else:
            est = negctl.loc[f"{key} → injuries (KPP)"]
            p_text = f"p = {est['p']:.3f} (nominal)" if est["p"] < 0.01 else f"p = {est['p']:.2f} (nominal)"
            spline_curve = {"ILI": "ILI → injuries (control)", "PM10": "PM10 → injuries (control)",
                            "PM25": "PM2.5 → injuries (control)"}[key]
        rr, lo, hi = linear_curve(key, est, grid, p10, p90)

        x = panel[col].dropna()
        x = x[(x >= grid.min()) & (x <= grid.max())]
        if key == "ILI":
            ax.set_xscale("symlog", linthresh=1, linscale=0.4)
            bins = np.concatenate([[0, 0.5], np.logspace(0, np.log10(x.max() + 1), 22)])
        else:
            bins = np.arange(np.floor(x.min()), x.max() + 1, 1.0)
        # exposure distribution as a strip at the bottom of the panel (relative height)
        counts, edges = np.histogram(x, bins=bins)
        span = np.log(0.90) - np.log(YLIM[0])
        heights = np.exp(np.log(YLIM[0]) + span * counts / counts.max())
        ax.bar(edges[:-1], heights - YLIM[0], width=np.diff(edges), bottom=YLIM[0], align="edge", color=HIST,
               edgecolor="white", linewidth=0.4, zorder=0)

        ax.axhline(1, color=INK2, linewidth=0.8)
        for v in (p10, p90):
            ax.vlines(v, YLIM[0], 1.125, color=GREY, linewidth=0.8, linestyle=(0, (1, 2)))  # stop below the text
        ax.text(p10, 1.13, " P10" if key == "ILI" else "P10", ha="left" if key == "ILI" else "center",
                va="bottom", fontsize=6.5, color=GREY)
        ax.text(p90, 1.13, "P90", ha="center", va="bottom", fontsize=6.5, color=GREY)
        ax.fill_between(grid, lo, hi, color=BLUE_BAND, linewidth=0, zorder=1)
        if spline_curve:
            spl = curves[(curves["curve"] == spline_curve) & (curves["model"] == "spline")].sort_values("exposure_value")
            ax.plot(spl["exposure_value"], spl["RR"], color=GREY, linewidth=1.1, linestyle=(0, (4, 2)), zorder=2,
                    label="Natural spline (exploratory)")
        ax.plot(grid, rr, color=BLUE, linewidth=2, zorder=3, label="Linear model")
        ax.text(0.04, 0.96, f"RR {est['RR']:.3f} ({est['lo']:.3f}–{est['hi']:.3f})\n{contrast}, lags {lags}\n{p_text}",
                transform=ax.transAxes, va="top", fontsize=7.3, color=INK, linespacing=1.35)
        ax.set_title(f"{letter}  {title}")
        if bottom:
            ax.set_xlabel(xlabel)
        ax.set_xlim(grid.min(), grid.max())
        ax.grid(axis="x", visible=False)
        if key == "ILI":
            ax.xaxis.set_major_locator(mticker.FixedLocator([0, 1, 10, 100]))
            ax.xaxis.set_major_formatter(mticker.FixedFormatter(["0", "1", "10", "100"]))
            ax.xaxis.set_minor_locator(mticker.NullLocator())

    ax0 = axes[0]
    name = "Medical arrivals" if outcome == "medical" else "Trauma arrivals (negative control)"
    ax0.set_ylabel(f"{name}\nRR, cumulative vs 10th percentile")


fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4), sharey=True, sharex="col")
draw_row(axes[0], "medical", "abc", bottom=False)
draw_row(axes[1], "trauma", "def", bottom=True)
ax0 = axes[0, 0]
ax0.set_yscale("log")
ax0.set_ylim(*YLIM)
ax0.yaxis.set_major_locator(mticker.FixedLocator(YTICKS))
ax0.yaxis.set_major_formatter(mticker.FixedFormatter([f"{t:.1f}" for t in YTICKS]))
ax0.yaxis.set_minor_locator(mticker.NullLocator())
handles, labels = axes[0, 1].get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.6)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_ILI_PM_medical_trauma.{ext}", dpi=300)
plt.close(fig)
print("Wrote", OUT / "Figure_ILI_PM_medical_trauma.png")
