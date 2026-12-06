"""Conference abstract figures (EUSEM 2027): long-term trends in ED attendances.

Reads data/processed/daily_panel.parquet (HIS-gap days dropped) and draws two figures:
  Figure_trend_volume  - mean daily ED episodes, weekly values + 13-week centred mean, 2021-2026
  Figure_trend_mix     - patient groups, trailing 12-month mean indexed to Mar 2022-Feb 2023 = 100

Run from the repository root:  python scripts/make_trend_figures.py
Writes outputs/figures_extra/Figure_trend_volume.(png|pdf) and Figure_trend_mix.(png|pdf), 300 dpi.
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/figures_extra"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GREY, GRID, SHADE = "#1f1f1d", "#52514e", "#8a8984", "#e4e3df", "#f0efec"
RESTRICTIONS_END = pd.Timestamp("2022-02-21")  # general COVID-19 restrictions lifted
BASE = (pd.Timestamp("2022-03-01"), pd.Timestamp("2023-02-28"))  # index base year

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})

d = pd.read_parquet(ROOT / "data/processed/daily_panel.parquet")
if "date" in d.columns:
    d = d.set_index("date")
d.index = pd.to_datetime(d.index)
d = d[d["his_gap"] != 1].copy()
d["mts12"] = d["arr_all_mts1"] + d["arr_all_mts2"]


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="x", visible=False)


# --- Figure 1: total volume ----------------------------------------------------------------------
wk = d["arr_all_mts_all"].resample("W-MON").mean()
wk = wk[d.index.min() + pd.Timedelta(days=7): d.index.max() - pd.Timedelta(days=7)]  # full weeks
smooth = wk.rolling(13, center=True, min_periods=7).mean()

fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axvspan(wk.index.min(), RESTRICTIONS_END, color=SHADE, zorder=0)
ax.text(wk.index.min() + pd.Timedelta(days=20), 338, "COVID-19\nrestrictions", fontsize=8, color=INK2, va="top")
ax.plot(wk.index, wk, color="#86b6ef", linewidth=1, label="Weekly mean")
ax.plot(smooth.index, smooth, color="#2a78d6", linewidth=2.2, label="13-week centred mean")
for yr, v in d["arr_all_mts_all"].groupby(d.index.year).mean().items():
    x = pd.Timestamp(f"{yr}-07-01") if yr < 2026 else pd.Timestamp("2026-03-31")
    ax.text(x, 168, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
ax.set_ylim(160, 345)
ax.set_ylabel("ED episodes per day")
ax.set_title("Daily ED attendances, UMC Maribor, 2021–2026")
date_axis(ax)
ax.legend(loc="upper right", fontsize=8, ncol=2)
fig.text(0.01, 0.01, "Numbers above the axis: annual mean episodes per day (2026: January–June).",
         fontsize=7, color=GREY)
fig.tight_layout(rect=(0, 0.03, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_trend_volume.{ext}", dpi=300)
plt.close(fig)

# --- Figure 2: case mix, indexed -----------------------------------------------------------------
SERIES = [  # column, label, colour (fixed categorical order; total in ink as the reference)
    ("mts12", "Triage 1–2 (red/orange)", "#2a78d6"),
    ("arr_ambulance", "Ambulance arrivals", "#eb6834"),
    ("arr_age65plus", "Aged ≥65", "#1baf7a"),
    ("arr_all_mts_all", "All episodes", INK),
    ("arr_age_under18", "Aged <18", "#eda100"),
]
post = d[d.index >= RESTRICTIONS_END]
mo = post[[s[0] for s in SERIES]].resample("MS").mean()
n_days = post["arr_all_mts_all"].resample("MS").count()
mo = mo[n_days >= 20]  # drop months with too few valid days
amb_days = post["arr_ambulance"].notna().resample("MS").sum()
mo.loc[amb_days.reindex(mo.index) < 20, "arr_ambulance"] = None  # eTriaža ends 21 Apr 2026
base = post.loc[BASE[0]:BASE[1], mo.columns].mean()
idx = mo.rolling(12, min_periods=12).mean() / base * 100  # trailing 12 months: no seasonality

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.axhline(100, color=GREY, linewidth=0.8)
ends = {}
for col, label, colour in SERIES:
    s = idx[col].dropna()
    lw = 1.6 if col == "arr_all_mts_all" else 2
    ls = (0, (4, 2)) if col == "arr_all_mts_all" else "-"
    ax.plot(s.index, s, color=colour, linewidth=lw, linestyle=ls, label=label)
    ends[col] = (s.index[-1], s.iloc[-1], label)
# direct labels at the right end, nudged apart so they do not collide
placed = []
for col, (x, y, label) in sorted(ends.items(), key=lambda kv: -kv[1][1]):
    ytxt = y
    for p in placed:
        if abs(ytxt - p) < 1.6:
            ytxt = p - 1.6
    placed.append(ytxt)
    ax.annotate(f"{label}  {y:.0f}", (x, y), xytext=(pd.Timestamp("2026-07-15"), ytxt),
                fontsize=7.5, color=INK, va="center", annotation_clip=False)
ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-07-10"))
ax.set_ylabel("Index, 12 months to Feb 2023 = 100")
ax.set_title("Who comes to the ED, 2023–2026")
date_axis(ax)
ax.legend(loc="upper left", fontsize=7.5, ncol=3, bbox_to_anchor=(-0.02, -0.09))
fig.text(0.01, 0.01, "Mean episodes per day over the preceding 12 months, indexed. Ambulance data end April 2026.",
         fontsize=7, color=GREY)
fig.tight_layout(rect=(0, 0.03, 0.78, 1))
fig.subplots_adjust(bottom=0.24)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_trend_mix.{ext}", dpi=300)
plt.close(fig)

print("Index at last month:", idx.ffill().iloc[-1].round(1).to_dict())
print("Wrote", OUT / "Figure_trend_volume.png", "and", OUT / "Figure_trend_mix.png")
