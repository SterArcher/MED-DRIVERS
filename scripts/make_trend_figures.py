"""Conference abstract figures (EUSEM 2027): long-term trends in ED attendances.

Reads data/processed/daily_panel.parquet (HIS-gap days dropped) and draws two figures:
  Figure_trend_volume  - mean daily ED episodes, weekly values + 13-week centred mean, 2021-2026
  Figure_trend_mix     - (a) aged >=65 and >=80 and admission rate, (b) Manchester triage categories, all episodes
                         as reference, trailing 12-month mean indexed to Mar 2022-Feb 2023 = 100; (c) share of
                         episodes by final ED unit (KPP, HP, INP, EzB), trailing 12 months, %. The 80+ count is not in the panel and is
                         rebuilt from data/raw/his/POD.parquet with the episode linking of notebook 01 (checked on 65+).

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


def episodes_by_age(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily episodes of patients aged >= 65 and >= 80 from the raw HIS records, linked into episodes as in
    notebooks/01_data_aggregation.ipynb (same patient within 6 h of the previous discharge = one episode; date and
    age of the first record). The panel has no 80+ column; the 65+ count must reproduce the panel's exactly."""
    v = pd.read_parquet(ROOT / "data/raw/his/POD.parquet", columns=["PAC", "CasPrihoda", "UC_DATOS", "STAROST"])
    v = v.sort_values(["PAC", "CasPrihoda"])
    prev_out = v.groupby("PAC")["UC_DATOS"].shift()
    v["episode"] = (prev_out.isna() | (v["CasPrihoda"] - prev_out > pd.Timedelta(hours=6))).cumsum()
    g = v.groupby("episode", sort=False)
    ep = pd.DataFrame({"date": g["CasPrihoda"].first().dt.normalize(), "age": g["STAROST"].first()})
    return pd.DataFrame({f"arr_age{a}plus": ep[ep["age"] >= a].groupby("date").size().reindex(days, fill_value=0)
                         for a in (65, 80)})


ages = episodes_by_age(d.index)
assert ages["arr_age65plus"].astype(float).equals(d["arr_age65plus"].astype(float)), "episode rebuild differs from notebook 01"
d["arr_age80plus"] = ages["arr_age80plus"]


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

# --- Figure 2: case mix (a: age and admissions, b: triage categories, c: share by ED unit) --------
TRIAGE_CHANGE = pd.Timestamp("2024-06-07")  # triage_break_2024_06: yellow -> green in INP and fast track
DASHED, DASHDOT = (0, (4, 2)), (0, (6, 1.5, 1.5, 1.5))
# column, label, colour, line style; each panel's colours validated as a set (all pairs, dataviz validator)
PANEL_A = [
    ("arr_age65plus", "Aged ≥65", "#1baf7a", "-"),
    ("arr_age80plus", "Aged ≥80", "#1baf7a", DASHDOT),       # same hue as 65+ (nested age group)
    ("adm_rate", "Admission rate", "#6250d6", "-"),
    ("arr_all_mts_all", "All episodes", INK, DASHED),
]
PANEL_B = [  # Manchester colours, red deepened and yellow made lemon so neighbouring categories stay distinguishable
    ("arr_all_mts1", "1 Red", "#b3201f", "-"),
    ("arr_all_mts2", "2 Orange", "#eb6834", "-"),
    ("arr_all_mts3", "3 Yellow", "#d4b000", "-"),
    ("arr_all_mts4", "4 Green", "#008300", "-"),
    ("arr_all_mts5", "5 Blue", "#2a78d6", "-"),
    ("arr_all_mts_all", "All episodes", INK, DASHED),
]
PANEL_C = [  # final unit of the episode; the two medical units share a hue (together: the medical stream)
    ("arr_injury_mts_all", "Trauma (KPP)", "#e87ba4", "-"),     # not orange: orange is triage 2 in panel b
    ("arr_fasttrack_mts_all", "Fast track (HP)", "#1baf7a", "-"),
    ("arr_inp_mts_all", "Medicine (INP)", "#6250d6", "-"),
    ("arr_disease_mts_all", "High acuity diseases (EzB)", "#6250d6", DASHDOT),
]
UNITS = [c for c, *_ in PANEL_C]
END_LABEL = {c: lab.split(" (")[0] for c, lab, *_ in PANEL_C}   # unit codes only in the legend, to fit the margin
COUNTS = ["arr_age65plus", "arr_age80plus", "arr_all_mts1", "arr_all_mts2", "arr_all_mts3", "arr_all_mts4", "arr_all_mts5",
          "arr_all_mts_all", "adm_all", *UNITS]
post = d[d.index >= RESTRICTIONS_END]
mo = post[COUNTS].resample("MS").mean()
n_days = post["arr_all_mts_all"].resample("MS").count()
mo = mo[n_days >= 20]  # drop months with too few valid days
base = post.loc[BASE[0]:BASE[1], COUNTS].mean()
roll = mo.rolling(12, min_periods=12).mean()  # trailing 12 months: no seasonality
idx = roll / base * 100
# admission rate = admissions / episodes over the same 12 months, indexed like the counts
rate, rate_base = roll["adm_all"] / roll["arr_all_mts_all"], base["adm_all"] / base["arr_all_mts_all"]
idx["adm_rate"] = rate / rate_base * 100
# share of all episodes ending in each unit, % (the four units add up to all episodes)
share = roll[UNITS].div(roll["arr_all_mts_all"], axis=0) * 100
assert (share.dropna().sum(axis=1) - 100).abs().max() < 1e-6


def draw_panel(ax, series, title, data=None, pct=False):
    data = idx if data is None else data
    if not pct:
        ax.axhline(100, color=GREY, linewidth=0.8)
    else:
        ax.set_ylim(0, 50)
    ends = {}
    for col, label, colour, ls in series:
        s = data[col].dropna()
        ax.plot(s.index, s, color=colour, linewidth=1.6 if col == "arr_all_mts_all" else 2, linestyle=ls, label=label)
        ends[col] = (s.index[-1], s.iloc[-1], label)
    lo, hi = ax.get_ylim()
    gap = 0.065 * (hi - lo)                 # minimum spacing of the end labels, in data units
    placed = []
    for col, (x, y, label) in sorted(ends.items(), key=lambda kv: -kv[1][1]):
        ytxt = y
        for p in placed:
            if abs(ytxt - p) < gap:
                ytxt = p - gap
        placed.append(ytxt)
        ax.annotate(f"{END_LABEL.get(col, label)}  {y:.1f}%" if pct else f"{label}  {y:.0f}", (x, y), xytext=(pd.Timestamp("2026-07-15"), ytxt),
                    fontsize=7.5, color=INK, va="center", annotation_clip=False)
    ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-07-10"))
    ax.set_ylabel("% of all episodes" if pct else "Index (12 months to\nFeb 2023 = 100)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=7.3, ncol=len(series), bbox_to_anchor=(-0.01, -0.07), handlelength=2.6,
              columnspacing=1.1)
    date_axis(ax)


fig, (axa, axb, axc) = plt.subplots(3, 1, figsize=(7.2, 11.0), gridspec_kw={"hspace": 0.42})
draw_panel(axa, PANEL_A, "a  Older patients and admission rate")
draw_panel(axb, PANEL_B, "b  Triage category (Manchester, most urgent in the episode)")
axb.axvline(TRIAGE_CHANGE, color=GREY, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
axb.annotate("Triage change\n(yellow → green)", (TRIAGE_CHANGE, 0), xytext=(4, 4), textcoords="offset points",
             xycoords=("data", "axes fraction"), fontsize=7, color=INK2, va="bottom")  # empty space below the lines
draw_panel(axc, PANEL_C, "c  Share of episodes by ED unit (unit where the episode ended)", data=share, pct=True)
fig.text(0.01, 0.01,
         "Mean episodes per day over the preceding 12 months, indexed. Data: hospital information system, UMC Maribor.\n"
         f"Admission rate: share of episodes admitted to hospital ({rate_base:.1%} in the base year, "
         f"{rate.dropna().iloc[-1]:.1%} in the last 12 months).\n"
         "From June 2024 part of the yellow caseload is triaged green (change in triage practice), so yellow falls and "
         "green rises.\n"
         f"Share by unit in the base year: " + ", ".join(f"{lab.split(' (')[1][:-1]} {roll0:.1f}%" for (c, lab, *_), roll0
                                                         in zip(PANEL_C, (base[UNITS] / base["arr_all_mts_all"] * 100))) + ".",
         fontsize=7, color=GREY, linespacing=1.4)
fig.subplots_adjust(left=0.11, right=0.77, top=0.965, bottom=0.10)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_trend_mix.{ext}", dpi=300)
plt.close(fig)

print("Index at last month:", idx.ffill().iloc[-1].round(1).to_dict())
print("Share by unit, last 12 months (%):", share.dropna().iloc[-1].round(1).to_dict())
print("Wrote", OUT / "Figure_trend_volume.png", "and", OUT / "Figure_trend_mix.png")
