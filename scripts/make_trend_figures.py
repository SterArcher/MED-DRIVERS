"""Conference abstract figures (EUSEM 2027): long-term trends in ED attendances.

Reads data/processed/daily_panel.parquet (HIS-gap days dropped) and draws two figures:
  Figure_trend_volume  - mean daily ED episodes, weekly values + 13-week centred mean, 2021-2026
  Figure_trend_mix     - two columns, a-e trailing 12-month means. Left: (a) aged >=65 and >=80 and admission rate,
                         (c) Manchester triage categories, all episodes as reference, indexed to Mar 2022-Feb 2023
                         = 100; (e) share of episodes by final ED unit (KPP, HP, INP, EzB), %. Right: (b) mean time from
                         start of care to end of ED treatment (AO), admitted vs discharged home; (d) mean wait from
                         arrival to start of care by triage category; (f) longest time to admission per month.
                         Full width: (g) admitted patients waiting 24-48 h and over 48 h per month. Times are per
                         attendance in KPP, INP and EzB.
                         The 80+ count and the times are not in the panel: they come from data/raw/his/POD.parquet,
                         linked into episodes as in notebook 01 (checked on 65+).

Run from the repository root:  python scripts/make_trend_figures.py
Writes outputs/figures_extra/Figure_trend_volume.(png|pdf) and Figure_trend_mix.(png|pdf), 300 dpi.
"""
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory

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


def load_records() -> pd.DataFrame:
    """Raw HIS records (one per unit attendance) linked into episodes as in notebooks/01_data_aggregation.ipynb: same
    patient within 6 h of the previous discharge = one episode. `ends_episode` marks the episode's last attendance."""
    v = pd.read_parquet(ROOT / "data/raw/his/POD.parquet",
                        columns=["PAC", "CasPrihoda", "UC_DATOS", "STAROST", "EnotaUC_Naziv", "KATE", "ZacetekAO",
                                 "KonecAO", "CASHOS", "UC_SMRT"])
    v = v.sort_values(["PAC", "CasPrihoda"])
    prev_out = v.groupby("PAC")["UC_DATOS"].shift()
    v["episode"] = (prev_out.isna() | (v["CasPrihoda"] - prev_out > pd.Timedelta(hours=6))).cumsum()
    v["ends_episode"] = ~v["episode"].duplicated(keep="last")
    return v


def episodes_by_age(v: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily episodes of patients aged >= 65 and >= 80 (date and age of the first record). The panel has no 80+
    column; the 65+ count must reproduce the panel's exactly."""
    g = v.groupby("episode", sort=False)
    ep = pd.DataFrame({"date": g["CasPrihoda"].first().dt.normalize(), "age": g["STAROST"].first()})
    return pd.DataFrame({f"arr_age{a}plus": ep[ep["age"] >= a].groupby("date").size().reindex(days, fill_value=0)
                         for a in (65, 80)})


# Hospital ED units (KPP, INP, EzB). Fast track (HP) is left out of the times: it records start of care in its own
# fields (HPZacetekAO), filled in >=87% of HP records every month to May 2024 and in ~1% from June 2024 (the month of
# the triage change).
HOSPITAL_UNITS = ["Enota za poškodbe (72)", "Internistična nujna pomoč (408)", "Enota za bolezni (71)"]
# Longer waits or treatments are taken as records left open, and dropped (one attendance: 8.6 days at KPP in 2022).
# Not 24 h: stays over a day are real and rising (0-4 admissions a quarter until 2023, 75-88 a quarter from late 2025).
MAX_MINUTES = 7 * 24 * 60
AO_BREAK = pd.Timestamp("2023-12-01")  # end of AO (KonecAO) recorded for 99% of admissions to Oct 2023, ~15% from Jan 2024


def care_times(v: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Per attendance in the hospital ED units, dated by arrival (HIS-gap days dropped), in minutes:
    wait = arrival -> start of care (ZacetekAO); treat = start of care -> end of AO (KonecAO, or the ED discharge time
    UC_DATOS where KonecAO is missing: the two agree to the minute in >99% of records with both).
    outcome: 'admitted' (admitted to hospital from this attendance) or 'home' (not admitted, did not die in the ED and
    not referred on to another unit within the episode)."""
    r = v[v["EnotaUC_Naziv"].isin(HOSPITAL_UNITS) & v["CasPrihoda"].dt.normalize().isin(days)].copy()
    both = r["KonecAO"].notna()
    agree = ((r.loc[both, "UC_DATOS"] - r.loc[both, "KonecAO"]).abs() < pd.Timedelta(minutes=1)).mean()
    assert agree > 0.99, f"end of AO and ED discharge agree in only {agree:.1%} of records"
    minutes = lambda td: td.dt.total_seconds() / 60
    r["wait"] = minutes(r["ZacetekAO"] - r["CasPrihoda"])
    r["treat"] = minutes(r["KonecAO"].fillna(r["UC_DATOS"]) - r["ZacetekAO"])
    admitted = r["CASHOS"].notna()
    r["outcome"] = np.select([admitted, r["ends_episode"] & r["UC_SMRT"].ne("DA")], ["admitted", "home"], "")
    r.attrs = {"agree": agree, "dropped": {}}
    for c in ("wait", "treat"):
        bad = (r[c] < 0) | (r[c] > MAX_MINUTES)
        r.attrs["dropped"][c] = int(bad.sum())
        print(f"{c}: {r[c].notna().mean():.1%} of attendances have both times; {int(bad.sum())} outside 0-7 days dropped")
        r.loc[bad, c] = np.nan
    return r


records = load_records()
ages = episodes_by_age(records, d.index)
assert ages["arr_age65plus"].astype(float).equals(d["arr_age65plus"].astype(float)), "episode rebuild differs from notebook 01"
d["arr_age80plus"] = ages["arr_age80plus"]
times = care_times(records, d.index)
del records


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

# --- Figure 2: case mix and times, 3 x 2 grid --------------------------------------------------------------------
# Left column, who comes: (a) age and admissions, (c) triage categories, (e) ED unit. Right column, how long it takes:
# (b) start of care -> end of AO by outcome, (d) wait to start of care by triage. Each row pairs a volume with a time.
TRIAGE_CHANGE = pd.Timestamp("2024-06-07")  # triage_break_2024_06: yellow -> green in INP and fast track
DASHED, DASHDOT = (0, (4, 2)), (0, (6, 1.5, 1.5, 1.5))
TRIAGE = [  # Manchester colours, red deepened and yellow made lemon so neighbouring categories stay distinguishable
    (1, "1 Red", "#b3201f"), (2, "2 Orange", "#eb6834"), (3, "3 Yellow", "#d4b000"), (4, "4 Green", "#008300"),
    (5, "5 Blue", "#2a78d6"),
]
# column, label, colour, line style; each panel's colours validated as a set (all pairs, dataviz validator)
PANEL_A = [
    ("arr_age65plus", "Aged ≥65", "#1baf7a", "-"),
    ("arr_age80plus", "Aged ≥80", "#1baf7a", DASHDOT),       # same hue as 65+ (nested age group)
    ("adm_rate", "Admission rate", "#6250d6", "-"),
    ("arr_all_mts_all", "All episodes", INK, DASHED),
]
PANEL_B = [  # admitted in the admission-rate purple of panel a; discharged home in neutral ink as the comparison
    ("admitted", "Admitted", "#6250d6", "-"),
    ("home", "Discharged home", INK2, "-"),
]
PANEL_C = [(f"arr_all_mts{m}", lab, col, "-") for m, lab, col in TRIAGE] + [("arr_all_mts_all", "All episodes", INK, DASHED)]
PANEL_D = [(m, lab, col, "-") for m, lab, col in TRIAGE]
PANEL_E = [  # final unit of the episode; the two medical units share a hue (together: the medical stream)
    ("arr_injury_mts_all", "Trauma", "#e87ba4", "-"),            # not orange: orange is triage 2 in panels c, d
    ("arr_fasttrack_mts_all", "Fast track", "#1baf7a", "-"),
    ("arr_inp_mts_all", "Medicine", "#6250d6", "-"),
    ("arr_disease_mts_all", "High acuity diseases", "#6250d6", DASHDOT),
]
UNIT_CODE = {"arr_injury_mts_all": "KPP", "arr_fasttrack_mts_all": "HP", "arr_inp_mts_all": "INP", "arr_disease_mts_all": "EzB"}
UNITS = list(UNIT_CODE)
COUNTS = ["arr_age65plus", "arr_age80plus", *[f"arr_all_mts{m}" for m, *_ in TRIAGE], "arr_all_mts_all", "adm_all", *UNITS]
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


def pooled_mean(value: str, by: str) -> pd.DataFrame:
    """Mean of `value` per group of `by` over the preceding 12 months, all attendances of those months pooled
    (not a mean of monthly means), on the months kept for the counts."""
    x = times.dropna(subset=[value])
    g = x.groupby([x["CasPrihoda"].dt.to_period("M").dt.to_timestamp(), x[by]])[value]
    total = g.sum().unstack().reindex(mo.index, fill_value=0).rolling(12, min_periods=12).sum()
    n = g.count().unstack().reindex(mo.index, fill_value=0).rolling(12, min_periods=12).sum()
    return total / n


wait = pooled_mean("wait", "KATE")                 # minutes, by the attendance's own triage category
treat = pooled_mean("treat", "outcome") / 60       # hours
# longest time to admission: the single admitted attendance with the longest start of care -> end of AO, per month
# (a 12-month running maximum would hold one patient's value for a year)
adm = times[times["outcome"] == "admitted"].dropna(subset=["treat"])
longest = (adm.groupby(adm["CasPrihoda"].dt.to_period("M").dt.to_timestamp())["treat"].max().reindex(mo.index) / 60
           ).to_frame("longest")
# admitted patients waiting more than a day, per month: 24-48 h and over 48 h (together: over 24 h)
adm_month = adm["CasPrihoda"].dt.to_period("M").dt.to_timestamp()
hours = adm["treat"] / 60
multiday = pd.DataFrame({"over48": (hours > 48).groupby(adm_month).sum(),
                         "24to48": ((hours > 24) & (hours <= 48)).groupby(adm_month).sum()}).reindex(mo.index)
n_adm = adm_month.value_counts().reindex(mo.index)


def multiday_summary(months):
    n24, n48 = int(multiday.loc[months].sum().sum()), int(multiday.loc[months, "over48"].sum())
    share = n24 / n_adm.loc[months].sum()
    return n24, n48, f"{share:.1%}" if share >= 0.001 else "<0.1%"


base_months, last_months = mo.index[(mo.index >= BASE[0]) & (mo.index <= BASE[1])], mo.index[-12:]
(b24, b48, bsh), (l24, l48, lsh) = multiday_summary(base_months), multiday_summary(last_months)
md_text = (f"Last 12 months: {l24} admitted patients waited over 24 h ({lsh} of admissions), {l48} over 48 h\n"
           f"12 months to Feb 2023: {b24} over 24 h ({bsh}), {b48} over 48 h")


X_START, X_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-07-10")
LABEL_GAP = 0.075     # minimum spacing of end labels, as a fraction of the y range


def end_labels(ax, ends, fmt):
    """Name every line at its end: a short sample of the line (colour and dash) and the label in ink, nudged apart."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    w_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    x0, x1, xt = 1 + 4 / w_pt, 1 + 26 / w_pt, 1 + 31 / w_pt
    last = None
    for y, label, colour, ls, lw in sorted(ends, key=lambda e: -e[0]):
        yt = y if last is None else min(y, last - LABEL_GAP * (hi - lo))
        last = yt
        ax.add_artist(Line2D([x0, x1], [yt, yt], transform=tr, color=colour, linewidth=lw, linestyle=ls, clip_on=False,
                             solid_capstyle="butt", dash_capstyle="butt"))
        ax.text(xt, yt, f"{label}  {fmt(y)}", transform=tr, fontsize=7.5, color=INK, va="center")


def draw_panel(ax, series, data, title, ylabel, fmt, ref=None, ymin=None):
    if ref is not None:
        ax.axhline(ref, color=GREY, linewidth=0.8)
    ends = []
    for col, label, colour, ls in series:
        s = data[col].dropna()
        lw = 1.6 if ls == DASHED else 2
        ax.plot(s.index, s, color=colour, linewidth=lw, linestyle=ls)
        ends.append((s.iloc[-1], label, colour, ls, lw))
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    ax.set_xlim(X_START, X_END)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    date_axis(ax)
    end_labels(ax, ends, fmt)


def mark(ax, when, text, top=False):
    """Dotted vertical line at a change in practice or recording, labelled in empty space at the top or bottom."""
    ax.axvline(when, color=GREY, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    ax.annotate(text, (when, 1 if top else 0), xytext=(4, -2 if top else 4), textcoords="offset points",
                xycoords=("data", "axes fraction"), fontsize=7, color=INK2, va="top" if top else "bottom")


# layout in inches: two columns of plots, each followed by room for its end labels; panel g spans both columns
LEFT, PLOT_W, COL_GAP = 0.8, 3.45, 2.65          # COL_GAP = end labels of the left column + y axis of the right
TOP, PLOT_H, ROW_GAP, NOTES_H = 0.4, 2.15, 0.8, 2.3
FIG_W = 12.4
FIG_H = TOP + 4 * PLOT_H + 3 * ROW_GAP + NOTES_H
fig = plt.figure(figsize=(FIG_W, FIG_H))


def axes_at(row, col, span=1):
    x = LEFT + col * (PLOT_W + COL_GAP)
    y = FIG_H - TOP - PLOT_H - row * (PLOT_H + ROW_GAP)
    w = PLOT_W + (span - 1) * (PLOT_W + COL_GAP)
    return fig.add_axes((x / FIG_W, y / FIG_H, w / FIG_W, PLOT_H / FIG_H))


index_label = "Index (12 months to\nFeb 2023 = 100)"
draw_panel(axes_at(0, 0), PANEL_A, idx, "a  Older patients and admission rate", index_label, lambda y: f"{y:.0f}", ref=100)
ax = axes_at(0, 1)
draw_panel(ax, PANEL_B, treat, "b  Start of care to end of ED treatment", "Mean time, hours", lambda y: f"{y:.1f} h", ymin=0)
mark(ax, AO_BREAK, "Admitted: ED discharge time\nused from Dec 2023", top=True)
ax = axes_at(1, 0)
draw_panel(ax, PANEL_C, idx, "c  Episodes by triage category", index_label, lambda y: f"{y:.0f}", ref=100)
mark(ax, TRIAGE_CHANGE, "Triage change\n(yellow → green)")
ax = axes_at(1, 1)
draw_panel(ax, PANEL_D, wait, "d  Wait from arrival to start of care", "Mean wait, minutes", lambda y: f"{y:.0f} min", ymin=0)
mark(ax, TRIAGE_CHANGE, "Triage change\n(yellow → green)", top=True)
ax = axes_at(2, 0)
draw_panel(ax, PANEL_E, share, "e  Share of episodes by ED unit", "% of all episodes", lambda y: f"{y:.1f}%", ymin=0)
ax.set_ylim(0, 50)

# f: longest time to admission per month, ticks in whole days
ax = axes_at(2, 1)
draw_panel(ax, [("longest", f"{longest.dropna().index[-1]:%b %Y}", "#6250d6", "-")], longest,
           "f  Longest time to admission, per month", "Hours", lambda y: f"{y:.0f} h", ymin=0)
ax.yaxis.set_major_locator(MultipleLocator(24))
s = longest["longest"][X_START:]
ax.annotate(f"{s.max():.0f} h ({s.max() / 24:.1f} days)", (s.idxmax(), s.max()), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK)
mark(ax, AO_BREAK, "")

# g: admitted patients waiting more than a day, per month; over 48 h at the base, darker = longer
OVER48, OVER24 = "#3d2f9e", "#a99ff0"
ax = axes_at(3, 0, span=2)
c = multiday[X_START:]
x = c.index + pd.Timedelta(days=15)
ax.bar(x, c["over48"], width=24, color=OVER48, edgecolor="white", linewidth=0.6, label="Over 48 h")
ax.bar(x, c["24to48"], bottom=c["over48"], width=24, color=OVER24, edgecolor="white", linewidth=0.6, label="24–48 h")
ax.set_xlim(X_START, X_END)
ax.set_ylabel("Patients per month")
ax.set_title("g  Admitted patients waiting more than a day from start of care to admission, per month")
date_axis(ax)
ax.legend(loc="upper left", fontsize=7.5, ncol=2, handlelength=1.2)
ax.text(0.005, 0.80, md_text, transform=ax.transAxes, fontsize=7.5, color=INK2, va="top", linespacing=1.4,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
mark(ax, AO_BREAK, "")

base_share = base[UNITS] / base["arr_all_mts_all"] * 100
n_drop = times.attrs["dropped"]["treat"]
NOTES = [
    "a–e: mean over the preceding 12 months (no seasonal swings), from March 2022, when the general COVID-19 "
    "restrictions ended. f, g: single calendar months. Data: hospital information system, UMC Maribor.",
    f"a, c  Episodes per day, indexed to the 12 months to February 2023 (= 100). Admission rate: share of episodes "
    f"admitted to hospital ({rate_base:.1%} in the base year, {rate.dropna().iloc[-1]:.1%} in the last 12 months). "
    "c: most urgent category in the episode. From June 2024 part of the yellow caseload is triaged green (change in "
    "triage practice), so yellow falls and green rises.",
    "b, d, f, g  Attendances at the hospital ED units (KPP, INP, EzB). Fast track (HP) is left out: its start of care "
    "is not recorded after May 2024. d: by the triage category of the attendance. b, f, g: start of care to end of ED "
    "treatment (AO). Admitted: admitted to hospital. Discharged home: not admitted, not referred on to another unit, "
    "alive. For most admissions the end of AO is not recorded from December 2023 (dotted line in b, f, g); the ED "
    f"discharge time is used instead (the two agree in {times.attrs['agree']:.1%} of attendances with both). "
    f"{n_drop} attendance{'s' if n_drop != 1 else ''} over 7 days (record left open) left out.",
    "e  Unit where the episode ended: trauma = KPP, fast track = HP, medicine = INP, high acuity diseases = EzB. "
    "Base year: " + ", ".join(f"{UNIT_CODE[c]} {base_share[c]:.1f}%" for c in UNITS) + ".",
]
notes_x, notes_top = (LEFT - 0.55) / FIG_W, (NOTES_H - 0.5) / FIG_H
fig.text(notes_x, notes_top, "Notes", fontsize=8.5, fontweight="bold", color=INK2, va="top")
fig.text(notes_x, notes_top - 0.22 / FIG_H, "\n".join(textwrap.fill(n, 190) for n in NOTES), fontsize=7.3,
         color=INK2, va="top", linespacing=1.45)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_trend_mix.{ext}", dpi=300)
plt.close(fig)

print("Index at last month:", idx.ffill().iloc[-1].round(1).to_dict())
print("Share by unit, last 12 months (%):", share.dropna().iloc[-1].round(1).to_dict())
for name, tab, unit in (("Wait to start of care", wait[[m for m, *_ in TRIAGE]], "min"),
                        ("Start of care to end of AO", treat[["admitted", "home"]], "h")):
    t = tab.dropna()
    print(f"{name} ({unit}), base year -> last 12 months:",
          {k: f"{t[k].iloc[0]:.1f} -> {t[k].iloc[-1]:.1f}" for k in t.columns})
print("Longest time to admission per month (h), last 12 months:", longest["longest"].iloc[-12:].round(0).to_dict())
print(md_text)
print("Wrote", OUT / "Figure_trend_volume.png", "and", OUT / "Figure_trend_mix.png")
