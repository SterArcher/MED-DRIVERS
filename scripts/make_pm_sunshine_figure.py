"""Exploratory figure: how particulate matter (PM10, PM2.5) co-varies with sunshine duration.

Context: PM was associated with injuries (negative-control outcome, notebook 03_2), so something linked to both is
still in the model. Stable, sunny weather (more outdoor activity, and also stagnant air) is one candidate. The
question that matters for confounding is not the raw correlation (dominated by season: winter has high PM and
little sun) but the correlation that is left after the model's own adjustment.

Panels
  a, b  daily PM vs sunshine, raw, split into heating season (Oct-Mar) and warm season (Apr-Sep), LOWESS per season
  c     Spearman correlation at three levels of adjustment, for all days and per season
          none                     raw daily values
          season                   residuals after the DLNM's confounders: time spline 7 df/year, day of week,
                                   holiday, COVID-19 period, HP referral era (as the PM models in 03_2)
          season + temperature     ... plus the DLNM's temperature cross-basis (natural spline of mean temperature,
                                   lags 0-21), i.e. what is left in the PM models
        95% CI from a moving-block bootstrap (14-day blocks, 1,000 resamples) to respect autocorrelation.
Same-day values; PM on the log scale for the residuals. Days with an HIS gap are dropped, as in the models.

Run from the repository root:  python scripts/make_pm_sunshine_figure.py
Writes outputs/figures_extra/Figure_PM_sunshine.(png|pdf) and Figure_PM_sunshine_data.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import patsy
from matplotlib.lines import Line2D
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/figures_extra"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GREY, GRID = "#1f1f1d", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"          # palette slots 1-2: heating season, warm season
SUBSETS = [("All days", INK), ("Heating season (Oct–Mar)", BLUE), ("Warm season (Apr–Sep)", ORANGE)]
LEVELS = ["No adjustment", "Season removed", "Season and temperature removed"]
DF_PER_YEAR, TEMP_LAG, BLOCK, N_BOOT = 7, 21, 14, 1000

plt.rcParams.update({
    "font.size": 8.5, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})

d = pd.read_parquet(ROOT / "data/processed/daily_panel.parquet")
if "date" in d.columns:
    d = d.set_index("date")
d.index = pd.to_datetime(d.index)
# temperature lags are built on the full calendar before HIS-gap days are dropped (as crossbasis in 03_2)
temp = d["temp_mean"].astype(float)


# --- confounder matrices, as in notebooks/03_2_dlnm.ipynb ------------------------------------------------------
def cr_basis(x, formula):
    x = np.asarray(x, dtype=float)
    info = patsy.dmatrix(formula, {"x": x[~np.isnan(x)]}).design_info
    out = np.full((x.size, len(info.column_names)), np.nan)
    ok = ~np.isnan(x)
    out[ok] = np.asarray(patsy.build_design_matrices([info], {"x": x[ok]})[0])
    return out


def temp_crossbasis(t: pd.Series) -> np.ndarray:
    v = t.to_numpy()
    q = np.nanpercentile(v, [10, 75, 90])
    lo, hi = np.nanmin(v), np.nanmax(v)
    ef = f"cr(x, knots=({q[0]!r}, {q[1]!r}, {q[2]!r}), lower_bound={lo!r}, upper_bound={hi!r}, constraints='center') - 1"
    lk = [float(np.exp((1 + np.log(TEMP_LAG)) / 4 * i - 1)) for i in range(1, 4)]   # dlnm::logknots(21, 3)
    lags = np.arange(TEMP_LAG + 1, dtype=float)
    C = cr_basis(lags, f"cr(x, knots=({lk[0]!r}, {lk[1]!r}, {lk[2]!r}), lower_bound=0.0, upper_bound={float(TEMP_LAG)!r}) - 1")
    Q = np.column_stack([t.shift(l).to_numpy() for l in range(TEMP_LAG + 1)])
    probe = cr_basis(v, ef)                                   # fixes knots/bounds on the observed values
    info = patsy.dmatrix(ef, {"x": v[~np.isnan(v)]}).design_info
    B = np.full((Q.size, probe.shape[1]), np.nan)
    ok = ~np.isnan(Q.ravel())
    B[ok] = np.asarray(patsy.build_design_matrices([info], {"x": Q.ravel()[ok]})[0])
    B = B.reshape(len(t), TEMP_LAG + 1, -1)
    return np.einsum("nlj,lk->njk", B, C).reshape(len(t), -1)


TCB = pd.DataFrame(temp_crossbasis(temp), index=d.index)
d = d[d["his_gap"] != 1].copy()
TCB = TCB.loc[d.index]
heating = d.index.month.isin([10, 11, 12, 1, 2, 3])

ts = np.asarray(patsy.dmatrix(f"cr(t, df={max(3, round(DF_PER_YEAR * len(d) / 365.25))}, constraints='center') - 1",
                              {"t": d["time"].to_numpy(dtype=float)}))
dow = pd.get_dummies(d["dow"].astype(int), drop_first=True, dtype=float).to_numpy()
X_season = np.column_stack([np.ones(len(d)), ts, dow, d[["holiday", "covid", "hp_referral_era"]].astype(float)])
X_temp = np.column_stack([X_season, TCB.to_numpy()])


def residual(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    m = ~(np.isnan(y) | np.isnan(X).any(axis=1))
    out = np.full(len(y), np.nan)
    beta = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    out[m] = y[m] - X[m] @ beta
    return out


# --- correlations with block-bootstrap CIs ----------------------------------------------------------------------
rng = np.random.default_rng(20261206)
n = len(d)
starts = rng.integers(0, n - BLOCK + 1, size=(N_BOOT, int(np.ceil(n / BLOCK))))
boot_idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(N_BOOT, -1)[:, :n]

rows = []
sun = d["sunshine"].to_numpy(dtype=float)
for pm, pm_name in (("pm10", "PM10"), ("pm25", "PM2.5")):
    logpm = np.log(d[pm].to_numpy(dtype=float))
    series = {"No adjustment": (logpm, sun),
              "Season removed": (residual(logpm, X_season), residual(sun, X_season)),
              "Season and temperature removed": (residual(logpm, X_temp), residual(sun, X_temp))}
    for level, (a, b) in series.items():
        for subset, _ in SUBSETS:
            sel = np.ones(n, bool) if subset == "All days" else (heating if subset.startswith("Heating") else ~heating)
            ok = sel & ~np.isnan(a) & ~np.isnan(b)
            r = stats.spearmanr(a[ok], b[ok])[0]
            boots = []
            for idx in boot_idx:
                k = idx[ok[idx]]
                boots.append(stats.spearmanr(a[k], b[k])[0])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(pollutant=pm_name, adjustment=level, subset=subset, n_days=int(ok.sum()),
                             spearman_r=r, lo=lo, hi=hi))
res = pd.DataFrame(rows)
res.to_csv(OUT / "Figure_PM_sunshine_data.csv", index=False)

# --- figure ---------------------------------------------------------------------------------------------------
fig = plt.figure(figsize=(10.2, 4.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.32)
ax_pm = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
ax_r = fig.add_subplot(gs[0, 2])

for ax, (pm, pm_name), letter in zip(ax_pm, (("pm10", "PM10"), ("pm25", "PM2.5")), "ab"):
    for (subset, col), sel in zip(SUBSETS[1:], (heating, ~heating)):
        s = d.loc[sel, ["sunshine", pm]].dropna()
        ax.scatter(s["sunshine"], s[pm], s=6, color=col, alpha=0.35, linewidth=0, zorder=2)
        fit = lowess(np.log(s[pm]), s["sunshine"], frac=0.5)
        ax.plot(fit[:, 0], np.exp(fit[:, 1]), color=col, linewidth=2.2, zorder=4)
        ax.plot(fit[:, 0], np.exp(fit[:, 1]), color="white", linewidth=4, zorder=3)   # surface ring
    raw = res[(res.pollutant == pm_name) & (res.adjustment == "No adjustment")].set_index("subset")["spearman_r"]
    ax.text(0.03, 0.97, "Spearman r\n" + "\n".join(f"{lab.split(' (')[0]}: {raw[lab]:.2f}" for lab, _ in SUBSETS),
            transform=ax.transAxes, va="top", fontsize=7.3, color=INK, linespacing=1.4, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set_yscale("log")
    ax.set_ylim(1, 110)
    ax.yaxis.set_major_locator(mticker.FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(mticker.FixedFormatter(["2", "5", "10", "20", "50", "100"]))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(-0.3, 15)
    ax.set_xlabel("Sunshine duration (hours per day)")
    ax.set_ylabel(f"{pm_name} (µg/m³, log scale)")
    ax.set_title(f"{letter}  {pm_name} and sunshine, daily values")

# (c) dot plot of correlations: one row per pollutant x adjustment level, dots per subset
ypos, labels = [], []
y = 0
for level in LEVELS:
    for pm_name in ("PM10", "PM2.5"):
        for k, (subset, col) in enumerate(SUBSETS):
            r = res[(res.pollutant == pm_name) & (res.adjustment == level) & (res.subset == subset)].iloc[0]
            yy = y + (k - 1) * 0.22
            ax_r.hlines(yy, r.lo, r.hi, color=col, linewidth=1.3, zorder=2)
            ax_r.scatter(r.spearman_r, yy, s=22, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ypos.append(y)
        labels.append(pm_name)
        y += 1
    y += 0.6
ax_r.axvline(0, color=INK2, linewidth=0.8)
ax_r.set_yticks(ypos, labels)
ax_r.invert_yaxis()
ax_r.set_xlim(-0.25, 0.6)
ax_r.set_xlabel("Spearman correlation with sunshine (95% CI)")
ax_r.grid(axis="y", visible=False)
ax_r.tick_params(axis="y", length=0)
for i, level in enumerate(LEVELS):          # group headers above each pair of rows
    ax_r.text(-0.24, ypos[2 * i] - 0.55, level, fontsize=7.8, fontweight="bold", color=INK, va="bottom", zorder=6,
              bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax_r.set_ylim(ypos[-1] + 0.5, ypos[0] - 0.85)
ax_r.set_title("c  Correlation by level of adjustment", pad=12)

handles = [Line2D([], [], color=c, marker="o", linestyle="-", linewidth=1.6, markersize=5, label=lab)
           for lab, c in SUBSETS]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.8, bbox_to_anchor=(0.5, -0.01))
fig.text(0.01, -0.06, "Same-day values, UMC Maribor area. Lines in a–b: LOWESS of log PM per season. Season = time "
         "spline 7 df/year, day of week, holidays, COVID-19 period, referral era; temperature = DLNM temperature "
         "cross-basis (lags 0–21).\nCIs from a 14-day moving-block bootstrap (1,000 resamples).",
         fontsize=6.8, color=GREY)
fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.2)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Figure_PM_sunshine.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

pd.set_option("display.width", 160)
print(res.round(3).to_string(index=False))
print("Wrote", OUT / "Figure_PM_sunshine.png")
