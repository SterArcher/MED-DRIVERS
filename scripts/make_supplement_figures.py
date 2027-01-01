"""Supplement figures in the style of the main-text figures, with their descriptions.

Redrawn from the saved outputs of notebooks 03_1 and 03_2; no regression model is refitted. The only thing
computed here is the MSTL decomposition of Figure S2 (as in notebook 03_1). Style (font, palette, bold lower-case
panel letters, grey subtitles) follows make_ili_pm_figure.py and notebook 04; units are named as in the manuscript.

Run from the repository root:  python scripts/make_supplement_figures.py
Writes outputs/figures_supplement/Figure_S*.png (300 dpi) and .pdf, and Figure_descriptions.md.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Rectangle
from statsmodels.tsa.seasonal import MSTL

ROOT = Path(__file__).resolve().parents[1]
CCF, DLNM = ROOT / "outputs/03_1_cross_correlation", ROOT / "outputs/03_2_dlnm"
OUT = ROOT / "outputs/figures_supplement"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GREY, GRID, NEUTRAL = "#1f1f1d", "#52514e", "#8a8984", "#e4e3df", "#f0efec"
BLUE, BLUE_BAND, ORANGE, AQUA, RED, RED_BAND, VIOLET = "#2a78d6", "#cfe0f6", "#eb6834", "#1baf7a", "#e34948", "#f9d5d4", "#6250d6"
DIV = LinearSegmentedColormap.from_list("div", [BLUE, NEUTRAL, RED])
plt.rcParams.update({
    "font.size": 8.5, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
})
W = 7.4
DESC = []
primary = pd.read_csv(DLNM / "primary_results.csv", index_col=0)


def title(ax, letter, name, sub=None):
    ax.set_title(f"{letter}  {name}", pad=15 if sub else 6)
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points", fontsize=7, color=INK2, va="bottom")


def log_axis(axis, ticks, fmt="{:.2f}"):
    axis.set_major_locator(mticker.FixedLocator(ticks))
    axis.set_major_formatter(mticker.FixedFormatter([fmt.format(t) for t in ticks]))
    axis.set_minor_locator(mticker.NullLocator())


def save(fig, num, name, head, text):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Figure_S{num}_{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    DESC.append((num, f"Figure_S{num}_{name}.png", head, text))


def forest(ax, y, d, color, marker="o", scale=lambda v: v):
    m, lo, hi = (scale(d[c].to_numpy(dtype=float)) for c in ("RR", "lo", "hi"))
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt=marker, color=color, ms=4, lw=1.2)


# ---- S2 MSTL -------------------------------------------------------------------------------------------------
panel = pd.read_parquet(ROOT / "data/processed/daily_panel.parquet")
fig, axes = plt.subplots(4, 3, figsize=(W, 6.2), sharex=True)
for j, (col, name) in enumerate((("arr_all_mts_all", "All episodes"), ("arr_medical_mts_all", "Medical"), ("arr_injury_mts_all", "Trauma"))):
    y = np.log(panel[col]).interpolate(limit_area="inside")
    y = y.loc[y.first_valid_index():y.last_valid_index()]
    r = MSTL(y, periods=(7, 365)).fit()
    for i, (lab, s) in enumerate((("Trend", r.trend), ("Weekly", r.seasonal["seasonal_7"]), ("Yearly", r.seasonal["seasonal_365"]), ("Residual", r.resid))):
        ax = axes[i, j]
        ax.plot(s.index, s, color=BLUE, lw=1.8 if i == 0 else 0.4)
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=6.5)
        if j == 0:
            ax.set_ylabel(lab)
    title(axes[0, j], "abc"[j], name)
fig.align_ylabels(axes[:, 0])
fig.tight_layout()
save(fig, 2, "decomposition", "Trend and seasonality of daily ED episodes.",
     "Multiple seasonal-trend decomposition using LOESS (MSTL; periods of 7 and 365 days) of log daily episodes: (a) all episodes, "
     "(b) medical episodes (high acuity diseases plus medicine) and (c) trauma episodes. Rows show the trend and the weekly, yearly and "
     "residual components, on the log scale; the vertical scale differs between panels. The five days with incomplete hospital extracts "
     "were linearly interpolated for this figure only. Descriptive.")

# ---- S3 exposure correlations ----------------------------------------------------------------------------------
NAMES = {"temp_mean": "Mean temperature", "temp_range": "Temperature range", "precip": "Precipitation", "snow_depth": "Snow depth", "snow_new": "New snow",
         "sunshine": "Sunshine", "cloud": "Cloud cover", "era5_rh_mean": "Relative humidity", "era5_dewpoint_mean": "Dew point",
         "era5_wind_mean": "Wind speed, mean", "era5_wind_max": "Wind speed, max", "era5_pressure_mean": "Surface pressure", "pm10": "PM10", "pm25": "PM2.5",
         "o3": "Ozone", "no2": "NO₂", "aqi_max": "Air quality index, max", "aqi_mean": "Air quality index, mean", "aqi_hours_poor": "Hours of poor air quality",
         "ari_rate": "ARI rate", "ili_rate": "ILI rate", "flu_index": "Influenza index"}
fig, axes = plt.subplots(1, 2, figsize=(W + 1.4, 4.9), sharey=True, gridspec_kw={"wspace": 0.05})
for ax, letter, f, name in zip(axes, "ab", ("raw", "adjusted"), ("Unadjusted values", "After seasonal adjustment")):
    m = pd.read_csv(CCF / f"exposure_spearman_{f}.csv", index_col=0)
    im = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1)
    lab = [NAMES[c] for c in m.index]
    ax.set_xticks(range(len(m)), lab, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(m)), lab, fontsize=6.5)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for i in range(len(m)):
        for j in range(len(m)):
            v = m.iat[i, j]
            if i != j and abs(v) >= 0.5:
                ax.text(j, i, f"{abs(v):.2f}"[1:], ha="center", va="center", fontsize=4.3, color="white" if abs(v) > 0.75 else INK)
    title(ax, letter, name)
cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.015)
cb.set_label("Spearman correlation"); cb.outline.set_visible(False)
save(fig, 3, "exposure_correlations", "Correlations between exposures.",
     "Spearman rank correlations between daily weather, air-quality and respiratory infection exposures, (a) on unadjusted values and "
     "(b) after removal of trend and seasonality. Colour shows the sign and strength; the absolute value is printed, without the leading "
     "zero, where it is at least 0.5. ARI, acute respiratory infection; ILI, influenza-like illness. Weekly series take the value of their ISO week on each day.")

# ---- S4 dummy QQ -----------------------------------------------------------------------------------------------
dummy = pd.read_csv(DLNM / "dummy_exposure.csv")
ANA = (("TEMP", "Temperature", "all episodes"), ("ILI", "ILI", "medical episodes"), ("PM10", "PM10", "medical episodes"), ("PM25", "PM2.5", "medical episodes"))
fig, axes = plt.subplots(1, 4, figsize=(W, 2.35), sharey=True)
for ax, letter, (k, name, o) in zip(axes, "abcd", ANA):
    p = np.sort(dummy.loc[dummy["analysis"] == k, "p"].to_numpy())
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, ls=(0, (4, 2)))
    ax.plot((np.arange(1, len(p) + 1) - 0.5) / len(p), p, color=BLUE, lw=2)
    ax.text(0.05, 0.95, f"p < 0.05: {100 * (p < 0.05).mean():.1f}%\nκ = {primary.loc[k, 'kappa']:.2f}", transform=ax.transAxes, va="top", fontsize=7, color=INK)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Expected p")
    title(ax, letter, name, f"→ {o}")
axes[0].set_ylabel("Observed nominal p")
fig.tight_layout()
save(fig, 4, "dummy_calibration", "Calibration of the F-test with dummy exposures.",
     "Quantile–quantile plots of the nominal p-values of 1,000 dummy exposures for each primary analysis: (a) temperature, (b) influenza-like illness (ILI), "
     "(c) PM10 and (d) PM2.5. The dummies keep the seasonal pattern and autocorrelation of the real exposure but are unrelated to episodes, so a "
     "calibrated test follows the dashed diagonal. A curve below the diagonal means that the nominal p-values are too small. Each panel gives the share of "
     "dummies with nominal p < 0.05 (expected 5%) and κ, the mean dummy F statistic.")

# ---- S5 Python vs R --------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(W, 2.7), gridspec_kw={"width_ratios": [2, 1, 1, 1]})
for ax, letter, (k, name, o) in zip(axes, "abcd", ANA):
    py, r = pd.read_csv(DLNM / f"r_validation/{k}_python.csv"), pd.read_csv(DLNM / f"r_validation/{k}_r.csv")
    e, s, er, sr = py["logRR_python"], py["se_python"], r["logRR_r"], r["se_r"]
    if k == "TEMP":
        ax.fill_between(py["at"], np.exp(e - 1.96 * s), np.exp(e + 1.96 * s), color=BLUE_BAND, lw=0)
        ax.plot(py["at"], np.exp(e), color=BLUE, lw=2)
        step = max(1, len(r) // 14)
        ax.plot(r["at"][::step], np.exp(er)[::step], "o", color=ORANGE, ms=3.2)
        ax.set_xlabel("Daily mean temperature (°C)"); ax.set_ylabel("Relative risk (nominal 95% CI)")
        sub = "Cumulative, lags 0–21; vs median"
    else:
        for x, a, b, c in ((0, e[0], s[0], BLUE), (1, er[0], sr[0], ORANGE)):
            ax.errorbar([x], [np.exp(a)], yerr=[[np.exp(a) - np.exp(a - 1.96 * b)], [np.exp(a + 1.96 * b) - np.exp(a)]], fmt="o", color=c, ms=4, lw=1.2)
        ax.set_xticks([0, 1], ["Python", "R"]); ax.set_xlim(-0.6, 1.6); ax.grid(axis="x", visible=False)
        sub = "10th to 90th pct" if k == "ILI" else "per 10 µg/m³"
    ax.axhline(1, color=INK2, lw=0.8)
    title(ax, letter, name, sub)
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, marker="o", ms=4, label="Python (this study)"), Line2D([], [], color=ORANGE, lw=0, marker="o", ms=4, label="R package dlnm")],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout()
save(fig, 5, "python_vs_r", "Validation of the Python implementation against the R package dlnm.",
     "The four primary models fitted to the same data in Python (blue) and with the R package dlnm (orange): (a) temperature and all episodes, "
     "cumulative over lags 0–21 days against the median temperature; (b) ILI, (c) PM10 and (d) PM2.5 and medical episodes, cumulative over lags 0–14 (ILI) "
     "and 0–3 days (PM). Bands and bars are nominal 95% confidence intervals. The vertical scale differs between panels.")

# ---- S6 temperature by stream ----------------------------------------------------------------------------------
st = pd.read_csv(DLNM / "TEMP_dose_response_by_stream.csv")
long = pd.read_csv(DLNM / "streams_triage_long.csv")
rk = np.sqrt(primary.loc["TEMP", "kappa"])
fig, axes = plt.subplots(2, 2, figsize=(W, 5.3), sharex=True, sharey=True)
for ax, letter, (k, name) in zip(axes.flat, "abcd", (("all arrivals", "All episodes"), ("injuries (KPP)", "Trauma"), ("medical (EzB + INP)", "Medical"), ("fast track (HP)", "Fast track"))):
    g = st[st["stream"] == k].sort_values("temperature")
    w = 1 if k == "all arrivals" else rk            # the all-episodes curve is saved already widened
    l = np.log(g["RR cumulative"])
    lo, hi = np.exp(l - w * (l - np.log(g["lo"]))), np.exp(l + w * (np.log(g["hi"]) - l))
    ax.fill_between(g["temperature"], lo, hi, color=BLUE_BAND, lw=0)
    ax.plot(g["temperature"], g["RR cumulative"], color=BLUE, lw=2)
    ax.plot(g["temperature"], g["RR lag 0"], color=RED, lw=1.6, ls=(0, (4, 2)))
    ax.axhline(1, color=INK2, lw=0.8)
    ax.axvline(primary.loc["TEMP", "median_temp"], color=GREY, lw=0.8, ls=(0, (1, 2)))
    ax.set_yscale("log"); ax.set_ylim(0.69, 1.38); log_axis(ax.yaxis, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3], "{:.1f}")
    title(ax, letter, name)
    print("S6 CI at 27 °C", name, f"{g['RR cumulative'].iloc[-1]:.3f} ({lo.iloc[-1]:.3f}–{hi.iloc[-1]:.3f})")
    i = (g["temperature"] - 22).abs().argmin()
    print("S6 at 22 °C", name, f"{g['RR cumulative'].iloc[i]:.3f} ({lo.iloc[i]:.3f}–{hi.iloc[i]:.3f})")
for ax in axes[:, 0]:
    ax.set_ylabel("Relative risk vs median")
for ax in axes[1]:
    ax.set_xlabel("Daily mean temperature (°C)")
fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label="Cumulative, lags 0–21 (95% CI)"), Line2D([], [], color=RED, lw=1.6, ls=(0, (4, 2)), label="Same day (lag 0)")],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(h_pad=1.5)
save(fig, 6, "temperature_by_stream", "Temperature and ED episodes by stream.",
     "Relative risk of daily episodes by daily mean temperature against the median (11.4 °C, dotted line), from the 1st (−3.7 °C) to the 99th percentile (27.0 °C): "
     "(a) all episodes, (b) trauma, (c) medical (high acuity diseases plus medicine) and (d) fast track. Blue: cumulative over lags 0–21 days, with 95% confidence "
     "intervals widened by √κ of the primary temperature analysis. Red dashed: same day (lag 0), without a confidence interval. All panels share one logarithmic scale.")

# ---- S7 lag response -------------------------------------------------------------------------------------------
lr = pd.read_csv(DLNM / "lag_response.csv")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.6))
for ax, letter, (k, name, _) in zip(axes, "abc", ANA[1:]):
    g = lr[lr["analysis"] == k].sort_values("lag_days")
    if k == "ILI":
        ax.fill_between(g["lag_days"], g["lo"], g["hi"], color=BLUE_BAND, lw=0)
        ax.plot(g["lag_days"], g["RR"], color=BLUE, lw=2)
        ax.set_xticks(range(0, 15, 2))
    else:
        ax.errorbar(g["lag_days"], g["RR"], yerr=[g["RR"] - g["lo"], g["hi"] - g["RR"]], fmt="o", color=BLUE, ms=4, lw=1.2)
        ax.set_xticks(range(4)); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.972, 1.020)
    ax.grid(axis="x", visible=False)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_xlabel("Lag (days)")
    title(ax, letter, name, "10th to 90th percentile" if k == "ILI" else "per 10 µg/m³")
axes[0].set_ylabel("Relative risk, medical episodes")
fig.tight_layout()
save(fig, 7, "lag_response", "Lag-specific associations with medical episodes.",
     "Relative risk of medical episodes at each lag in the primary models: (a) influenza-like illness (ILI), for an increase from the 10th to the 90th percentile "
     "of the consultation rate, lags 0–14 days; (b) PM10 and (c) PM2.5, per 10 µg/m³, lags 0–3 days. Bands and bars are 95% confidence intervals corrected by √κ. "
     "The vertical scale of (a) differs from (b) and (c).")

# ---- S8 CCF ----------------------------------------------------------------------------------------------------
cv = pd.read_csv(CCF / "ccf_values.csv")
ROWS = [[("TEMP", "Temperature", "All episodes"), None, None],
        [("ILI", "ILI", "Medical episodes"), ("ILI_injury_kpp", "ILI", "Control: trauma unit"), ("ILI_injury_icd", "ILI", "Control: injury diagnoses")],
        [("PM10", "PM10", "Medical episodes"), ("PM10_injury_kpp", "PM10", "Control: trauma unit"), ("PM10_injury_icd", "PM10", "Control: injury diagnoses")],
        [("PM25", "PM2.5", "Medical episodes"), ("PM25_injury_kpp", "PM2.5", "Control: trauma unit"), ("PM25_injury_icd", "PM2.5", "Control: injury diagnoses")]]
fig, axes = plt.subplots(4, 3, figsize=(W, 8.4), sharey="row")
letters = iter("abcdefghij")
for i, row in enumerate(ROWS):
    for j, spec in enumerate(row):
        ax = axes[i, j]
        if spec is None:
            ax.axis("off"); continue
        k, name, o = spec
        g = cv[cv["id"] == k].sort_values("lag")
        week = k.startswith("ILI")
        col = ORANGE if "injury" in k else BLUE
        ax.axvspan(g["lag"].min() - 0.6, -0.5, color=NEUTRAL, lw=0, zorder=0)
        ax.fill_between(g["lag"], g["dummy_lo"], g["dummy_hi"], color="#dcdbd6", alpha=0.8, lw=0, zorder=1)
        ax.bar(g["lag"], g["r"], width=0.6, color=col, zorder=3)
        sim = g["simultaneous_limit"].dropna().iloc[0]
        for v in (-sim, sim):
            ax.hlines(v, -0.5, g["lag"].max() + 0.5, color=RED, lw=1, ls=(0, (1, 1.5)), zorder=4)
        ax.axhline(0, color=INK2, lw=0.8, zorder=4)
        ax.set_xlim(g["lag"].min() - 0.6, g["lag"].max() + 0.6)
        ax.set_xticks(range(-3, 4) if week else range(-20, 21, 10))
        ax.set_xlabel("Lag (weeks)" if week else "Lag (days)")
        ax.grid(axis="x", visible=False)
        title(ax, next(letters), name, o)
        if j == 0:
            ax.set_ylabel("Prewhitened r")
fig.legend(handles=[Patch(color=BLUE, label="Primary analysis"), Patch(color=ORANGE, label="Negative-control outcome"), Patch(color="#dcdbd6", label="Pointwise 95% limits (dummy exposures)"),
                           Line2D([], [], color=RED, lw=1, ls=(0, (1, 1.5)), label="Simultaneous 95% limits (lags ≥ 0)"), Patch(color=NEUTRAL, label="Negative lags (episodes before exposure)")],
                  loc="center left", bbox_to_anchor=(0.42, 0.9))
fig.tight_layout(h_pad=1.2)
save(fig, 8, "cross_correlation", "Prewhitened cross-correlations of the primary analyses and negative-control outcomes.",
     "(a) Temperature and all episodes; (b–d) influenza-like illness (ILI, weekly data), (e–g) PM10 and (h–j) PM2.5 with medical episodes (blue) and with the two negative-control "
     "outcomes (orange): episodes in the trauma unit and episodes with an injury diagnosis (ICD-10 S and T). Positive lags: exposure before episodes. Grey band: pointwise 95% limits "
     "and red dotted lines: simultaneous 95% limits, both from 1,000 dummy exposures. Correlations at negative lags (shaded) check for reverse timing or residual confounding. "
     "The vertical scale is shared within rows only.")

# ---- S9 screen -------------------------------------------------------------------------------------------------
g = pd.read_csv(CCF / "ccf_exploratory_grid.csv")
FULL = {**NAMES, "hot_day": "Hot day", "heatwave": "Heatwave", "frost_day": "Frost day", "wx_storm": "Thunderstorm", "wx_thunder": "Thunder", "wx_gale": "Gale",
        "warn_fire_danger": "Fire danger", "warn_heat": "Heat", "warn_thunderstorm": "Thunderstorm", "warn_wind": "Wind", "warn_any": "Any",
        "warn_strict_thunderstorm": "Thunderstorm, strict", "warn_strict_wind": "Wind, strict", "warn_strict_any": "Any, strict",
        "ma_warn_thunderstorm": "Thunderstorm, official", "ma_warn_wind": "Wind, official", "ma_warn_level": "Highest level, official", "ma_warn_any": "Any, official", "ma_warn_orange_plus": "Orange or red, official",
        "pos_flu": "Influenza positivity", "pos_rsv": "RSV positivity", "pos_sars": "SARS-CoV-2 positivity", "det_flu": "Influenza detections", "det_rsv": "RSV detections", "det_sars": "SARS-CoV-2 detections",
        "pcr_sars": "SARS-CoV-2 PCR, Maribor", "pcr_rsv": "RSV PCR, Maribor", "covid_cases_mb": "COVID-19 cases, Podravska", "covid_cases_ce": "COVID-19 cases, Savinjska",
        "covid_cases_stajerska": "COVID-19 cases, both regions", "covid_active_stajerska": "COVID-19 active cases", "covid_deaths_stajerska": "COVID-19 deaths",
        "covid_ukcmb_inpatients": "COVID-19 inpatients", "covid_ukcmb_icu": "COVID-19 intensive care", "covid_ukcmb_admissions": "COVID-19 admissions", "covid_sewage_mb": "SARS-CoV-2 in wastewater",
        "pollen_total": "Total pollen", "pollen_alnus": "Alder", "pollen_betula": "Birch", "pollen_cupressaceae": "Cypress family", "pollen_poaceae": "Grasses", "pollen_fraxinus": "Ash",
        "pollen_platanus": "Plane", "pollen_urticaceae": "Nettle family", "pollen_carpinus": "Hornbeam", "pollen_quercus": "Oak", "pollen_pinus": "Pine", "pollen_castanea": "Chestnut",
        "pollen_artemisia": "Mugwort", "pollen_ambrosia": "Ragweed", "ndvi_maribor": "NDVI, Maribor", "ndvi_stajerska": "NDVI, both regions", "football_matches": "Football matches",
        "full_moon": "Full moon", "new_moon": "New moon", "full_moon_window": "Full moon ± 1 day", "ems_calls": "EMS calls", "ems_vuz": "EMS calls, flagged subset", "hosp_occupancy": "Hospital occupancy"}
GROUP = {"arso_weather": "Weather", "era5": "Weather", "arso_warnings": "Weather warnings", "meteoalarm": "Weather warnings", "arso_air": "Air quality", "erviss": "Respiratory infections",
         "pcr": "Respiratory infections", "flu_index": "Respiratory infections", "covid": "Respiratory infections", "pollen": "Pollen", "ndvi": "Other", "football": "Other", "moon": "Other",
         "ems": "Linked to ED activity", "hospital_capacity": "Linked to ED activity"}
assert set(g["exposure"]) <= set(FULL)
g["group"] = g["source"].map(GROUP)
OUTC = [("all", "All"), ("injury", "Trauma"), ("medical", "Medical"), ("disease", "High acuity"), ("inp", "Medicine"), ("fasttrack", "Fast track")]
NORM = Normalize(-0.3, 0.3)
fig, axes = plt.subplots(1, 2, figsize=(W + 0.6, 8.4), gridspec_kw={"wspace": 0.95})
for ax, letter, name, groups in ((axes[0], "a", "Environment", ["Weather", "Weather warnings", "Air quality"]), (axes[1], "b", "Infections, pollen and other", ["Respiratory infections", "Pollen", "Other", "Linked to ED activity"])):
    y, yt, yl = 0.0, [], []
    for grp in groups:
        ax.text(-0.62, y, grp, ha="right", va="center", fontsize=7, fontweight="bold", color=INK); y += 1
        for e in dict.fromkeys(g.loc[g["group"] == grp, "exposure"]):
            for j, (o, _) in enumerate(OUTC):
                r = g[(g["exposure"] == e) & (g["outcome"] == o)].iloc[0]
                ax.add_patch(Rectangle((j - 0.48, y - 0.46), 0.96, 0.92, color=DIV(NORM(r["peak r"])), lw=0))
                if r["crosses"]:
                    ax.text(j, y, f"{int(r['peak lag'])}{'w' if r['unit'] == 'week' else ''}{'†' if r['reverse crosses'] else ''}", ha="center", va="center", fontsize=6, fontweight="bold",
                            color="white" if abs(r["peak r"]) > 0.24 else INK)
            yt.append(y); yl.append(FULL[e]); y += 1
        y += 0.3
    ax.set_xlim(-0.5, 5.5); ax.set_ylim(47.8, -0.6)
    ax.set_yticks(yt, yl, fontsize=6.5); ax.set_xticks(range(6), [n for _, n in OUTC], rotation=90, fontsize=7)
    ax.xaxis.tick_top(); ax.tick_params(length=0); ax.grid(False); ax.spines[:].set_visible(False)
    ax.text(-0.95, 1.075, f"{letter}  {name}", transform=ax.transAxes, fontsize=9.5, fontweight="bold")
cb = fig.colorbar(ScalarMappable(NORM, DIV), ax=axes, orientation="horizontal", shrink=0.4, pad=0.02, aspect=30, extend="both")
cb.set_label("Strongest prewhitened correlation (r)"); cb.outline.set_visible(False)
save(fig, 9, "exposure_screen", "Exploratory cross-correlation screen of 80 exposures and six ED streams.",
     "(a) Weather, weather warnings and air quality; (b) respiratory infections, pollen, other factors and series linked to ED activity. Colour: the strongest prewhitened cross-correlation at lags "
     "0–21 days (0–3 weeks for weekly series), sign kept; colours saturate at |r| = 0.3. A number marks a pair that crosses the simultaneous (Bonferroni over lags) 95% limit and gives its lag in days, or in weeks (w). "
     "†: the negative lags also cross the limit, which suggests shared timing or confounding. The 80 exposures include the four primary exposures and three series that are part or a consequence of ED activity "
     "(two emergency medical service (EMS) series and hospital occupancy); the text counts refer to the other 73. High acuity: high acuity diseases unit; medical: high acuity diseases plus medicine. "
     "Weather warnings are taken from warning texts; strict: with an explicit date and area; official: MeteoAlarm, from April 2025. NDVI, normalised difference vegetation index. Not corrected for the number of pairs.")

# ---- S10 holidays ----------------------------------------------------------------------------------------------
h = pd.read_csv(DLNM / "holidays_individual.csv")
order = ["New Year (1–2 Jan)", "Prešeren Day (8 Feb)", "Easter (Sun–Mon)", "Day of Uprising (27 Apr)", "Labour Day (1–2 May)", "Whit Sunday", "Statehood Day (25 Jun)", "Day of Solidarity (14 Aug 2023)",
         "Assumption (15 Aug)", "Reformation Day (31 Oct)", "All Saints' Day (1 Nov)", "Martinovo (11 Nov)", "Christmas (25 Dec)", "Independence Day (26 Dec)"]
assert set(order) == set(h["holiday"])
fig, axes = plt.subplots(1, 4, figsize=(W + 0.6, 4.6), sharey=True, gridspec_kw={"wspace": 0.09})
pos = {n: len(order) - 1 - i for i, n in enumerate(order)}
for ax, letter, (o, name) in zip(axes, "abcd", (("all", "All episodes"), ("injuries", "Trauma"), ("medical", "Medical"), ("fast track", "Fast track"))):
    for d, col, dy in (("on", BLUE, 0.17), ("after", ORANGE, -0.17)):
        q = h[(h["outcome"] == o) & (h["day"] == d)]
        forest(ax, q["holiday"].map(pos) + dy, q, col)
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(0.57, 1.85); log_axis(ax.xaxis, [0.6, 0.8, 1.0, 1.25, 1.6], "{:g}")
    ax.set_xlabel("Relative risk"); title(ax, letter, name)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(list(pos.values()), [n.replace("Martinovo", "St Martin's Day").replace(" (14 Aug 2023)", "\n(14 Aug 2023)") for n in pos])
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, lw=1.2, label="Holiday"), Line2D([], [], color=ORANGE, marker="o", ms=4, lw=1.2, label="First ordinary day after")], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
save(fig, 10, "holidays", "Individual holidays and daily ED episodes.",
     "Relative risk of (a) all, (b) trauma, (c) medical and (d) fast-track episodes on each holiday (blue) and on the first ordinary day after it (orange), compared with an ordinary day of the same weekday. "
     "Estimates come from the temperature model, also adjusted for the 2022 referral change, with one indicator per holiday and one per day after in place of the single holiday indicator. Bars are nominal 95% confidence intervals. "
     "Where another holiday follows directly, the day after is shown for the later holiday only. Whit Sunday is always a Sunday, St Martin's Day is not a work-free day, and the Day of Solidarity was a single "
     "work-free day in 2023. All panels share one logarithmic scale. Exploratory, not corrected for multiple testing.")

# ---- S11 occupancy, moon, St Martin's Day, pollen --------------------------------------------------------------
x = pd.read_csv(DLNM / "exploratory_exposures.csv")
x["outcome"] = x["outcome"].str.replace(" (control)", "", regex=False)
OC = {"all": ("All episodes", GREY), "injuries": ("Trauma", ORANGE), "medical": ("Medical", BLUE), "fast track": ("Fast track", AQUA), "admissions": ("Hospital admissions", VIOLET), "respiratory dx (J)": ("Respiratory diagnoses", VIOLET)}
PAN = [("a", "Hospital occupancy", "per 50 more patients, days 1–7 before", [("Hospital occupancy", "")], ["all", "injuries", "medical", "fast track", "admissions"], (0.94, 1.046), [0.95, 1.0]),
       ("b", "St Martin's Day", "the day and the day after", [("Martinovo", "")], ["all", "injuries", "medical", "fast track"], (0.66, 1.28), [0.7, 0.8, 0.9, 1.0, 1.2]),
       ("c", "Moon phase", "same day", [("Full moon", "Full moon"), ("Full moon ± 1 day", "Full moon ± 1 day"), ("New moon", "New moon")], ["all", "injuries", "medical", "fast track"], (0.94, 1.06), [0.95, 1.0, 1.05]),
       ("d", "Pollen", "high-pollen day vs no pollen, lags 0–3", [(f"Pollen: {k}", v) for k, v in (("total", "Total pollen"), ("betula", "Birch"), ("poaceae", "Grasses"), ("ambrosia", "Ragweed"), ("urticaceae", "Nettle family"), ("cupressaceae", "Cypress family"))],
        ["all", "injuries", "medical", "respiratory dx (J)"], (0.72, 2.3), [0.8, 1.0, 1.25, 1.6, 2.0])]
fig = plt.figure(figsize=(W + 0.4, 7.4))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 2.3], hspace=0.62, wspace=0.62)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[:, 1])]
for ax, (letter, name, sub, exps, outs, xlim, ticks) in zip(axs, PAN):
    y, yt, yl = 0, [], []
    for e, lab in exps:
        if lab:
            ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, fontweight="bold", color=INK); y -= 1
        for o in outs:
            q = x[(x["exposure"] == e) & (x["outcome"] == o)]
            assert len(q) == 1, (e, o)
            forest(ax, [y], q, OC[o][1])
            if q["p kappa-adjusted"].iloc[0] < 0.05:
                ax.text(q["hi"].iloc[0], y, " *", va="center", fontsize=9, color=INK)
            yt.append(y); yl.append(OC[o][0]); y -= 1
        y -= 0.4
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_yticks(yt, yl, fontsize=7); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_ylim(min(yt) - 0.6, 0.6); ax.set_xscale("log"); ax.set_xlim(*xlim); log_axis(ax.xaxis, ticks, "{:g}")
    ax.set_xlabel("Relative risk (95% CI)"); title(ax, letter, name, sub)
save(fig, 11, "occupancy_moon_pollen", "Hospital occupancy, St Martin's Day, moon phase, pollen and daily ED episodes.",
     "Relative risks for (a) hospital occupancy over the previous 1–7 days, per 50 more patients; (b) St Martin's Day and the day after; (c) moon phase on the same day (negative-control exposure); and "
     "(d) pollen, cumulative over lags 0–3 days, for a high-pollen day (90th percentile of days with pollen) compared with no pollen. Data: occupancy to October 2024, pollen 2021–2023. Colours show the outcome; trauma serves as a negative-control outcome for pollen. Respiratory diagnoses: ICD-10 chapter J. "
     "Bars are 95% confidence intervals corrected by √κ from 200 dummy exposures per exposure; * κ-adjusted p < 0.05, not corrected for multiple testing across outcomes and exposures. "
     "The horizontal scales are logarithmic and differ between panels. Exploratory, added after the primary results were known.")

# ---- S12 stock returns (notebooks/03_2_dlnm.ipynb, section 16.1) -------------------------------------------------
mb, ml = pd.read_csv(DLNM / "stock_returns_arrivals.csv"), pd.read_csv(DLNM / "stock_returns_arrivals_lags.csv")
R12 = [("Same day (lag 0)", "returns", "all", 0, 9), ("Next day (lag 1)", "returns", "all", 1, 8), ("Second day (lag 2)", "returns", "all", 2, 7), ("Cumulative, lags 0–2", "returns", "all", None, 6),
       ("Falls only, cumulative", "falls only", "all", None, 5), ("Trauma", "returns", "injuries", None, 3), ("Medical", "returns", "medical", None, 2), ("Fast track", "returns", "fast track", None, 1)]
fig, axes = plt.subplots(1, 2, figsize=(W, 3.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.07})
for ax, letter, ix in zip(axes, "ab", ("SBI TOP", "S&P 500")):
    for _, v, o, l, y in R12:
        d = mb if l is None else ml[ml["lag"] == l]
        d = d[(d["index"] == ix) & (d["outcome"] == o) & (d["variant"] == v)]
        assert len(d) == 1
        forest(ax, [y], d, OC[o][1])
    m = mb[(mb["index"] == ix) & (mb["variant"] == "returns") & (mb["outcome"] == "all")].iloc[0]
    ax.axvline(1, color=INK2, lw=0.8)
    ax.set_yticks([r[4] for r in R12], [r[0] for r in R12]); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_ylim(0.4, 10.6); ax.set_xscale("log"); ax.set_xlim(0.984, 1.0235); log_axis(ax.xaxis, [0.99, 1.0, 1.01, 1.02])
    ax.set_xlabel("Relative risk per 1 SD fall (95% CI)")
    title(ax, letter, ix, f"1 SD fall = {m['SD of daily return (%)']:.2f}%; all episodes, calibrated p = {m['p calibrated']:.2f}")
for y, lab in ((10, "All episodes"), (4, "By stream, cumulative")):
    axes[0].text(-0.02, y, lab, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=7.5, fontweight="bold", color=INK)
save(fig, 12, "stock_returns", "Stock market returns and daily ED episodes.",
     "Relative risk of ED episodes per 1 standard deviation (SD) fall in the daily return of (a) the Slovenian index SBI TOP and (b) the S&P 500. Top: all episodes, at each lag and cumulative over lags 0–2 days; "
     "falls only: rises in the index counted as zero. Bottom: trauma, medical (high acuity diseases plus medicine) and fast-track episodes, cumulative over lags 0–2 days. The return was set to zero on days when the exchange was closed. "
     "Models were adjusted for trend and season, day of week, holidays, the COVID-19 period, the 2022 referral change and temperature. Bars are 95% confidence intervals corrected by √κ; the calibrated p-values are based on 1,000 dummy "
     "exposures and test the three lags together. A cumulative change of about 1% in all episodes was detectable with 80% power. The horizontal scale is logarithmic. Exploratory.")

md = ["# Supplement figures and descriptions", "", "Built by `scripts/make_supplement_figures.py`. Figure S1 (record flow) is already in the manuscript.", ""]
for num, f, head, text in DESC:
    md += [f"**Figure S{num}. {head}** {text}", "", f"File: `{f}`", ""]
(OUT / "Figure_descriptions.md").write_text("\n".join(md), encoding="utf-8")
print("Wrote", len(DESC), "figures to", OUT)
