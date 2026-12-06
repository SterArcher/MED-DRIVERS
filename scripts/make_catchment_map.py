"""Map of UKC Maribor and its catchment: eastern Slovenia (Podravska, Pomurska, Koroška, Savinjska, Zasavska).

Boundaries: Eurostat GISCO NUTS 2021, level 3, 1:1 million (data/raw/ndvi/nuts3_si.geojson).
Point coordinates are approximate and set by hand below: check them before publishing.

Run from the repository root:  python scripts/make_catchment_map.py
Writes outputs/maps/catchment_map.png (300 dpi) and .pdf.
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
GEOJSON = ROOT / "data/raw/ndvi/nuts3_si.geojson"
OUT = ROOT / "outputs/maps"

CATCHMENT = {"SI032": "Podravska", "SI031": "Pomurska", "SI033": "Koroška", "SI034": "Savinjska", "SI035": "Zasavska"}
# (lon, lat), approximate: verify before publishing
POINTS = {
    "UKC Maribor (ED)": (15.639, 46.554),
    "Maribor–letališče\n(weather station)": (15.686, 46.480),
}

# Region label positions (lon, lat), placed clear of the points
LABELS = {"SI032": (15.98, 46.36), "SI031": (16.17, 46.66), "SI033": (15.03, 46.50), "SI034": (15.30, 46.33), "SI035": (14.99, 46.10)}

# Colours of the other article figures (notebooks/04_article_outputs.ipynb)
BLUE, GREY, NEUTRAL, INK = "#2a78d6", "#8a8984", "#f0efec", "#1f1f1d"
CATCH_FILL = "#cfe0f5"   # light step of BLUE

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})


def rings(geom):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    for p in polys:
        yield list(p.exterior.coords)


def main():
    regions = json.load(open(GEOJSON, encoding="utf-8"))["features"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    for f in regions:
        nid = f["properties"]["NUTS_ID"]
        geom = shape(f["geometry"])
        inside = nid in CATCHMENT
        for ring in rings(geom):
            ax.add_patch(MplPolygon(ring, closed=True,
                                    facecolor=CATCH_FILL if inside else NEUTRAL,
                                    edgecolor="white", linewidth=1.0, zorder=1))
        if inside:
            lx, ly = LABELS[nid]
            ax.text(lx, ly, CATCHMENT[nid], ha="center", va="center",
                    fontsize=7 if nid == "SI035" else 9, color=INK, zorder=4)

    # Outline of the catchment as a whole
    from shapely.ops import unary_union
    union = unary_union([shape(f["geometry"]) for f in regions if f["properties"]["NUTS_ID"] in CATCHMENT])
    for ring in rings(union):
        ax.add_patch(MplPolygon(ring, closed=True, fill=False, edgecolor=BLUE, linewidth=1.6, zorder=2))

    # Points
    (hx, hy), (wx, wy) = POINTS.values()
    ax.plot(hx, hy, marker="o", ms=8, mfc=INK, mec="white", mew=1.5, zorder=5)
    ax.annotate("UKC Maribor (ED)", (hx, hy), xytext=(15.30, 46.80), textcoords="data",
                ha="right", va="center", fontsize=9, fontweight="bold", color=INK, zorder=6,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=2, shrinkB=6))
    ax.plot(wx, wy, marker="^", ms=7, mfc=GREY, mec="white", mew=1.2, zorder=5)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=CATCH_FILL, edgecolor=BLUE, linewidth=1.6, label="Catchment: eastern Slovenia"),
        Line2D([], [], ls="none", marker="^", ms=7, mfc=GREY, mec="white", label="Weather station Maribor–letališče"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8, handlelength=1.4, columnspacing=2.0)

    # Slovenia, the other regions in light grey
    minx, miny, maxx, maxy = unary_union([shape(f["geometry"]) for f in regions]).bounds
    ax.set_xlim(minx - 0.05, maxx + 0.05)
    ax.set_ylim(miny - 0.05, maxy + 0.12)
    ax.set_aspect(1 / math.cos(math.radians((miny + maxy) / 2)))
    ax.axis("off")

    # Scale bar: 50 km at this latitude
    lat0 = miny + 0.10
    km_per_deg = 111.32 * math.cos(math.radians(lat0))
    x0 = maxx - 0.05 - 50 / km_per_deg
    ax.plot([x0, x0 + 50 / km_per_deg], [lat0, lat0], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x0 + 25 / km_per_deg, lat0 + 0.04, "50 km", ha="center", va="bottom", fontsize=8, color=INK)

    ax.text(maxx + 0.05, miny - 0.05, "Boundaries: © EuroGeographics (Eurostat GISCO, NUTS 2021)",
            ha="right", va="bottom", fontsize=6.5, color=GREY)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"catchment_map.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "catchment_map.png")


if __name__ == "__main__":
    main()
