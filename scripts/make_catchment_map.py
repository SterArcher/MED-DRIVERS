"""Map of UMC Maribor and its catchment for tertiary referrals, with the general hospitals in it (unnamed dots).
The population of the catchment is printed and written to a CSV (not shown on the map).

Catchment: Podravska, Pomurska, Koroška and Savinjska without the Upper Savinja Valley. Co-author comment on the draft
(Dec 2026): Zasavska and part of Savinjska gravitate to Ljubljana, at least for HEMS transports (Logarska dolina and
Gornji Grad are flown to Ljubljana, Celje sometimes). Out: Zasavska and the Upper Savinja Valley (EXCLUDED). Celje
stays in; the population without the Celje administrative unit is printed as a sensitivity figure (SOMETIMES_LJUBLJANA).

Data (data/raw; fetch() downloads what is missing):
  lau/lau_si_2024.geojson                municipalities, Eurostat GISCO LAU 2024, 1:1 million, Slovenia only
  population/surs_05C4004S_2026H2.json   population by municipality, 1 July 2026, SURS table 05C4004S
  population/surs_05C2004S_2026H2.json   population by statistical region, SURS 05C2004S (checks the sums)
  ndvi/nuts3_si.geojson                  statistical regions, NUTS 2021 level 3 (assigns municipalities to regions)
Regions and the catchment outline are drawn from the municipalities, so all borders come from one source.
Hospital coordinates are from OpenStreetMap (Nominatim, Dec 2026).

Run from the repository root:  python scripts/make_catchment_map.py
Writes outputs/maps/catchment_map.png (300 dpi) and .pdf, and outputs/maps/catchment_population.csv.
"""
import json
import math
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from shapely.geometry import shape
from shapely.ops import polylabel, unary_union

ROOT = Path(__file__).resolve().parents[1]
NUTS = ROOT / "data/raw/ndvi/nuts3_si.geojson"
LAU = ROOT / "data/raw/lau/lau_si_2024.geojson"
LAU_URL = "https://gisco-services.ec.europa.eu/distribution/v2/lau/geojson/LAU_RG_01M_2024_4326.geojson"
HALF_YEAR = "2026H2"     # SURS half-year: population on 1 July 2026
POP_DATE = "1 July 2026"
POP_MUNI = ROOT / f"data/raw/population/surs_05C4004S_{HALF_YEAR}.json"
POP_REGION = ROOT / f"data/raw/population/surs_05C2004S_{HALF_YEAR}.json"
OUT = ROOT / "outputs/maps"

CATCHMENT_REGIONS = ["Podravska", "Pomurska", "Koroška", "Savinjska"]
EXCLUDED = {  # Upper Savinja Valley (Zgornja Savinjska dolina), Savinjska region: HEMS transports go to Ljubljana
    "030": "Gornji Grad", "062": "Ljubno", "067": "Luče", "079": "Mozirje", "083": "Nazarje",
    "209": "Rečica ob Savinji", "180": "Solčava",
}
SOMETIMES_LJUBLJANA = {"011": "Celje", "127": "Štore", "139": "Vojnik", "155": "Dobrna"}  # administrative unit Celje

UMC = (15.6489, 46.5527)   # (lon, lat), OpenStreetMap
HOSPITALS = {  # general hospitals in the catchment, OpenStreetMap; marked, not named
    "SB Celje": (15.2615, 46.2336), "SB Murska Sobota": (16.1889, 46.6498), "SB Ptuj": (15.8762, 46.4265),
    "SB Slovenj Gradec": (15.0816, 46.5083),
}
# Region name positions (lon, lat): searched so each name sits inside its region and clear of the dots
LABELS = {"Podravska": (15.78, 46.355), "Pomurska": (16.20, 46.56), "Koroška": (15.18, 46.597), "Savinjska": (15.25, 46.31)}
EXCLUDED_LABEL = (14.47, 46.53)   # too narrow to hold its name: labelled in the grey to the west, with a leader

# Colours of the other article figures (notebooks/04_article_outputs.ipynb)
BLUE, GREY, NEUTRAL, INK, INK2 = "#2a78d6", "#8a8984", "#f0efec", "#1f1f1d", "#52514e"
CATCH_FILL = "#cfe0f5"   # light step of BLUE

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})


def fetch():
    """Download the raw files that are missing: population from the SURS PxWeb API (JSON-stat 2), municipalities
    from GISCO (the EU-wide file, ~150 MB, is read once and reduced to Slovenia)."""
    for table, path in (("05C4004S", POP_MUNI), ("05C2004S", POP_REGION)):
        if path.exists():
            continue
        query = {"query": [{"code": "SPOL", "selection": {"filter": "item", "values": ["0"]}},          # both sexes
                           {"code": "POLLETJE", "selection": {"filter": "item", "values": [HALF_YEAR]}},
                           {"code": "STAROST", "selection": {"filter": "item", "values": ["0"]}}],      # all ages
                 "response": {"format": "json-stat2"}}
        req = urllib.request.Request(f"https://pxweb.stat.si/SiStatData/api/v1/en/Data/{table}.px",
                                     data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    if not LAU.exists():
        with urllib.request.urlopen(LAU_URL, timeout=900) as r:
            eu = json.load(r)
        eu["features"] = [f for f in eu["features"] if f["properties"]["CNTR_CODE"] == "SI"]
        LAU.parent.mkdir(parents=True, exist_ok=True)
        LAU.write_text(json.dumps(eu, ensure_ascii=False), encoding="utf-8")


def read_jsonstat(path):
    """Population by code from a one-dimensional SURS JSON-stat 2 extract: {code: (label, population)}."""
    j = json.loads(path.read_text(encoding="utf-8"))
    dim = next(d for d, n in zip(j["id"], j["size"]) if n > 1)
    cat = j["dimension"][dim]["category"]
    return {code: (cat["label"][code], j["value"][i]) for code, i in cat["index"].items()}


def municipalities():
    """One row per municipality: code, name, region (NUTS-3 polygon with the largest overlap), population, geometry,
    in_catchment. Region sums must reproduce the SURS regional figures exactly."""
    regions = {f["properties"]["NAME_LATN"]: shape(f["geometry"])
               for f in json.loads(NUTS.read_text(encoding="utf-8"))["features"]}
    pop = read_jsonstat(POP_MUNI)
    rows = []
    for f in json.loads(LAU.read_text(encoding="utf-8"))["features"]:
        code, geom = f["properties"]["GISCO_ID"].split("_")[1], shape(f["geometry"])
        region = max(regions, key=lambda r: regions[r].intersection(geom).area)
        name, n = pop[code]
        rows.append({"code": code, "municipality": name, "region": region, "population": n, "geometry": geom})
    m = pd.DataFrame(rows)
    assert len(m) == len(pop) - 1 == 212, "municipalities in GISCO and SURS differ"   # SURS also has SLOVENIA
    assert set(EXCLUDED) | set(SOMETIMES_LJUBLJANA) <= set(m["code"])
    assert (m.loc[m["code"].isin(EXCLUDED), "region"] == "Savinjska").all()
    check = {label: n for code, (label, n) in read_jsonstat(POP_REGION).items() if code != "0"}
    by_region = m.groupby("region")["population"].sum()
    assert by_region.to_dict() == check, f"region sums differ from SURS: {by_region.to_dict()} vs {check}"
    m["in_catchment"] = m["region"].isin(CATCHMENT_REGIONS) & ~m["code"].isin(EXCLUDED)
    return m


def add_geom(ax, geom, **kw):
    """Polygon or MultiPolygon as one patch, holes (enclaves) included."""
    verts, codes = [], []
    for p in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
        for ring in [p.exterior, *p.interiors]:
            xy = list(ring.coords)
            verts += xy
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(xy) - 2) + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), **kw))


def add_outline(ax, geom, **kw):
    for line in (geom.boundary.geoms if geom.boundary.geom_type == "MultiLineString" else [geom.boundary]):
        ax.plot(*line.xy, **kw)


def main():
    fetch()
    m = municipalities()
    fig, ax = plt.subplots(figsize=(6.5, 4.4))

    # municipalities filled (edge in the fill colour hides hairline gaps), then region borders in white
    for _, r in m.iterrows():
        fill = CATCH_FILL if r["in_catchment"] else NEUTRAL
        add_geom(ax, r["geometry"], facecolor=fill, edgecolor=fill, linewidth=0.3, zorder=1)
    regions = m.groupby("region")["geometry"].apply(unary_union)
    for geom in regions:
        add_outline(ax, geom, color="white", linewidth=1.0, zorder=2, solid_joinstyle="round")
    catchment = unary_union(m.loc[m["in_catchment"], "geometry"].tolist())
    add_outline(ax, catchment, color=BLUE, linewidth=1.6, zorder=3, solid_joinstyle="round")

    # region names
    for region, (lx, ly) in LABELS.items():
        ax.text(lx, ly, region, ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
    excl = unary_union(m.loc[m["code"].isin(EXCLUDED), "geometry"].tolist())
    inner = polylabel(max(getattr(excl, "geoms", [excl]), key=lambda g: g.area), tolerance=0.001)
    ax.annotate("Upper Savinja Valley", (inner.x, inner.y), xytext=EXCLUDED_LABEL, ha="right", va="center",
                fontsize=7, color=INK2, style="italic", zorder=4,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=0))

    # points
    ax.plot(*UMC, marker="*", ms=16, mfc=INK, mec="white", mew=1.2, zorder=6)   # star: not a general hospital dot
    ax.annotate("UMC Maribor (ED)", UMC, xytext=(15.30, 46.80), textcoords="data",
                ha="right", va="center", fontsize=9, fontweight="bold", color=INK, zorder=6,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8, shrinkA=2, shrinkB=8))
    hosp = dict(ls="none", marker="o", ms=4.5, mfc=INK, mec="white", mew=0.8)
    for x, y in HOSPITALS.values():
        ax.plot(x, y, zorder=5, **hosp)
    ax.legend(handles=[
        Patch(facecolor=CATCH_FILL, edgecolor=BLUE, linewidth=1.6, label="Catchment"),
        Line2D([], [], label="General hospital", **hosp),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8, handlelength=1.4, columnspacing=1.8)

    # extent: Slovenia, the other regions in light grey
    minx, miny, maxx, maxy = unary_union(regions.tolist()).bounds
    ax.set_xlim(minx - 0.05, maxx + 0.05)
    ax.set_ylim(miny - 0.05, maxy + 0.12)
    ax.set_aspect(1 / math.cos(math.radians((miny + maxy) / 2)))
    ax.axis("off")

    # scale bar: 50 km at this latitude
    lat0 = miny + 0.10
    km_per_deg = 111.32 * math.cos(math.radians(lat0))
    x0 = maxx - 0.05 - 50 / km_per_deg
    ax.plot([x0, x0 + 50 / km_per_deg], [lat0, lat0], color=INK, lw=2, solid_capstyle="butt")
    ax.text(x0 + 25 / km_per_deg, lat0 + 0.04, "50 km", ha="center", va="bottom", fontsize=8, color=INK)

    ax.text(maxx + 0.05, miny - 0.05, "Boundaries: © EuroGeographics (Eurostat GISCO, LAU 2024)",
            ha="right", va="bottom", fontsize=6.5, color=GREY)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"catchment_map.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    m.drop(columns="geometry").sort_values(["region", "municipality"]).to_csv(OUT / "catchment_population.csv",
                                                                              index=False)

    # summary for the text
    pop_in = m[m["in_catchment"]].groupby("region")["population"].sum()
    total = int(pop_in.sum())
    regional = m.groupby("region")["population"].sum()
    old = regional[["Podravska", "Pomurska", "Koroška", "Savinjska", "Zasavska"]].sum()
    no_celje = total - int(m.loc[m["code"].isin(SOMETIMES_LJUBLJANA), "population"].sum())
    print(f"Population on {POP_DATE} (SURS):")
    for region in CATCHMENT_REGIONS:
        print(f"  {region:<10} {pop_in[region]:>9,}" + (f"  (of {regional[region]:,})" if pop_in[region] != regional[region] else ""))
    print(f"  catchment  {total:>9,}")
    print(f"  previous definition (5 whole regions incl. Zasavska): {old:,}")
    print(f"  Upper Savinja Valley left out: {int(m.loc[m['code'].isin(EXCLUDED), 'population'].sum()):,}; "
          f"Zasavska left out: {regional['Zasavska']:,}")
    print(f"  sensitivity, also without the Celje administrative unit ({', '.join(SOMETIMES_LJUBLJANA.values())}): "
          f"{no_celje:,}")
    print("wrote", OUT / "catchment_map.png", "and", OUT / "catchment_population.csv")


if __name__ == "__main__":
    main()
