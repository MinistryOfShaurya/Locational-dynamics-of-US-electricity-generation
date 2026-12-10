#!/usr/bin/env python3
"""
Census urban areas of 2020 (tl_2023_us_uac20) and 2010 (tl_2010_us_uac10) with their population, EPSG:5070

Output: data_processed/urban_areas_2020.gpkg, urban_areas_2010.gpkg
"""
import csv
import datetime as dt
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
ROOT = ROOT_PATH
RAW = ROOT / "data_raw" / "socio"
OUT = ROOT / "data_processed"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}


def dl(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, headers=UA, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    log = RAW / "download_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "file", "bytes", "downloaded_utc"])
        w.writerow([url, str(dest.relative_to(ROOT)), dest.stat().st_size,
                    dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")])
    return dest


def main():
    d = RAW / "urban_areas"
    z20 = dl("https://www2.census.gov/geo/tiger/TIGER2023/UAC/tl_2023_us_uac20.zip", d / "tl_2023_us_uac20.zip")
    z10 = dl("https://www2.census.gov/geo/tiger/TIGER2010/UA/2010/tl_2010_us_uac10.zip", d / "tl_2010_us_uac10.zip")
    l20 = dl("https://www2.census.gov/geo/docs/reference/ua/2020_Census_ua_list_all.xlsx", d / "2020_Census_ua_list_all.xlsx")
    l10 = dl("https://www2.census.gov/geo/docs/reference/ua/ua_list_all.txt", d / "ua_list_all.txt")

    # ============ 2020 ============
    g = gpd.read_file(f"zip://{z20}")
    pop = pd.read_excel(l20, dtype={"UACE": str})
    pop["UACE"] = pop.UACE.str.zfill(5)
    g = g.merge(pop[["UACE", "POP", "HOUSING"]], left_on="UACE20", right_on="UACE", how="left")
    o = gpd.GeoDataFrame({
        "UACE": g.UACE20, "NAME": g.NAME20, "NAMELSAD": g.NAMELSAD20,
        "type": "Urban Area (2020 criteria; UA/UC distinction discontinued)",
        "pop2020": g.POP.astype("Int64"), "housing2020": g.HOUSING.astype("Int64"),
        "pop_ge_50k": g.POP.ge(50000),
        "aland_km2": g.ALAND20 / 1e6, "awater_km2": g.AWATER20 / 1e6,
        "intpt_lat": g.INTPTLAT20.astype(float), "intpt_lon": g.INTPTLON20.astype(float),
    }, geometry=g.geometry, crs=g.crs).to_crs(5070)
    o.to_file(OUT / "urban_areas_2020.gpkg", layer="urban_areas_2020", driver="GPKG")
    print("2020 UAs", len(o), "pop matched", int(o.pop2020.notna().sum()), "total pop", int(o.pop2020.sum()))

    # ============ 2010 ============
    g = gpd.read_file(f"zip://{z10}")
    # ua_list_all.txt is fixed width with right-aligned numbers -> parse each record with a regex
    import re
    rx = re.compile(r"^(\d{5})\s+(.*?)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$")
    recs = []
    with open(l10, encoding="latin1") as fh:
        next(fh)
        for line in fh:
            m = rx.match(line.rstrip())
            if m:
                recs.append((m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(10)))
            elif line.strip():
                raise SystemExit(f"unparsed line in ua_list_all.txt: {line!r}")
    lst = pd.DataFrame(recs, columns=["UACE", "NAME", "POP", "HU", "LSADC"])
    g = g.merge(lst[["UACE", "POP", "HU"]], left_on="UACE10", right_on="UACE", how="left")
    o = gpd.GeoDataFrame({
        "UACE": g.UACE10, "NAME": g.NAME10, "NAMELSAD": g.NAMELSAD10,
        "UATYP": g.UATYP10,
        "type": g.UATYP10.map({"U": "Urbanized Area (50,000+)", "C": "Urban Cluster (2,500-49,999)"}),
        "pop2010": g.POP.astype("Int64"), "housing2010": g.HU.astype("Int64"),
        "aland_km2": g.ALAND10 / 1e6, "awater_km2": g.AWATER10 / 1e6,
        "intpt_lat": g.INTPTLAT10.astype(float), "intpt_lon": g.INTPTLON10.astype(float),
    }, geometry=g.geometry, crs=g.crs).to_crs(5070)
    o.to_file(OUT / "urban_areas_2010.gpkg", layer="urban_areas_2010", driver="GPKG")
    print("2010 UAs", len(o), "pop matched", int(o.pop2010.notna().sum()), "total pop", int(o.pop2010.sum()))
    print(o["type"].value_counts())


if __name__ == "__main__":
    main()
