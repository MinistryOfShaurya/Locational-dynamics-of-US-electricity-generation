#!/usr/bin/env python3
"""
2020 county and state boundaries for the maps (cb_2020, 1:500,000), 50 states + DC, EPSG:5070

Output: data_processed/counties_2020.gpkg, states_2020.gpkg
"""
import csv
import datetime as dt
from pathlib import Path

import geopandas as gpd
import requests

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
ROOT = ROOT_PATH
RAW = ROOT / "data_raw" / "socio"
OUT = ROOT / "data_processed"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
DROP = {"60", "66", "69", "72", "78"}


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
    t = RAW / "tiger"
    zc = dl("https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_county_500k.zip", t / "cb_2020_us_county_500k.zip")
    zs = dl("https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_state_500k.zip", t / "cb_2020_us_state_500k.zip")
    c = gpd.read_file(f"zip://{zc}")
    c = c[~c.STATEFP.isin(DROP)].copy()
    c["region"] = c.STATEFP.map(lambda s: "AK" if s == "02" else ("HI" if s == "15" else "CONUS"))
    c["aland_km2"] = c.ALAND / 1e6
    c = c.rename(columns={"GEOID": "fips"})[["fips", "STATEFP", "COUNTYFP", "NAME", "NAMELSAD", "STUSPS",
                                             "STATE_NAME", "LSAD", "ALAND", "AWATER", "aland_km2", "region",
                                             "geometry"]].to_crs(5070)
    c.to_file(OUT / "counties_2020.gpkg", layer="counties_2020", driver="GPKG")
    s = gpd.read_file(f"zip://{zs}")
    s = s[~s.STATEFP.isin(DROP)].copy()
    s["region"] = s.STATEFP.map(lambda x: "AK" if x == "02" else ("HI" if x == "15" else "CONUS"))
    s = s[["STATEFP", "STUSPS", "NAME", "ALAND", "AWATER", "region", "geometry"]].to_crs(5070)
    s.to_file(OUT / "states_2020.gpkg", layer="states_2020", driver="GPKG")
    print("counties", len(c), c.region.value_counts().to_dict(), "states", len(s))


if __name__ == "__main__":
    main()
