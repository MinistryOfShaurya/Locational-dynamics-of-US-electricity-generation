#!/usr/bin/env python3
"""
ACS 2019-2023 tract and county tables (B01003, B19013, B17001, B03002, B15003, B25077)
Adds land area and the 2020 population-weighted tract centroid. Connecticut tracts are matched back to their 2020 GEOID.

Output: data_processed/tract_acs2023.csv, county_acs2023.csv
"""
import csv
import datetime as dt
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
ROOT = ROOT_PATH
RAW = ROOT / "data_raw" / "socio"
RAWC = ROOT / "data_raw" / "census"
OUT = ROOT / "data_processed"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}
SF = "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF"
GZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer"
TABLES = ["b01003", "b19013", "b17001", "b03002", "b15003", "b25077"]
# SHA-256 of the table that is over 100 MB, is not stored in the repository and is downloaded on the first run, as used
# for the paper. The Census Bureau can replace a file at the same address: a file that differs is used, with a warning.
KNOWN_SHA256 = {"acsdt5y2023-b17001.dat": "578e998daf0823a16e923e937cdff470392fcdd5fc1b0f963487ba5672c1c0b7"}


def check_known(dest):
    want = KNOWN_SHA256.get(dest.name)
    if want is None:
        return
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        print(f"WARNING: {dest.name} differs from the file used for the paper (SHA-256 {h.hexdigest()[:12]}..., expected {want[:12]}...)")


def dl(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        check_known(dest)
        return dest
    with requests.get(url, headers=UA, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    check_known(dest)
    log = RAW / "download_log.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "file", "bytes", "downloaded_utc"])
        w.writerow([url, str(dest.relative_to(ROOT)), dest.stat().st_size,
                    dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")])
    return dest


def read_gaz(zp):
    with zipfile.ZipFile(zp) as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        g = pd.read_csv(z.open(name), sep="\t", dtype=str, encoding="latin1")
    g.columns = g.columns.str.strip()
    return g.apply(lambda s: s.str.strip())


def load_tables(files, prefix):
    out = None
    for t, p in files.items():
        keep = None
        d = pd.read_csv(p, sep="|", dtype=str)
        d = d[d.GEO_ID.str.startswith(prefix, na=False)]
        num = d.columns.drop("GEO_ID")
        d[num] = d[num].apply(pd.to_numeric, errors="coerce")
        out = d if out is None else out.merge(d, on="GEO_ID", how="outer")
    return out


def derive(d):
    o = pd.DataFrame({"GEO_ID": d.GEO_ID, "geoid": d.GEO_ID.str.split("US").str[1]})
    o["pop_total"] = d.B01003_E001
    o["pop_total_moe"] = d.B01003_M001
    # medians: negative values are ACS annotation codes (e.g. -666666666 = not computed) -> NA
    o["med_hh_income"] = d.B19013_E001.where(d.B19013_E001 >= 0)
    o["med_hh_income_moe"] = d.B19013_M001.where(d.B19013_M001 >= 0)
    o["med_home_value"] = d.B25077_E001.where(d.B25077_E001 >= 0)
    o["med_home_value_moe"] = d.B25077_M001.where(d.B25077_M001 >= 0)
    o["pov_universe"] = d.B17001_E001
    o["pov_below"] = d.B17001_E002
    o["race_total"] = d.B03002_E001
    o["nh_white"] = d.B03002_E003
    o["nh_black"] = d.B03002_E004
    o["hispanic"] = d.B03002_E012
    o["edu_pop25"] = d.B15003_E001
    o["edu_ba_plus"] = d[[f"B15003_E{i:03d}" for i in range(22, 26)]].sum(axis=1, min_count=4)

    def ratio(a, b):
        return (a / b.replace(0, np.nan)).round(5)
    o["poverty_rate"] = ratio(o.pov_below, o.pov_universe)
    o["nh_white_share"] = ratio(o.nh_white, o.race_total)
    o["nh_black_share"] = ratio(o.nh_black, o.race_total)
    o["hispanic_share"] = ratio(o.hispanic, o.race_total)
    o["ba_plus_share"] = ratio(o.edu_ba_plus, o.edu_pop25)
    o["minority_share"] = (1 - o.nh_white_share).round(5)
    return o


def main():
    acs = RAW / "acs2023"
    files = {t: dl(f"{SF}/data/5YRData/acsdt5y2023-{t}.dat", acs / f"acsdt5y2023-{t}.dat") for t in TABLES}
    for f in ["Geos20235YR.txt", "ACS20235YR_Table_Shells.txt", "README.txt"]:
        dl(f"{SF}/documentation/{f}", acs / f)
    gz = RAW / "gazetteer"
    gt23 = read_gaz(dl(f"{GZ}/2023_Gazetteer/2023_Gaz_tracts_national.zip", gz / "2023_Gaz_tracts_national.zip"))
    gc23 = read_gaz(dl(f"{GZ}/2023_Gazetteer/2023_Gaz_counties_national.zip", gz / "2023_Gaz_counties_national.zip"))
    gt20 = read_gaz(dl(f"{GZ}/2020_Gazetteer/2020_Gaz_tracts_national.zip", gz / "2020_Gaz_tracts_national.zip"))

    geos = pd.read_csv(acs / "Geos20235YR.txt", sep="|", dtype=str, encoding="utf-8-sig",
                       usecols=["GEO_ID", "NAME", "STUSAB", "SUMLEVEL", "COMPONENT"])
    geos = geos[geos.COMPONENT == "00"]

    # ===================== tracts =====================
    t = derive(load_tables(files, "1400000US"))
    t = t.merge(geos[["GEO_ID", "NAME", "STUSAB"]], on="GEO_ID", how="left")
    t.insert(2, "state_fips", t.geoid.str[:2])
    t.insert(3, "county_fips", t.geoid.str[:5])
    g = gt23.rename(columns={"GEOID": "geoid"})[["geoid", "ALAND", "AWATER", "INTPTLAT", "INTPTLONG"]]
    t = t.merge(g, on="geoid", how="left")
    t["aland_km2"] = t.ALAND.astype(float) / 1e6
    t["awater_km2"] = t.AWATER.astype(float) / 1e6
    t["intpt_lat"] = t.INTPTLAT.astype(float)
    t["intpt_lon"] = t.INTPTLONG.astype(float)
    t["pop_density_km2"] = (t.pop_total / t.aland_km2.replace(0, np.nan)).round(3)
    t = t.drop(columns=["ALAND", "AWATER", "INTPTLAT", "INTPTLONG"])

    # 2020 tract GEOID (same except Connecticut)
    t["geoid_2020"] = t.geoid.where(t.state_fips != "09")
    a = gt20[gt20.GEOID.str[:2] == "09"].copy()
    a["tr"] = a.GEOID.str[5:]
    a["lat"], a["lon"] = a.INTPTLAT.astype(float), a.INTPTLONG.astype(float)
    ct = t[t.state_fips == "09"]
    method = pd.Series("identical GEOID", index=t.index)
    method[t.state_fips == "09"] = "CT: no match"
    dist_km = pd.Series(np.nan, index=t.index)
    for i, r in ct.iterrows():
        c = a[a.tr == r.geoid[5:]]
        if c.empty:
            continue
        dlat = np.radians(c.lat - r.intpt_lat)
        dlon = np.radians(c.lon - r.intpt_lon) * np.cos(np.radians(r.intpt_lat))
        dk = 6371.0 * np.sqrt(dlat ** 2 + dlon ** 2)
        j = dk.idxmin()
        if dk[j] <= 5.0:
            t.at[i, "geoid_2020"] = c.at[j, "GEOID"]
            dist_km[i] = round(float(dk[j]), 3)
            method[i] = "CT: tract code + nearest 2020 Gazetteer internal point"
    t["geoid_2020_match"] = method
    t["geoid_2020_match_dist_km"] = dist_km

    cp = pd.read_csv(RAWC / "CenPop2020_Mean_TR.txt", dtype=str, encoding="utf-8-sig")
    cp["geoid_2020"] = cp.STATEFP + cp.COUNTYFP + cp.TRACTCE
    cp = cp.rename(columns={"POPULATION": "cenpop2020_pop", "LATITUDE": "cenpop2020_lat", "LONGITUDE": "cenpop2020_lon"})
    cp = cp[["geoid_2020", "cenpop2020_pop", "cenpop2020_lat", "cenpop2020_lon"]]
    for c in ["cenpop2020_pop", "cenpop2020_lat", "cenpop2020_lon"]:
        cp[c] = pd.to_numeric(cp[c])
    t = t.merge(cp, on="geoid_2020", how="left")
    t.to_csv(OUT / "tract_acs2023.csv", index=False)
    print("tracts", len(t), "with land area", int(t.aland_km2.notna().sum()), "with cenpop", int(t.cenpop2020_lat.notna().sum()))
    print(t.geoid_2020_match.value_counts())
    print(t[["pop_total", "med_hh_income", "poverty_rate", "ba_plus_share", "med_home_value"]].describe().T)

    # ===================== counties =====================
    c = derive(load_tables(files, "0500000US"))
    c = c.merge(geos[["GEO_ID", "NAME", "STUSAB"]], on="GEO_ID", how="left")
    c.insert(2, "state_fips", c.geoid.str[:2])
    g = gc23.rename(columns={"GEOID": "geoid"})[["geoid", "ALAND", "AWATER", "INTPTLAT", "INTPTLONG"]]
    c = c.merge(g, on="geoid", how="left")
    c["aland_km2"] = c.ALAND.astype(float) / 1e6
    c["intpt_lat"] = c.INTPTLAT.astype(float)
    c["intpt_lon"] = c.INTPTLONG.astype(float)
    c["pop_density_km2"] = (c.pop_total / c.aland_km2).round(3)
    c = c.drop(columns=["ALAND", "AWATER", "INTPTLAT", "INTPTLONG"])
    c["note"] = np.where(c.geoid.str.match(r"^091[1-9]0$", na=False),
                         "CT planning region (2022+ county equivalent); not comparable to pre-2022 CT counties", "")
    c.to_csv(OUT / "county_acs2023.csv", index=False)
    print("counties", len(c), "with land", int(c.aland_km2.notna().sum()), "PR", int((c.state_fips == "72").sum()))


if __name__ == "__main__":
    main()
