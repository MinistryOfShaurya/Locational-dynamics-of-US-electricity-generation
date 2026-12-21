#!/usr/bin/env python3
"""
County population 1950-2020 assigned to 2020 county FIPS, with land area and density. Boundaries are not converted:
a county created later has no population for the years before it.
Also builds the FIPS crosswalk used by the other 02a scripts.
Sources: NBER cencounts (1950-1990), Census intercensal files, CenPop 2010 and 2020, TIGER 2020
"""
import csv
import datetime as dt
import hashlib
import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
ROOT = ROOT_PATH
RAW = ROOT / "data_raw" / "socio"
RAWC = ROOT / "data_raw" / "census"
OUT = ROOT / "data_processed"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"}


# SHA-256 of three Census files as used for the paper. cc-est2020int-alldata.csv is over 100 MB, is not stored in the
# repository and is downloaded on the first run.
# The Census Bureau can replace a file at the same address: a file that differs is used, with a warning.
KNOWN_SHA256 = {"cc-est2020int-alldata.csv": "5e08b698433316c2643c3986a8046e5dffbbcc99c06b6e14d54c55f1600dc900",
                "co-est00int-tot.csv": "273e56203b61c2ccfb05a54c9b2b025b0521e3764b175469ca22bcad4b6ae8f6",
                "tl_2020_us_county.zip": "a490d33145b8cd308b0b53113d4bb31575b84a2b4cf6ec28fa5855be37559d8d"}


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


# ============ crosswalk ============
# (a) legacy FIPS that sit wholly in one 2020 county -> summed into it
DIRECT = {
    "12025": ("12086", "Dade County FL renamed Miami-Dade, new FIPS 1997"),
    "46113": ("46102", "Shannon County SD renamed Oglala Lakota 2015"),
    "02270": ("02158", "Wade Hampton CA AK renamed Kusilvak 2015"),
    "29193": ("29186", "Ste. Genevieve MO: old code 29193 used in 1970s files"),
    "46131": ("46071", "Washabaugh County SD annexed to Jackson County 1979"),
    "46001": ("46041", "Armstrong County SD annexed to Dewey County 1952/54"),
    "51515": ("51019", "Bedford city VA merged into Bedford County 2013"),
    "51560": ("51005", "Clifton Forge city VA merged into Alleghany County 2001"),
    "51780": ("51083", "South Boston city VA merged into Halifax County 1995"),
    "51123": ("51800", "Nansemond County VA -> Nansemond city 1972 -> Suffolk city 1974"),
    "51055": ("51650", "Elizabeth City County VA annexed to Hampton city 1952"),
    "51189": ("51700", "Warwick County VA -> Warwick city 1952 -> Newport News 1958"),
    "51129": ("51550", "Norfolk County VA (+South Norfolk city) -> Chesapeake city 1963; Norfolk Co. also lost territory to Norfolk/Portsmouth by 1950s annexation"),
    "51785": ("51550", "South Norfolk city VA -> Chesapeake city 1963"),
    "51151": ("51810", "Princess Anne County VA annexed to Virginia Beach city 1963"),
}

# (b) groups of 2020 counties combined to keep boundaries consistent over 1950-2020
GROUPS = [
    # --- new counties created from parents after 1950 ---
    (["04012", "04027"], "La Paz AZ formed from Yuma 1983"),
    (["35006", "35061"], "Cibola NM formed from Valencia 1981"),
    (["55078", "55115", "55083"], "Menominee WI formed 1961 from Shawano and Oconto"),
    (["08014", "08013", "08001", "08059", "08123"], "Broomfield CO formed 2001 from Boulder, Adams, Jefferson, Weld"),
    (["30031", "30067"], "Yellowstone NP (MT part, legacy 30113) absorbed by Gallatin and Park MT 1997"),
    (["56039", "56029"], "Yellowstone NP (WY part, legacy 56047) included in Teton and Park WY from 1970"),
    # --- Virginia independent cities combined with counties (Forstall 1995 notes / BEA practice) ---
    (["51013", "51510"], "VA: Alexandria city with Arlington"),
    (["51059", "51600", "51610"], "VA: Fairfax County with Fairfax city (1961) and Falls Church city"),
    (["51191", "51520"], "VA: Bristol city with Washington County"),
    (["51163", "51530", "51678"], "VA: Rockbridge with Buena Vista and Lexington (1966) cities"),
    (["51003", "51540"], "VA: Charlottesville city with Albemarle"),
    (["51550", "51710", "51740", "51810"], "VA: Chesapeake, Norfolk, Portsmouth, Virginia Beach (former Norfolk & Princess Anne Cos.)"),
    (["51053", "51570", "51730"], "VA: Dinwiddie with Colonial Heights and Petersburg cities"),
    (["51005", "51580"], "VA: Alleghany with Covington (1952) and Clifton Forge cities"),
    (["51143", "51590"], "VA: Pittsylvania with Danville city"),
    (["51081", "51595"], "VA: Greensville with Emporia city (1967)"),
    (["51175", "51620"], "VA: Southampton with Franklin city (1961)"),
    (["51177", "51630"], "VA: Spotsylvania with Fredericksburg city"),
    (["51035", "51077", "51640"], "VA: Carroll and Grayson with Galax city (1953)"),
    (["51650", "51700"], "VA: Hampton and Newport News (former Elizabeth City & Warwick Cos.)"),
    (["51165", "51660"], "VA: Rockingham with Harrisonburg city"),
    (["51149", "51670"], "VA: Prince George with Hopewell city"),
    (["51031", "51680", "51019"], "VA: Campbell and Bedford (incl. former Bedford city) with Lynchburg city"),
    (["51153", "51683", "51685"], "VA: Prince William with Manassas and Manassas Park cities (1975)"),
    (["51089", "51690"], "VA: Henry with Martinsville city"),
    (["51195", "51720"], "VA: Wise with Norton city (1954)"),
    (["51199", "51735", "51095", "51830"], "VA: York, James City with Poquoson (1975) and Williamsburg cities"),
    (["51121", "51750"], "VA: Montgomery with Radford city"),
    (["51087", "51041", "51760"], "VA: Henrico and Chesterfield with Richmond city"),
    (["51161", "51770", "51775"], "VA: Roanoke County with Roanoke and Salem (1968) cities"),
    (["51015", "51790", "51820"], "VA: Augusta with Staunton and Waynesboro cities"),
    (["51069", "51840"], "VA: Frederick with Winchester city"),
    (["51083"], "VA: Halifax (incl. former South Boston city)"),
]
ALASKA_NOTE = ("Alaska: all boroughs/census areas form one group (state total) because 1950 data exist only "
               "for 4 judicial divisions and borough/census-area boundaries changed in 1960-2019")


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def build_crosswalk(fips2020):
    """Return dataframe: fips2020, harm_group, harm_note (one row per 2020 county)."""
    uf = UF()
    notes = {}
    for f in fips2020:
        uf.find(f)
    for members, note in GROUPS:
        for m in members:
            assert m in fips2020, m
            notes.setdefault(m, []).append(note)
        for m in members[1:]:
            uf.union(members[0], m)
    ak = sorted(f for f in fips2020 if f.startswith("02"))
    for m in ak[1:]:
        uf.union(ak[0], m)
    for m in ak:
        notes.setdefault(m, []).append(ALASKA_NOTE)
    for old, (new, note) in DIRECT.items():
        notes.setdefault(new, []).append(f"includes legacy {old}: {note}")
    rows = []
    for f in sorted(fips2020):
        root = uf.find(f)
        rows.append((f, root, "; ".join(dict.fromkeys(notes.get(f, [])))))
    cw = pd.DataFrame(rows, columns=["fips", "root", "harm_note"])
    sizes = cw.groupby("root").fips.transform("size")
    cw["harm_group"] = cw.root.where(sizes == 1, "G" + cw.root)
    cw.loc[cw.fips.str.startswith("02", na=False), "harm_group"] = "G02-AK"
    return cw[["fips", "harm_group", "harm_note"]]


def map_source(df, fips2020, cw, year_label):
    """df: columns fips, pop (source geography). Returns (county-level by 2020 fips, group-level)."""
    df = df.copy()
    df["fips2020"] = df.fips.map(lambda f: DIRECT[f][0] if f in DIRECT else (f if f in fips2020 else None))
    g = cw.set_index("fips").harm_group
    df["harm_group"] = df.fips2020.map(g)
    # legacy units with no single 2020 target -> group only
    legacy_group = {"30113": g["30031"], "56047": g["56039"]}
    m = df.harm_group.isna()
    df.loc[m & df.fips.str.startswith("02", na=False), "harm_group"] = "G02-AK"
    df.loc[m, "harm_group"] = df.loc[m, "harm_group"].fillna(df.loc[m, "fips"].map(legacy_group))
    bad = df[df.harm_group.isna() & df["pop"].fillna(0).gt(0)]
    if len(bad):
        raise SystemExit(f"{year_label}: unmapped source units with population:\n{bad}")
    cty = df.dropna(subset=["fips2020"]).groupby("fips2020", as_index=True)["pop"].sum(min_count=1)
    grp = df.dropna(subset=["harm_group"]).groupby("harm_group")["pop"].sum(min_count=1)
    return cty, grp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pe = RAW / "popest"
    f00 = dl("https://www2.census.gov/programs-surveys/popest/datasets/2000-2010/intercensal/county/co-est00int-tot.csv",
             pe / "co-est00int-tot.csv")
    f1020 = dl("https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/intercensal/county/asrh/cc-est2020int-alldata.csv",
               pe / "cc-est2020int-alldata.csv")
    ftl = dl("https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip",
             RAW / "tiger" / "tl_2020_us_county.zip")

    # 2020 county universe (50 states + DC) from CenPop2020
    c20 = pd.read_csv(RAWC / "CenPop2020_Mean_CO.txt", dtype=str, encoding="utf-8-sig")
    c20["fips"] = c20.STATEFP + c20.COUNTYFP
    c20 = c20[c20.STATEFP != "72"].copy()
    c20["pop"] = c20.POPULATION.astype(float)
    fips2020 = set(c20.fips)
    cw = build_crosswalk(fips2020)
    legacy = pd.DataFrame([(k, v[0], v[1]) for k, v in DIRECT.items()], columns=["legacy_fips", "fips", "note"])
    xw = cw.merge(legacy.groupby("fips").legacy_fips.agg(";".join).rename("legacy_fips_mapped_in"),
                  left_on="fips", right_index=True, how="left")
    xw.to_csv(OUT / "county_fips_crosswalk_to2020.csv", index=False)
    legacy.to_csv(OUT / "county_fips_legacy_direct_map.csv", index=False)

    res_cty, res_grp, src = {}, {}, {}
    # 1950-1990: NBER cencounts
    cc = pd.read_csv(RAWC / "cencounts.csv", dtype={"fips": str}, na_values=".")
    cc = cc[~cc.fips.str.endswith("000", na=False) | cc.fips.str.contains(r"\.", na=False)]
    cc = cc[cc.fips.str[:2] != "00"]
    for y in range(1950, 2000, 10):
        d = cc[["fips", f"pop{y}"]].rename(columns={f"pop{y}": "pop"})
        res_cty[y], res_grp[y] = map_source(d, fips2020, cw, y)
        src[y] = "NBER cencounts (Census/Forstall 1995, as published)"

    # 2000: April 1 2000 estimates base (2010 county geography)
    t = pd.read_csv(f00, dtype={"STATE": str, "COUNTY": str}, encoding="latin1")
    t = t[t.SUMLEV == 50]
    t["fips"] = t.STATE.str.zfill(2) + t.COUNTY.str.zfill(3)
    d = t[["fips"]].assign(pop=t.ESTIMATESBASE2000.astype(float))
    res_cty[2000], res_grp[2000] = map_source(d, fips2020, cw, 2000)

    # 2010: 2010 Census counts (CenPop2010; 2010 geography)
    c10 = pd.read_csv(RAWC / "CenPop2010_Mean_CO.txt", dtype=str, encoding="latin1")
    c10["fips"] = c10.STATEFP.str.zfill(2) + c10.COUNTYFP.str.zfill(3)
    c10 = c10[c10.STATEFP != "72"]
    d = c10[["fips"]].assign(pop=c10.POPULATION.astype(float))
    res_cty[2010], res_grp[2010] = map_source(d, fips2020, cw, 2010)
    # Chugach (02063) / Copper River (02066) split from Valdez-Cordova (02261) in 2019:
    ic = pd.read_csv(f1020, usecols=["SUMLEV", "STATE", "COUNTY", "YEAR", "AGEGRP", "TOT_POP"],
                     dtype={"STATE": str, "COUNTY": str}, encoding="latin1")
    ic = ic[(ic.AGEGRP == 0)]
    ic["fips"] = ic.STATE.str.zfill(2) + ic.COUNTY.str.zfill(3)
    base10 = ic[ic.YEAR == 1].set_index("fips").TOT_POP
    for f in ["02063", "02066"]:
        res_cty[2010].loc[f] = float(base10[f])
    # 2020: 2020 Census counts (CenPop2020)
    d = c20[["fips", "pop"]]
    res_cty[2020], res_grp[2020] = map_source(d, fips2020, cw, 2020)
    # cross-check 2020 with intercensal YEAR=12 (April 1 2020 census) and 2010 with YEAR=1 (base)
    chk20 = ic[ic.YEAR == 12].set_index("fips").TOT_POP
    diff20 = (res_cty[2020] - chk20.reindex(res_cty[2020].index)).abs()
    print("2020 CenPop vs intercensal Apr-2020: max abs diff", diff20.max(), "n diff>0:", int((diff20 > 0).sum()))

    years = list(range(1950, 2030, 10))
    out = cw.copy()
    names = c20.set_index("fips")
    out.insert(1, "state_fips", out.fips.str[:2])
    out.insert(2, "state_name", out.fips.map(names.STNAME))
    out.insert(3, "county_name", out.fips.map(names.COUNAME))
    for y in years:
        out[f"pop{y}"] = out.fips.map(res_cty[y]).astype("Int64")

    # land area from TIGER 2020
    import geopandas as gpd
    tl = gpd.read_file(f"zip://{ftl}", columns=["GEOID", "ALAND", "AWATER"], ignore_geometry=True)
    tl = pd.DataFrame(tl).set_index("GEOID")
    out["aland_km2"] = out.fips.map(tl.ALAND.astype(float) / 1e6)
    out["aland_sqmi"] = out.aland_km2 / 2.589988110336
    for y in years:
        out[f"dens{y}_per_km2"] = (out[f"pop{y}"].astype(float) / out.aland_km2).round(3)
    out["boundary_consistent_1950_2020"] = (~out.harm_group.str.startswith("G", na=False))
    out["harm_note"] = out.harm_note.fillna("")
    out["notes"] = ""
    out.loc[out.fips.isin(["02063", "02066"]), "notes"] = ("pop2010 = 2010-2020 intercensal April 1 2010 estimates base "
                                                           "(2010 Census reported Valdez-Cordova 02261 only); pop2000 NA")
    cols = (["fips", "state_fips", "state_name", "county_name"] + [f"pop{y}" for y in years] +
            ["aland_km2", "aland_sqmi"] + [f"dens{y}_per_km2" for y in years] +
            ["harm_group", "boundary_consistent_1950_2020", "harm_note", "notes"])
    out = out[cols].sort_values("fips")
    out.to_csv(OUT / "county_pop_1950_2020.csv", index=False)

    # group-level file
    grp = cw.groupby("harm_group").agg(member_fips=("fips", lambda s: ";".join(sorted(s))),
                                        n_members=("fips", "size")).reset_index()
    for y in years:
        grp[f"pop{y}"] = grp.harm_group.map(res_grp[y]).astype("Int64")
    land = out.groupby("harm_group").aland_km2.sum()
    grp["aland_km2"] = grp.harm_group.map(land)
    for y in years:
        grp[f"dens{y}_per_km2"] = (grp[f"pop{y}"].astype(float) / grp.aland_km2).round(3)
    grp.to_csv(OUT / "county_pop_1950_2020_harmonized_groups.csv", index=False)

    # checks
    for y in years:
        print(y, "county-sum", int(out[f"pop{y}"].sum()), "group-sum", int(grp[f"pop{y}"].sum()),
              "n non-missing counties", int(out[f"pop{y}"].notna().sum()))
    print("rows", len(out), "groups", len(grp), "multi-member groups", int((grp.n_members > 1).sum()))


if __name__ == "__main__":
    main()
