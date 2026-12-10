"""
EIA-860M planned generators -> eia860m_planned.gpkg ; LBNL Queued Up project file -> lbnl_queue.csv
and lbnl_queue_county.gpkg (points at 2020 Census county population-weighted centroids; queue file has no coordinates).
"""
import geopandas as gpd, pandas as pd, numpy as np, pathlib, glob
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
RAW = ROOT_PATH / "data_raw"; OUT = ROOT_PATH / "data_processed"
f = sorted(glob.glob(str(RAW / "eia860m" / "*_generator20*.xlsx")))[-1]
p = pd.read_excel(f, sheet_name="Planned", skiprows=2)
p = p[pd.to_numeric(p["Plant ID"], errors="coerce").notna()].copy()     # drop footnote rows
p = p.drop(columns=["Google Map", "Bing Map"], errors="ignore")
p.columns = [c.lower().replace(" (mw)", "_mw").replace(" ", "_") for c in p.columns]
p["latitude"] = pd.to_numeric(p["latitude"], errors="coerce"); p["longitude"] = pd.to_numeric(p["longitude"], errors="coerce")
nocoord = p["latitude"].isna() | p["longitude"].isna()
print("860M planned rows", len(p), "missing coords", int(nocoord.sum()), "file", f)
p["lat"] = p["latitude"]; p["lon"] = p["longitude"]; p["source_file"] = pathlib.Path(f).name
g = gpd.GeoDataFrame(p[~nocoord], geometry=gpd.points_from_xy(p.loc[~nocoord, "lon"], p.loc[~nocoord, "lat"]), crs=4326).to_crs(5070)
g.to_file(OUT / "eia860m_planned.gpkg", layer="eia860m_planned", driver="GPKG")
print(g["status"].value_counts().to_dict()); print("MW", round(g["nameplate_capacity_mw"].astype(float).sum()))
# --- LBNL queue ---
q = pd.read_excel(RAW / "lbnl" / "lbnl_ix_queue_data_file_thru2025.xlsx", sheet_name="03. Complete Queue Data", skiprows=1)
q = q.loc[:, ~q.columns.astype(str).str.startswith("Unnamed", na=False)]
q.to_csv(OUT / "lbnl_queue_thru2025.csv", index=False)
print("queue rows", len(q), q["q_status"].value_counts().to_dict())
cen = pd.read_csv(RAW / "census" / "CenPop2020_Mean_CO.txt", dtype={"STATEFP": str, "COUNTYFP": str}, encoding="utf-8-sig")
cen["fips_code"] = (cen["STATEFP"] + cen["COUNTYFP"]).astype(int)
q["fips_code"] = pd.to_numeric(q["fips_code"], errors="coerce")
m = q.merge(cen[["fips_code", "LATITUDE", "LONGITUDE"]], on="fips_code", how="left")
ok = m["LATITUDE"].notna()
print("queue rows matched to county centroid", int(ok.sum()), "unmatched", int((~ok).sum()))
m = m.rename(columns={"LATITUDE": "lat", "LONGITUDE": "lon"}); m["geom_note"] = "2020 Census county population-weighted centroid (not project location)"
for c in m.columns:
    if m[c].dtype == object: m[c] = m[c].astype(str).replace("nan", None)
gq = gpd.GeoDataFrame(m[ok], geometry=gpd.points_from_xy(m.loc[ok, "lon"], m.loc[ok, "lat"]), crs=4326).to_crs(5070)
gq.to_file(OUT / "lbnl_queue_county.gpkg", layer="lbnl_queue_county", driver="GPKG")
