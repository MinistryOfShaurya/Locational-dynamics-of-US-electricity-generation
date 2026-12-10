"""
USWTDB (turbine points) and USPVDB (facility polygons -> also centroid lon/lat) -> GeoPackages EPSG:5070.
Also writes a project-level USWTDB aggregation (one point per project: mean turbine location).
"""
import geopandas as gpd, pandas as pd, numpy as np, pathlib, glob
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT_PATH
RAW = ROOT_PATH / "data_raw"; OUT = ROOT_PATH / "data_processed"
w = pd.read_csv(glob.glob(str(RAW / "uswtdb/csv/uswtdb_*.csv"))[0])
for c in ["p_year", "p_cap", "t_cap", "xlong", "ylat"]:
    w[c] = pd.to_numeric(w[c], errors="coerce").replace(-9999, np.nan)
w["lon"], w["lat"] = w["xlong"], w["ylat"]
gw = gpd.GeoDataFrame(w, geometry=gpd.points_from_xy(w.lon, w.lat), crs=4326).to_crs(5070)
gw.to_file(OUT / "uswtdb.gpkg", layer="turbines", driver="GPKG")
proj = w.groupby(["p_name", "eia_id", "t_state", "t_county"], dropna=False).agg(
    p_year=("p_year", "min"), p_cap_mw=("p_cap", "max"), n_turbines=("case_id", "size"),
    sum_t_cap_kw=("t_cap", "sum"), lon=("lon", "mean"), lat=("lat", "mean")).reset_index()
gp = gpd.GeoDataFrame(proj, geometry=gpd.points_from_xy(proj.lon, proj.lat), crs=4326).to_crs(5070)
gp.to_file(OUT / "uswtdb.gpkg", layer="projects", driver="GPKG")
print("USWTDB turbines", len(gw), "projects", len(gp), "p_year range", w.p_year.min(), w.p_year.max(), "missing p_year", int(w.p_year.isna().sum()))
s = gpd.read_file(glob.glob(str(RAW / "uspvdb/gj/uspvdb_*.geojson"))[0])
s = s.set_crs(4326, allow_override=True) if s.crs is None else s
for c in ["p_year", "p_cap_ac", "p_cap_dc", "xlong", "ylat"]:
    if c in s: s[c] = pd.to_numeric(s[c], errors="coerce").replace(-9999, np.nan)
s["lon"], s["lat"] = s["xlong"], s["ylat"]
s = s.to_crs(5070)
s.to_file(OUT / "uspvdb.gpkg", layer="facilities", driver="GPKG")
print("USPVDB facilities", len(s), "geom", s.geom_type.value_counts().to_dict(), "p_year", s.p_year.min(), s.p_year.max(), "AC MW", round(s.p_cap_ac.sum()))
