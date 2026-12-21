"""
How much of the fall in distance to the urbanized areas of each census comes from newly designated areas,
and how much from growth of areas that already existed in 1990
(a later area is "existing" if it overlaps a 1990 area)
"""
import os, sys, zipfile, tempfile
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(__file__)); from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'lat', 'lon']]
pts = gpd.GeoSeries(gpd.points_from_xy(pl.lon, pl.lat), crs=4326).to_crs(5070)

def old_ua(zname, shp):
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(os.path.join(RAW, 'socio', 'urban_areas', zname)).extractall(td)
        u = gpd.read_file(os.path.join(td, shp))
    return u.set_crs(4269, allow_override=True)
def clean(u):
    u = u[~u.geometry.is_empty & u.geometry.notna()].copy()
    rp = u.to_crs(4326).geometry.representative_point()
    u = u[(rp.y > 24) & (rp.y < 50) & (rp.x > -130)]                     # contiguous states: no Alaska, Hawaii or Puerto Rico
    u = u.to_crs(5070); u['geometry'] = u.geometry.buffer(0)
    return u.reset_index(drop=True)
ua90 = clean(old_ua('ua99_d90_shp.zip', 'ua99_d90.shp'))
ua00 = old_ua('ua99_d00_shp.zip', 'ua99_d00.shp'); ua00 = clean(ua00[ua00.LSAD.astype(str) == '75'])
ua10 = gpd.read_file(os.path.join(PROC, 'urban_areas_2010.gpkg'))
ua10 = clean(ua10[ua10['type'].astype(str).str.contains('Urbanized', case=False, na=False)] if 'type' in ua10 else ua10)
# old files have one row per polygon part -> parts are grouped by name
def areas(u):
    name = next((c for c in ('NAME', 'NAME10', 'name', 'UA_NAME') if c in u.columns), None)
    return u.dissolve(by=name).reset_index() if name else u
ua90, ua00, ua10 = areas(ua90), areas(ua00), areas(ua10)
u90 = ua90.geometry.union_all()
D = {('1990', 'all'): pts.distance(u90).values / 1000.0}
rows_n = []
for y, u in [(2000, ua00), (2010, ua10)]:
    old = u.geometry.intersects(u90).values
    D[(str(y), 'existing')] = pts.distance(u[old].geometry.union_all()).values / 1000.0
    D[(str(y), 'all')] = pts.distance(u.geometry.union_all()).values / 1000.0
    rows_n.append((y, len(u), int(old.sum()), int((~old).sum()), u[old].geometry.area.sum() / 1e9, u[~old].geometry.area.sum() / 1e9))
    print(f'{y}: {len(u)} urbanized areas, {int(old.sum())} overlap a 1990 area ({u[old].geometry.area.sum() / 1e9:.0f} thousand km2), {int((~old).sum())} do not ({u[~old].geometry.area.sum() / 1e9:.1f} thousand km2)')
print(f'1990: {len(ua90)} urbanized areas, {ua90.geometry.area.sum() / 1e9:.0f} thousand km2')
for k, v in D.items(): pl['d_%s_%s' % k] = v

G = g.merge(pl.drop(columns=['lat', 'lon']), on='plant_id')
FU = ['coal', 'gas', 'gas_peaker', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
rows = []
for fleet in (1990, 2000, 2010):
    st = operating(G, fleet)
    for grp, fl in [('all', FU), ('all_ex_hydro', [f for f in FU if f != 'hydro'])]:
        s = st[st.fuel.isin(fl)]; m = lambda c: float(np.average(s[c], weights=s.cap_mw))
        d90, e00, a00, e10, a10 = m('d_1990_all'), m('d_2000_existing'), m('d_2000_all'), m('d_2010_existing'), m('d_2010_all')
        rows.append(dict(fleet_year=fleet, group=grp, d_1990_areas=d90, d_2000_existing=e00, d_2000_all=a00, d_2010_existing=e10, d_2010_all=a10,
                         change_1990_2010=a10 - d90, growth_of_existing_areas=e10 - d90, newly_designated_areas=a10 - e10,
                         share_newly_designated_pct=100 * (a10 - e10) / (a10 - d90),
                         existing_1990_2000=e00 - d90, new_1990_2000=a00 - e00,
                         # 2000 to 2010, with areas grouped by whether they overlap a 1990 area
                         existing_2000_2010=e10 - e00, new_2000_2010=(a10 - e10) - (a00 - e00)))
out = pd.DataFrame(rows)
for y, n, no, nn, ao, an in rows_n:
    out[f'n_areas_{y}'] = n; out[f'n_existing_{y}'] = no; out[f'n_new_{y}'] = nn; out[f'area_existing_{y}_thousand_km2'] = ao; out[f'area_new_{y}_thousand_km2'] = an
out['n_areas_1990'] = len(ua90); out['area_1990_thousand_km2'] = ua90.geometry.area.sum() / 1e9
# ranges for the fixed 1990 fleet: plants resampled with replacement (2,000 draws), as in 03f
st = operating(G, 1990); pid = np.sort(st.plant_id.unique()); ix = pd.Series(np.arange(len(pid)), index=pid)[st.plant_id].values
rng = np.random.default_rng(2025); Cb = np.stack([np.bincount(rng.integers(0, len(pid), len(pid)), minlength=len(pid)) for _ in range(2000)]).astype(float)
W = np.bincount(ix, weights=st.cap_mw.values, minlength=len(pid))
mb = {c: (Cb @ np.bincount(ix, weights=(st.cap_mw * st[c]).values, minlength=len(pid))) / (Cb @ W) for c in ['d_1990_all', 'd_2010_existing', 'd_2010_all']}
for lab, v in [('change_1990_2010', mb['d_2010_all'] - mb['d_1990_all']), ('growth_of_existing_areas', mb['d_2010_existing'] - mb['d_1990_all']),
               ('newly_designated_areas', mb['d_2010_all'] - mb['d_2010_existing'])]:
    out.loc[(out.fleet_year == 1990) & (out.group == 'all'), lab + '_lo'] = np.percentile(v, 2.5)
    out.loc[(out.fleet_year == 1990) & (out.group == 'all'), lab + '_hi'] = np.percentile(v, 97.5)
out.to_csv(os.path.join(OUT, 'c1_urbanized_area_split.csv'), index=False)
print(out[['fleet_year', 'group', 'd_1990_areas', 'd_2010_existing', 'd_2010_all', 'growth_of_existing_areas', 'newly_designated_areas', 'share_newly_designated_pct',
           'existing_1990_2000', 'new_1990_2000', 'existing_2000_2010', 'new_2000_2010']].round(2).to_string(index=False))

# ============ main results under other fixed references, and without storage ============
# plants minus residents (relative_shift in the files) against three fixed references: edges of the 2020 urban
# areas (main), edges of the 1990 urbanized areas, centres of the 2020 areas
from scipy.spatial import cKDTree
pm = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'd_ua_km']]
ua20 = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua20 = ua20[ua20.pop2020 >= 50000].to_crs(5070)
u20 = ua20.geometry.union_all(); cxy = np.c_[ua20.geometry.centroid.x, ua20.geometry.centroid.y]
pl['d_centre_2020'] = cKDTree(cxy).query(np.c_[pts.x.values, pts.y.values])[0] / 1000.0
G = g.merge(pl.drop(columns=['lat', 'lon']), on='plant_id').merge(pm, on='plant_id')
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
cp = cp.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips').query("state_fips not in [2, 15]").reset_index(drop=True)
cpt = gpd.GeoSeries(gpd.points_from_xy(cp.LONGITUDE, cp.LATITUDE), crs=4326).to_crs(5070)
cp['d_ua_km'] = cpt.distance(u20).values / 1000.0; cp['d_1990_all'] = cpt.distance(u90).values / 1000.0
cp['d_centre_2020'] = cKDTree(cxy).query(np.c_[cpt.x.values, cpt.y.values])[0] / 1000.0
R = []
for name, col in [('edges of the 2020 urban areas (main)', 'd_ua_km'), ('edges of the 1990 urbanized areas', 'd_1990_all'), ('centres of the 2020 urban areas', 'd_centre_2020')]:
    a, b = operating(G, 1970), operating(G, 2025)
    c0, c1 = np.average(a[col], weights=a.cap_mw), np.average(b[col], weights=b.cap_mw)
    p0, p1 = np.average(cp[col], weights=cp.pop1970.fillna(0)), np.average(cp[col], weights=cp.pop2020.fillna(0))
    R.append(dict(reference=name, capacity_1970=c0, capacity_2025=c1, capacity_change=c1 - c0, population_1970=p0, population_2020=p1, population_change=p1 - p0,
                  relative_shift=(c1 - c0) - (p1 - p0)))
R = pd.DataFrame(R); R.to_csv(os.path.join(OUT, 'c1_reference_checks.csv'), index=False); print(R.round(2).to_string(index=False))
S = []
for y in YEARS:
    st = operating(G, y); ns = st[st.fuel != 'storage']
    S.append(dict(year=y, storage_gw=st[st.fuel == 'storage'].cap_mw.sum() / 1000, mean_all=np.average(st.d_ua_km, weights=st.cap_mw), mean_excluding_storage=np.average(ns.d_ua_km, weights=ns.cap_mw),
                  median_all=wmedian(st.d_ua_km, st.cap_mw), median_excluding_storage=wmedian(ns.d_ua_km, ns.cap_mw),
                  median_excluding_hydro=wmedian(st[st.fuel != 'hydro'].d_ua_km, st[st.fuel != 'hydro'].cap_mw), share_inside_urban_area=np.average(st.d_ua_km <= 0, weights=st.cap_mw)))
S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, 'c1_median_and_storage.csv'), index=False); print(S.round(2).to_string(index=False))
