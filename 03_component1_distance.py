"""
Component 1: distance between generation and population, 1950-2025, by fuel

Population = county counts by decade at the 2020 population-weighted centroid (2025 uses 2020)
'stock' = fleet at year end, 'vintage' = capacity opened in the decade, against the population at its start
Measures: pop50 (population within 50 km of capacity), d_ua (distance to the nearest 2020 urban area of 50k or more),
d_pp (people to the nearest plant of 50 MW or more), d_1gw (people to 1 GW), gravity, d_big (nearest county of 250k that year)
Generation-weighted for 2005-2025. 95% intervals from a bootstrap over plants, 1,000 draws
"""
import os, sys, json
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0)]
g = g[~g.state.isin(['AK', 'HI'])]  # CONUS only (AK/HI grids are isolated), reported separately in counts
n_noyear = (g.status_class.isin(['operable', 'retired']) & g.open_year.isna()).sum()

cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
cp = cp.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips', how='left')
# counties without a 2020 centroid (should be about 0)
cp = cp[cp.LATITUDE.notna() & ~cp.state_fips.isin([2, 15])]
POPYEARS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
def popcol(y): return 'pop%d' % min(max(1950, (y // 10) * 10), 2020)
ctree = tree(cp.LATITUDE.values, cp.LONGITUDE.values)

ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg'))
ua = ua[ua.pop2020 >= 50000].to_crs(5070)
ua_union = ua.geometry.union_all() if hasattr(ua.geometry, 'union_all') else ua.unary_union

# ---- plant-level geometry metrics (once per plant, population metrics per year) ----
pl = g.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
pts = gpd.GeoSeries(gpd.points_from_xy(pl.lon, pl.lat), crs=4326).to_crs(5070)
pl['d_ua_km'] = pts.distance(ua_union).values / 1000.0
pl['in_ua'] = pl.d_ua_km <= 0
for y in POPYEARS:
    P = cp[popcol(y)].fillna(0).values; Ptot = P.sum()
    for r in (10, 25, 50, 100):
        pl[f'pop{r}_{y}'] = radius_sum(ctree, P, pl.lat.values, pl.lon.values, r) / Ptot
    pl[f'grav_{y}'] = gravity(ctree, P, pl.lat.values, pl.lon.values, 50.0) / Ptot
    big = cp[cp[popcol(y)] >= 250000]
    d, _ = nearest_km(tree(big.LATITUDE.values, big.LONGITUDE.values), pl.lat.values, pl.lon.values)
    pl[f'dbig_{y}'] = d[:, 0]
pl.to_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'), index=False)

G = g.merge(pl, on=['plant_id'], suffixes=('', '_p'))
rows = []
def summarize(sub, year, popyear, kind, fuel, weight='cap_mw'):
    if len(sub) == 0: return
    w = sub[weight].values; grp = sub.plant_id.values
    rec = dict(year=year, kind=kind, fuel=fuel, n_units=len(sub), n_plants=sub.plant_id.nunique(), gw=sub.cap_mw.sum() / 1000)
    for name, col in [('pop10', f'pop10_{popyear}'), ('pop25', f'pop25_{popyear}'), ('pop50', f'pop50_{popyear}'),
                      ('pop100', f'pop100_{popyear}'), ('grav', f'grav_{popyear}'), ('d_ua', 'd_ua_km'), ('d_big', f'dbig_{popyear}')]:
        e, lo, hi = wmean_ci(sub[col].values, w, grp, n_boot=1000)
        rec[name], rec[name + '_lo'], rec[name + '_hi'] = e, lo, hi
    d = sub.d_ua_km.values
    for k in (0, 10, 25, 50, 100):
        rec[f'share_ua_{k}km'] = np.average(d <= k, weights=w)
    rec['d_ua_median'] = wmedian(d, w)
    rows.append(rec)

FUEL_GROUPS = {f: [f] for f in FUELS}
FUEL_GROUPS['all'] = FUELS; FUEL_GROUPS['fossil'] = ['coal', 'gas', 'gas_peaker', 'oil']
FUEL_GROUPS['all_ex_hydro'] = [f for f in FUELS if f != 'hydro']; FUEL_GROUPS['vre_storage'] = ['wind', 'solar', 'storage']
for y in YEARS:
    py = min(y, 2020)
    st = operating(G, y)
    for fg, fl in FUEL_GROUPS.items():
        summarize(st[st.fuel.isin(fl)], y, py, 'stock', fg)
    # vintage = opened in the decade ending at y (1950 -> 1941-1950, 2025 -> 2021-2025), against population at its start
    lo = y - 10 if y != 2025 else 2020
    vin = G[G.status_class.isin(['operable', 'retired']) & (G.open_year > lo) & (G.open_year <= y)]
    vin = at_year(vin, y)   # fuel class and nameplate as listed nearest to the decade the unit opened
    for fg, fl in FUEL_GROUPS.items():
        summarize(vin[vin.fuel.isin(fl)], y, min(max(lo, 1950), 2020), 'vintage', fg)
    # retirements during the decade
    ret = G[(G.retire_year > lo) & (G.retire_year <= y)]
    for fg, fl in FUEL_GROUPS.items():
        summarize(ret[ret.fuel.isin(fl)], y, min(max(lo, 1950), 2020), 'retired_in_decade', fg)
res = pd.DataFrame(rows)

# ---- M3/M4: people -> plants ----
pp = []
plantcap = G.copy()
for y in YEARS:
    py = min(y, 2020); P = cp[popcol(py)].fillna(0).values
    st = operating(plantcap, y)
    for fg, fl in FUEL_GROUPS.items():
        s = st[st.fuel.isin(fl)].groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first'))
        s50 = s[s.cap >= 50]
        rec = dict(year=y, fuel=fg)
        if len(s50):
            d, _ = nearest_km(tree(s50.lat.values, s50.lon.values), cp.LATITUDE.values, cp.LONGITUDE.values)
            rec['d_people_to_plant'] = np.average(d[:, 0], weights=P)
            rec['d_people_to_plant_median'] = wmedian(d[:, 0], P)
        if fg in ('all', 'fossil', 'vre_storage', 'all_ex_hydro') and s.cap.sum() > 2000:
            k = min(len(s), 400)
            dd, ii = nearest_km(tree(s.lat.values, s.lon.values), cp.LATITUDE.values, cp.LONGITUDE.values, k=k)
            cum = np.cumsum(s.cap.values[ii], axis=1)
            idx = np.argmax(cum >= 1000, axis=1); ok = cum[:, -1] >= 1000
            d1 = np.where(ok, dd[np.arange(len(dd)), idx], np.nan)
            rec['d_people_to_1GW'] = np.nansum(d1 * P) / P[ok].sum()
        pp.append(rec)
pp = pd.DataFrame(pp)

# ---- generation-weighted (2005-2025) ----
gen = pd.read_csv(os.path.join(PROC, 'plant_generation.csv'))
gw = []
for y in sorted(gen.year.unique()):
    py = min((y // 10) * 10, 2020)
    gy = gen[(gen.year == y) & (gen.net_gen_mwh > 0)].merge(pl, on='plant_id')
    gy = gy.merge(g.groupby('plant_id').state.first().reset_index(), on='plant_id')
    for fg, fl in FUEL_GROUPS.items():
        s = gy[gy.fuel.isin(fl)]
        if len(s) == 0: continue
        rec = dict(year=y, fuel=fg, twh=s.net_gen_mwh.sum() / 1e6)
        for name, col in [('pop50', f'pop50_{py}'), ('grav', f'grav_{py}'), ('d_ua', 'd_ua_km')]:
            e, lo, hi = wmean_ci(s[col].values, s.net_gen_mwh.values, s.plant_id.values, n_boot=1000)
            rec[name], rec[name + '_lo'], rec[name + '_hi'] = e, lo, hi
        rec['share_ua_25km'] = np.average(s.d_ua_km <= 25, weights=s.net_gen_mwh)
        gw.append(rec)
gw = pd.DataFrame(gw)

os.makedirs(OUT, exist_ok=True)
res.to_csv(os.path.join(OUT, 'c1_capacity_weighted_metrics.csv'), index=False)
pp.to_csv(os.path.join(OUT, 'c1_people_to_plants.csv'), index=False)
gw.to_csv(os.path.join(OUT, 'c1_generation_weighted_metrics.csv'), index=False)
json.dump({'units_without_open_year_excluded': int(n_noyear)}, open(os.path.join(OUT, 'c1_notes.json'), 'w'))
pd.set_option('display.width', 250)
print(res[(res.kind == 'stock') & res.fuel.isin(['all', 'coal', 'gas', 'gas_peaker', 'nuclear', 'hydro', 'wind', 'solar', 'storage'])]
      .pivot(index='year', columns='fuel', values='pop50').round(4))
print(res[(res.kind == 'stock')].pivot(index='year', columns='fuel', values='d_ua').round(1))
print(res[(res.kind == 'vintage')].pivot(index='year', columns='fuel', values='d_ua').round(1))
print(pp.pivot(index='year', columns='fuel', values='d_people_to_plant').round(1))
print(pp[['year', 'fuel', 'd_people_to_1GW']].dropna().pivot(index='year', columns='fuel', values='d_people_to_1GW').round(1))
print(gw.pivot(index='year', columns='fuel', values='d_ua').round(1))
