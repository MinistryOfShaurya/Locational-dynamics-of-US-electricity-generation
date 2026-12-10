"""
The population-based measures again, with electricity demand as the weight (total, residential, commercial,
industrial), and the plants-versus-weight split, 1970-2020
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pm = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'd_ua_km']]
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
D = pd.read_parquet(os.path.join(PROC, 'county_demand_1960_2024.parquet')).merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips')
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070)
C = D[['fips', 'LATITUDE', 'LONGITUDE']].drop_duplicates('fips').reset_index(drop=True)
C['d_ua'] = gpd.GeoSeries(gpd.points_from_xy(C.LONGITUDE, C.LATITUDE), crs=4326).to_crs(5070).distance(ua.geometry.union_all()).values / 1000
ctree = tree(C.LATITUDE.values, C.LONGITUDE.values)
cap_d = pd.read_csv(os.path.join(OUT, 'c1_capacity_weighted_metrics.csv'))
cap_d = cap_d[(cap_d.kind == 'stock') & (cap_d.fuel == 'all')].set_index('year').d_ua

def weights(y):
    dy = D[D.year == min(y, 2024)].set_index('fips').reindex(C.fips)
    pop = cp.set_index('fips').reindex(C.fips)[f'pop{min(max(1950, (y // 10) * 10), 2020)}'].fillna(0).values
    return {'population': pop, 'demand, industry by jobs': dy.total_jobs.fillna(0).values, 'demand, industry by population': dy.total.fillna(0).values,
            'residential': dy.res.fillna(0).values, 'commercial': dy.com.fillna(0).values, 'industrial': dy.ind_jobs.fillna(0).values}

def fleet(y):
    st = operating(g, y).groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
    return st.merge(pm, on='plant_id')

def w50(st, w): return np.average(radius_sum(ctree, w, st.lat.values, st.lon.values, 50) / w.sum(), weights=st.cap.values)

rows = []
for y in [1970, 1980, 1990, 2000, 2010, 2020, 2025]:
    st = fleet(y); s50 = st[st.cap >= 50]
    dp, _ = nearest_km(tree(s50.lat.values, s50.lon.values), C.LATITUDE.values, C.LONGITUDE.values)
    for name, w in weights(y).items():
        rows.append(dict(year=y, weight=name, w_ua_km=np.average(C.d_ua, weights=w), share_within_50km=w50(st, w),
                         km_to_plant_50mw=np.average(dp[:, 0], weights=w)))
M = pd.DataFrame(rows)
base = M[M.year == 1970].set_index('weight').w_ua_km
M['cap_d_ua'] = M.year.map(cap_d)
M['relative_shift_since_1970'] = (M.cap_d_ua - cap_d[1970]) - (M.w_ua_km - M.weight.map(base))
M.to_csv(os.path.join(OUT, 'c1_demand_weighted_metrics.csv'), index=False)

sh = []
f0, f1 = fleet(1970), fleet(2020); W0, W1 = weights(1970), weights(2020)
for name in W0:
    a, b = w50(f0, W0[name]), w50(f1, W1[name]); fo, wo = w50(f1, W0[name]), w50(f0, W1[name])
    plants = 0.5 * ((fo - a) + (b - wo)); other = 0.5 * ((wo - a) + (b - fo))
    sh.append(dict(weight=name, share_1970=a, share_2020=b, change=b - a, fleet_change=plants, weight_redistribution=other,
                   plants_share_of_change=plants / (b - a)))
pd.DataFrame(sh).to_csv(os.path.join(OUT, 'c1_demand_plants_vs_demand.csv'), index=False)
pd.set_option('display.width', 200)
print(M.pivot(index='year', columns='weight', values='relative_shift_since_1970').round(2).to_string(), '\n')
print(pd.DataFrame(sh).round(4).to_string(index=False))
