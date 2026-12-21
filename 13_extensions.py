"""
Capacity against population

(1) Plants minus residents (called relative_shift in the files): change in capacity-weighted distance to the nearest
    2020 urban area minus the same for residents (after Sakai et al. 2015), with the share of capacity and of residents
    (at county population centres) inside a 2020 urban area
(2) Plants vs people: Shapley split of the change in population within 50 km of the average MW, 1970-2020
(3) Distance to the US population barycentre of each year
"""
import os, sys, warnings
import numpy as np, pandas as pd, geopandas as gpd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__)); from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))
G = g.merge(pl, on='plant_id', suffixes=('', '_p'))
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
cp = cp.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips').query("state_fips not in [2, 15]").reset_index(drop=True)
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070)
uau = ua.geometry.union_all()
cp['d_ua'] = gpd.GeoSeries(gpd.points_from_xy(cp.LONGITUDE, cp.LATITUDE), crs=4326).to_crs(5070).distance(uau).values / 1000
PY = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
def py(y): return min(y, 2020)

# (1) plants minus residents (relative_shift)
R = []
for y in YEARS:
    st = operating(G, y); P = cp[f'pop{py(y)}'].fillna(0)
    for grp, fl in [('all', FUELS), ('all_ex_hydro', [f for f in FUELS if f != 'hydro'])]:
        s = st[st.fuel.isin(fl)]
        R.append(dict(year=y, group=grp, cap_d_ua=np.average(s.d_ua_km, weights=s.cap_mw), pop_d_ua=np.average(cp.d_ua, weights=P),
                       cap_share_inside=np.average(s.d_ua_km <= 0, weights=s.cap_mw), pop_share_inside=np.average(cp.d_ua <= 0, weights=P)))
R = pd.DataFrame(R)
for grp in R.group.unique():
    m = R.group == grp; b = R[m & (R.year == 1970)].iloc[0]
    R.loc[m, 'cap_change_since_1970'] = R.loc[m, 'cap_d_ua'] - b.cap_d_ua
    R.loc[m, 'pop_change_since_1970'] = R.loc[m, 'pop_d_ua'] - b.pop_d_ua
    R.loc[m, 'relative_shift_since_1970'] = R.loc[m, 'cap_change_since_1970'] - R.loc[m, 'pop_change_since_1970']
    R.loc[m, 'ratio_cap_to_pop'] = R.loc[m, 'cap_d_ua'] / R.loc[m, 'pop_d_ua']
R.to_csv(os.path.join(OUT, 'c1_relative_shift.csv'), index=False)

# (2) plants vs people (Shapley, 2x2)
def pop50(y_fleet, y_pop, fl):
    st = operating(G, y_fleet); s = st[st.fuel.isin(fl)]
    return np.average(s[f'pop50_{y_pop}'], weights=s.cap_mw)
V = []
for grp, fl in [('all', FUELS), ('all_ex_hydro', [f for f in FUELS if f != 'hydro'])]:
    for a, b in [(1970, 2020), (1950, 2020), (1970, 1990), (1990, 2020)]:
        f00, f10, f01, f11 = pop50(a, a, fl), pop50(b, a, fl), pop50(a, b, fl), pop50(b, b, fl)
        plant = 0.5 * ((f10 - f00) + (f11 - f01)); people = 0.5 * ((f01 - f00) + (f11 - f10))
        V.append(dict(group=grp, y0=a, y1=b, pop50_start=f00, pop50_end=f11, change=f11 - f00, fleet_change=plant, population_redistribution=people,
                      fleet_end_pop_start=f10, fleet_start_pop_end=f01))
V = pd.DataFrame(V); V.to_csv(os.path.join(OUT, 'c1_plants_vs_people.csv'), index=False)

# (3) barycentre
Bc = []
for y in YEARS:
    P = cp[f'pop{py(y)}'].fillna(0).values
    lat0 = np.average(cp.LATITUDE, weights=P); lon0 = np.average(cp.LONGITUDE, weights=P)
    bt = tree(np.array([lat0]), np.array([lon0]))
    dp = nearest_km(bt, cp.LATITUDE.values, cp.LONGITUDE.values)[0][:, 0]
    st = operating(G, y); s = st[~st.fuel.isin(['hydro'])]
    dc_ = nearest_km(bt, s.lat.values, s.lon.values)[0][:, 0]
    Bc.append(dict(year=y, bary_lat=lat0, bary_lon=lon0, pop_mean_km=np.average(dp, weights=P), cap_mean_km_ex_hydro=np.average(dc_, weights=s.cap_mw)))
Bc = pd.DataFrame(Bc); Bc.to_csv(os.path.join(OUT, 'c1_barycentre.csv'), index=False)
pd.set_option('display.width', 220)
print(R[R.group == 'all_ex_hydro'].round(2).to_string()); print(V.round(5).to_string()); print(Bc.round(1).to_string())
