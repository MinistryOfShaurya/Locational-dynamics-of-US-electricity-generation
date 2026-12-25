"""
The interconnection queue and the planned units against the operating fleet

Queue requests (LBNL Queued Up, to the end of 2025) carry a county and no coordinates, so the requests and the 2025
fleet are both placed at the population centre of their county. Planned units (EIA-860M) are measured at their own
coordinates. Measures: share of US residents within 25 km and distance to the nearest 2020 urban area of 50,000
people or more. Distances are great-circle, except to urban-area polygons (EPSG:5070).
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

CONUS_EXCL = ['AK', 'HI', 'PR']
g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & ~g.state.isin(CONUS_EXCL)]
op = g[g.status_class == 'operable']
plants = op.groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first'),
                                    main_fuel=('fuel', lambda s: s.value_counts().index[0])).reset_index()
big = plants[plants.cap >= 100]
tr = pd.read_csv(os.path.join(PROC, 'tract_acs2023.csv'), dtype={'geoid': str, 'state_fips': str})
tr = tr[~tr.state_fips.isin(['02', '15', '72'])]
tr['plat'] = tr.cenpop2020_lat.fillna(tr.intpt_lat); tr['plon'] = tr.cenpop2020_lon.fillna(tr.intpt_lon)
tr = tr[tr.plat.notna()]
ttree = tree(tr.plat.values, tr.plon.values); POP = tr.pop_total.fillna(0).values; PT = POP.sum()
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070)
ua_u = ua.geometry.union_all()

def features(lat, lon):
    f = {}
    f['d_plant100'] = nearest_km(tree(big.lat, big.lon), lat, lon)[0][:, 0]
    f['pop_within_25km_share'] = radius_sum(ttree, POP, lat, lon, 25) / PT
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(5070)
    f['d_ua'] = pts.distance(ua_u).values / 1000
    return pd.DataFrame(f)

# ===================== queue: where is FUTURE generation heading? =====================
cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg')).to_crs(4326)
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
cen = cen[~cen.STATEFP.isin(['02', '15', '72'])]
cF = features(cen.LATITUDE.values, cen.LONGITUDE.values); cF['fips'] = cen.fips.values
q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str})
q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
q['mw'] = q[['mw_1', 'mw_2', 'mw_3']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)
tmap = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'offshore wind', 'Battery': 'storage', 'Solar+Battery': 'solar+storage',
        'Gas': 'gas', 'Gas+Oil': 'gas', 'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro', 'Wind+Battery': 'wind', 'Other Storage': 'storage'}
q['qfuel'] = queue_class(q.type_clean, tmap)
q = q.merge(cF, on='fips', how='inner')
# fleet measured the same way (plant -> its county centroid)
gpts = gpd.GeoDataFrame(plants, geometry=gpd.points_from_xy(plants.lon, plants.lat), crs=4326)
gj = gpd.sjoin(gpts, cnt[['GEOID', 'geometry']] if 'GEOID' in cnt else cnt.rename(columns={'fips': 'GEOID'})[['GEOID', 'geometry']], how='left', predicate='within')
gj = gj.merge(cF, left_on='GEOID', right_on='fips', how='inner', suffixes=('', '_c'))
qrows = []
for (st, fu), s in q[q.q_status.isin(['active', 'operational', 'withdrawn'])].groupby(['q_status', 'qfuel']):
    if s.mw.sum() < 1000: continue
    qrows.append(dict(status=st, fuel=fu, gw=s.mw.sum() / 1000, n=len(s),
                      pop25_share=np.average(s.pop_within_25km_share, weights=s.mw), d_ua=np.average(s.d_ua, weights=s.mw),
                      share_county_in_ua=np.average(s.d_ua <= 0, weights=s.mw)))
for fu, s in gj.groupby('main_fuel'):
    qrows.append(dict(status='operating fleet 2025 (county-centroid method)', fuel=fu, gw=s.cap.sum() / 1000, n=len(s),
                      pop25_share=np.average(s.pop_within_25km_share, weights=s.cap), d_ua=np.average(s.d_ua, weights=s.cap),
                      share_county_in_ua=np.average(s.d_ua <= 0, weights=s.cap)))
s = gj
qrows.append(dict(status='operating fleet 2025 (county-centroid method)', fuel='all', gw=s.cap.sum() / 1000, n=len(s),
                  pop25_share=np.average(s.pop_within_25km_share, weights=s.cap), d_ua=np.average(s.d_ua, weights=s.cap),
                  share_county_in_ua=np.average(s.d_ua <= 0, weights=s.cap)))
for st in ['active', 'operational']:
    s = q[q.q_status == st]
    qrows.append(dict(status=st, fuel='all', gw=s.mw.sum() / 1000, n=len(s), pop25_share=np.average(s.pop_within_25km_share, weights=s.mw),
                      d_ua=np.average(s.d_ua, weights=s.mw), share_county_in_ua=np.average(s.d_ua <= 0, weights=s.mw)))
Q = pd.DataFrame(qrows); Q.to_csv(os.path.join(OUT, 'c1_queue_vs_fleet.csv'), index=False)
# share of the queue in very large counties, where a centroid says little
akm = cnt.set_index('fips').aland_km2 if 'fips' in cnt else cnt.set_index('GEOID').aland_km2
q['county_km2'] = q.fips.map(akm); gj['county_km2'] = gj.GEOID.map(akm); lc = []
for name, s_, w_ in [('active queue', q[q.q_status == 'active'], 'mw'), ('operational (queue records)', q[q.q_status == 'operational'], 'mw'), ('operating fleet 2025 (county-centroid method)', gj, 'cap')]:
    small = s_[s_.county_km2 <= 5000]
    lc.append(dict(group=name, gw=s_[w_].sum() / 1000, share_of_capacity_in_counties_over_5000_km2=float(s_.loc[s_.county_km2 > 5000, w_].sum() / s_[w_].sum()),
                   d_ua_all_counties=np.average(s_.d_ua, weights=s_[w_]), d_ua_counties_up_to_5000_km2=np.average(small.d_ua, weights=small[w_]),
                   pop25_share_all=np.average(s_.pop_within_25km_share, weights=s_[w_]), pop25_share_counties_up_to_5000_km2=np.average(small.pop_within_25km_share, weights=small[w_])))
pd.DataFrame(lc).to_csv(os.path.join(OUT, 'c1_queue_large_counties.csv'), index=False)
# EIA-860M planned (point locations) as a second source
pm = gpd.read_file(os.path.join(PROC, 'eia860m_planned.gpkg'))
pm = pm[~pm.plant_state.isin(CONUS_EXCL) & pm.lat.notna()]
Fp = features(pm.lat.values, pm.lon.values)
pm['fuel'] = ['storage' if p == 'PS' else {'SUN': 'solar', 'WND': 'wind', 'MWH': 'storage', 'NG': 'gas', 'NUC': 'nuclear', 'WAT': 'hydro'}.get(e, 'other')
              for e, p in zip(pm.energy_source_code, pm.prime_mover_code)]   # pumped storage (PS) is storage, as in the fleet
P2 = []
for fu, idx in pm.groupby('fuel').groups.items():
    s = Fp.loc[pm.index.get_indexer(idx)]; w = pm.loc[idx, 'nameplate_capacity_mw'].values
    P2.append(dict(fuel=fu, gw=w.sum() / 1000, d_ua=np.average(s.d_ua, weights=w), pop25_share=np.average(s.pop_within_25km_share, weights=w),
                   d_plant100=np.average(s.d_plant100, weights=w)))
w = pm.nameplate_capacity_mw.values
P2.append(dict(fuel='all', gw=w.sum() / 1000, d_ua=np.average(Fp.d_ua, weights=w), pop25_share=np.average(Fp.pop_within_25km_share, weights=w),
               d_plant100=np.average(Fp.d_plant100, weights=w)))
pd.DataFrame(P2).to_csv(os.path.join(OUT, 'c1_eia860m_planned_metrics.csv'), index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(Q.round(3).to_string()); print(pd.DataFrame(P2).round(3).to_string())
print(pd.DataFrame(lc).round(3).to_string())
