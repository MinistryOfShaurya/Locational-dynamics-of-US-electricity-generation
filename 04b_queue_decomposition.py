"""
Why is the active queue farther from urban areas than the 2025 fleet?
Resource mix vs within-resource siting, and active and withdrawn requests by entry year.
Fleet gas = combined cycle + steam + peaking, solar with and without storage, wind onshore and offshore,
fleet oil goes with 'other'.
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *

ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070); ua_u = ua.geometry.buffer(0).union_all()
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP; cen = cen[~cen.STATEFP.isin(['02', '15', '72'])].reset_index(drop=True)
cen['d_ua'] = gpd.GeoSeries(gpd.points_from_xy(cen.LONGITUDE, cen.LATITUDE), crs=4326).to_crs(5070).distance(ua_u).values / 1000

q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str}, low_memory=False)
q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
q['mw'] = q[['mw_1', 'mw_2', 'mw_3']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)
tmap = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'wind', 'Battery': 'storage', 'Solar+Battery': 'solar', 'Gas': 'gas', 'Gas+Oil': 'gas',
        'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro', 'Wind+Battery': 'wind', 'Other Storage': 'storage'}
q['res'] = q.type_clean.map(tmap).fillna('other'); q = q.merge(cen[['fips', 'd_ua']], on='fips', how='inner'); q = q[q.mw > 0]

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); g = operating(g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])], 2025)
cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg')).to_crs(4326); cnt = cnt.rename(columns={'fips': 'GEOID'}) if 'GEOID' not in cnt else cnt
pl = g.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
pj = gpd.sjoin(gpd.GeoDataFrame(pl, geometry=gpd.points_from_xy(pl.lon, pl.lat), crs=4326), cnt[['GEOID', 'geometry']], how='left', predicate='within')
pj = pj.drop_duplicates('plant_id').merge(cen[['fips', 'd_ua']], left_on='GEOID', right_on='fips', how='inner')
g = g.merge(pj[['plant_id', 'd_ua']], on='plant_id'); g['res'] = g.fuel.replace({'gas_peaker': 'gas', 'oil': 'other'}); g['mw'] = g.cap_mw

def table(d): return pd.DataFrame({'share': d.groupby('res').mw.sum() / d.mw.sum(), 'd': d.groupby('res').apply(lambda s: np.average(s.d_ua, weights=s.mw), include_groups=False)})
def split(a, b):
    r = sorted(set(a.index) | set(b.index)); s0 = a.share.reindex(r).fillna(0); s1 = b.share.reindex(r).fillna(0)
    d0 = a.d.reindex(r); d1 = b.d.reindex(r); d0 = d0.fillna(d1); d1 = d1.fillna(d0)
    out = pd.DataFrame({'share_fleet': s0, 'share_queue': s1, 'km_fleet': a.d.reindex(r), 'km_queue': b.d.reindex(r),
                        'mix_km': (s1 - s0) * (d0 + d1) / 2, 'within_km': (d1 - d0) * (s0 + s1) / 2})
    tot = pd.DataFrame({'share_fleet': 1.0, 'share_queue': 1.0, 'km_fleet': (s0 * d0).sum(), 'km_queue': (s1 * d1).sum(), 'mix_km': out.mix_km.sum(), 'within_km': out.within_km.sum()}, index=['all'])
    return pd.concat([out, tot]).rename_axis('resource').reset_index()
F = table(g); rows = []
for st in ['active', 'withdrawn', 'operational']:
    o = split(F, table(q[q.q_status == st])); o.insert(0, 'queue_status', st); rows.append(o)
D = pd.concat(rows); D['difference_km'] = D.km_queue - D.km_fleet; D.to_csv(os.path.join(OUT, 'c1_queue_decomposition.csv'), index=False)
print(D.round(3).to_string(index=False))

q['period'] = pd.cut(pd.to_numeric(q.q_year, errors='coerce'), [0, 2009, 2014, 2019, 2022, 2030], labels=['to 2009', '2010-2014', '2015-2019', '2020-2022', '2023-2025'])
Y = (q[q.q_status.isin(['active', 'withdrawn']) & q.res.isin(['gas', 'solar', 'wind', 'storage'])].groupby(['res', 'q_status', 'period'], observed=True)
     .apply(lambda s: pd.Series({'gw': s.mw.sum() / 1000, 'requests': len(s), 'km': np.average(s.d_ua, weights=s.mw)}), include_groups=False).reset_index())
Y.to_csv(os.path.join(OUT, 'c1_queue_by_request_year.csv'), index=False); print(Y.round(1).to_string(index=False))
