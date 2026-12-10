"""
Plants placed at a county centroid (no coordinates in any file) and what they do to the resident's distance

Residents sit at the same point, at zero distance from such a plant. The distance to the nearest plant of 50 MW or
more is given with these plants (lower bound) and without them (upper bound), and from tract centroids for 2020
and 2025.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
g['cen'] = g.coord_source.astype(str).str.startswith('county')
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str}); cen['fips'] = cen.STATEFP + cen.COUNTYFP
cp = cp.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips', how='left'); cp = cp[cp.LATITUDE.notna() & ~cp.state_fips.isin([2, 15])]
tr = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_TR.txt'), encoding='utf-8-sig', dtype={'STATEFP': str}); tr = tr[~tr.STATEFP.isin(['02', '15', '72']) & (tr.POPULATION > 0)]
popcol = lambda y: 'pop%d' % min(max(1950, (y // 10) * 10), 2020)

def plants(y):
    st = operating(g, y)
    return st.groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first'), cen=('cen', 'any'))
def dist(s, lat, lon, w):
    d = nearest_km(tree(s.lat.values, s.lon.values), lat, lon)[0][:, 0]
    return np.average(d, weights=w), wmedian(d, w), d

rows, bounds = [], []
for y in YEARS:
    st = operating(g, y); s = plants(y); big = s[s.cap >= 50]; P = cp[popcol(y)].fillna(0).values
    m_all, md_all, d = dist(big, cp.LATITUDE.values, cp.LONGITUDE.values, P)
    rec = dict(year=y, capacity_at_county_point_pct=100 * st.cap_mw[st.cen].sum() / st.cap_mw.sum(), plants=len(s), plants_at_county_point=int(s.cen.sum()),
               plants_50mw=len(big), plants_50mw_at_county_point=int(big.cen.sum()), population_at_zero_distance_pct=100 * P[d < 0.01].sum() / P.sum())
    for f in ['coal', 'gas', 'gas_peaker', 'oil', 'nuclear', 'hydro']:
        q = st[st.fuel == f]; rec[f'{f}_at_county_point_pct'] = 100 * q.cap_mw[q.cen].sum() / q.cap_mw.sum() if q.cap_mw.sum() else np.nan
    rows.append(rec)
    b = dict(year=y, residents='county centroids', mean_all=m_all, median_all=md_all)
    if big.cen.any(): b['mean_without'], b['median_without'], _ = dist(big[~big.cen], cp.LATITUDE.values, cp.LONGITUDE.values, P)
    else: b['mean_without'], b['median_without'] = m_all, md_all
    bounds.append(b)
    if y >= 2020:
        mt, mdt, _ = dist(big, tr.LATITUDE.values, tr.LONGITUDE.values, tr.POPULATION.values)
        bounds.append(dict(year=y, residents='census-tract centroids (2020)', mean_all=mt, median_all=mdt, mean_without=mt, median_without=mdt))
A, B = pd.DataFrame(rows), pd.DataFrame(bounds)
A.to_csv(os.path.join(OUT, 'c1_centroid_plants.csv'), index=False); B.to_csv(os.path.join(OUT, 'c1_resident_distance_bounds.csv'), index=False)
print(A.round(1).to_string()); print(B.round(1).to_string())
