"""
Checks on the fleet table and on the distance measures. Writes results/validation_*.csv

  (a1) population near plants from tract centroids in place of county centroids
  (a2) planar (EPSG:5070) vs geodesic distance to the nearest urban area, 400 plants
  (c)  record checks, flagged records go to validation_anomalies.csv
  (c2) fixed random sample of 30 plants and the state of its review
  (d)  sensitivity of the headline series
  (g)  comparison with Cirillo et al. (1977)
In other scripts: (b) capacity against EIA totals in 03b, (e) re-run comparison in 06b, placebo and queue of joins in 01
"""
import os, sys, glob
import numpy as np, pandas as pd, geopandas as gpd
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import Point
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import review_records

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))
G = g.merge(pl, on='plant_id', suffixes=('', '_p'))
out = []

# invariants, a failure here means the build is broken
assert pl.plant_id.is_unique, 'plant_geometry_metrics: a plant appears twice'
assert np.isfinite(pl[['lat', 'lon', 'd_ua_km']].values).all(), 'plant_geometry_metrics: missing coordinate or distance'
assert pl.lat.between(-90, 90).all() and pl.lon.between(-180, 180).all(), 'plant_geometry_metrics: coordinate outside the globe'
assert (pl.d_ua_km >= 0).all(), 'plant_geometry_metrics: negative distance'
assert g.cap_mw.gt(0).all() and g.plant_id.notna().all()

# (a1) population within 50 km of the 2020/2025 fleet from tract centroids (85k points)
tr = pd.read_csv(os.path.join(PROC, 'tract_acs2023.csv'), dtype={'state_fips': str})
tr = tr[~tr.state_fips.isin(['02', '15', '72'])]
lat = tr.cenpop2020_lat.fillna(tr.intpt_lat); lon = tr.cenpop2020_lon.fillna(tr.intpt_lon)
P = tr.cenpop2020_pop.fillna(tr.pop_total).fillna(0).values; m = lat.notna().values
tt = tree(lat.values[m], lon.values[m]); P = P[m]
pl['pop50_tract_2020'] = radius_sum(tt, P, pl.lat.values, pl.lon.values, 50) / P.sum()
pl['grav_tract_2020'] = gravity(tt, P, pl.lat.values, pl.lon.values, 50) / P.sum()
G = G.merge(pl[['plant_id', 'pop50_tract_2020', 'grav_tract_2020']], on='plant_id')
for y in (2020, 2025):
    st = operating(G, y)
    for fu in ['all', 'coal', 'gas', 'nuclear', 'wind', 'solar']:
        s = st if fu == 'all' else st[st.fuel == fu]
        w = s.cap_mw
        out.append(dict(check='a1 tract vs county centroids', year=y, fuel=fu,
                        county_method=np.average(s.pop50_2020, weights=w), tract_method=np.average(s.pop50_tract_2020, weights=w),
                        metric='share of US pop within 50 km (cap-weighted)'))
        out.append(dict(check='a1 tract vs county centroids', year=y, fuel=fu,
                        county_method=np.average(s.grav_2020, weights=w), tract_method=np.average(s.grav_tract_2020, weights=w),
                        metric='gravity index (cap-weighted)'))

# (a2) planar vs geodesic distance, 400 random plants: azimuthal equidistant projection centred on each plant,
# polygons within 10% + 10 km of the planar minimum. Second row with boundary segments split to 0.0005 degrees (50 m)
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000]
ua4326 = ua.to_crs(4326).geometry.values
ua5070 = ua.to_crs(5070).geometry.values
geod = Geod(ellps='WGS84')
samp = pl.sample(400, random_state=3)
p5070 = gpd.GeoSeries(gpd.points_from_xy(samp.lon, samp.lat), crs=4326).to_crs(5070).values
DENSIFY_DEG = 0.0005

def geodesic_min_km(lon, lat, polygons):
    """Geodesic distance (km) from one point to the nearest of `polygons` (lon/lat), 0 if inside one."""
    to_plane = Transformer.from_crs(4326, f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m', always_xy=True)
    origin = Point(0, 0)
    best = np.inf
    for poly in polygons:
        flat = shapely.transform(poly, lambda xy: np.column_stack(to_plane.transform(xy[:, 0], xy[:, 1])))
        best = min(best, flat.distance(origin))
    return best / 1000

d_geod, d_dense = [], []
for (lon, lat), pt in zip(samp[['lon', 'lat']].values, p5070):
    planar = shapely.distance(ua5070, pt)
    near = ua4326[planar <= planar.min() * 1.10 + 10000]
    d_geod.append(geodesic_min_km(lon, lat, near))
    d_dense.append(geodesic_min_km(lon, lat, shapely.segmentize(near, DENSIFY_DEG)))
samp['d_geod'] = d_geod; samp['d_geod_dense'] = d_dense
out.append(dict(check='a2 planar(5070) vs geodesic distance to UA', year=2020, fuel='sample400', county_method=samp.d_ua_km.mean(),
                tract_method=samp.d_geod.mean(), metric='mean km; corr=%.6f; max abs diff=%.2f km' % (np.corrcoef(samp.d_ua_km, samp.d_geod)[0, 1], np.abs(samp.d_ua_km - samp.d_geod).max())))
out.append(dict(check='a2 geodesic distance to UA: boundary vertices as given vs segments split to 0.0005 degrees', year=2020, fuel='sample400',
                county_method=samp.d_geod.mean(), tract_method=samp.d_geod_dense.mean(),
                metric='mean km; max abs diff=%.4f km' % np.abs(samp.d_geod - samp.d_geod_dense).max()))
A = pd.DataFrame(out); A.to_csv(os.path.join(OUT, 'validation_second_method.csv'), index=False)

# (c) spot checks
st = gpd.read_file(os.path.join(PROC, 'states_2020.gpkg')).to_crs(4326)
gp = gpd.GeoDataFrame(g.drop_duplicates('plant_id'), geometry=gpd.points_from_xy(g.drop_duplicates('plant_id').lon, g.drop_duplicates('plant_id').lat), crs=4326)
sj = gpd.sjoin(gp, st[['STUSPS', 'geometry']], how='left', predicate='within')
mism = sj[(sj.STUSPS != sj.state) & sj.STUSPS.notna()]
offshore = sj[sj.STUSPS.isna()]
cvals = dict(n_plants=len(gp), state_mismatch=len(mism), outside_any_state=len(offshore),
             open_after_retire=int((g.open_year > g.retire_year).sum()), open_before_1880=int((g.open_year < 1880).sum()),
             open_missing_oper_or_retired=int((g.status_class.isin(['operable', 'retired']) & g.open_year.isna()).sum()),
             county_centroid_coords_units=int((g.coord_source.str.startswith('county', na=False)).sum()),
             county_centroid_coords_gw=g.loc[g.coord_source.str.startswith('county', na=False), 'cap_mw'].sum() / 1000)
mism[['plant_id', 'plant_name', 'state', 'STUSPS', 'lat', 'lon', 'coord_source']].to_csv(os.path.join(OUT, 'validation_state_mismatch.csv'), index=False)
# cross-vintage coordinate drift (2013 vs 2025 plant files)
def plantfile(path):
    d = pd.read_excel(path, skiprows=1); d = d[pd.to_numeric(d['Plant Code'], errors='coerce').notna()]
    return d[['Plant Code', 'Latitude', 'Longitude']].apply(pd.to_numeric, errors='coerce').dropna()
a = plantfile(os.path.join(RAW, 'eia860_2025', '2___Plant_Y2025.xlsx')); b = plantfile(glob.glob(os.path.join(RAW, 'eia860_hist', 'e2013', '2___Plant*'))[0])
ab = a.merge(b, on='Plant Code', suffixes=('_25', '_13'))
dd = geod.inv(ab.Longitude_25.values, ab.Latitude_25.values, ab.Longitude_13.values, ab.Latitude_13.values)[2] / 1000
cvals.update(coord_drift_pairs=len(ab), coord_drift_median_km=float(np.median(dd)), coord_drift_gt5km=int((dd > 5).sum()), coord_drift_gt50km=int((dd > 50).sum()))
# candidates for source review
# the 30 plants were drawn at random once (seed 11) and are kept: a new draw would change with every unit added to the fleet
pool = g[g.status_class.isin(['operable', 'retired'])].drop_duplicates('plant_id')
kept = review_records.load('spotcheck_review', 'plant_id').plant_id.astype(int).tolist()
gone = sorted(set(kept) - set(pool.plant_id))
if gone: raise SystemExit(f'spot check: plants of the sample are no longer in the fleet table: {gone}')
spot = pool.set_index('plant_id', drop=False).loc[kept] if len(kept) == 30 else pool.sample(30, random_state=11)
spot = spot[['plant_id', 'plant_name', 'state', 'county', 'fuel', 'cap_mw', 'open_year', 'retire_year', 'lat', 'lon', 'coord_source', 'source']]
spot.to_csv(os.path.join(OUT, 'validation_spotcheck_sample.csv'), index=False)
pd.Series(cvals).to_csv(os.path.join(OUT, 'validation_spotchecks.csv'))

# (c2) state of the spot check. A reviewed plant whose record changed since then is flagged
CHECKED = ['plant_name', 'state', 'county', 'fuel', 'cap_mw', 'open_year', 'retire_year', 'lat', 'lon', 'coord_source']
frame = g[g.status_class.isin(['operable', 'retired'])].drop_duplicates('plant_id').set_index('plant_id')
rec = review_records.load('spotcheck_review', 'plant_id')
# what the reviewer found, by part of the check (review/README.md)
FOUND = [c for c in ['matching_generator_ids', 'record_finding', 'location_finding', 'county_at_point'] if c in rec.columns]

def same_value(recorded, current):
    """Compare a value as written in the review table with the value in this run's fleet table."""
    if pd.isna(current) or str(current) == 'nan':
        return recorded in ('', 'nan')
    if isinstance(current, (int, float, np.integer, np.floating)):
        try: return bool(np.isclose(float(recorded), float(current), rtol=1e-9, atol=1e-9))
        except ValueError: return False
    return recorded == str(current).strip()

status = []
for pid in dict.fromkeys(list(spot.plant_id.astype(str)) + list(rec.plant_id)):
    r = rec[rec.plant_id == pid]
    row = dict(plant_id=pid, in_current_sample=pid in set(spot.plant_id.astype(str)),
               **(r.iloc[0][FOUND + review_records.RECORD].to_dict() if len(r) else dict(review_status='unreviewed')))
    if row['review_status'] == 'reviewed':
        if int(pid) in frame.index:
            changed = [c for c in CHECKED if not same_value(r.iloc[0][c], frame.loc[int(pid), c])]
        else:
            changed = ['plant no longer in the fleet table']
        row.update(record_changed_since_review=bool(changed), changed_fields='; '.join(changed))
    status.append(row)
status = pd.DataFrame(status, columns=['plant_id', 'in_current_sample'] + FOUND + review_records.RECORD + ['record_changed_since_review', 'changed_fields']).fillna('')
status.to_csv(os.path.join(OUT, 'validation_spotcheck_review.csv'), index=False)
n_changed = int((status.record_changed_since_review == True).sum())
print('spot-check sample:', review_records.tally(status[status.in_current_sample]), '| reviewed records changed since the check:', n_changed)
for c in ('record_finding', 'location_finding'):
    if c in FOUND:
        print('  ' + c + ':', status.loc[status.in_current_sample & (status.review_status == 'reviewed'), c].value_counts().to_dict())

# flagged records, one row each, with the decision in review/anomaly_review.csv
unit_cap = g.groupby('plant_id').cap_mw.sum()
def flagged(check, d, detail, unit=False):
    ids = check + ':' + d.plant_id.astype(str) + ((':' + d.gen_id.astype(str)) if unit else '')
    return pd.DataFrame(dict(anomaly_id=ids.values, check=check, plant_id=d.plant_id.values, gen_id=d.gen_id.values if unit else '',
                             plant_name=d.plant_name.values, state=d.state.values,
                             capacity_mw=(d.cap_mw if unit else d.plant_id.map(unit_cap)).round(1).values, detail=detail))
names = g.drop_duplicates('plant_id').set_index('plant_id')[['plant_name', 'state']]
drift = ab.assign(km=dd)[dd > 5].rename(columns={'Plant Code': 'plant_id'}).astype({'plant_id': int})
drift = drift.join(names, on='plant_id')      # plants outside the contiguous fleet table keep an empty name and capacity
late = g[g.open_year > g.retire_year]
noyear = g[g.status_class.isin(['operable', 'retired']) & g.open_year.isna()]
anom = pd.concat([
    flagged('state_mismatch', mism, ('reported in ' + mism.state + ', coordinates fall in ' + mism.STUSPS).values),
    flagged('outside_any_state', offshore, 'coordinates fall in no state polygon'),
    flagged('open_after_retire', late, ('opening year ' + late.open_year.astype(int).astype(str) + ', retirement year ' + late.retire_year.astype(int).astype(str)).values, unit=True),
    flagged('no_opening_year', noyear, 'operating or retired unit with no opening year in any file', unit=True),
    flagged('coordinate_drift', drift, (drift.km.round(1).astype(str) + ' km between the 2013 and 2025 plant files').values)], ignore_index=True)
assert anom.anomaly_id.is_unique
anom = review_records.attach(anom, 'anomaly_review', 'anomaly_id').sort_values(['check', 'capacity_mw', 'anomaly_id'], ascending=[True, False, True], kind='stable')
anom.to_csv(os.path.join(OUT, 'validation_anomalies.csv'), index=False)
print('flagged records:', anom.groupby('check').size().to_dict(), '|', review_records.tally(anom))

# (d) sensitivity of the headline series: capacity-weighted distance to UA and pop within 50 km
S = []
ua10 = gpd.read_file(os.path.join(PROC, 'urban_areas_2010.gpkg'))
ua10 = ua10[ua10['type'].astype(str).str.contains('Urbanized', case=False, na=False)] if 'type' in ua10 else ua10
pts = gpd.GeoSeries(gpd.points_from_xy(pl.lon, pl.lat), crs=4326).to_crs(5070)
pl['d_ua10'] = pts.distance(ua10.to_crs(5070).geometry.union_all()).values / 1000
uaall = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')).to_crs(5070)
pl['d_uaall'] = pts.distance(uaall.geometry.union_all()).values / 1000
G = G.merge(pl[['plant_id', 'd_ua10', 'd_uaall']], on='plant_id')
variants = {
    'baseline (all fuels, UA>=50k 2020, backfill on)': lambda d: d,
    'excluding hydro': lambda d: d[d.fuel != 'hydro'],
    'no backfilled units': lambda d: d[~d.backfilled],
    'plants >=100 MW only': lambda d: d[d.groupby('plant_id').cap_mw.transform('sum') >= 100],   # plant size in that year
    'exclude county-centroid coordinates': lambda d: d[~d.coord_source.str.startswith('county', na=False)],
}
for y in YEARS:
    py = min(y, 2020)
    st_ = operating(G, y)
    for name, f in variants.items():
        s = f(st_)
        S.append(dict(year=y, variant=name, gw=s.cap_mw.sum() / 1000, d_ua=np.average(s.d_ua_km, weights=s.cap_mw),
                      pop50=np.average(s[f'pop50_{py}'], weights=s.cap_mw), pop25=np.average(s[f'pop25_{py}'], weights=s.cap_mw),
                      pop100=np.average(s[f'pop100_{py}'], weights=s.cap_mw), share_within_25km_ua=np.average(s.d_ua_km <= 25, weights=s.cap_mw)))
    s = operating(G, y, as_listed=False)      # every unit with the fuel class and nameplate of its last listing, as in the first version
    S.append(dict(year=y, variant='fuel class and nameplate as last reported', gw=s.cap_mw.sum() / 1000, d_ua=np.average(s.d_ua_km, weights=s.cap_mw),
                  pop50=np.average(s[f'pop50_{py}'], weights=s.cap_mw), pop25=np.average(s[f'pop25_{py}'], weights=s.cap_mw),
                  pop100=np.average(s[f'pop100_{py}'], weights=s.cap_mw), share_within_25km_ua=np.average(s.d_ua_km <= 25, weights=s.cap_mw)))
    s = st_
    S.append(dict(year=y, variant='2010 urbanized areas instead of 2020 UA>=50k', gw=s.cap_mw.sum() / 1000, d_ua=np.average(s.d_ua10, weights=s.cap_mw)))
    S.append(dict(year=y, variant='all 2020 urban areas (incl. <50k)', gw=s.cap_mw.sum() / 1000, d_ua=np.average(s.d_uaall, weights=s.cap_mw)))
    S.append(dict(year=y, variant='unweighted plant mean (count, not MW)', gw=s.cap_mw.sum() / 1000,
                  d_ua=s.drop_duplicates('plant_id').d_ua_km.mean(), pop50=s.drop_duplicates('plant_id')[f'pop50_{py}'].mean()))
    # same for plants of at least 20 MW in that year: the fall above comes from plants under 5 MW
    big = s[s.groupby('plant_id').cap_mw.transform('sum') >= 20].drop_duplicates('plant_id')
    S.append(dict(year=y, variant='unweighted plant mean, plants >=20 MW', gw=s[s.plant_id.isin(big.plant_id)].cap_mw.sum() / 1000,
                  d_ua=big.d_ua_km.mean(), pop50=big[f'pop50_{py}'].mean()))
S = pd.DataFrame(S); S.to_csv(os.path.join(OUT, 'validation_sensitivity.csv'), index=False)
pd.set_option('display.width', 250)
print(A.round(4).to_string()); print(pd.Series(cvals))
print(S.pivot(index='year', columns='variant', values='d_ua').round(1).to_string())
print(S.pivot(index='year', columns='variant', values='pop50').round(4).to_string())

# (g) Cirillo et al. (1977): capacity-weighted percentiles of distance (miles) to the nearest urban area for units
#     online in 1975-1984 (Table S8). Cirillo's values are planned additions and 1970 urbanized areas.
def wpct(x, w, q):
    """Weighted percentile: the first value at which the cumulative share of weight reaches q."""
    order = np.argsort(x)
    x, w = x[order], w[order]
    share = np.cumsum(w) / w.sum()
    return x[np.searchsorted(share, q)]
gc = g[~g.state.isin(['AK', 'HI'])].merge(pl[['plant_id', 'd_ua_km']], on='plant_id', how='left')
rows = [dict(series='Cirillo et al. 1977, fossil (planned)', gw=np.nan, p50=21, p75=50, p90=135, max=225),
        dict(series='Cirillo et al. 1977, nuclear (planned)', gw=np.nan, p50=16, p75=30, p90=47, max=125)]
for name, fuels in [('This study, fossil (built)', ['coal', 'gas', 'gas_peaker', 'oil']), ('This study, nuclear (built)', ['nuclear'])]:
    s = gc[gc.open_year.between(1975, 1984) & gc.fuel.isin(fuels) & (gc.status_class != 'canceled')].dropna(subset=['d_ua_km'])
    d, w = s.d_ua_km.values / 1.609344, s.cap_mw.values
    rows.append(dict(series=name, gw=round(w.sum() / 1000), p50=round(wpct(d, w, .5)), p75=round(wpct(d, w, .75)),
                     p90=round(wpct(d, w, .9)), max=round(d.max())))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'validation_cirillo_check.csv'), index=False)
print(pd.DataFrame(rows).to_string(index=False))
