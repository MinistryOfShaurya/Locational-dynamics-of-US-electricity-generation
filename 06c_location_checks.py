"""
Plant locations checked against records that do not come from EIA

(1) Wind and solar plants: the EIA plant coordinates against the US Wind Turbine Database (turbine positions) and the
    US Large-Scale Solar Photovoltaic Database (array outlines), both mapped from aerial imagery and keyed to the EIA
    plant code. For each matched plant: the offset between the two locations and the distance to the nearest 2020
    urban area of 50,000 or more recomputed at the mapped location (mean turbine position; centroid of the arrays,
    weighted by AC capacity).
(2) A check list of the 1970 plants that no outside inventory places (no OpenStreetMap plant within 20 km carries
    their EIA code; every 1970 plant if the OpenStreetMap file is absent): the 50 largest, the 20 largest of the rest
    that sit at a county population centre or carry a flagged coordinate (validation_anomalies.csv), and 50 drawn among
    the others in strata of fuel and Census region, in proportion to stratum capacity and, within a stratum, with
    probability proportional to plant capacity (seed 1970). Decisions are recorded in review/location_review.csv
    (one row per plant, filled in by the reviewer, with corrected_lat and corrected_lon for a rejected location).
    Once 100 or more plants have been reviewed, the reviewed plants stay the list and no new ones are drawn. A reviewed
    plant that no longer operates in 1970, or that OpenStreetMap now places, leaves it.
(3) Every plant operating in 1970 against the power plants mapped in OpenStreetMap (data_raw/osm/us_power_plants.geojson,
    an Overpass export of power=plant in the contiguous US, or the same export as Overpass JSON in us_power_plants.json;
    skipped if neither file is present). A plant is matched to an OpenStreetMap plant within 20 km that carries its
    EIA code. A plant without such a match is shown, for the hand check only, the nearest OpenStreetMap plant whose
    name shares a distinctive word with it; these name candidates include false matches and are left out of the summary.
(4) The 1970 mean recalculated with the reviewed locations: the change from the checked plants of the first two parts,
    plus, for each stratum of the drawn part, the stratum capacity times the mean change at its reviewed plants.
Writes results/validation_location_wind_solar.csv, results/validation_location_wind_solar_summary.csv,
results/validation_location_sample_1970.csv, results/validation_location_recalc_1970.csv and, with the OpenStreetMap
file, results/validation_location_osm_1970.csv and results/validation_location_osm_1970_summary.csv
"""
import json, re
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import review_records

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]     # the fleet of 03_component1_distance.py
pm = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'), columns=['plant_id', 'lat', 'lon', 'd_ua_km'])
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg'))
ua = ua[ua.pop2020 >= 50000].to_crs(5070)
ua_union = ua.geometry.union_all()

def d_ua(lat, lon):
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(5070)
    return pts.distance(ua_union).values / 1000.0

def gc_km(lat1, lon1, lat2, lon2):
    p1, p2, l1, l2 = map(np.radians, (lat1, lat2, lon1, lon2))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))

# ============ (1) wind and solar against the imagery databases ============
st = operating(g, 2025)
fleet_gw = st.cap_mw.sum() / 1000
pc = st.groupby(['plant_id', 'fuel']).cap_mw.sum().reset_index()

tw = gpd.read_file(os.path.join(PROC, 'uswtdb.gpkg'), layer='turbines', ignore_geometry=True)
tw = tw[tw.eia_id.notna() & tw.lat.notna()]
mw = tw.groupby(tw.eia_id.astype(int)).agg(lat_m=('lat', 'mean'), lon_m=('lon', 'mean'), n_mapped=('case_id', 'size')).reset_index()
sp = gpd.read_file(os.path.join(PROC, 'uspvdb.gpkg'), layer='facilities')
sp = sp[sp.eia_id.notna()].copy()
c = sp.geometry.centroid.to_crs(4326); sp['lat_c'], sp['lon_c'] = c.y.values, c.x.values
sp['w'] = sp.p_cap_ac.fillna(0).clip(lower=0.001)
ms = (sp.assign(wl=sp.w * sp.lat_c, wn=sp.w * sp.lon_c).groupby(sp.eia_id.astype(int))
        .agg(wl=('wl', 'sum'), wn=('wn', 'sum'), w=('w', 'sum'), n_mapped=('case_id', 'size')).reset_index())
ms['lat_m'], ms['lon_m'] = ms.wl / ms.w, ms.wn / ms.w

rows, summ = [], []
for fuel, M, src in [('wind', mw, 'US Wind Turbine Database'), ('solar', ms, 'US Large-Scale Solar Photovoltaic Database')]:
    f = pc[pc.fuel == fuel].merge(pm, on='plant_id', how='left')
    m = f.merge(M[['eia_id', 'lat_m', 'lon_m', 'n_mapped']], left_on='plant_id', right_on='eia_id', how='inner')
    m['offset_km'] = gc_km(m.lat, m.lon, m.lat_m, m.lon_m)
    m['d_ua_mapped_km'] = d_ua(m.lat_m.values, m.lon_m.values)
    m['source'] = src
    rows.append(m[['plant_id', 'fuel', 'cap_mw', 'lat', 'lon', 'lat_m', 'lon_m', 'n_mapped', 'offset_km', 'd_ua_km', 'd_ua_mapped_km', 'source']])
    w = m.cap_mw.values; o = m.offset_km.values
    summ.append(dict(fuel=fuel, source=src, plants_2025=len(f), gw_2025=f.cap_mw.sum() / 1000, plants_matched=len(m),
                     gw_matched=w.sum() / 1000, share_gw_matched=w.sum() / f.cap_mw.sum(),
                     offset_median_km=wmedian(o, w), share_gw_offset_le_1km=np.average(o <= 1, weights=w),
                     share_gw_offset_le_5km=np.average(o <= 5, weights=w), share_gw_offset_gt_10km=np.average(o > 10, weights=w),
                     d_ua_eia_km=np.average(m.d_ua_km, weights=w), d_ua_mapped_km=np.average(m.d_ua_mapped_km, weights=w),
                     change_in_fleet_mean_2025_km=(w * (m.d_ua_mapped_km - m.d_ua_km)).sum() / (fleet_gw * 1000)))
pd.concat(rows).to_csv(os.path.join(OUT, 'validation_location_wind_solar.csv'), index=False)
S = pd.DataFrame(summ)
S.to_csv(os.path.join(OUT, 'validation_location_wind_solar_summary.csv'), index=False)
print(S.round(3).T)

# ============ the plants of 1970 ============
s70 = operating(g, 1970)
tot70 = s70.cap_mw.sum()
P = (s70.sort_values(['cap_mw', 'unit_id'], ascending=[False, True], kind='stable')          # ties broken by unit ID
        .groupby('plant_id').agg(plant_name=('plant_name', 'first'), state=('state', 'first'), county=('county', 'first'),
                                 fuel_main=('fuel', 'first'), cap_1970_mw=('cap_mw', 'sum'), n_units=('unit_id', 'size'),
                                 coord_source=('coord_source', 'first'), any_joined=('n_ids', lambda s: bool((s > 1).any())))
        .reset_index().merge(pm, on='plant_id', how='left'))
P = P.sort_values(['cap_1970_mw', 'plant_id'], ascending=[False, True], kind='stable').reset_index(drop=True)
P['share_1970_pct'] = 100 * P.cap_1970_mw / tot70
# ============ (3) the 1970 fleet against OpenStreetMap ============
OSM_GEOJSON = os.path.join(RAW, 'osm', 'us_power_plants.geojson')
OSM = os.path.join(RAW, 'osm', 'us_power_plants.json')
def eia_tag(tags):
    # the EIA plant code, from ref:US:EIA where present (it may list several codes), else from any other key naming EIA
    keys = sorted(tags, key=lambda k: (str(k) != 'ref:US:EIA', str(k)))
    return next((str(v) for k in keys for v in [tags[k]] if 'eia' in str(k).lower() and v is not None and str(v) != 'nan'), '')
def read_osm():
    if os.path.exists(OSM_GEOJSON):
        f = gpd.read_file(OSM_GEOJSON)
        f = f[f.geometry.notna() & ~f.geometry.is_empty]
        pt = f.geometry.to_crs(5070).representative_point().to_crs(4326)
        idcol = next((c for c in ['@id', 'id'] if c in f.columns), None)
        ids = f[idcol].astype(str) if idcol else pd.Series(range(len(f)), index=f.index).astype(str)
        props = f.drop(columns='geometry')
        return pd.DataFrame(dict(osm_type=ids.str.split('/').str[0].values, osm_id=ids.str.split('/').str[-1].values,
                                 lat=pt.y.values, lon=pt.x.values,
                                 name=(props['name'] if 'name' in props else pd.Series('', index=props.index)).fillna('').astype(str).values,
                                 eia=[eia_tag(r) for r in props.to_dict('records')]))
    el = json.load(open(OSM, encoding='utf-8'))['elements']
    return pd.DataFrame([dict(osm_type=e['type'], osm_id=e['id'], lat=e.get('lat', e.get('center', {}).get('lat')),
                              lon=e.get('lon', e.get('center', {}).get('lon')), name=e.get('tags', {}).get('name', ''),
                              eia=eia_tag(e.get('tags', {}))) for e in el])
COMMON_WORDS = {'power', 'plant', 'station', 'generating', 'generation', 'steam', 'electric', 'energy', 'center', 'centre', 'project',
                'facility', 'unit', 'units', 'plants', 'stations', 'hydro', 'hydroelectric', 'dam', 'nuclear', 'coal', 'gas', 'combustion',
                'turbine', 'turbines', 'the', 'of', 'and', 'co', 'company', 'corp', 'inc', 'llc', 'city', 'county', 'lake', 'river', 'creek',
                'north', 'south', 'east', 'west', 'new', 'fort', 'mount', 'saint', 'st', 'point', 'park', 'street', 'avenue', 'diesel'}
def words(name):
    return {w for w in re.findall(r'[a-z]+', str(name).lower()) if len(w) > 2 and w not in COMMON_WORDS}
if os.path.exists(OSM_GEOJSON) or os.path.exists(OSM):
    o = read_osm()
    o = o[o.lat.notna()].reset_index(drop=True)
    o['words'] = o.name.map(words)
    o['eia_codes'] = o.eia.astype(str).map(lambda v: {int(x) for x in re.findall(r'\d+', v)})
    ot = tree(o.lat.values, o.lon.values)
    A = P.copy()
    near = ot.query_radius(np.radians(np.c_[A.lat, A.lon]), r=20.0 / R_EARTH)
    res = []
    for r, idx in zip(A.itertuples(), near):
        cand = o.iloc[idx].assign(d=gc_km(r.lat, r.lon, o.lat.values[idx], o.lon.values[idx])).sort_values('d', kind='stable')
        by_code = cand[[r.plant_id in c for c in cand.eia_codes]]
        wa = words(r.plant_name)
        by_name = cand[[len(wa & ww) > 0 for ww in cand.words]] if wa else cand.iloc[0:0]
        if len(by_code): m, how = by_code.iloc[0], 'EIA code'
        elif len(by_name): m, how = by_name.iloc[0], 'name candidate'
        else: m, how = None, 'none within 20 km' if len(cand) == 0 else 'no name match within 20 km'
        res.append(dict(plant_id=r.plant_id, osm_match=how, osm_id=None if m is None else f"{m.osm_type}/{m.osm_id}",
                        osm_name=None if m is None else m['name'], osm_lat=None if m is None else m.lat, osm_lon=None if m is None else m.lon,
                        osm_offset_km=None if m is None else m.d, nearest_osm_km=cand.d.iloc[0] if len(cand) else np.nan))
    R = A[['plant_id', 'plant_name', 'state', 'fuel_main', 'cap_1970_mw', 'share_1970_pct', 'coord_source', 'lat', 'lon', 'd_ua_km']].merge(pd.DataFrame(res), on='plant_id')
    hit = R.osm_offset_km.notna()
    R.loc[hit, 'd_ua_osm_km'] = d_ua(R.loc[hit, 'osm_lat'].astype(float).values, R.loc[hit, 'osm_lon'].astype(float).values)
    R.round(4).to_csv(os.path.join(OUT, 'validation_location_osm_1970.csv'), index=False)
    w = R.cap_1970_mw; code = R.osm_match == 'EIA code'; m = R[code]; wm = m.cap_1970_mw
    summ = dict(plants_1970=len(R), gw_1970=w.sum() / 1000, osm_plants_read=len(o), plants_matched_by_code=int(code.sum()),
                share_gw_matched_by_code=wm.sum() / w.sum(), share_gw_name_candidates=w[R.osm_match == 'name candidate'].sum() / w.sum(),
                offset_median_km=wmedian(m.osm_offset_km, wm), share_matched_gw_offset_le_1km=np.average(m.osm_offset_km <= 1, weights=wm),
                share_matched_gw_offset_le_2km=np.average(m.osm_offset_km <= 2, weights=wm),
                share_matched_gw_offset_gt_5km=np.average(m.osm_offset_km > 5, weights=wm),
                d_ua_1970_matched_eia_km=np.average(m.d_ua_km, weights=wm), d_ua_1970_matched_osm_km=np.average(m.d_ua_osm_km, weights=wm),
                change_in_1970_fleet_mean_km=(wm * (m.d_ua_osm_km - m.d_ua_km)).sum() / w.sum(),
                share_matched_gw_drawn_as_outline=wm[m.osm_id.str.split('/').str[0] != 'node'].sum() / wm.sum())
    open25 = R.plant_id.isin(operating(g, 2025).plant_id)
    for k, sub in [('top50', R.head(50)), ('centroid_coords', R[R.coord_source.str.contains('centroid', na=False)]),
                   ('plants_closed_by_2025', R[~open25]), ('plants_still_operating_2025', R[open25])]:
        summ[f'share_gw_matched_by_code_{k}'] = sub.cap_1970_mw[sub.osm_match == 'EIA code'].sum() / max(sub.cap_1970_mw.sum(), 1e-9)
    pd.DataFrame([summ]).to_csv(os.path.join(OUT, 'validation_location_osm_1970_summary.csv'), index=False)
    print(pd.Series(summ).round(3))
    S0 = P.merge(R[['plant_id', 'osm_match', 'osm_name', 'osm_offset_km']], on='plant_id', how='left')
else:
    print('OpenStreetMap check skipped: no file in data_raw/osm/ (see the README, Data sources)')
    S0 = P.assign(osm_match='', osm_name='', osm_offset_km=np.nan)


# ============ (2) check list of the 1970 plants that no outside inventory places ============
REGION = {**dict.fromkeys(['CT', 'ME', 'MA', 'NH', 'RI', 'VT', 'NJ', 'NY', 'PA'], 'Northeast'),
          **dict.fromkeys(['IL', 'IN', 'MI', 'OH', 'WI', 'IA', 'KS', 'MN', 'MO', 'NE', 'ND', 'SD'], 'Midwest'),
          **dict.fromkeys(['DE', 'DC', 'FL', 'GA', 'MD', 'NC', 'SC', 'VA', 'WV', 'AL', 'KY', 'MS', 'TN', 'AR', 'LA', 'OK', 'TX'], 'South'),
          **dict.fromkeys(['AZ', 'CO', 'ID', 'MT', 'NV', 'NM', 'UT', 'WY', 'CA', 'OR', 'WA'], 'West')}
FUEL_GROUP = {'gas_peaker': 'gas', 'nuclear': 'other'}      # fuels with few plants in 1970 join a neighbouring stratum
DRAWN = 'drawn by fuel and region, in proportion to capacity'
an = pd.read_csv(os.path.join(OUT, 'validation_anomalies.csv'))
flagged_ids = set(an[an.check.isin(['coordinate_drift', 'state_mismatch', 'outside_any_state'])].plant_id)
U = S0[S0.osm_match.fillna('') != 'EIA code'].copy()        # P is sorted by 1970 capacity
U['region'] = U.state.map(REGION); U['fuel_group'] = U.fuel_main.replace(FUEL_GROUP)
assert U.region.notna().all(), sorted(set(U.state[U.region.isna()]))
U['centre_or_flagged'] = U.coord_source.str.contains('centroid', na=False) | U.plant_id.isin(flagged_ids)
U['stratum'] = U.fuel_group + ' / ' + U.region
top = U.head(50).assign(selection='50 largest unmatched')
rest = U.iloc[50:]
rl = review_records.load('location_review', 'plant_id')
kept = set(rl.plant_id[rl.review_status == 'reviewed'].astype(int)); keep = len(kept) >= 100     # a reviewed list is not drawn again
if keep: print('reviewed plants no longer on the list:', sorted(kept - set(U.plant_id)))
pri = rest[rest.centre_or_flagged].head(20).assign(selection='20 largest other unmatched at a county centre or flagged')
rest = rest.drop(pri.index)
C_h = rest.groupby('stratum').cap_1970_mw.sum()
quota = 50 * C_h / C_h.sum(); n_h = np.floor(quota).astype(int)
for s_ in (quota - n_h).sort_values(ascending=False, kind='stable').index[:50 - int(n_h.sum())]: n_h[s_] += 1
n_h = np.minimum(n_h, rest.groupby('stratum').size())
rng = np.random.default_rng(1970)
drawn = []
for s_, k in n_h.items():
    if k == 0: continue
    sub = rest[rest.stratum == s_]
    pick = rng.choice(len(sub), size=int(k), replace=False, p=(sub.cap_1970_mw / sub.cap_1970_mw.sum()).values)
    drawn.append(sub.iloc[np.sort(pick)])
drawn = pd.concat(drawn).assign(selection=DRAWN)
if keep:
    top, pri = top[top.plant_id.isin(kept)], pri[pri.plant_id.isin(kept)]
    drawn = rest[rest.plant_id.isin(kept)].sort_values('stratum', kind='stable').assign(selection=DRAWN)
smp = pd.concat([top, pri, drawn], ignore_index=True)
smp['imagery_link'] = [f'https://www.google.com/maps/@{a:.5f},{b:.5f},1500m/data=!3m1!1e3' for a, b in zip(smp.lat, smp.lon)]
smp = review_records.attach(smp, 'location_review', 'plant_id')
smp[['selection', 'stratum', 'plant_id', 'plant_name', 'state', 'county', 'fuel_main', 'n_units', 'cap_1970_mw', 'share_1970_pct',
     'any_joined', 'centre_or_flagged', 'coord_source', 'lat', 'lon', 'd_ua_km', 'osm_match', 'osm_name', 'osm_offset_km', 'imagery_link']
    + review_records.RECORD].round(4).to_csv(os.path.join(OUT, 'validation_location_sample_1970.csv'), index=False)
print('location review of the 1970 check list:', review_records.tally(smp))
print(smp.groupby('selection').agg(plants=('plant_id', 'size'), gw=('cap_1970_mw', lambda x: x.sum() / 1000)).round(2))
print('plants of the drawn part by stratum:', drawn.groupby('stratum').size().to_dict())

# ============ (4) the 1970 mean recalculated with the reviewed locations ============
rec = review_records.load('location_review', 'plant_id')
miss = [c for c in ['corrected_lat', 'corrected_lon'] if c not in rec.columns]
if miss: raise SystemExit(f'review/location_review.csv: missing column(s) {miss}')
K = smp.merge(rec[['plant_id', 'corrected_lat', 'corrected_lon']], on='plant_id', how='left')
K[['corrected_lat', 'corrected_lon']] = K[['corrected_lat', 'corrected_lon']].fillna('')
done = K.review_status.eq('reviewed')
moved = done & K.decision.eq('rejected') & K.corrected_lat.ne('') & K.corrected_lon.ne('')
K['delta_km'] = np.where(done & K.decision.eq('accepted'), 0.0, np.nan)
if moved.any():
    K.loc[moved, 'delta_km'] = d_ua(K.loc[moved, 'corrected_lat'].astype(float).values, K.loc[moved, 'corrected_lon'].astype(float).values) - K.loc[moved, 'd_ua_km'].values
sure = K.selection.ne(DRAWN)
d_sure = (K.cap_1970_mw * K.delta_km)[sure].sum()
d_est, c_cov = 0.0, 0.0
for s_, sub in K[~sure].groupby('stratum'):
    kn = sub.delta_km.dropna()
    if len(kn): d_est += C_h[s_] * kn.mean(); c_cov += C_h[s_]
st25 = operating(g, 2025).merge(pm[['plant_id', 'd_ua_km']], on='plant_id')
mean70 = np.average(P.d_ua_km, weights=P.cap_1970_mw); mean25 = np.average(st25.d_ua_km, weights=st25.cap_mw)
rise = mean25 - mean70; share_u = U.cap_1970_mw.sum() / tot70
closed = ~U.plant_id.isin(operating(g, 2025).plant_id)
RC = dict(plants_1970=len(P), plants_unmatched=len(U), share_gw_unmatched=share_u, plants_on_list=len(K),
          share_unmatched_gw_at_plants_closed_by_2025=U.cap_1970_mw[closed].sum() / U.cap_1970_mw.sum(),
          share_list_gw_at_plants_closed_by_2025=K.cap_1970_mw[~K.plant_id.astype(int).isin(operating(g, 2025).plant_id)].sum() / K.cap_1970_mw.sum(),
          share_unmatched_gw_on_list=K.cap_1970_mw.sum() / U.cap_1970_mw.sum(),
          plants_reviewed=int(done.sum()), plants_accepted=int((done & K.decision.eq('accepted')).sum()), plants_moved=int(moved.sum()),
          plants_rejected_without_location=int((done & K.decision.eq('rejected') & ~moved).sum()), plants_unresolved=int((done & K.decision.eq('unresolved')).sum()),
          change_1970_mean_from_checked_plants_km=d_sure / tot70, change_1970_mean_estimated_from_draws_km=d_est / tot70,
          share_of_drawn_strata_capacity_with_a_review=c_cov / C_h.sum(), mean_1970_km=mean70, mean_2025_km=mean25, increase_1970_2025_km=rise,
          increase_after_review_km=rise - (d_sure + d_est) / tot70,
          unmatched_shift_that_would_cancel_the_increase_km=rise / share_u)
pd.DataFrame([RC]).to_csv(os.path.join(OUT, 'validation_location_recalc_1970.csv'), index=False)
print(pd.Series(RC).round(3))
