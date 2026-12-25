"""
Further checks on the main results

(1)  Siting within fuels split into units that opened in the period, units that retired, units listed under another
     fuel class, and units operating in both years
(2)  Capacity outside the urban land of its own year but inside a 2020 urban area
(3)  Interconnection requests of 2000-2019 that reached operation, by distance band
(4)  Ranges of the change in distance when whole states are resampled in place of plants
(5)  Distance of each unit when it opened (urban land or urbanized areas of that time) and now
(6)  Retirements: how much of the gap in distance between retired and surviving units age, size, fuel and state predict
(7)  Coordinate error: plants moved at random by the distances their coordinates moved between the 2013 and 2025 files
(8)  Population moved within its county with the built-up land of each year
(9)  Residents near capacity, from 2020 census tracts
(10) Plants of 50 MW or more by main fuel
(11) The queue against recent additions, both measured from county population centres, completed requests by the year they came online
(12) Unit relabels the joining rules may have missed
(13) One range for the change in distance from five sources of uncertainty together
(14) Capacity whose imputed retirement year could move if the EIA-860 files not read were added
(15) The main result without the joined units and without the plants whose coordinates are flagged
(16) The queue: active requests counted step by step, split by component and without hybrids, and on a site basis
(17) Counts behind the text: units without a location, distance from residents with fewer plants or another plant size, and terms of
     the fuel mix measured from the mean of the fleet
(18) The fleet of 2000 taken directly from the two generator files of that year that the build does not read
(19) Plants under 1 MW and the main result without them, the entry limit behind the fixed-distance line of Figure 4a, and
     the coal units opened in 1970-1990 at plant codes that did or did not operate in 1970

Run one part with its number as an argument, e.g. `python 16_further_checks.py 7` (default: all, in order;
part 13 reads the coordinate-error draws of part 7).
"""
import os, sys, glob
import numpy as np, pandas as pd, geopandas as gpd, shapely
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *

PARTS = [int(a) for a in sys.argv[1:]]
def run(k): return not PARTS or k in PARTS

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'd_ua_km']]
G = g.merge(pl, on='plant_id')
fp = pd.read_parquet(os.path.join(PROC, 'plant_footprint_distances.parquet'))
check_footprint_file(os.path.join(PROC, 'plant_footprint_distances.parquet'), fp[['plant_id', 'lat', 'lon']])
GF = g.merge(fp.drop(columns=['lat', 'lon']), on='plant_id')
FU = FUELS
GROUPS = {'all': FU, 'all_ex_hydro': [f for f in FU if f != 'hydro'], 'fossil': ['coal', 'gas', 'gas_peaker', 'oil'],
          'coal': ['coal'], 'gas': ['gas', 'gas_peaker'], 'wind_solar_storage': ['wind', 'solar', 'storage']}
PERIODS = [(1970, 2025), (1970, 1990), (1990, 2010), (2010, 2025)]
def avg(s): return float(np.average(s.d_ua_km, weights=s.cap_mw)) if len(s) else np.nan
def wavg(x, w): return float(np.average(x, weights=w)) if np.sum(w) > 0 else np.nan
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070)
UTREE = shapely.STRtree(ua.geometry.explode(index_parts=False).values)
TO = Transformer.from_crs(4326, 5070, always_xy=True); FROM = Transformer.from_crs(5070, 4326, always_xy=True)
def d_ua_xy(x, y):
    """Distance (km) from points in EPSG:5070 to the nearest 2020 urban area of 50,000 or more, zero inside."""
    (i, _), d = UTREE.query_nearest(shapely.points(x, y), return_distance=True, all_matches=False)
    out = np.full(len(x), np.nan); out[i] = d / 1000.0; return out
def d_ua_points(lat, lon):
    x, y = TO.transform(np.asarray(lon), np.asarray(lat)); return d_ua_xy(np.asarray(x), np.asarray(y))
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP; cen = cen[~cen.STATEFP.isin(['02', '15', '72'])]
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

# ---- 1. siting within fuels: opened, retired, reclassified, operating in both years ----
if run(1):
    # for one fuel, d1 - d0 = (dC1 - dC0) + SE (dE - dC1) - SX (dX - dC0), with C the units of that fuel in both years,
    # E those only in the end year, X those only in the start year, S their share of the fuel's capacity
    rows = []
    for y0, y1 in PERIODS:
        a = operating(G, y0)[['unit_id', 'fuel', 'cap_mw', 'd_ua_km']]; b = operating(G, y1)[['unit_id', 'fuel', 'cap_mw', 'd_ua_km']]
        t0, t1 = a.cap_mw.sum(), b.cap_mw.sum(); in0, in1 = set(a.unit_id), set(b.unit_id)
        for f in FU:
            A = a[a.fuel == f].set_index('unit_id'); B = b[b.fuel == f].set_index('unit_id')
            s0, s1 = A.cap_mw.sum() / t0, B.cap_mw.sum() / t1
            if s0 < 0.001 or s1 < 0.001: continue          # a fuel under 0.1% of capacity in either year enters through the mix term only
            wbar = (s0 + s1) / 2; C = A.index.intersection(B.index); dC0, dC1 = avg(A.loc[C]), avg(B.loc[C])
            X = A.drop(C); E = B.drop(C)
            Xret, Xcls = X[~X.index.isin(in1)], X[X.index.isin(in1)]; Enew, Ecls = E[~E.index.isin(in0)], E[E.index.isin(in0)]
            part = lambda S, tot, ref: (S.cap_mw.sum() / tot) * (avg(S) - ref) if len(S) else 0.0
            rows.append(dict(y0=y0, y1=y1, fuel=f, within_km=wbar * (avg(B) - avg(A)),
                             opened_km=wbar * part(Enew, B.cap_mw.sum(), dC1), retired_km=-wbar * part(Xret, A.cap_mw.sum(), dC0),
                             reclassified_km=wbar * part(Ecls, B.cap_mw.sum(), dC1) - wbar * part(Xcls, A.cap_mw.sum(), dC0),
                             both_years_km=wbar * (dC1 - dC0),
                             opened_gw=Enew.cap_mw.sum() / 1e3, opened_d_km=avg(Enew), retired_gw=Xret.cap_mw.sum() / 1e3, retired_d_km=avg(Xret),
                             both_years_gw=B.loc[C].cap_mw.sum() / 1e3, both_years_d_km=dC1))
    W = pd.DataFrame(rows)
    tot = W.groupby(['y0', 'y1'])[['within_km', 'opened_km', 'retired_km', 'reclassified_km', 'both_years_km']].sum().reset_index().assign(fuel='all')
    W = pd.concat([W, tot], ignore_index=True); W.to_csv(os.path.join(OUT, 'c1_within_fuel_split.csv'), index=False)
    print(W[W.fuel == 'all'].round(2).to_string()); print(W[W.fuel != 'all'].round(2).to_string())

# ---- 2. capacity outside the urban land of its own year but inside a 2020 urban area ----
if run(2):
    check_footprint_file(os.path.join(PROC, 'plant_footprint_distances.parquet'), fp[['plant_id', 'lat', 'lon']])
    rows = []
    for y, col, lab in [(1970, 'd_built_1970', 'built-up urban land of 1970'), (1970, 'd_built5_1970', 'built-up urban land of 1970, wider rule'),
                        (1990, 'd_built_1990', 'built-up urban land of 1990'), (1990, 'd_census_1990', 'Census urbanized areas of 1990'),
                        (2010, 'd_census_2010', 'Census urbanized areas of 2010')]:
        for grp, fl in [('all', FU), ('all_ex_hydro', [f for f in FU if f != 'hydro'])]:
            s = operating(GF, y); s = s[s.fuel.isin(fl)]; w = s.cap_mw; now = s.d_ua_km <= 0; then = s[col] <= 0
            rows.append(dict(year=y, urban_land_of_the_year=lab, group=grp, gw=w.sum() / 1e3, inside_2020_pct=100 * np.average(now, weights=w),
                             inside_then_pct=100 * np.average(then, weights=w), outside_then_inside_2020_pct=100 * np.average(now & ~then, weights=w),
                             inside_then_outside_2020_pct=100 * np.average(then & ~now, weights=w)))
    E_ = pd.DataFrame(rows); E_.to_csv(os.path.join(OUT, 'c1_urban_growth_around_plants.csv'), index=False)
    print(E_.round(1).to_string())

# ---- 3. interconnection requests of 2000-2019 that reached operation, by distance band ----
if run(3):
    ua_u = ua.geometry.union_all()
    cen['d_ua'] = gpd.GeoSeries(gpd.points_from_xy(cen.LONGITUDE, cen.LATITUDE), crs=4326).to_crs(5070).distance(ua_u).values / 1000
    q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str}, low_memory=False)
    q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
    q['mw'] = q[['mw_1', 'mw_2', 'mw_3']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)
    tmap = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'offshore wind', 'Battery': 'storage', 'Solar+Battery': 'solar+storage',
            'Gas': 'gas', 'Gas+Oil': 'gas', 'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro', 'Wind+Battery': 'wind', 'Other Storage': 'storage'}
    # capacity of the requests whose county is missing: it has no distance and is left out of the bands
    q['placed'] = q.fips.isin(set(cen.fips)); NC = []
    for lab, c in [('all years', q), ('entered 2000-2019', q[q.q_year.between(2000, 2019)])]:
        for st in ['active', 'operational', 'withdrawn', 'suspended', 'all']:
            s = c[c.q_status.isin(['active', 'operational', 'withdrawn', 'suspended']) if st == 'all' else c.q_status == st]
            NC.append(dict(requests_of=lab, region='all', status=st, gw=s.mw.sum() / 1e3, gw_without_county=s.mw[~s.placed].sum() / 1e3))
        for rg, s in c[c.q_status.isin(['active', 'operational', 'withdrawn', 'suspended'])].groupby('region'):
            NC.append(dict(requests_of=lab, region=rg, status='all', gw=s.mw.sum() / 1e3, gw_without_county=s.mw[~s.placed].sum() / 1e3))
    NC = pd.DataFrame(NC); NC['share_without_county_pct'] = 100 * NC.gw_without_county / NC.gw
    NC.to_csv(os.path.join(OUT, 'c1_queue_without_county.csv'), index=False); print(NC.round(1).to_string(index=False))
    q['qfuel'] = queue_class(q.type_clean, tmap); q = q.merge(cen[['fips', 'd_ua']], on='fips', how='inner')
    BANDS = [('inside an urban area', -1, 0), ('up to 25 km', 0, 25), ('25 to 50 km', 25, 50), ('more than 50 km', 50, 1e9),
             ('50 to 75 km', 50, 75), ('75 to 100 km', 75, 100), ('100 to 150 km', 100, 150), ('more than 150 km', 150, 1e9), ('all', -1, 1e9)]
    rows = []
    for lab, y0, y1 in [('2000-2019', 2000, 2019), ('2000-2009', 2000, 2009), ('2010-2019', 2010, 2019)]:
        c = q[q.q_year.between(y0, y1) & q.q_status.isin(['active', 'operational', 'withdrawn', 'suspended'])]
        for res, cc in [('all', c), ('gas', c[c.qfuel == 'gas']), ('solar', c[c.qfuel.isin(['solar', 'solar+storage'])]), ('wind', c[c.qfuel == 'wind'])]:
            for band, lo, hi in BANDS:
                s = cc[(cc.d_ua > lo) & (cc.d_ua <= hi)]
                if s.mw.sum() <= 0: continue
                sh = s.groupby('q_status').mw.sum() / s.mw.sum()
                rows.append(dict(entered=lab, resource=res, band=band, gw=s.mw.sum() / 1e3, requests=len(s), operational_pct=100 * sh.get('operational', 0.0),
                                 withdrawn_pct=100 * sh.get('withdrawn', 0.0), active_or_suspended_pct=100 * (sh.get('active', 0.0) + sh.get('suspended', 0.0)),
                                 d_ua_km=np.average(s.d_ua, weights=s.mw)))
    Q_ = pd.DataFrame(rows); Q_.to_csv(os.path.join(OUT, 'c1_queue_completion_by_distance.csv'), index=False)
    print(Q_.round(1).to_string())

# ---- 4. whole states resampled in place of plants ----
if run(4):
    NB = int(os.environ.get('P5_BOOT', 2000)); rng = np.random.default_rng(1); states = np.array(sorted(G.state.dropna().unique())); rows = []
    for grp, fl in [('all', FU), ('all_ex_hydro', [f for f in FU if f != 'hydro'])]:
        S = {}
        for y in [1970, 1990, 2010, 2025]:
            s = operating(G, y); s = s[s.fuel.isin(fl)]
            S[y] = (s.assign(wd=s.cap_mw * s.d_ua_km).groupby('state')[['wd', 'cap_mw']].sum().reindex(states).fillna(0).values)
        draws = rng.integers(0, len(states), (NB, len(states)))
        lev = {y: np.array([S[y][d, 0].sum() / S[y][d, 1].sum() for d in draws]) for y in S}
        for a, b in PERIODS:
            est = S[b][:, 0].sum() / S[b][:, 1].sum() - S[a][:, 0].sum() / S[a][:, 1].sum(); dd = lev[b] - lev[a]
            rows.append(dict(group=grp, y0=a, y1=b, change_km=est, lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), share_of_draws_with_opposite_sign=float(np.mean(np.sign(dd) != np.sign(est))),
                             states=len(states), draws=NB))
    R_ = pd.DataFrame(rows); R_.to_csv(os.path.join(OUT, 'c1_change_intervals_by_state.csv'), index=False)
    print(R_.round(2).to_string())

# ---- 5. distance at opening and distance now ----
# distance at opening: to the Census urbanized areas of the last census at or before the opening year (from 1990),
# before 1990 to the built-up urban land of the last mapped decade (fitted rule, or the wider rule); now: 2020 urban areas
if run(5):
    oy = GF.open_year
    def at_open(pre):
        return np.select([oy >= 2020, oy >= 2010, oy >= 2000, oy >= 1990, oy >= 1980, oy >= 1970, oy >= 1960],
                         [GF.d_ua_km, GF.d_census_2010, GF.d_census_2000, GF.d_census_1990, GF[f'{pre}_1980'], GF[f'{pre}_1970'], GF[f'{pre}_1960']],
                         default=GF[f'{pre}_1950'])
    rows = []
    c90 = np.select([oy >= 2020, oy >= 2010, oy >= 2000], [GF.d_ua_km, GF.d_census_2010, GF.d_census_2000], default=GF.d_census_1990)
    for rule, dopen in [('fitted rule before 1990', at_open('d_built')), ('wider rule before 1990', at_open('d_built5')),
                        ('1990 urbanized areas for units opened before 1990', c90)]:
        H = GF.assign(d_open=dopen)
        for y in YEARS:
            s = operating(H, y)
            for grp, fl in GROUPS.items():
                q = s[s.fuel.isin(fl)]
                if q.cap_mw.sum() <= 0: continue
                rows.append(dict(kind='fleet', rule=rule, year=y, group=grp, gw=q.cap_mw.sum() / 1e3, d_now=wavg(q.d_ua_km, q.cap_mw),
                                 d_at_opening=wavg(q.d_open, q.cap_mw), envelopment=wavg(q.d_ua_km - q.d_open, q.cap_mw)))
        ok = H[H.status_class.isin(['operable', 'retired']) & H.open_year.notna()]
        for lo, hi, lab in [(1940, 1949, '1940s'), (1950, 1959, '1950s'), (1960, 1969, '1960s'), (1970, 1979, '1970s'), (1980, 1989, '1980s'),
                            (1990, 1999, '1990s'), (2000, 2009, '2000s'), (2010, 2019, '2010s'), (2020, 2025, '2020-2025')]:
            c = ok[ok.open_year.between(lo, hi)]; c = at_year(c, min(hi, 2025))
            for grp, fl in GROUPS.items():
                q = c[c.fuel.isin(fl)]
                if q.cap_mw.sum() <= 0: continue
                rows.append(dict(kind='opened in', rule=rule, year=lab, group=grp, gw=q.cap_mw.sum() / 1e3, d_now=wavg(q.d_ua_km, q.cap_mw),
                                 d_at_opening=wavg(q.d_open, q.cap_mw), envelopment=wavg(q.d_ua_km - q.d_open, q.cap_mw)))
    O = pd.DataFrame(rows); O.to_csv(os.path.join(OUT, 'c1_distance_at_opening.csv'), index=False)

    print(O[(O.kind == 'fleet') & O.group.isin(['all', 'all_ex_hydro'])].round(1).to_string())
    print(O[(O.kind == 'opened in') & O.group.isin(['all', 'coal', 'gas', 'wind_solar_storage'])].pivot_table(index=['rule', 'group'], columns='year', values='d_at_opening').round(1).to_string())

# ---- 6. retirements: distance, age and size ----
def logit(X, y, w=None, iters=50, cluster=None):
    """Unpenalised logistic regression by Newton steps. Returns coefficients and their standard errors
    (with cluster: also the standard errors that let units of one cluster move together)."""
    b = np.zeros(X.shape[1]); w = np.ones(len(y)) if w is None else w
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); W = w * p * (1 - p); H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - p))); b += step
        if np.abs(step).max() < 1e-9: break
    Hi = np.linalg.inv(H)
    if cluster is None: return b, np.sqrt(np.diag(Hi))
    S = pd.DataFrame(X * (w * (y - p))[:, None]).groupby(np.asarray(cluster)).sum().values; n = len(S)      # scores summed by cluster
    return b, np.sqrt(np.diag(Hi)), np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi * n / (n - 1)))
if run(6):
    rows = []
    for (y0, y1), grp in [((2010, 2025), 'coal'), ((2010, 2025), 'fossil'), ((2000, 2010), 'coal'), ((2000, 2010), 'fossil')]:
        s = operating(G, y0); s = s[s.fuel.isin(GROUPS[grp]) & s.open_year.notna()].copy()
        s['ret'] = (s.retire_year.notna() & (s.retire_year <= y1)).astype(float)
        s['age'] = (y0 - s.open_year).clip(lower=0); s['lcap'] = np.log(s.cap_mw); s['ldist'] = np.log1p(s.d_ua_km)
        dums = pd.get_dummies(s[['fuel', 'state']].astype(str), drop_first=True, dtype=float)
        dums = dums.loc[:, dums.sum() >= 5]                      # drop very rare categories
        base = np.c_[np.ones(len(s)), s.age / 10, s.lcap, dums.values]
        b1, se1, sc1 = logit(np.c_[base, s.ldist], s.ret.values, cluster=s.plant_id.values)      # units of one plant mostly retire together -> intervals by plant
        b0, _ = logit(base, s.ret.values); p0 = 1 / (1 + np.exp(-base @ b0))
        w = s.cap_mw.values; d = s.d_ua_km.values; r = s.ret.values
        obs_ret, obs_stay = wavg(d, w * r), wavg(d, w * (1 - r)); pred_ret, pred_stay = wavg(d, w * p0), wavg(d, w * (1 - p0))
        rows.append(dict(period=f'{y0}-{y1}', group=grp, units=len(s), plants=s.plant_id.nunique(), gw=w.sum() / 1e3, retired_gw=(w * r).sum() / 1e3,
                         retired_d_km=obs_ret, still_operating_d_km=obs_stay,
                         predicted_retired_d_km=pred_ret, predicted_still_operating_d_km=pred_stay,
                         gap_explained_by_age_size_fuel_state=(pred_stay - pred_ret) / (obs_stay - obs_ret),
                         odds_ratio_per_doubling_of_distance=float(np.exp(b1[-1] * np.log(2))),
                         odds_ratio_lo=float(np.exp((b1[-1] - 1.96 * sc1[-1]) * np.log(2))), odds_ratio_hi=float(np.exp((b1[-1] + 1.96 * sc1[-1]) * np.log(2))),
                         odds_ratio_lo_units_independent=float(np.exp((b1[-1] - 1.96 * se1[-1]) * np.log(2))), odds_ratio_hi_units_independent=float(np.exp((b1[-1] + 1.96 * se1[-1]) * np.log(2))),
                         odds_ratio_per_decade_of_age=float(np.exp(b1[1])), odds_ratio_per_doubling_of_size=float(np.exp(b1[2] * np.log(2)))))
    RT = pd.DataFrame(rows); RT.to_csv(os.path.join(OUT, 'c1_retirement_model.csv'), index=False); print(RT.round(3).T.to_string())

# ---- 7. coordinate error: plants moved by the distance their coordinates moved between the 2013 and 2025 plant files ----
if run(7):
    from pyproj import Geod; geod = Geod(ellps='WGS84')
    def plantfile(path):
        d = pd.read_excel(path, skiprows=1); d = d[pd.to_numeric(d['Plant Code'], errors='coerce').notna()]
        return d[['Plant Code', 'Latitude', 'Longitude']].apply(pd.to_numeric, errors='coerce').dropna()
    a = plantfile(os.path.join(RAW, 'eia860_2025', '2___Plant_Y2025.xlsx')); b = plantfile(glob.glob(os.path.join(RAW, 'eia860_hist', 'e2013', '2___Plant*'))[0])
    ab = a.merge(b, on='Plant Code', suffixes=('_25', '_13'))
    drift = geod.inv(ab.Longitude_25.values, ab.Latitude_25.values, ab.Longitude_13.values, ab.Latitude_13.values)[2] / 1000
    drift = drift[drift <= 50]                                    # moves over 50 km are listed as anomalies for review
    P = G.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
    NJ = int(os.environ.get('P5_JITTER', 100)); rng = np.random.default_rng(7); rows = []
    base = {y: operating(G, y) for y in [1970, 1980, 1990, 2010, 2025]}
    def series(dmap):
        return {y: wavg(s.plant_id.map(dmap).values, s.cap_mw.values) for y, s in base.items()}
    est = series(pd.Series(pl.d_ua_km.values, index=pl.plant_id))
    for k in range(NJ):
        r = rng.choice(drift, len(P)); az = rng.uniform(0, 360, len(P))
        lon2, lat2, _ = geod.fwd(P.lon.values, P.lat.values, az, r * 1000)
        dj = pd.Series(d_ua_points(lat2, lon2), index=P.plant_id); v = series(dj)
        rows.append(dict(draw=k, **{str(y): v[y] for y in v}))
    J = pd.DataFrame(rows); out = []
    for y in est: out.append(dict(quantity=str(y), estimate=est[y], lo=J[str(y)].quantile(0.025), hi=J[str(y)].quantile(0.975)))
    for y0, y1 in [(1970, 2025), (1980, 2025), (1970, 1990), (1990, 2010), (2010, 2025)]:
        dd = J[str(y1)] - J[str(y0)]
        out.append(dict(quantity=f'{y0}-{y1}', estimate=est[y1] - est[y0], lo=dd.quantile(0.025), hi=dd.quantile(0.975)))
    dall = geod.inv(ab.Longitude_25.values, ab.Latitude_25.values, ab.Longitude_13.values, ab.Latitude_13.values)[2] / 1000
    JT = pd.DataFrame(out).assign(draws=NJ, plants_compared=len(ab), moved_over_50km=int((dall > 50).sum()), share_moved_over_100m=float(np.mean(dall > 0.1)),
                                  share_moved_over_1km=float(np.mean(dall > 1)), p99_move_km=float(np.quantile(drift, 0.99)))
    JT.to_csv(os.path.join(OUT, 'c1_coordinate_error.csv'), index=False); J.to_csv(os.path.join(PROC, 'coordinate_error_draws.csv'), index=False); print(JT.round(2).to_string())

# ---- 8. population moved within its county with the built-up land of each year ----
# each county's 2020 population centre is shifted by the move of the centre of its built-up land (HISDAC-US) between
# that year and 2015; 2020 keeps the Census centre
if run(8):
    import rasterio, rasterio.features
    cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str}).merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips')
    cp = cp[~cp.state_fips.isin([2, 15])].reset_index(drop=True)
    cx, cy = TO.transform(cp.LONGITUDE.values, cp.LATITUDE.values)
    cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg'))
    with rasterio.open(os.path.join(RAW, 'hisdac', 'BUA', 'BUA_2015.tif')) as r:
        tf, shape, crs = r.transform, r.shape, r.crs
    cnt = cnt.to_crs(crs); idx = {f: i + 1 for i, f in enumerate(cnt.fips)}
    lab = rasterio.features.rasterize(((geom, idx[f]) for f, geom in zip(cnt.fips, cnt.geometry)), out_shape=shape, transform=tf, fill=0, dtype='uint16')
    def centres(y):
        with rasterio.open(os.path.join(RAW, 'hisdac', 'BUA', f'BUA_{y}.tif')) as r: a = r.read(1)
        rr, cc = np.nonzero(a == 1); k = lab[rr, cc]; m = k > 0; rr, cc, k = rr[m], cc[m], k[m]
        x = tf.c + (cc + 0.5) * tf.a; yy = tf.f + (rr + 0.5) * tf.e
        n = np.bincount(k, minlength=len(cnt) + 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            return n, np.bincount(k, weights=x, minlength=len(cnt) + 1) / n, np.bincount(k, weights=yy, minlength=len(cnt) + 1) / n
    n15, x15, y15 = centres(2015); ci = cp.fips.map(idx).fillna(0).astype(int).values
    PTS = {}
    for y in [1950, 1960, 1970, 1980, 1990, 2000, 2010]:
        n, x, yy = centres(y); ok = (n[ci] > 0) & (n15[ci] > 0)
        dx = np.where(ok, x[ci] - x15[ci], 0.0); dy = np.where(ok, yy[ci] - y15[ci], 0.0)
        lon, lat = FROM.transform(cx + dx, cy + dy); PTS[y] = (lat, lon, cx + dx, cy + dy, float(np.median(np.hypot(dx, dy)[ok]) / 1000))
    PTS[2020] = (cp.LATITUDE.values, cp.LONGITUDE.values, cx, cy, 0.0)
    BASE = {y: (cp.LATITUDE.values, cp.LONGITUDE.values, cx, cy, 0.0) for y in PTS}
    def popcol(y): return 'pop%d' % min(max(1950, (y // 10) * 10), 2020)
    def metrics(pts, fy, py):
        lat, lon, x, y, _ = pts[py]; P = cp[popcol(py)].fillna(0).values; st = operating(G, fy)
        p = st.groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first'))
        t = tree(lat, lon); share = radius_sum(t, P, p.lat.values, p.lon.values, 50) / P.sum()
        out = dict(pop50=wavg(share, p.cap.values))
        big = p[p.cap >= 50]; d, _ = nearest_km(tree(big.lat.values, big.lon.values), lat, lon)
        out.update(resident_mean=wavg(d[:, 0], P), resident_median=wmedian(d[:, 0], P), P_UA=wavg(d_ua_xy(x, y), P))
        return out
    rows = []
    for lab_, pts in [('2020 population centres (main series)', BASE), ('centres moved with the built-up land of each year', PTS)]:
        M = {(fy, py): metrics(pts, fy, py) for fy, py in [(1970, 1970), (2020, 2020), (2025, 2020), (1970, 2020), (2020, 1970), (1990, 1990), (2010, 2010)]}
        D = {y: wavg(operating(G, y).d_ua_km, operating(G, y).cap_mw) for y in [1970, 1990, 2010, 2020, 2025]}
        fleet = 0.5 * ((M[2020, 1970]['pop50'] - M[1970, 1970]['pop50']) + (M[2020, 2020]['pop50'] - M[1970, 2020]['pop50']))
        tot = M[2020, 2020]['pop50'] - M[1970, 1970]['pop50']
        rows.append(dict(population_placement=lab_, median_move_1970_km=pts[1970][4], P_UA_1970=M[1970, 1970]['P_UA'], P_UA_1990=M[1990, 1990]['P_UA'],
                         P_UA_2010=M[2010, 2010]['P_UA'], P_UA_2020=M[2020, 2020]['P_UA'],
                         relative_shift_1970_2025=(D[2025] - D[1970]) - (M[2020, 2020]['P_UA'] - M[1970, 1970]['P_UA']),
                         pop50_1970_pct=100 * M[1970, 1970]['pop50'], pop50_2020_pct=100 * M[2020, 2020]['pop50'], fleet_share_of_pop50_decline=fleet / tot,
                         resident_mean_1970=M[1970, 1970]['resident_mean'], resident_mean_2025=M[2025, 2020]['resident_mean'],
                         resident_median_1970=M[1970, 1970]['resident_median'], resident_median_2025=M[2025, 2020]['resident_median']))
    PP = pd.DataFrame(rows); PP.to_csv(os.path.join(OUT, 'c1_population_placement.csv'), index=False); print(PP.round(3).T.to_string())

# ---- 9. residents near capacity, from census tracts ----
if run(9):
    tr = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_TR.txt'), encoding='utf-8-sig')
    tr = tr[~tr.STATEFP.isin([2, 15, 72])]; t = tree(tr.LATITUDE.values, tr.LONGITUDE.values); P = tr.POPULATION.values
    rows = []
    for y in [1970, 2025]:
        st = operating(G, y); p = st.groupby(['plant_id', 'fuel']).agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first')).reset_index()
        for r in (5, 10, 25):
            p[f'pop{r}'] = radius_sum(t, P, p.lat.values, p.lon.values, r)
        for f, q in list(p.groupby('fuel')) + [('all', p)]:
            rows.append(dict(fleet=y, population='2020 census tracts', fuel=f, gw=q.cap.sum() / 1e3,
                             **{f'residents_within_{r}km': wavg(q[f'pop{r}'], q.cap) for r in (5, 10, 25)},
                             **{f'share_of_capacity_with_none_within_{r}km': wavg(q[f'pop{r}'] == 0, q.cap) for r in (5, 10)}))
    T9 = pd.DataFrame(rows); T9.to_csv(os.path.join(OUT, 'c1_residents_near_capacity.csv'), index=False); print(T9.round(2).to_string())

# ---- 10. plants of 50 MW or more by main fuel ----
if run(10):
    rows = []
    for y in [1970, 2025]:
        st = operating(G, y); p = st.groupby('plant_id').agg(cap=('cap_mw', 'sum'))
        main = (st.groupby(['plant_id', 'fuel']).cap_mw.sum().reset_index()  # ties between fuels go to the first fuel in alphabetical order
                .sort_values(['cap_mw', 'fuel'], ascending=[False, True], kind='mergesort').drop_duplicates('plant_id').set_index('plant_id').fuel)
        p['fuel'] = main; p = p[p.cap >= 50]
        for f, n in p.fuel.value_counts().items(): rows.append(dict(year=y, main_fuel=f, plants=n, gw=p[p.fuel == f].cap.sum() / 1e3))
        rows.append(dict(year=y, main_fuel='all', plants=len(p), gw=p.cap.sum() / 1e3))
    T10 = pd.DataFrame(rows); T10.to_csv(os.path.join(OUT, 'c1_large_plants_by_fuel.csv'), index=False); print(T10.round(1).to_string())

# ---- 11. the queue against recent additions, both from county population centres ----
if run(11):
    cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg')).to_crs(4326)
    cx, cy = TO.transform(cen.LONGITUDE.values, cen.LATITUDE.values); cen['d_ua_c'] = d_ua_xy(np.asarray(cx), np.asarray(cy))
    u = G[G.status_class.isin(['operable', 'retired']) & G.open_year.notna()]
    pts = gpd.GeoDataFrame(u[['unit_id', 'plant_id', 'cap_mw', 'open_year', 'fuel', 'd_ua_km']], geometry=gpd.points_from_xy(u.lon, u.lat), crs=4326)
    j = gpd.sjoin(pts, cnt[['fips', 'geometry']], how='left', predicate='within').merge(cen[['fips', 'd_ua_c']], on='fips', how='inner')
    q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str}, low_memory=False)
    q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
    q['mw'] = q[['mw_1', 'mw_2', 'mw_3']].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)
    q = q.merge(cen[['fips', 'd_ua_c']], on='fips', how='inner')
    rows = []
    for lab, lo, hi in [('opened 2011-2020', 2011, 2020), ('opened 2021-2025', 2021, 2025), ('opened 2011-2025', 2011, 2025)]:
        s = j[j.open_year.between(lo, hi)]
        rows.append(dict(group=lab, gw=s.cap_mw.sum() / 1e3, d_ua_county_centre=wavg(s.d_ua_c, s.cap_mw), d_ua_plant=wavg(s.d_ua_km, s.cap_mw)))
    # completed requests came online over several decades -> those of the same years as the additions, with the rest listed apart
    on = pd.to_numeric(q.on_date, errors='coerce'); on = pd.to_datetime(on, unit='D', origin='1899-12-30', errors='coerce').dt.year if on.notna().any() else pd.to_datetime(q.on_date, errors='coerce').dt.year
    done = q.q_status == 'operational'
    for lab, s in [('queue, active', q[q.q_status == 'active']), ('queue, operational 2011-2025', q[done & on.between(2011, 2025)]), ('queue, operational before 2011', q[done & (on < 2011)]),
                   ('queue, operational, no online date', q[done & on.isna()]), ('queue, operational, all', q[done]),
                   ('queue, operational 2011-2025, proposed year where no online date', q[done & on.fillna(pd.to_numeric(q.prop_year, errors='coerce')).between(2011, 2025)])]:
        rows.append(dict(group=lab, gw=s.mw.sum() / 1e3, d_ua_county_centre=wavg(s.d_ua_c, s.mw),
                         hybrid_share_of_capacity=float(s.loc[s.type_clean.astype(str).str.contains(r'\+'), 'mw'].sum() / s.mw.sum())))
    T11 = pd.DataFrame(rows); T11.to_csv(os.path.join(OUT, 'c1_queue_vs_recent_additions.csv'), index=False); print(T11.round(2).to_string())
    # active queue minus additions of 2011-2025: split by resource, and range when whole states are resampled
    TM = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'wind', 'Battery': 'storage', 'Solar+Battery': 'solar', 'Gas': 'gas', 'Gas+Oil': 'gas',
          'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro', 'Wind+Battery': 'wind', 'Other Storage': 'storage'}
    a = q[(q.q_status == 'active') & (q.mw > 0)].copy(); a['res'] = queue_class(a.type_clean, TM); s = j[j.open_year.between(2011, 2025)].copy()
    s = s.merge(at_year(G[G.unit_id.isin(s.unit_id)], 2025)[['unit_id', 'fuel']].rename(columns={'fuel': 'f25'}), on='unit_id'); s['res'] = s.f25.replace({'gas_peaker': 'gas', 'oil': 'other'}); s['mw'] = s.cap_mw
    tb = lambda d: pd.DataFrame({'s': d.groupby('res').mw.sum() / d.mw.sum(), 'd': d.groupby('res').apply(lambda x: wavg(x.d_ua_c, x.mw), include_groups=False)})
    A0, B0 = tb(s), tb(a); r = sorted(set(A0.index) | set(B0.index)); s0, s1 = A0.s.reindex(r).fillna(0), B0.s.reindex(r).fillna(0)
    d0, d1 = A0.d.reindex(r), B0.d.reindex(r); d0, d1 = d0.fillna(d1), d1.fillna(d0)
    fst = lambda d: d.fips.str[:2]; st = sorted(set(fst(a)) | set(fst(s))); rng = np.random.default_rng(1)
    SA, SQ = [d.assign(st=fst(d), wd=d.mw * d.d_ua_c).groupby('st')[['wd', 'mw']].sum().reindex(st).fillna(0).values for d in (s, a)]
    dr = rng.integers(0, len(st), (2000, len(st))); gap = SQ[dr, 0].sum(1) / SQ[dr, 1].sum(1) - SA[dr, 0].sum(1) / SA[dr, 1].sum(1)
    T11b = pd.DataFrame([dict(additions_km=(s0 * d0).sum(), queue_km=(s1 * d1).sum(), gap_km=(s1 * d1).sum() - (s0 * d0).sum(), mix_km=((s1 - s0) * (d0 + d1) / 2).sum(),
                              within_resource_km=((d1 - d0) * (s0 + s1) / 2).sum(), gap_lo_km=np.percentile(gap, 2.5), gap_hi_km=np.percentile(gap, 97.5), states=len(st), draws=len(gap))])
    T11b.to_csv(os.path.join(OUT, 'c1_queue_gap_split.csv'), index=False); print(T11b.round(2).T.to_string())

# ---- 12. unit relabels the joining rules may have missed ----
# a unit that first appears after another unit of the same plant and fuel left the files, but reports an opening year
# before its first appearance (so it existed while the other unit was listed); both sit at the same coordinates
if run(12):
    u = g[g.status_class.isin(['operable', 'retired'])].copy()
    ret = u[u.retire_year.notna()][['plant_id', 'unit_id', 'fuel', 'cap_mw', 'open_year', 'last_obs']]
    new = u[['plant_id', 'unit_id', 'fuel', 'cap_mw', 'open_year', 'first_obs']]
    m = ret.merge(new, on=['plant_id', 'fuel'], suffixes=('_x', '_n'))
    m = m[(m.unit_id_x != m.unit_id_n) & (m.first_obs > m.last_obs) & (m.open_year_n < m.first_obs) & (m.open_year_n <= m.last_obs)]
    close = m[(m.cap_mw_n / m.cap_mw_x).between(0.8, 1.25) & (m.open_year_n - m.open_year_x).abs().le(2)]
    op70 = operating(g, 1970).cap_mw.sum(); op25 = operating(g, 2025).cap_mw.sum()
    T12 = pd.DataFrame([dict(candidate_pairs=len(close.drop_duplicates('unit_id_n')), retired_units=close.unit_id_x.nunique(), gw_new_side=close.drop_duplicates('unit_id_n').cap_mw_n.sum() / 1e3,
                             any_capacity_pairs=len(m.drop_duplicates('unit_id_n')), gw_any=m.drop_duplicates('unit_id_n').cap_mw_n.sum() / 1e3,
                             fleet_2025_gw=op25 / 1e3)])
    # the same at another plant code: other code in the state within 10 km, fuel, capacity within 20% and opening year within 1 alike
    n2 = u[['plant_id', 'unit_id', 'state', 'fuel', 'cap_mw', 'open_year', 'first_obs', 'lat', 'lon']]; o2 = u[u.retire_year.notna()][['plant_id', 'unit_id', 'state', 'fuel', 'cap_mw', 'open_year', 'last_obs', 'lat', 'lon']]
    n2 = n2[(n2.open_year < n2.first_obs) & (n2.cap_mw >= 1)]; m2 = o2.merge(n2, on=['state', 'fuel'], suffixes=('_x', '_n'))
    m2 = m2[(m2.plant_id_x != m2.plant_id_n) & (m2.first_obs > m2.last_obs) & (m2.open_year_n <= m2.last_obs) & (m2.cap_mw_n / m2.cap_mw_x).between(0.8, 1.25) & (m2.open_year_n - m2.open_year_x).abs().le(1)]
    p1, p2 = np.radians(m2[['lat_x', 'lon_x']].values), np.radians(m2[['lat_n', 'lon_n']].values)
    h = np.sin((p2[:, 0] - p1[:, 0]) / 2) ** 2 + np.cos(p1[:, 0]) * np.cos(p2[:, 0]) * np.sin((p2[:, 1] - p1[:, 1]) / 2) ** 2; m2['km'] = 2 * R_EARTH * np.arcsin(np.sqrt(h))
    m2 = m2[m2.km <= 10].sort_values(['km', 'unit_id_x', 'unit_id_n'], kind='stable').drop_duplicates('unit_id_n').drop_duplicates('unit_id_x')
    T12['other_plant_code_pairs'] = len(m2); T12['gw_other_plant_code'] = m2.cap_mw_n.sum() / 1e3
    f25 = operating(G, 2025); T12['km_2025_without_these_units'] = avg(f25[~f25.unit_id.isin(m2.unit_id_n)])
    T12.to_csv(os.path.join(OUT, 'c1_missed_relabels.csv'), index=False); print(T12.round(2).T.to_string())

# ---- 13. one range for the change in distance from five sources of uncertainty together ----
# each draw resamples whole states and takes one fixed urban reference, one set of plants, one coverage scenario for the early
# fleet and one draw of coordinate error; the last three enter as their effect on the change, added to the state draw
if run(13):
    REFS = {'edges of the 2020 urban areas (main)': 'd_ua_km', 'edges of the 2010 urbanized areas': 'd_census_2010',
            'edges of the 1990 urbanized areas': 'd_census_1990', 'built-up land of 2010, held fixed': 'd_built_2010'}
    SETS = {'all units (main)': lambda y: operating(GF, y), 'without plants placed at county centres': lambda y: (lambda s: s[~s.coord_source.str.startswith('county', na=False)])(operating(GF, y)),
            'fuel class and nameplate as last reported': lambda y: operating(GF, y, as_listed=False)}
    P14 = [(1970, 2025), (1980, 2025), (1970, 1990), (1990, 2010), (2010, 2025)]; YR = sorted({y for p in P14 for y in p})
    cov = pd.read_csv(os.path.join(OUT, 'validation_coverage_like_for_like.csv')).set_index('year')
    cap = pd.read_csv(os.path.join(OUT, 'validation_capacity_vs_eia.csv')); hyd = cap[cap.group == 'hydro'].set_index('year')
    def coverage_offsets(col, y):
        """Change in the mean of year y if the missing fossil capacity lay with the backfilled units, or the missing hydro with hydro."""
        s = operating(GF, y); W = s.cap_mw.sum(); d = np.average(s[col], weights=s.cap_mw); out = {'files as they are (main)': 0.0}
        bf = s[s.backfilled]; sf = float(cov.loc[y, 'shortfall']) if y in cov.index else 0.0
        sh = sf / (1 - sf) * s[s.fuel.isin(['coal', 'gas', 'gas_peaker', 'oil'])].cap_mw.sum() / W
        out['missing fossil units placed like the backfilled units'] = (d + sh * np.average(bf[col], weights=bf.cap_mw)) / (1 + sh) - d if len(bf) and sh > 0 else 0.0
        h = s[s.fuel == 'hydro']; gap = max(0.0, float(hyd.loc[y, 'eia_summer_mw'] - hyd.loc[y, 'recon_mw'])) if y in hyd.index else 0.0
        out['missing hydro placed at the mean of hydro'] = (d * W + gap * np.average(h[col], weights=h.cap_mw)) / (W + gap) - d
        return out
    states = np.array(sorted(GF.state.dropna().unique())); NB = int(os.environ.get('P5_BOOT', 2000)); rng = np.random.default_rng(14)
    DR = rng.integers(0, len(states), (NB, len(states)))
    SUMS = {}
    for rk, col in REFS.items():
        for sk, f in SETS.items():
            for y in YR:
                s = f(y); SUMS[rk, sk, y] = s.assign(wd=s.cap_mw * s[col]).groupby('state')[['wd', 'cap_mw']].sum().reindex(states).fillna(0).values
    def level(rk, sk, y, d=None):
        a = SUMS[rk, sk, y] if d is None else SUMS[rk, sk, y][d]; return a[:, 0].sum() / a[:, 1].sum()
    COV = {(rk, y): coverage_offsets(col, y) for rk, col in REFS.items() for y in YR}
    JD = pd.read_csv(os.path.join(PROC, 'coordinate_error_draws.csv'))
    ref0, set0 = list(REFS)[0], list(SETS)[0]; rows = []
    for y0, y1 in P14:
        est = level(ref0, set0, y1) - level(ref0, set0, y0)
        boot = np.array([level(ref0, set0, y1, d) - level(ref0, set0, y0, d) for d in DR])
        refc = {rk: level(rk, set0, y1) - level(rk, set0, y0) for rk in REFS}
        setc = {sk: level(ref0, sk, y1) - level(ref0, sk, y0) for sk in SETS}
        covc = {ck: COV[ref0, y0][ck] * -1 + COV[ref0, y1][ck] for ck in COV[ref0, y0]}
        jit = (JD[str(y1)] - JD[str(y0)]).values - est
        rk_ = rng.integers(0, len(REFS), NB); sk_ = rng.integers(0, len(SETS), NB); ck_ = rng.integers(0, 3, NB); jk_ = rng.integers(0, len(jit), NB)
        comb = np.empty(NB)
        for b in range(NB):
            rk, sk = list(REFS)[rk_[b]], list(SETS)[sk_[b]]; ck = list(COV[rk, y0])[ck_[b]]
            comb[b] = (level(rk, sk, y1, DR[b]) - level(rk, sk, y0, DR[b])) + (COV[rk, y1][ck] - COV[rk, y0][ck]) + jit[jk_[b]]
        def add(src, lo, hi, n): rows.append(dict(period=f'{y0}-{y1}', estimate_km=est, source=src, lo_km=lo, hi_km=hi, cases=n))
        add('whole states resampled (2.5th to 97.5th percentile)', np.percentile(boot, 2.5), np.percentile(boot, 97.5), NB)
        add('fixed urban reference (least and most of four)', min(refc.values()), max(refc.values()), len(refc))
        add('set of plants (least and most of three)', min(setc.values()), max(setc.values()), len(setc))
        add('coverage of the early files (least and most of three)', min(covc.values()), max(covc.values()), len(covc))
        add('coordinate error (2.5th to 97.5th percentile)', est + np.percentile(jit, 2.5), est + np.percentile(jit, 97.5), len(jit))
        add('all five together (2.5th to 97.5th percentile)', np.percentile(comb, 2.5), np.percentile(comb, 97.5), NB)
        add('all five together (least and most of the draws)', comb.min(), comb.max(), NB)
        rows[-1]['share_of_draws_with_sign_of_estimate'] = rows[-2]['share_of_draws_with_sign_of_estimate'] = float(np.mean(np.sign(comb) == np.sign(est)))
    CR = pd.DataFrame(rows); CR.to_csv(os.path.join(OUT, 'c1_change_combined_range.csv'), index=False); print(CR.round(2).to_string())


# ---- 14. capacity whose imputed retirement year could move if the files not read were added ----
# a unit missing from a later file is taken to retire the year after it was last listed. Utility units (Form EIA-860A) are
# read to 1997 and non-utility units (Form EIA-860B) in 1998, and both from the 2001 file on: a unit last listed in year L
# of its own series could have retired in any year up to the next file of that series, so its status is uncertain in the
# benchmark years from L + 1 to one year before that file
if run(14):
    gall = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); gall = gall[gall.cap_mw.gt(0)]
    ser = np.where(gall.last_obs >= 2001, 'combined (EIA-860 from 2001)', np.where(gall.source.str.startswith('EIA-860A'), 'utility (EIA-860A)',
                   np.where(gall.source.str.startswith('EIA-860B'), 'non-utility (EIA-860B)', 'combined (EIA-860 from 2001)')))
    gall = gall.assign(series=ser)
    later = sorted(y for y in set(gall.last_obs.dropna().astype(int)) | set(gall.first_obs.dropna().astype(int)) if y >= 2001)
    READ = {k: sorted(set(gall[gall.series == k].last_obs.dropna().astype(int)) | set(later)) for k in gall.series.unique()}
    imp = gall[gall.retire_year_imputed & gall.last_obs.notna()].copy(); imp['L'] = imp.last_obs.astype(int)
    imp['next_file'] = [next((f for f in READ[k] if f > L), np.nan) for k, L in zip(imp.series, imp.L)]
    rows = []
    for y in [y for y in YEARS + [2005, 2015] if y > min(min(v) for v in READ.values())]:
        u = imp[(imp.L + 1 <= y) & (imp.next_file > y)]
        r = dict(year=y, gw_imputed_in_gap=u.cap_mw.sum() / 1e3, share_of_operating_capacity_pct=100 * u.cap_mw.sum() / operating(gall, y).cap_mw.sum(),
                 last_files_listed=', '.join(f'{L} ({k})' for (k, L) in sorted(set(zip(u.series, u.L)), key=lambda t: t[1])) or '-')
        for k in sorted(gall.series.unique()): r['gw_' + k.split(' ')[0].replace('-', '_')] = u[u.series == k].cap_mw.sum() / 1e3
        rows.append(r)
    T14 = pd.DataFrame(rows).sort_values('year'); T14.to_csv(os.path.join(OUT, 'c1_imputed_retirement_gaps.csv'), index=False); print(T14.round(2).to_string())


# ---- 15. main result without the joined units and without the plants whose coordinates are flagged ----
# a wrong join or a wrong coordinate can move the result at most by what these units carry -> each set left out in turn
if run(15):
    Q = pd.read_csv(os.path.join(OUT, 'validation_link_review_queue.csv'), dtype={'gen_id_a': str, 'gen_id_b': str})
    A = pd.read_csv(os.path.join(OUT, 'validation_anomalies.csv'))
    joined = (G.n_ids > 1) | (G.n_plant_codes > 1)
    first = Q[Q.check_first]; keys = set(zip(first.plant_id_a, first.gen_id_a)) | set(zip(first.plant_id_b, first.gen_id_b))
    ids = lambda col: pd.Series(list(zip(G.plant_id, G[col].astype(str))), index=G.index).isin(keys)
    top = joined & (ids('gen_id') | ids('gen_id_raw'))
    flag = G.plant_id.isin(A[A.check.isin(['coordinate_drift', 'state_mismatch', 'outside_any_state'])].plant_id)
    rows = []
    for name, out in [('all units', joined & False), ('without joined units', joined), ('without the units of the joins to check first', top),
                      ('without plants with a flagged coordinate', flag), ('without units known only from a retirement record with opening year 1900', (G.open_year == 1900) & G.first_obs.isna())]:
        r = dict(fleet=name, units_left_out=int(out.sum()), plants_left_out=int(G[out].plant_id.nunique()), gw_left_out=G[out].cap_mw.sum() / 1e3)
        for y in (1970, 1990, 2010, 2025):
            st = operating(G, y); o = st.unit_id.isin(G[out].unit_id)
            r[f'km_{y}'] = avg(st[~o]); r[f'left_out_pct_of_capacity_{y}'] = 100 * st[o].cap_mw.sum() / st.cap_mw.sum(); r[f'left_out_km_{y}'] = avg(st[o])
        r['change_1970_2025_km'] = r['km_2025'] - r['km_1970']; rows.append(r)
    T15 = pd.DataFrame(rows); T15.to_csv(os.path.join(OUT, 'c1_change_without_joined_or_flagged.csv'), index=False); print(T15.round(2).T.to_string())

# ---- 16. the queue: active requests counted step by step, split by component, and the site-minus-centre difference ----
# 04b classes a hybrid request by its first resource and sums its components -> here each component keeps its own class
# (fleet as in 04b), and hybrid requests are also left out. Units opened in 2011-2025 give the difference between the
# distance at their site and at their county centre, by resource, side of 100 degrees W and county-size tercile;
# reweighted to the queue's capacity in the same cells it gives the queue's distance on a site basis.
if run(16):
    cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg')); cnt['area_km2'] = cnt.to_crs(5070).area / 1e6; cnt = cnt.to_crs(4326)
    c = cen.merge(cnt[['fips', 'area_km2']], on='fips', how='left')
    cx, cy = TO.transform(c.LONGITUDE.values, c.LATITUDE.values); c['d_ua_c'] = d_ua_xy(np.asarray(cx), np.asarray(cy))
    t1, t2 = c.area_km2.quantile([1 / 3, 2 / 3]).values
    c['size'] = np.select([c.area_km2 <= t1, c.area_km2 <= t2], ['small', 'middle'], 'large'); c['side'] = np.where(c.LONGITUDE < -100, 'west', 'east')
    q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str}, low_memory=False); q = q[q.q_status == 'active'].copy()
    for k in (1, 2, 3): q[f'mw_{k}'] = pd.to_numeric(q[f'mw_{k}'], errors='coerce').fillna(0)
    q['mw'] = q.mw_1 + q.mw_2 + q.mw_3
    q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
    steps = [('active requests in the file', q), ('with a county code', q[q.fips.notna()]), ('county in the contiguous states', q[q.fips.isin(set(c.fips))]),
             ('capacity above zero', q[q.fips.isin(set(c.fips)) & (q.mw > 0)])]
    hyb = q.type_clean.astype(str).str.contains(r'\+'); sto = q.type_clean.astype(str).str.contains('Battery|Storage')
    smw = sum(np.where(q[f'type_{k}'].astype('string').str.strip().isin(['Battery', 'Other Storage']).fillna(False), q[f'mw_{k}'], 0) for k in (1, 2, 3))
    T = pd.DataFrame([dict(step=n, requests=len(d), gw=d.mw.sum() / 1e3) for n, d in steps])
    T = pd.concat([T, pd.DataFrame([dict(step='hybrid requests with storage', requests=int((hyb & sto).sum()), gw=q.mw[hyb & sto].sum() / 1e3),
                                    dict(step='of which listing no storage capacity', requests=int((hyb & sto & (smw <= 0)).sum()), gw=q.mw[hyb & sto & (smw <= 0)].sum() / 1e3)])])
    T.to_csv(os.path.join(OUT, 'c1_queue_count_steps.csv'), index=False); print(T.round(2).to_string(index=False))
    q = steps[-1][1].merge(c[['fips', 'd_ua_c', 'size', 'side']], on='fips')
    CM = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'wind', 'Battery': 'storage', 'Other Storage': 'storage', 'Gas': 'gas', 'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro'}
    QC = pd.concat([q.assign(res=q[f'type_{k}'].astype('string').str.strip().map(CM).fillna('other').values, cmw=q[f'mw_{k}'].values) for k in (1, 2, 3)])
    QC = QC[QC.cmw > 0]; QC['hybrid'] = QC.type_clean.astype(str).str.contains(r'\+')
    TM = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'wind', 'Battery': 'storage', 'Solar+Battery': 'solar', 'Gas': 'gas', 'Gas+Oil': 'gas',
          'Nuclear': 'nuclear', 'Coal': 'coal', 'Hydro': 'hydro', 'Wind+Battery': 'wind', 'Other Storage': 'storage'}
    q['res'] = queue_class(q.type_clean, TM)
    f25 = operating(G, 2025); pts = gpd.GeoDataFrame(f25[['unit_id', 'cap_mw', 'fuel']], geometry=gpd.points_from_xy(f25.lon, f25.lat), crs=4326)
    fj = gpd.sjoin(pts, cnt[['fips', 'geometry']], how='left', predicate='within').drop_duplicates('unit_id').merge(c[['fips', 'd_ua_c']], on='fips')
    fj['res'] = fj.fuel.replace({'gas_peaker': 'gas', 'oil': 'other'})
    def table(d, w): return pd.DataFrame({'share': d.groupby('res')[w].sum() / d[w].sum(), 'd': d.groupby('res').apply(lambda s: wavg(s.d_ua_c, s[w]), include_groups=False)})
    def split(a, b):
        r = sorted(set(a.index) | set(b.index)); s0 = a.share.reindex(r).fillna(0); s1 = b.share.reindex(r).fillna(0)
        d0 = a.d.reindex(r); d1 = b.d.reindex(r); d0 = d0.fillna(d1); d1 = d1.fillna(d0)
        return dict(km_fleet=(s0 * d0).sum(), km_queue=(s1 * d1).sum(), mix_km=((s1 - s0) * (d0 + d1) / 2).sum(), within_km=((d1 - d0) * (s0 + s1) / 2).sum())
    F = table(fj, 'cap_mw')
    T16 = pd.DataFrame([dict(queue='requests classed by their first resource (04b)', gw=q.mw.sum() / 1e3, **split(F, table(q, 'mw'))),
                        dict(queue='components, each in its own class', gw=QC.cmw.sum() / 1e3, **split(F, table(QC, 'cmw'))),
                        dict(queue='components, hybrid requests left out', gw=QC.cmw[~QC.hybrid].sum() / 1e3, **split(F, table(QC[~QC.hybrid], 'cmw')))])
    T16.to_csv(os.path.join(OUT, 'c1_queue_components.csv'), index=False); print(T16.round(2).to_string(index=False))
    u = G[G.status_class.isin(['operable', 'retired']) & G.open_year.between(2011, 2025)]
    uj = gpd.sjoin(gpd.GeoDataFrame(u[['unit_id', 'cap_mw', 'fuel', 'd_ua_km']], geometry=gpd.points_from_xy(u.lon, u.lat), crs=4326), cnt[['fips', 'geometry']], how='left', predicate='within')
    uj = uj.drop_duplicates('unit_id').merge(c[['fips', 'd_ua_c', 'size', 'side']], on='fips'); uj['diff'] = uj.d_ua_km - uj.d_ua_c
    R5 = {'solar': 'solar', 'wind': 'wind', 'storage': 'storage', 'gas': 'gas', 'gas_peaker': 'gas'}
    uj['cell'] = uj.fuel.map(R5).fillna('other'); QC['cell'] = QC.res.map(R5).fillna('other')
    rows = []
    for keys in [['cell'], ['cell', 'side'], ['cell', 'side', 'size']]:
        a = uj.groupby(keys).agg(gw_additions=('cap_mw', lambda x: x.sum() / 1e3), units=('cap_mw', 'size'))
        a['diff_km'] = uj.groupby(keys).apply(lambda s: wavg(s['diff'], s.cap_mw), include_groups=False)
        k = a.join(QC.groupby(keys).cmw.sum().div(1e3).rename('gw_queue'), how='outer').fillna({'gw_queue': 0})
        sparse = k.diff_km.isna() | (k.gw_additions < 1) | (k.units < 10); ok = k.diff_km.notna()
        est = float((k.gw_queue[ok] * k.diff_km[ok]).sum() / k.gw_queue[ok].sum())
        rows.append(dict(cells=' x '.join(keys), n_cells=len(k), queue_share_in_sparse_cells=float(k.gw_queue[sparse].sum() / k.gw_queue.sum()),
                         additions_gw=uj.cap_mw.sum() / 1e3, additions_km_centre=wavg(uj.d_ua_c, uj.cap_mw), additions_km_site=wavg(uj.d_ua_km, uj.cap_mw),
                         additions_site_minus_centre=wavg(uj['diff'], uj.cap_mw), queue_km_centre=wavg(QC.d_ua_c, QC.cmw), queue_site_minus_centre=est,
                         queue_km_site_estimate=wavg(QC.d_ua_c, QC.cmw) + est))
    T16b = pd.DataFrame(rows); T16b['gap_site_basis'] = T16b.queue_km_site_estimate - T16b.additions_km_site
    T16b.to_csv(os.path.join(OUT, 'c1_queue_site_reweighted.csv'), index=False); print(T16b.round(2).T.to_string())

# ---- 17. counts behind the text ----
if run(17):
    # units of the contiguous states with neither coordinates nor a county: in no distance
    gall = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); gall = gall[(gall.unit_id >= 0) & gall.cap_mw.gt(0) & ~gall.state.isin(['AK', 'HI'])]
    N = gall[gall.lat.isna()]; rows = [dict(year='all', units=len(N), gw=N.cap_mw.sum() / 1e3)]
    for y in YEARS:
        s = operating(N, y); rows.append(dict(year=y, units=len(s), gw=s.cap_mw.sum() / 1e3, share_of_operating_capacity_pct=100 * s.cap_mw.sum() / operating(gall, y).cap_mw.sum()))
    T17 = pd.DataFrame(rows); T17.to_csv(os.path.join(OUT, 'c1_units_without_location.csv'), index=False); print(T17.round(2).to_string(index=False))
    # residents: distance to the nearest plant with as many plants in 2025 as in 1970, and with other minimum sizes
    cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str}).merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips')
    def plants(y, size): 
        s = operating(G, y).groupby('plant_id').agg(cap=('cap_mw', 'sum'), lat=('lat', 'first'), lon=('lon', 'first')); return s[s.cap >= size]
    def dres(p, y): return wavg(nearest_km(tree(p.lat.values, p.lon.values), cp.LATITUDE.values, cp.LONGITUDE.values)[0][:, 0], cp[f'pop{min(y, 2020)}'].fillna(0).values)
    rows = [dict(size_mw=m, plants_1970=len(plants(1970, m)), plants_2025=len(plants(2025, m)), km_1970=dres(plants(1970, m), 1970), km_2025=dres(plants(2025, m), 2025)) for m in (20, 50, 100, 200)]
    p70, p25 = plants(1970, 50), plants(2025, 50); rng = np.random.default_rng(1)
    d = np.array([dres(p25.iloc[rng.choice(len(p25), len(p70), replace=False)], 2025) for _ in range(200)])
    R17 = pd.DataFrame(rows); R17['change_km'] = R17.km_2025 - R17.km_1970
    k = R17.size_mw == 50; R17.loc[k, 'km_2025_with_1970_count'] = d.mean(); R17.loc[k, 'lo_km'] = np.percentile(d, 2.5); R17.loc[k, 'hi_km'] = np.percentile(d, 97.5)
    R17.to_csv(os.path.join(OUT, 'c1_resident_distance_checks.csv'), index=False); print(R17.round(2).to_string(index=False))
    # terms of the fuel mix measured from the mean of the fleet (average of the two years), by capacity and by output
    O_ = pd.read_parquet(os.path.join(PROC, 'unit_output_estimates.parquet')).merge(pl, on='plant_id'); O_ = O_[O_.unit_id.isin(G.unit_id)]
    rows = []
    for y0, y1 in PERIODS:
        for lab, col in [('capacity', 'cap_mw'), ('output', 'gen_state')]:
            t = {}
            for y in (y0, y1):
                s = O_[(O_.year == y) & (O_[col] > 0)]; t[y] = (s.groupby('fuel')[col].sum() / s[col].sum(), s.groupby('fuel').apply(lambda x: wavg(x.d_ua_km, x[col]), include_groups=False), wavg(s.d_ua_km, s[col]))
            mb = (t[y0][2] + t[y1][2]) / 2
            for f in FU:
                s0, s1 = t[y0][0].get(f, 0.0), t[y1][0].get(f, 0.0); d0, d1 = t[y0][1].get(f, np.nan), t[y1][1].get(f, np.nan)
                if s0 < 0.001 or s1 < 0.001: mix = (s1 * (d1 if s1 else 0) - s0 * (d0 if s0 else 0)) - (s1 - s0) * mb; wi = 0.0
                else: mix = (s1 - s0) * ((d0 + d1) / 2 - mb); wi = (d1 - d0) * (s0 + s1) / 2
                rows.append(dict(y0=y0, y1=y1, weight=lab, fuel=f, share0=s0, share1=s1, km0=d0, km1=d1, fuel_mix_km=mix, within_km=wi))
    M17 = pd.DataFrame(rows); M17.to_csv(os.path.join(OUT, 'c1_mix_terms_from_mean.csv'), index=False)
    print(M17.pivot_table(index=['weight', 'y0', 'y1'], columns='fuel', values='fuel_mix_km').round(2).to_string()); print(M17.groupby(['weight', 'y0', 'y1'])[['fuel_mix_km', 'within_km']].sum().round(2).to_string())

if run(18):
    # fleet of 2000 taken directly from the two generator files of that year that the build does not read
    A = pd.read_excel(os.path.join(RAW, 'eia860a', 'a2000', 'ExistingGenerators2000.xls'), sheet_name='Existing Generators')
    A = A[~A.EXISTING_STATUS.isin(['RE', 'SD'])]     # retired, or sold to a non-utility (then listed in the other file)
    A = pd.DataFrame({'plant_id': A.PLANT_CODE, 'gen_id': A.GENERATOR_ID, 'mw': pd.to_numeric(A.EXISTING_NAMEPLATE, errors='coerce') / 1e3, 'file': 'EIA-860A 2000'})
    B = pd.read_excel(os.path.join(RAW, 'eia860b', 'b2000', 'generator.xls'), sheet_name='Existing Generators')
    B = B[~B.GENSTATUS.isin(['RE', 'CN'])]
    B = pd.DataFrame({'plant_id': B.FACLCD, 'gen_id': B.GENCD, 'mw': pd.to_numeric(B.NMPLATERTG, errors='coerce') / 1e3, 'file': 'EIA-860B 2000'})
    D = pd.concat([A, B]).dropna(subset=['plant_id', 'mw']); D['plant_id'] = D.plant_id.astype(int); D['gen_id'] = D.gen_id.astype(str).str.strip().str.upper()
    D = D[D.mw > 0].drop_duplicates(['plant_id', 'gen_id'], keep='last')
    st = pd.read_parquet(os.path.join(PROC, 'generators.parquet')).drop_duplicates('plant_id').set_index('plant_id').state
    D = D[~D.plant_id.map(st).isin(['AK', 'HI'])].merge(pl, on='plant_id', how='left')
    fl = operating(G, 2000); L = D[D.d_ua_km.notna()]
    T18 = pd.DataFrame([dict(fleet=k, units=len(s), gw=s.mw.sum() / 1e3, gw_with_distance=s.mw[s.d_ua_km.notna()].sum() / 1e3, km=wavg(s.d_ua_km[s.d_ua_km.notna()], s.mw[s.d_ua_km.notna()]))
                        for k, s in [('EIA-860A 2000', D[D.file == 'EIA-860A 2000']), ('EIA-860B 2000', D[D.file == 'EIA-860B 2000']), ('both files of 2000', D), ('fleet of this study in 2000', fl.assign(mw=fl.cap_mw))]])
    T18.to_csv(os.path.join(OUT, 'c1_fleet_2000_direct_check.csv'), index=False); print(T18.round(2).to_string(index=False))

# ---- 19. plants under 1 MW, the entry limit of the fixed-distance series, and coal units at new plant codes ----
if run(19):
    # the source files cover plants of 1 MW or more, and nothing in the build removes the few smaller ones
    rows = []
    for y in YEARS:
        s = operating(G, y); p = s.groupby('plant_id').agg(cap=('cap_mw', 'sum'), d=('d_ua_km', 'first')); k = p.cap >= 1; t = s[s.plant_id.map(k)]
        rows.append(dict(year=y, plants=len(p), plants_under_1mw=int((~k).sum()), gw_under_1mw=p.cap[~k].sum() / 1e3, d_ua_km=avg(s), d_ua_km_from_1mw=avg(t),
                         plant_mean_km=p.d.mean(), plant_mean_km_from_1mw=p.d[k].mean()))
    T19 = pd.DataFrame(rows); T19.to_csv(os.path.join(OUT, 'c1_plants_under_1mw.csv'), index=False); print(T19.round(3).to_string(index=False))
    # distances fixed at 1970 (Figure 4a): a fuel absent in 1970 takes the distance of the first year in which it reaches the limit
    F19 = pd.read_csv(os.path.join(OUT, 'c1_fuel_shares_and_means.csv')); b70 = F19[F19.year == 1970].set_index('fuel'); rows = []
    for lim in (0.005, 0.001, 0.01):
        fi = F19[F19.share >= lim].sort_values('year').groupby('fuel')[['year', 'd_ua']].first()
        for y in YEARS:
            a = F19[F19.year == y].set_index('fuel'); d = b70.d_ua.where(b70.share >= 0.001).reindex(a.index).fillna(fi.d_ua.reindex(a.index))
            rows.append(dict(entry_limit_pct=100 * lim, year=y, distances_fixed_1970=(a.share * d).sum(), **{f'{f}_{k}': fi[c].get(f, np.nan) for f in ('wind', 'solar') for k, c in (('from_year', 'year'), ('km', 'd_ua'))}))
    L19 = pd.DataFrame(rows); L19.to_csv(os.path.join(OUT, 'c1_fixed_distance_entry_limit.csv'), index=False); print(L19[L19.year == 2025].round(2).to_string(index=False))
    # coal units of 1990 that opened after 1970, by whether their plant code operated in 1970 (contributions as in part 1)
    a, b = operating(G, 1970), operating(G, 1990); A, B = a[a.fuel == 'coal'].set_index('unit_id'), b[b.fuel == 'coal'].set_index('unit_id')
    wbar = (A.cap_mw.sum() / a.cap_mw.sum() + B.cap_mw.sum() / b.cap_mw.sum()) / 2; dC1 = avg(B.loc[A.index.intersection(B.index)])
    E = B[~B.index.isin(a.unit_id)]; old = E.plant_id.isin(a.plant_id); pa = a.drop_duplicates('plant_id')
    near = nearest_km(tree(pa.lat.values, pa.lon.values), E.lat.values, E.lon.values)[0][:, 0] <= 5
    T19c = pd.DataFrame([dict(units_at=k, units=len(s), plants=s.plant_id.nunique(), gw=s.cap_mw.sum() / 1e3, d_ua_km=avg(s), contribution_km=wbar * s.cap_mw.sum() / B.cap_mw.sum() * (avg(s) - dC1))
                         for k, s in [('all coal units opened in 1970-1990', E), ('plant codes that did not operate in 1970', E[~old]), ('plant codes that operated in 1970', E[old]),
                                      ('plant codes that did not operate in 1970, within 5 km of a plant of 1970', E[~old & near])]])
    T19c.to_csv(os.path.join(OUT, 'c1_coal_new_plant_codes.csv'), index=False); print(T19c.round(2).to_string(index=False))
