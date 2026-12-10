"""
Least distance from where electricity is generated to where it is used (MWh-km per MWh)

Exact optimal transport between plant output and county demand (05a). A lower bound on the haul, not actual flows.
Solved inside each interconnection with supply scaled to demand. Plants without a NERC region, and counties, take
the majority of their five nearest plants. Checks: one national market, NERC regions, balancing authorities.
Supply: estimated output (03e), nameplate, and published output for 2005-2025. The 2025 fleet is set against 2024 demand.
"""
import os, sys, glob
import numpy as np, pandas as pd, ot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
U = pd.read_parquet(os.path.join(PROC, 'unit_output_estimates.parquet')); U = U[U.plant_id.isin(set(g.plant_id))]
gen = pd.read_csv(os.path.join(PROC, 'plant_generation.csv'))
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
D = pd.read_parquet(os.path.join(PROC, 'county_demand_1960_2024.parquet')).merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips')
C = D[['fips', 'LATITUDE', 'LONGITUDE']].drop_duplicates('fips').sort_values('fips').reset_index(drop=True)

# ---- regions: plants from the latest EIA-860 plant file that lists them, counties from their nearest plants ----
fs = [(2025, os.path.join(RAW, 'eia860_2025', '2___Plant_Y2025.xlsx'))]
fs += [(y, f) for y in (2024, 2022, 2019, 2016, 2013) for f in glob.glob(os.path.join(RAW, 'eia860_hist', f'e{y}', '2___Plant*'))[:1]]
R = []
for y, f in fs:
    d = pd.read_excel(f, skiprows=1); d = d[pd.to_numeric(d['Plant Code'], errors='coerce').notna()]
    R.append(pd.DataFrame({'plant_id': d['Plant Code'].astype(int), 'nerc': d['NERC Region'].astype('string').str.strip(),
                           'ba': d['Balancing Authority Code'].astype('string').str.strip()}))
R = pd.concat(R); R = R[R.nerc.notna() & R.nerc.isin(['WECC', 'TRE', 'SERC', 'NPCC', 'RFC', 'MRO', 'SPP', 'FRCC'])].drop_duplicates('plant_id')
R['nerc'] = R.nerc.replace({'FRCC': 'SERC', 'SPP': 'MRO'})  # regions merged since 2018-2019 -> the six of today are used throughout
R['ic'] = R.nerc.map({'WECC': 'Western', 'TRE': 'ERCOT'}).fillna('Eastern')
P = g.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first')).reset_index().merge(R, on='plant_id', how='left')
known = P[P.nerc.notna()].reset_index(drop=True); kt = tree(known.lat.values, known.lon.values)

def vote(lat, lon, col, k=5):
    """Most frequent value of `col` among the k nearest plants that report one. Ties go to the nearer plants, then by plant code."""
    src = known[known[col].notna()].reset_index(drop=True); t = kt if len(src) == len(known) else tree(src.lat.values, src.lon.values)
    d, i = nearest_km(t, lat, lon, k=k + 5); pid = src.plant_id.to_numpy()[i]
    o = np.lexsort((pid, np.round(d, 3)), axis=1)[:, :k]; i = np.take_along_axis(i, o, axis=1)
    v = src[col].to_numpy(dtype=object)[i]; out = []
    for r in v:
        _, first, n = np.unique(r, return_index=True, return_counts=True); out.append(r[first[n == n.max()].min()])
    return np.array(out, dtype=object)

for col in ['ic', 'nerc', 'ba']:
    m = P[col].isna()
    if m.any(): P.loc[m, col] = vote(P.lat[m].values, P.lon[m].values, col)
    C[col] = vote(C.LATITUDE.values, C.LONGITUDE.values, col)
P['national'] = 'United States'; C['national'] = 'United States'
print('plants by interconnection:', P.ic.value_counts().to_dict(), '| counties:', C.ic.value_counts().to_dict())
print(f'plants given a region from their neighbours: {int(P.plant_id.isin(R.plant_id).eq(False).sum()):,} of {len(P):,}')

def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1[:, None], lo1[:, None], la2[None, :], lo2[None, :]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))

def supply(y, weight):
    """Plant-level supply in year y: columns plant_id, lat, lon, w and the region codes."""
    if weight == 'generation (EIA-923 plant output)':
        s = gen[(gen.year == y) & (gen.net_gen_mwh > 0)].groupby('plant_id').net_gen_mwh.sum().rename('w').reset_index()
    else:
        s = U[U.year == y].groupby('plant_id')[WCOL[weight]].sum().rename('w').reset_index()
    return s[s.w > 0].merge(P, on='plant_id')

def demand(y, col='total_jobs'):
    d = D[D.year == min(y, 2024)].set_index('fips')[col].reindex(C.fips).fillna(0).values
    return C.assign(w=d)

def transport(s, d, part):
    """Exact optimal transport inside each region of `part`. Returns one row per region and the per-plant mean haul."""
    out, haul = [], []
    for r in sorted(set(d[part])):
        ss = s[s[part] == r]; dd = d[(d[part] == r) & (d.w > 0)]
        if len(ss) == 0 or len(dd) == 0: continue
        M = hav(ss.lat.values, ss.lon.values, dd.LATITUDE.values, dd.LONGITUDE.values)
        a = ss.w.values / ss.w.sum(); b = dd.w.values / dd.w.sum()
        T, log = ot.emd(a, b, M, numItermax=50_000_000, log=True)
        if log.get('warning'): print('  warning', part, r, log['warning'])
        nz = T > 0; dist = M[nz]; fl = T[nz]; o = np.argsort(dist); cum = np.cumsum(fl[o])
        out.append(dict(region=r, plants=len(ss), counties=len(dd), supply=ss.w.sum(), demand_gwh=dd.w.sum(), mean_km=float((fl * dist).sum()),
                        median_km=float(dist[o][np.searchsorted(cum, 0.5 * cum[-1])]), p90_km=float(dist[o][np.searchsorted(cum, 0.9 * cum[-1])]),
                        share_within_50km=float(fl[dist <= 50].sum()), share_within_100km=float(fl[dist <= 100].sum()),
                        share_within_200km=float(fl[dist <= 200].sum()), share_beyond_500km=float(fl[dist > 500].sum())))
        haul.append(pd.DataFrame({'plant_id': ss.plant_id.values, 'w': ss.w.values, 'haul_km': (T * M).sum(1) / a}))
    return pd.DataFrame(out), pd.concat(haul)

def summarise(o):
    w = o.demand_gwh / o.demand_gwh.sum()
    return {k: float((o[k] * w).sum()) for k in ['mean_km', 'share_within_50km', 'share_within_100km', 'share_within_200km', 'share_beyond_500km']}

YRS = [1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]
GEN = 'generation (state-fuel-year capacity factor)'
WCOL = {GEN: 'gen_state', 'generation (fuel-year capacity factor)': 'gen', 'capacity': 'cap_mw'}
rows, reg, fuel = [], [], []
for y in YRS:
    d = demand(y)
    for weight in [GEN, 'generation (fuel-year capacity factor)', 'capacity'] + (['generation (EIA-923 plant output)'] if y in set(gen.year) else []):
        s = supply(y, weight)
        for part in ['ic', 'national', 'nerc', 'ba']:
            if part in ('nerc', 'ba') and weight != GEN: continue
            o, h = transport(s, d, part)
            name = {'ic': 'interconnection', 'national': 'national', 'nerc': 'NERC region', 'ba': 'balancing authority'}[part]
            rows.append(dict(year=y, demand_year=min(y, 2024), weight=weight, partition=name, regions=len(o), **summarise(o)))
            if part in ('ic', 'nerc'): reg.append(o.assign(year=y, weight=weight, partition=name))
            if part == 'ic' and weight == GEN:      # mean haul of each fuel's output under the least-distance assignment
                st = U[U.year == y].merge(h[['plant_id', 'haul_km']], on='plant_id')
                for f, q in st[st.gen_state > 0].groupby('fuel'):
                    fuel.append(dict(year=y, fuel=f, generation_share=q.gen_state.sum() / st.gen_state.sum(), haul_km=np.average(q.haul_km, weights=q.gen_state)))
    print(y, 'done', flush=True)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'c1_supply_demand_distance.csv'), index=False)
pd.concat(reg).to_csv(os.path.join(OUT, 'c1_supply_demand_by_region.csv'), index=False)
Fh = pd.DataFrame(fuel); Fh.to_csv(os.path.join(OUT, 'c1_supply_demand_by_fuel.csv'), index=False)

# ---- did the plants move or did the demand? (Shapley split, same as for the proximity share) ----
sp = []
for y0, y1 in [(1960, 2025), (1970, 2025), (1970, 1990), (1990, 2010), (2010, 2025)]:
    W = {(a, b): summarise(transport(supply(a, GEN), demand(b), 'ic')[0])['mean_km'] for a in (y0, y1) for b in (y0, y1)}
    plants = 0.5 * ((W[y1, y0] - W[y0, y0]) + (W[y1, y1] - W[y0, y1])); dem = 0.5 * ((W[y0, y1] - W[y0, y0]) + (W[y1, y1] - W[y1, y0]))
    sp.append(dict(y0=y0, y1=y1, km0=W[y0, y0], km1=W[y1, y1], change=W[y1, y1] - W[y0, y0], plants=plants, demand=dem,
                   fleet_of_y1_demand_of_y0=W[y1, y0], fleet_of_y0_demand_of_y1=W[y0, y1]))
SP = pd.DataFrame(sp); SP.to_csv(os.path.join(OUT, 'c1_supply_demand_plants_vs_demand.csv'), index=False)

pd.set_option('display.width', 250)
for k in ['mean_km', 'share_within_50km', 'share_within_100km']:
    print(k); print(S.assign(c=S.partition.str[:8] + '|' + S.weight.str.replace('generation ', 'gen ').str.replace(' capacity factor', '')).pivot(index='year', columns='c', values=k).round(1 if k == 'mean_km' else 3).to_string())
q = pd.concat(reg); q = q[(q.partition == 'interconnection') & (q.weight == GEN)]
print(q.pivot(index='year', columns='region', values='mean_km').round(1).to_string())
print(Fh.pivot(index='year', columns='fuel', values='haul_km').round(0).to_string())
print(SP.round(1).to_string(index=False))
print(S[S.partition == 'interconnection'].pivot(index='year', columns='weight', values='share_beyond_500km').round(3).to_string())
