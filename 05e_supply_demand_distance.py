"""
Least distance from where electricity is generated to where it is used (MWh-km per MWh)

Exact optimal transport between plant output and county demand (05a): the least possible straight-line haul for the estimated
output and demand, matched on annual energy. It is not a bound on actual flows, which follow the network and the hour.
Solved inside each interconnection with supply scaled to demand. Plants without a NERC region, and counties, take
the majority of their five nearest plants. Checks: one national market, NERC regions, balancing authorities.
Supply: estimated output (03e), nameplate, and published output for 2005-2025. The 2025 fleet is set against 2024 demand.
Check: fossil output shared among states by reported generation in place of fuel burned (03e), with both orderings of the split.
Last part: output reported by utility plants on Form EIA-759 for 1970, 1980 and 1990 set against the estimated output,
the fuels they reported set against the fuel classes of the fleet, and the capacity the form lists set against the fleet.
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
for y0, y1 in [(1960, 2025), (1970, 2025), (1970, 1990), (1990, 2025), (1990, 2010), (2010, 2025)]:
    W = {(a, b): summarise(transport(supply(a, GEN), demand(b), 'ic')[0])['mean_km'] for a in (y0, y1) for b in (y0, y1)}
    plants = 0.5 * ((W[y1, y0] - W[y0, y0]) + (W[y1, y1] - W[y0, y1])); dem = 0.5 * ((W[y0, y1] - W[y0, y0]) + (W[y1, y1] - W[y1, y0]))
    sp.append(dict(y0=y0, y1=y1, km0=W[y0, y0], km1=W[y1, y1], change=W[y1, y1] - W[y0, y0], plants=plants, demand=dem,
                   fleet_of_y1_demand_of_y0=W[y1, y0], fleet_of_y0_demand_of_y1=W[y0, y1]))
SP = pd.DataFrame(sp); SP.to_csv(os.path.join(OUT, 'c1_supply_demand_plants_vs_demand.csv'), index=False)

# ---- fossil output shared among states by reported generation (03e) in place of fuel burned ----
# least distance by year, and the split of each change with both orderings, nationally and by interconnection
GENR = 'generation (state factors, fossil shared by reported generation)'; WCOL[GENR] = 'gen_state_reported'
_T = {}
def least(a, b, w):
    if (a, b, w) not in _T:
        o = transport(supply(a, w), demand(b), 'ic')[0]; _T[a, b, w] = dict(national=summarise(o)['mean_km'], **{r.region: r.mean_km for r in o.itertuples()})
    return _T[a, b, w]
rfy = [dict(year=y, weight=w, **least(y, y, w)) for y in YRS for w in [GEN, GENR]]
RF = pd.DataFrame(rfy); RF.to_csv(os.path.join(OUT, 'c1_supply_demand_reported_fossil.csv'), index=False)
sr = []
for y0, y1 in [(1960, 2025), (1970, 2025), (1970, 1990), (1990, 2025), (1990, 2010), (2010, 2025)]:
    for w in [GEN, GENR]:
        for ic in ['national', 'Eastern', 'Western', 'ERCOT']:
            k = {(a, b): least(a, b, w)[ic] for a in (y0, y1) for b in (y0, y1)}
            sr.append(dict(y0=y0, y1=y1, weight=w, region=ic, km0=k[y0, y0], km1=k[y1, y1], change=k[y1, y1] - k[y0, y0],
                           demand_with_fleet_of_y0=k[y0, y1] - k[y0, y0], demand_with_fleet_of_y1=k[y1, y1] - k[y1, y0],
                           demand=0.5 * ((k[y0, y1] - k[y0, y0]) + (k[y1, y1] - k[y1, y0])), plants=0.5 * ((k[y1, y0] - k[y0, y0]) + (k[y1, y1] - k[y0, y1]))))
SR = pd.DataFrame(sr); SR.to_csv(os.path.join(OUT, 'c1_supply_demand_reported_fossil_split.csv'), index=False)

# ============ reported plant output, 1970, 1980 and 1990 (Form EIA-759, utilities) ============
# which reporting plants the fleet holds, and the same measures with reported output in place of the estimate
dua = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet')).set_index('plant_id').d_ua_km
REP_FUEL = {'BIT': 'coal', 'LIG': 'coal', 'ANT': 'coal', 'SUB': 'coal', 'NG': 'gas', 'SNG': 'gas', 'OIL': 'oil', 'FO2': 'oil', 'FO4': 'oil', 'FO5': 'oil', 'FO6': 'oil',
            'PC': 'oil', 'CRU': 'oil', 'KER': 'oil', 'JF': 'oil', 'UR': 'nuclear', 'WAT': 'hydro'}   # fuel codes of the form -> fuel family
chk, miss, fu, cp = [], [], [], []
for y in (1970, 1980, 1990):
    f = os.path.join(RAW, 'eia759', f'f759{y}u.xls')
    if not os.path.exists(f): print(f'{f} not found -> no check against reported output for {y}'); continue
    e = pd.read_excel(f); e['mwh'] = e[[f'GEN{m:02d}' for m in range(1, 13)]].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1)
    if e.mwh.sum() > 1e10: e['mwh'] /= 1000.0                                 # the 1970 and 1980 files are in kWh, 1990 in MWh
    e['mw'] = pd.to_numeric(e.CAPACITY, errors='coerce').fillna(0) / 1000.0     # listed once per prime mover; empty in the 1990 file
    e = e[~e.MULTIST.astype(str).str.strip().eq('I') & ~pd.to_numeric(e.FIPST, errors='coerce').isin([2, 15])].copy()   # I = industrial plant; contiguous states
    e['plant_id'] = e.PCODE.where(e.PCODE.between(1, 9998), -1).astype(int)     # 0 and 9999 = no plant code
    u = U[U.year == y].groupby('plant_id').agg(cap_mw=('cap_mw', 'sum'), est=('gen', 'sum'), est_state=('gen_state', 'sum'))
    e['held'] = np.where(e.plant_id.isin(u.index), 'operating in the fleet that year', np.where(e.plant_id.isin(set(g.plant_id)), 'in the fleet in other years', 'not in the fleet'))
    q = e[e.held != 'operating in the fleet that year'].groupby(['plant_id', 'PLTNAME', 'UTILNAME', 'FIPST', 'held'], dropna=False)[['mwh', 'mw']].sum().reset_index()
    miss.append(q[(q.mwh > 0) | (q.mw > 0)].assign(year=y))
    twh = e.groupby('held').mwh.sum() / 1e6; k = e[e.held == 'operating in the fleet that year'].groupby('plant_id')[['mwh', 'mw']].sum().join(u)
    k = k[k.mwh > 0].reset_index(); k['d'] = k.plant_id.map(dua)
    row = dict(year=y, utility_twh=e.mwh.sum() / 1e6, **{'twh_' + h.replace(' ', '_'): twh.get(h, 0.0) for h in ['operating in the fleet that year', 'in the fleet in other years', 'not in the fleet']},
               plants_with_output_operating_in_the_fleet=len(k), other_plants_with_output=int((miss[-1].mwh > 0).sum()),
               file_capacity_gw=e.mw.sum() / 1e3, file_capacity_gw_at_plants_operating_in_the_fleet=e[e.held == 'operating in the fleet that year'].mw.sum() / 1e3,
               fleet_capacity_gw_at_those_plants=u.cap_mw.reindex(e.plant_id.unique()).sum() / 1e3, fleet_capacity_gw=u.cap_mw.sum() / 1e3,
               r_state_factors=np.corrcoef(k.mwh, k.est_state)[0, 1], r_national_factors=np.corrcoef(k.mwh, k.est)[0, 1],
               share_of_output_within_factor_two=k.mwh[(k.est_state / k.mwh).between(0.5, 2)].sum() / k.mwh.sum(),
               **{'d_ua_' + n: np.average(k.d, weights=k[c]) for n, c in [('reported', 'mwh'), ('estimated_state_factors', 'est_state'), ('estimated_national_factors', 'est')]})
    for n, c in [('reported', 'mwh'), ('estimated_state_factors', 'est_state'), ('estimated_national_factors', 'est')]:
        o = transport(k[['plant_id', c]].rename(columns={c: 'w'}).merge(P, on='plant_id'), demand(y), 'ic')[0]
        row.update({f'least_km_{n}': summarise(o)['mean_km'], **{f'least_km_{n}_{r.region}': r.mean_km for r in o.itertuples()}})
    row['least_km_all_plants_estimated'] = float(S[(S.year == y) & (S.weight == GEN) & (S.partition == 'interconnection')].mean_km.iloc[0])
    chk.append(row)
    # capacity as the form lists it, plant by plant, at the same coordinates -> distance without any unit matching (the 1990 file lists none)
    c = e[e.plant_id > 0].groupby('plant_id').mw.sum(); c = c[(c > 0) & c.index.isin(dua.index)]
    if len(c):
        fl = operating(g, y).groupby('plant_id').cap_mw.sum(); fs = fl.reindex(c.index).fillna(0); d = dua.reindex(c.index); df = dua.reindex(fl.index)
        more = (c - fs).clip(lower=0); less = (fs - c).clip(lower=0)
        cp.append(dict(year=y, listed_gw=e.mw.sum() / 1e3, listed_gw_at_fleet_coordinates=c.sum() / 1e3, plants=len(c),
                       km_listed_capacity=np.average(d, weights=c), pct_inside_listed_capacity=100 * c[d == 0].sum() / c.sum(),
                       fleet_gw=fl.sum() / 1e3, km_fleet=np.average(df, weights=fl), pct_inside_fleet=100 * fl[df == 0].sum() / fl.sum(),
                       fleet_gw_at_those_plants=fs.sum() / 1e3, km_fleet_at_those_plants=np.average(d, weights=fs),
                       listed_above_fleet_gw=more.sum() / 1e3, km_listed_above_fleet=np.average(d, weights=more),
                       fleet_above_listed_gw=less.sum() / 1e3, km_fleet_above_listed=np.average(d, weights=less)))
    # fuel classes of the fleet at these plants against the fuels the plants reported (gas = steam, combined cycle and peakers; hydro with pumped storage)
    r = e[e.held == 'operating in the fleet that year'].assign(fam=lambda d: d.FUELDESC.astype(str).str.strip().map(REP_FUEL).fillna('other'))
    r = r.groupby(['plant_id', 'fam']).mwh.sum().clip(lower=0).unstack(fill_value=0); r = r[r.sum(axis=1) > 0]
    uu = U[(U.year == y) & U.plant_id.isin(r.index)].assign(fam=lambda d: d.fuel.replace({'gas_peaker': 'gas', 'storage': 'hydro'}), d=lambda d: d.plant_id.map(dua))
    uu['largest'] = uu.plant_id.map(r.idxmax(axis=1)); uu['reported'] = [f in r.columns and r.at[p, f] > 0 for p, f in zip(uu.plant_id, uu.fam)]
    rf = r.reindex(columns=['coal', 'gas', 'oil'], fill_value=0); top = rf.idxmax(axis=1).where(rf.sum(axis=1) > 0)
    uu['alt'] = np.where(uu.fam.isin(['coal', 'gas', 'oil']), uu.plant_id.map(top).fillna(uu.fam), uu.fam)   # fossil capacity classed by the plant's largest reported fossil fuel
    for f in ['coal', 'gas', 'oil', 'nuclear', 'hydro']:
        a = uu[uu.fam == f]; b = uu[uu.alt == f]; n = a[a.largest != f]
        fu.append(dict(year=y, fuel=f, fleet_gw_at_reporting_plants=a.cap_mw.sum() / 1e3,
                       pct_at_plants_where_fuel_is_largest_reported=100 * a.cap_mw[a.largest == f].sum() / a.cap_mw.sum(),
                       pct_at_plants_that_reported_the_fuel=100 * a.cap_mw[a.reported].sum() / a.cap_mw.sum(),
                       km_fleet_class=np.average(a.d, weights=a.cap_mw), km_where_fuel_is_largest_reported=np.average(a.d[a.largest == f], weights=a.cap_mw[a.largest == f]),
                       gw_elsewhere=n.cap_mw.sum() / 1e3, km_elsewhere=np.average(n.d, weights=n.cap_mw) if len(n) else np.nan,
                       gw_by_largest_reported_fossil_fuel=b.cap_mw.sum() / 1e3, km_by_largest_reported_fossil_fuel=np.average(b.d, weights=b.cap_mw)))
if chk:
    CK = pd.DataFrame(chk); CK.to_csv(os.path.join(OUT, 'c1_reported_output_1970_1990.csv'), index=False)
    pd.concat(miss)[['year', 'plant_id', 'PLTNAME', 'UTILNAME', 'FIPST', 'held', 'mwh', 'mw']].sort_values(['year', 'mwh'], ascending=[True, False]).to_csv(os.path.join(OUT, 'c1_reported_output_plants_not_matched.csv'), index=False)
    FU = pd.DataFrame(fu); FU.to_csv(os.path.join(OUT, 'c1_reported_fuels_1970_1990.csv'), index=False)
    CP = pd.DataFrame(cp); CP.to_csv(os.path.join(OUT, 'c1_reported_capacity_1970_1980.csv'), index=False)

pd.set_option('display.width', 250)
for k in ['mean_km', 'share_within_50km', 'share_within_100km']:
    print(k); print(S.assign(c=S.partition.str[:8] + '|' + S.weight.str.replace('generation ', 'gen ').str.replace(' capacity factor', '')).pivot(index='year', columns='c', values=k).round(1 if k == 'mean_km' else 3).to_string())
q = pd.concat(reg); q = q[(q.partition == 'interconnection') & (q.weight == GEN)]
print(q.pivot(index='year', columns='region', values='mean_km').round(1).to_string())
print(Fh.pivot(index='year', columns='fuel', values='haul_km').round(0).to_string())
print(SP.round(1).to_string(index=False))
print(RF.round(1).to_string(index=False)); print(SR[SR.region.isin(['national', 'Western'])].round(1).to_string(index=False))
print(S[S.partition == 'interconnection'].pivot(index='year', columns='weight', values='share_beyond_500km').round(3).to_string())
if chk: print(CK.set_index('year').T.round(3).to_string()); print(FU.round(1).to_string(index=False)); print(CP.set_index('year').T.round(2).to_string())
