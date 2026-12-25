"""
Checks on the least distance of 05e

(1) capacity factors averaged over five years
(2) Shapley split of a change into siting, utilisation and demand, and the split with the fleet as one factor
    (siting and utilisation together), which equals the plants term of 05e. Where the factors of one year meet the
    fleet of another, a state factor above one is not a utilisation rate (the state burned more of the fuel than its
    listed units could) -> the national factor of that fuel and year is used; repeated with the factor capped at one
    and with the factors as estimated. A state and fuel with no factor in the other year keeps the factor of its own
    year; repeated with the national factor of the other year
(3) ranges of the changes: whole states left out in turn, and half of the plants drawn without replacement
    (200 half-samples, the same plants in every year; with half of the plants drawn, their spread is already the
    spread of the full fleet, as in a delete-d jackknife with d = n/2, and the range is not rescaled)
(4) other demand surfaces (industry by population, no industrial demand) and other capacity factors
    (averaged over five years, national factor of the year); the change since 1990 under each, split between
    the fleet and demand
(5) a fleet for 2030: the 2025 fleet less the retirements that the 2025 EIA-860 file dates to 2026-2030, plus EIA-860M
    planned units or active requests multiplied by the share of requests that reached operation (16, part 3), with and
    without the requests that propose a year after 2030 or none

Run one part with its number as an argument, e.g. `python 05i_haul_checks.py 3` (default: all).
"""
import os, sys, itertools
import numpy as np, pandas as pd, ot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *

g0 = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); g0 = g0[g0.cap_mw.gt(0)]
g = g0[g0.lat.notna() & ~g0.state.isin(['AK', 'HI'])]
gen = pd.read_csv(os.path.join(PROC, 'plant_generation.csv'))
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str}); cen['fips'] = cen.STATEFP + cen.COUNTYFP
D = pd.read_parquet(os.path.join(PROC, 'county_demand_1960_2024.parquet')).merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips')
C = D[['fips', 'LATITUDE', 'LONGITUDE']].drop_duplicates('fips').sort_values('fips').reset_index(drop=True)

# ---- interconnection of every plant and county, as in 05e ----
import glob
fs = [(2025, os.path.join(RAW, 'eia860_2025', '2___Plant_Y2025.xlsx'))] + [(y, f) for y in (2024, 2022, 2019, 2016, 2013) for f in glob.glob(os.path.join(RAW, 'eia860_hist', f'e{y}', '2___Plant*'))[:1]]
R = []
for y, f in fs:
    d = pd.read_excel(f, skiprows=1); d = d[pd.to_numeric(d['Plant Code'], errors='coerce').notna()]
    R.append(pd.DataFrame({'plant_id': d['Plant Code'].astype(int), 'nerc': d['NERC Region'].astype('string').str.strip()}))
R = pd.concat(R); R = R[R.nerc.notna() & R.nerc.isin(['WECC', 'TRE', 'SERC', 'NPCC', 'RFC', 'MRO', 'SPP', 'FRCC'])].drop_duplicates('plant_id')
R['ic'] = R.nerc.map({'WECC': 'Western', 'TRE': 'ERCOT'}).fillna('Eastern')
P = g.groupby('plant_id').agg(lat=('lat', 'first'), lon=('lon', 'first')).reset_index().merge(R[['plant_id', 'ic']], on='plant_id', how='left')
known = P[P.ic.notna()].reset_index(drop=True); kt = tree(known.lat.values, known.lon.values)
def vote(lat, lon, k=5):
    _, i = nearest_km(kt, lat, lon, k=k); v = known.ic.to_numpy(dtype=object)[i]; out = []
    for r in v:
        _, first, n = np.unique(r, return_index=True, return_counts=True); out.append(r[first[n == n.max()].min()])
    return np.array(out, dtype=object)
m = P.ic.isna(); P.loc[m, 'ic'] = vote(P.lat[m].values, P.lon[m].values); C['ic'] = vote(C.LATITUDE.values, C.LONGITUDE.values)
PI = P.set_index('plant_id')

# ---- capacity factors by state, fuel and year (the method of 03e), for every year from 1960 ----
mer = pd.read_csv(os.path.join(RAW, 'mer_t0702a.csv')); mer = mer[mer.YYYYMM % 100 == 13]
mer = mer.assign(year=mer.YYYYMM // 100, v=pd.to_numeric(mer.Value, errors='coerce').fillna(0)).pivot_table(index='year', columns='MSN', values='v', aggfunc='sum')
NAT = pd.DataFrame({'coal': mer.CLETPUS, 'oil': mer.PAETPUS, 'gas_all': mer.NGETPUS + mer.OJETPUS, 'nuclear': mer.NUETPUS, 'hydro': mer.HVETPUS,
                    'wind': mer.WYETPUS, 'solar': mer.SOETPUS, 'other': mer.WDETPUS + mer.WSETPUS + mer.GEETPUS})
c05 = operating(g0, 2005).groupby('fuel').cap_mw.sum(); o05 = gen[gen.year == 2005].groupby('fuel').net_gen_mwh.sum()
RP = (o05['gas_peaker'] / c05['gas_peaker']) / (o05['gas'] / c05['gas'])
sb = pd.read_csv(os.path.join(RAW, 'eia_seds', 'use_all_btu.csv')); sp_ = pd.read_csv(os.path.join(RAW, 'eia_seds', 'use_all_phy.csv'))
SEDS = {'coal': (sb, 'CLEIB'), 'gas_all': (sb, 'NGEIB'), 'oil': (sb, 'PAEIB'), 'nuclear': (sp_, 'NUETP'), 'hydro': (sp_, 'HYTCP'), 'wind': (sp_, 'WYTCP'), 'solar': (sp_, 'SOEGP')}
def state_share(f, y):
    t, msn = SEDS[f]; v = pd.to_numeric(t[t.MSN == msn].set_index('State')[str(min(y, 2024))], errors='coerce').fillna(0).clip(lower=0)
    return v[(v.index.str.len() == 2) & ~v.index.isin(['US', 'X3', 'X5'])]
_F = {}
def factors(y):
    """{(state, fuel): capacity factor} in year y, and the national factor by fuel."""
    if y in _F: return _F[y]
    st = operating(g0, y); cap = st.groupby(['state', 'fuel']).cap_mw.sum().unstack(fill_value=0).reindex(columns=FUELS, fill_value=0); capn = cap.sum()
    n = NAT.loc[min(y, NAT.index.max())] * 1000.0; out = {}
    nat = {f: (n[f] / (capn[f] * 8760) if capn[f] > 0 else 0.0) for f in ['coal', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'other']}
    nat['gas'] = n['gas_all'] / ((capn['gas'] + RP * capn['gas_peaker']) * 8760) if capn['gas'] + capn['gas_peaker'] > 0 else 0.0
    nat['gas_peaker'] = RP * nat['gas']; nat['storage'] = 0.0
    for f in ['coal', 'gas_all', 'oil', 'nuclear', 'hydro', 'wind', 'solar']:
        den = (cap['gas'] + RP * cap['gas_peaker']) if f == 'gas_all' else cap[f]
        sh = state_share(f, y).reindex(den.index).fillna(0); ok = den > 0; sh = sh.where(ok, 0); sh = sh / sh.sum() if sh.sum() > 0 else sh
        fac = (n[f] * sh / (den * 8760)).where(ok, np.nan)
        for s_, v in fac.items():
            if not np.isfinite(v): continue
            if f == 'gas_all': out[(s_, 'gas')] = v; out[(s_, 'gas_peaker')] = RP * v
            else: out[(s_, f)] = v
    _F[y] = (out, nat); return _F[y]
def window(y): return [1960, 1961, 1962] if y == 1960 else ([2021, 2022, 2023, 2024, 2025] if y == 2025 else list(range(y - 2, y + 3)))
def factor_table(y, averaged):
    """Factor by (state, fuel) for benchmark year y: the year alone, or the mean over the window."""
    ys = window(y) if averaged else [y]; acc, natacc = {}, {}
    for yy in ys:
        o, nat = factors(yy)
        for k, v in o.items(): acc.setdefault(k, []).append(v)
        for k, v in nat.items(): natacc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}, {k: float(np.mean(v)) for k, v in natacc.items()}

def fleet(y): return operating(g, y)[['unit_id', 'plant_id', 'state', 'fuel', 'cap_mw']]
def plant_supply(st, ftab, fallback=None, above_one=None):
    """Plant output: capacity x factor of (state, fuel) in `ftab`, else `fallback`, else the national factor.
    above_one: what a factor of `ftab` above one becomes: None (kept), 'national' (national factor of the fuel) or 'one'."""
    tab, nat = ftab; fb = fallback[0] if fallback else {}
    def fac(s_, f):
        v = tab.get((s_, f))
        if v is None: return fb.get((s_, f), nat.get(f, 0.0))
        if above_one and v > 1: return nat.get(f, 0.0) if above_one == 'national' else 1.0
        return v
    cf = np.array([fac(s_, f) for s_, f in zip(st.state.values, st.fuel.values)])
    s = (st.cap_mw * 8760 * cf).groupby(st.plant_id).sum().rename('w').reset_index(); s = s[s.w > 0]
    return s.assign(lat=PI.lat.reindex(s.plant_id).values, lon=PI.lon.reindex(s.plant_id).values, ic=PI.ic.reindex(s.plant_id).values)
def demand(y): return C.assign(w=D[D.year == min(y, 2024)].set_index('fips')['total_jobs'].reindex(C.fips).fillna(0).values)
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1[:, None], lo1[:, None], la2[None, :], lo2[None, :]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))
def haul(s, d):
    """Least mean distance by interconnection and for the country (interconnections weighted by demand)."""
    out = {}; tot = 0.0; W = 0.0
    for r in ['Eastern', 'Western', 'ERCOT']:
        ss = s[s.ic == r]; dd = d[(d.ic == r) & (d.w > 0)]
        if ss.w.sum() <= 0 or dd.w.sum() <= 0: out[r] = np.nan; continue          # a region emptied when a state is left out
        M = hav(ss.lat.values, ss.lon.values, dd.LATITUDE.values, dd.LONGITUDE.values)
        out[r] = float(ot.emd2(ss.w.values / ss.w.sum(), dd.w.values / dd.w.sum(), M, numItermax=50_000_000)); tot += out[r] * dd.w.sum(); W += dd.w.sum()
    out['United States'] = tot / W; return out

YRS = [1960, 1970, 1980, 1990, 2000, 2005, 2010, 2015, 2020, 2025]; REG = ['United States', 'Eastern', 'Western', 'ERCOT']
PARTS = sys.argv[1:]

# ---- 1. single-year and averaged factors ----
if not PARTS or '1' in PARTS:
    rows = []
    for y in YRS:
        d = demand(y); st = fleet(y)
        for lab, av in [('factors of the benchmark year', False), ('factors averaged over five years', True)]:
            h = haul(plant_supply(st, factor_table(y, av)), d)
            rows += [dict(year=y, factors=lab, region=r, mean_km=h[r]) for r in REG]
        print(y, 'done', flush=True)
    A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, 'c1_haul_averaged_factors.csv'), index=False)
    print(A.pivot_table(index='year', columns=['region', 'factors'], values='mean_km').round(1).to_string())

# ---- 2. siting, utilisation and demand ----
if not PARTS or '2' in PARTS:
    RULES = [('national', True, 'factor above one replaced by the national factor (main)'), ('one', True, 'factor above one capped at one'), (None, True, 'factors as estimated'),
             ('national', False, 'state and fuel with no factor in the other year given the national factor of that year')]
    PERIODS = [(1970, 1990), (1990, 2025), (1990, 2010), (2010, 2025), (1970, 2025)]
    _H = {}
    def corner(a, c, b, av, rule, own=True):
        """Least distance with the fleet of year a, the factors of year c and the demand of year b.
        own: a state and fuel with no factor in year c keeps the factor of its own year (False -> the national factor of year c)."""
        k = (a, c, b, av, rule if a != c else None, own or a == c)           # a fleet with the factors of its own year is the series itself
        if k not in _H: _H[k] = haul(plant_supply(fleet(a), factor_table(c, av), factor_table(a, av) if k[5] else None, above_one=k[4]), demand(b))
        return _H[k]
    def shapley(y0, y1, av, rule, lab, own=True):
        out = []
        for r in REG:
            v = lambda a, c, b: corner(y1 if a else y0, y1 if c else y0, y1 if b else y0, av, rule, own)[r]; sh = [0.0, 0.0, 0.0]
            for perm in itertools.permutations(range(3)):
                state = [0, 0, 0]
                for k in perm:
                    before = v(*state); state[k] = 1; sh[k] += (v(*state) - before) / 6
            out.append(dict(factors=lab, y0=y0, y1=y1, region=r, km0=v(0, 0, 0), km1=v(1, 1, 1), change=v(1, 1, 1) - v(0, 0, 0), siting=sh[0], utilisation=sh[1], demand=sh[2],
                            fleet_as_one_factor=0.5 * ((v(1, 1, 0) - v(0, 0, 0)) + (v(1, 1, 1) - v(0, 0, 1))),
                            demand_with_fleet_as_one_factor=0.5 * ((v(0, 0, 1) - v(0, 0, 0)) + (v(1, 1, 1) - v(1, 1, 0)))))
        return out
    rows = []
    for av, lab in [(False, 'factors of the benchmark year'), (True, 'factors averaged over five years')]:
        for y0, y1 in PERIODS:
            rows += shapley(y0, y1, av, 'national', lab); print(lab, y0, y1, 'done', flush=True)
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, 'c1_haul_three_way.csv'), index=False); print(T.round(1).to_string())
    rows = []
    for rule, own, rl in RULES:
        for y0, y1 in PERIODS:
            rows += [dict(rule=rl, **{k: v for k, v in r.items() if k not in ('factors', 'fleet_as_one_factor', 'demand_with_fleet_as_one_factor')}) for r in shapley(y0, y1, False, rule, '', own)]
        print(rl, 'done', flush=True)
    TR = pd.DataFrame(rows); TR.to_csv(os.path.join(OUT, 'c1_haul_three_way_factor_rules.csv'), index=False)
    print(TR[TR.region.isin(['United States', 'Western'])].round(1).to_string())
    # the cells that the rule touches: state, fuel and year with a factor above one, with the capacity they would scale in the other year
    rows = []
    for y0, y1 in PERIODS:
        for c, a in [(y0, y1), (y1, y0)]:
            tab, nat = factor_table(c, False); fl = fleet(a); cap = fl.groupby(['state', 'fuel']).cap_mw.sum()
            for (s_, f), v in tab.items():
                if v > 1 and cap.get((s_, f), 0) > 0 and s_ not in ('AK', 'HI'):
                    rows.append(dict(factors_of=c, fleet_of=a, state=s_, fuel=f, state_factor=v, national_factor=nat.get(f, 0.0), fleet_capacity_mw=cap[(s_, f)],
                                     output_as_estimated_twh=cap[(s_, f)] * 8760 * v / 1e6, output_with_national_factor_twh=cap[(s_, f)] * 8760 * nat.get(f, 0.0) / 1e6))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'c1_haul_factors_above_one.csv'), index=False)
    # the capacity that the second pair of rules touches: fleet of one year in a state and fuel with no factor in the other year, by fuel
    rows = []
    for y0, y1 in PERIODS:
        for c, a in [(y0, y1), (y1, y0)]:
            tab = factor_table(c, False)[0]; own, nat = factor_table(a, False); fl = fleet(a)
            fl = fl.assign(twh=[m * 8760 * own.get((s_, f), nat.get(f, 0.0)) / 1e6 for s_, f, m in zip(fl.state.values, fl.fuel.values, fl.cap_mw.values)],
                           missing=[(s_, f) not in tab for s_, f in zip(fl.state.values, fl.fuel.values)])
            for f, q in fl[fl.missing].groupby('fuel'):
                rows.append(dict(factors_of=c, fleet_of=a, fuel=f, fleet_capacity_gw=q.cap_mw.sum() / 1e3, output_with_own_factors_twh=q.twh.sum(), pct_of_fleet_output=100 * q.twh.sum() / fl.twh.sum()))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'c1_haul_factors_missing.csv'), index=False)

# ---- 3. whole states left out in turn, and half of the plants drawn without replacement ----
# a state left out takes its plants and its counties with it; a half-sample keeps every county and the same plants in every year
if not PARTS or '3' in PARTS:
    BYRS = [1970, 1990, 2010, 2025]; PST = g.groupby('plant_id').state.first(); C['st'] = D.drop_duplicates('fips').set_index('fips').st.reindex(C.fips).values
    base = {y: plant_supply(fleet(y), factor_table(y, False)) for y in BYRS}; DMD = {y: demand(y) for y in BYRS}
    est = {y: haul(base[y], DMD[y]) for y in BYRS}; states = sorted(set(PST.dropna()) & set(C.st.dropna()))
    def drop_state(s_):
        out = []
        for y in BYRS:
            q = base[y][PST.reindex(base[y].plant_id).values != s_]; d = DMD[y].copy(); d.loc[d.st == s_, 'w'] = 0.0
            h = haul(q, d); out += [dict(left_out=s_, year=y, region=r, km=h[r]) for r in REG]
        return out
    ids = np.array(sorted(PI.index)); NS = int(os.environ.get('P5_SUB', 200)); rng = np.random.default_rng(3)
    HALF = [rng.choice(ids, len(ids) // 2, replace=False) for _ in range(NS)]
    def half(b):
        keep = set(HALF[b]); out = []
        for y in BYRS:
            q = base[y][base[y].plant_id.isin(keep)]; h = haul(q, DMD[y]); out += [dict(draw=b, year=y, region=r, km=h[r]) for r in REG]
        return out
    import multiprocessing as mp
    with mp.get_context('fork').Pool(int(os.environ.get('P5_WORKERS', 6))) as pool:
        J = pd.DataFrame([r for o in pool.map(drop_state, states) for r in o]); Hs = pd.DataFrame([r for o in pool.map(half, range(NS)) for r in o])
    rows = []; n = len(states)
    for r in REG:
        wj = J[J.region == r].pivot(index='left_out', columns='year', values='km'); wh = Hs[Hs.region == r].pivot(index='draw', columns='year', values='km')
        for a, b in [(1970, 1990), (1990, 2010), (2010, 2025), (1990, 2025), (1970, 2025)]:
            e = est[b][r] - est[a][r]; dj = wj[b] - wj[a]; dh = wh[b] - wh[a]
            rows.append(dict(region=r, period=f'{a}-{b}', estimate=e,
                             states_left_out=int(dj.notna().sum()), jackknife_se=float(np.sqrt((dj.notna().sum() - 1) / dj.notna().sum() * ((dj - dj.mean()) ** 2).sum())),
                             least_with_one_state_out=dj.min(), most_with_one_state_out=dj.max(), states_out_with_sign_of_estimate=float(np.mean(np.sign(dj.dropna()) == np.sign(e))),
                             half_samples=NS, half_sample_median=dh.median(), half_sample_lo=dh.quantile(0.025), half_sample_hi=dh.quantile(0.975),
                             half_samples_with_sign_of_estimate=float(np.mean(np.sign(dh) == np.sign(e))),
                             # range for the full fleet: the spread of the half-samples about their median, placed around the estimate
                             range_lo=e + (dh.quantile(0.025) - dh.median()), range_hi=e + (dh.quantile(0.975) - dh.median())))
    K = pd.DataFrame(rows); K.to_csv(os.path.join(OUT, 'c1_haul_states_and_half_samples.csv'), index=False); print(K.round(2).to_string())

# ---- 4. other demand surfaces and other capacity factors ----
if not PARTS or '4' in PARTS:
    DEM = {'industry by employment (main)': 'total_jobs', 'industry by population': 'total', 'without industry': None}
    def demand_v(y, col):
        d0 = D[D.year == min(y, 2024)].set_index('fips')
        v = (d0.res + d0.com + d0.trn) if col is None else d0[col]
        return C.assign(w=v.reindex(C.fips).fillna(0).values)
    def facs(y):
        tab = factor_table(y, False)
        return {'state factors of the year (main)': tab, 'state factors averaged over five years': factor_table(y, True), 'national factor of the year': ({}, tab[1])}
    rows = []; H = {}
    for y in [1970, 1990, 2010, 2025]:
        st = fleet(y)
        for dl, col in DEM.items():
            d = demand_v(y, col)
            for fl, ft in facs(y).items():
                h = H[y, y, dl, fl] = haul(plant_supply(st, ft), d); rows += [dict(year=y, demand=dl, factors=fl, region=r, km=h[r]) for r in REG]
        print(y, 'done', flush=True)
    V = pd.DataFrame(rows); out = []
    for (dl, fl, r), q in V.groupby(['demand', 'factors', 'region']):
        k = q.set_index('year').km
        for a, b in [(1970, 1990), (1990, 2010), (2010, 2025), (1990, 2025), (1970, 2025)]:
            out.append(dict(demand=dl, factors=fl, region=r, period=f'{a}-{b}', km0=k[a], km1=k[b], change=k[b] - k[a]))
    V2 = pd.DataFrame(out); V2.to_csv(os.path.join(OUT, 'c1_haul_variants.csv'), index=False)
    print(V2[V2.region == 'United States'].pivot_table(index=['demand', 'factors'], columns='period', values='change').round(1).to_string())
    # the change since 1990 under each variant, split between the fleet (each year's plants with their own factors) and demand: average of the two orderings
    y0, y1 = 1990, 2025; out = []
    for dl, col in DEM.items():
        for fl in facs(y0):
            for a, b in [(y0, y1), (y1, y0)]: H[a, b, dl, fl] = haul(plant_supply(fleet(a), facs(a)[fl]), demand_v(b, col))
            for r in REG:
                W = {k: H[k[0], k[1], dl, fl][r] for k in [(y0, y0), (y0, y1), (y1, y0), (y1, y1)]}
                out.append(dict(demand=dl, factors=fl, region=r, period=f'{y0}-{y1}', change=W[y1, y1] - W[y0, y0],
                                fleet=0.5 * ((W[y1, y0] - W[y0, y0]) + (W[y1, y1] - W[y0, y1])), demand_part=0.5 * ((W[y0, y1] - W[y0, y0]) + (W[y1, y1] - W[y1, y0]))))
        print(dl, 'split done', flush=True)
    V3 = pd.DataFrame(out); V3.to_csv(os.path.join(OUT, 'c1_haul_variants_fleet_demand.csv'), index=False)
    print(V3[V3.region == 'United States'].round(1).to_string(index=False))

# ---- 5. a fleet for 2030: the 2025 fleet less scheduled retirements, plus planned units or completed requests ----
if not PARTS or '5' in PARTS:
    import geopandas as gpd
    from pyproj import Transformer
    tab = factor_table(2025, False); d24 = demand(2025); base = fleet(2025)
    U1 = g.drop_duplicates('unit_id').set_index('unit_id'); keep = base[~U1.planned_retire_year.reindex(base.unit_id).between(2026, 2030).values]
    pm = gpd.read_file(os.path.join(PROC, 'eia860m_planned.gpkg')); pm = pm[~pm.plant_state.isin(['AK', 'HI', 'PR']) & pm.lat.notna() & pm.planned_operation_year.le(2030)]
    # the EIA-860M workbook is of October 2026: units that opened in January-October 2026 are on its Operating sheet and no longer among the planned units
    f860m = sorted(glob.glob(os.path.join(RAW, 'eia860m', '*generator*.xlsx')))[-1]; op = pd.read_excel(f860m, sheet_name='Operating', skiprows=2)
    op = op[pd.to_numeric(op['Plant ID'], errors='coerce').notna() & (pd.to_numeric(op['Operating Year'], errors='coerce') == 2026) & ~op['Plant State'].isin(['AK', 'HI', 'PR']) & op.Latitude.notna()]
    op = pd.DataFrame({'plant_state': op['Plant State'], 'energy_source_code': op['Energy Source Code'], 'prime_mover_code': op['Prime Mover Code'],
                       'nameplate_capacity_mw': pd.to_numeric(op['Nameplate Capacity (MW)'], errors='coerce'), 'lat': pd.to_numeric(op.Latitude), 'lon': pd.to_numeric(op.Longitude)})
    print(f'units opened in 2026: {len(op)}, {op.nameplate_capacity_mw.sum() / 1e3:.1f} GW; planned to 2030: {len(pm)}, {pm.nameplate_capacity_mw.sum() / 1e3:.1f} GW')
    pm = pd.concat([pm[op.columns], op], ignore_index=True)
    def fuel860(es, pmc):
        if pmc == 'PS': return 'storage'   # pumped storage, as in the fleet
        if es == 'NG': return 'gas_peaker' if pmc in ('GT', 'IC') else 'gas'
        return {'SUN': 'solar', 'WND': 'wind', 'MWH': 'storage', 'NUC': 'nuclear', 'WAT': 'hydro', 'BIT': 'coal', 'SUB': 'coal', 'DFO': 'oil'}.get(es, 'other')
    new = pd.DataFrame({'unit_id': [f'p{i}' for i in range(len(pm))], 'plant_id': 90_000_000 + np.arange(len(pm)), 'state': pm.plant_state.values,
                        'fuel': [fuel860(a, b) for a, b in zip(pm.energy_source_code, pm.prime_mover_code)], 'cap_mw': pm.nameplate_capacity_mw.values,
                        'lat': pm.lat.values, 'lon': pm.lon.values})
    cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str}); cen['fips'] = cen.STATEFP + cen.COUNTYFP
    q = pd.read_csv(os.path.join(PROC, 'lbnl_queue_thru2025.csv'), dtype={'q_id': str}, low_memory=False); q = q[q.q_status == 'active']
    q['fips'] = pd.to_numeric(q.fips_code, errors='coerce').dropna().astype(int).astype(str).str.zfill(5).reindex(q.index)
    q = q.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips', how='inner')
    QF = {'Solar': 'solar', 'Wind': 'wind', 'Offshore Wind': 'wind', 'Battery': 'storage', 'Other Storage': 'storage', 'Gas': 'gas', 'Nuclear': 'nuclear',
          'Coal': 'coal', 'Hydro': 'hydro', 'Oil': 'oil', 'Diesel': 'oil', 'Geothermal': 'other', 'Other': 'other', 'Hydrogen': 'other'}
    parts_ = []
    for k in (1, 2, 3):
        t = q[f'type_{k}'].astype('string').str.strip(); mw = pd.to_numeric(q[f'mw_{k}'], errors='coerce').fillna(0)
        parts_.append(pd.DataFrame({'qi': np.arange(len(q)), 'fuel': t.map(QF).fillna('other').values, 'cap_mw': mw.values, 'state': q.state.values, 'prop_year': pd.to_numeric(q.prop_year, errors='coerce').values,
                                    'lat': q.LATITUDE.values, 'lon': q.LONGITUDE.values}))
    Qp = pd.concat(parts_); Qp = Qp[Qp.cap_mw > 0].reset_index(drop=True)
    # completion: share of capacity entering in 2000-2019 that reached operation, by resource and distance band (16), else 13.3%
    comp = pd.read_csv(os.path.join(OUT, 'c1_queue_completion_by_distance.csv')); comp = comp[comp.entered == '2000-2019']
    TO = Transformer.from_crs(4326, 5070, always_xy=True); ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua = ua[ua.pop2020 >= 50000].to_crs(5070)
    import shapely; ut = shapely.STRtree(ua.geometry.explode(index_parts=False).values)
    def dua(lat, lon):
        x, y = TO.transform(np.asarray(lon), np.asarray(lat)); (i, _), dd = ut.query_nearest(shapely.points(x, y), return_distance=True); o = np.full(len(x), np.nan); o[i] = dd / 1000; return o
    Qp['d'] = dua(Qp.lat, Qp.lon); band = np.select([Qp.d <= 0, Qp.d <= 25, Qp.d <= 50], ['inside an urban area', 'up to 25 km', '25 to 50 km'], 'more than 50 km')
    res = Qp.fuel.map({'gas': 'gas', 'solar': 'solar', 'wind': 'wind'}).fillna('all')
    rate = comp.set_index(['resource', 'band']).operational_pct / 100
    Qp['rate_uniform'] = rate[('all', 'all')]; Qp['rate_by_resource_and_distance'] = [rate.get((r_, b_), rate[('all', b_)]) for r_, b_ in zip(res, band)]
    def extra_points(df, w):
        k = df.assign(cap_mw=df.cap_mw * (df[w] if w else 1.0), plant_id=80_000_000 + np.arange(len(df)), unit_id=[f'q{i}' for i in range(len(df))])
        return k[['unit_id', 'plant_id', 'state', 'fuel', 'cap_mw', 'lat', 'lon']]
    def supply_with(extra):
        s1 = plant_supply(keep, tab)
        if extra is None or not len(extra): return s1
        cf = np.array([v if (v := tab[0].get((s_, f))) is not None and v <= 1 else tab[1].get(f, 0.0) for s_, f in zip(extra.state, extra.fuel)])   # state factor of 2025, national where it is missing or above one
        e = extra.assign(w=extra.cap_mw * 8760 * cf); e = e[e.w > 0]
        e = e.assign(ic=vote(e.lat.values, e.lon.values)); return pd.concat([s1, e[['plant_id', 'w', 'lat', 'lon', 'ic']]], ignore_index=True)
    SC = {'2025 fleet': (plant_supply(base, tab), base.cap_mw.sum()),
          '2025 fleet less retirements scheduled to 2030': (supply_with(None), keep.cap_mw.sum()),
          'plus units opened in 2026 and all EIA-860M planned units to 2030': (supply_with(new), keep.cap_mw.sum() + new.cap_mw.sum()),
          'plus active requests x 13.3% completion': (supply_with(extra_points(Qp, 'rate_uniform')), keep.cap_mw.sum() + (Qp.cap_mw * Qp.rate_uniform).sum()),
          'plus active requests x completion by resource and distance': (supply_with(extra_points(Qp, 'rate_by_resource_and_distance')), keep.cap_mw.sum() + (Qp.cap_mw * Qp.rate_by_resource_and_distance).sum())}
    # the completion rates count capacity built in any year: the same two scenarios without the requests that propose a year after 2030 or give none
    late, none = Qp.prop_year > 2030, Qp.prop_year.isna(); Q30 = Qp[~late & ~none]
    print(f'active requests: {Qp.cap_mw.sum() / 1e3:.1f} GW, {Qp.cap_mw[late].sum() / 1e3:.1f} GW ({Qp.qi[late].nunique()} requests) propose a year after 2030, {Qp.cap_mw[none].sum() / 1e3:.1f} GW ({Qp.qi[none].nunique()}) give no year')
    N30 = {'plus active requests proposed to 2030 x 13.3% completion': 'rate_uniform', 'plus active requests proposed to 2030 x completion by resource and distance': 'rate_by_resource_and_distance'}
    SC.update({k: (supply_with(extra_points(Q30, r_)), keep.cap_mw.sum() + (Q30.cap_mw * Q30[r_]).sum()) for k, r_ in N30.items()})
    capd = lambda df: float(np.average(dua(df.lat, df.lon), weights=df.cap_mw))
    kd = keep.assign(lat=U1.lat.reindex(keep.unit_id).values, lon=U1.lon.reindex(keep.unit_id).values)
    rows = []
    for lab, (s, gw) in SC.items():
        h = haul(s, d24); rows += [dict(scenario=lab, gw=gw / 1e3, region=r, least_distance_km=h[r]) for r in REG]
    S6 = pd.DataFrame(rows)
    dist = {'2025 fleet': capd(base.assign(lat=U1.lat.reindex(base.unit_id).values, lon=U1.lon.reindex(base.unit_id).values)), '2025 fleet less retirements scheduled to 2030': capd(kd),
            'plus units opened in 2026 and all EIA-860M planned units to 2030': capd(pd.concat([kd, new])),
            'plus active requests x 13.3% completion': capd(pd.concat([kd, extra_points(Qp, 'rate_uniform')])),
            'plus active requests x completion by resource and distance': capd(pd.concat([kd, extra_points(Qp, 'rate_by_resource_and_distance')]))}
    dist.update({k: capd(pd.concat([kd, extra_points(Q30, r_)])) for k, r_ in N30.items()})
    S6['d_ua_capacity_km'] = S6.scenario.map(dist); S6.to_csv(os.path.join(OUT, 'c1_haul_2030.csv'), index=False)
    print(S6.pivot(index='scenario', columns='region', values='least_distance_km').round(1).to_string()); print(pd.Series(dist).round(1))
