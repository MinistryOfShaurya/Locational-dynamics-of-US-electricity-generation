"""
The headline series with generation as the weight in place of capacity, 1950-2025

Unit output = nameplate x capacity factor of its fuel that year (EIA Monthly Energy Review Table 7.2a over rebuilt
capacity), national and, from 1960, by state (SEDS).
Gas peakers and steam / combined cycle share the gas total by their 2005 capacity factors, storage gets zero.
Fossil output is shared among states by fuel burned (SEDS); the shares of reported generation give a check (end of script).
The state factor is a scaling weight: above one where a state burned a fuel in units listed under another class,
or where the early fleet is incomplete (cells listed in c1_capacity_factors_above_one.csv). Compared with published plant output from 2005.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from common import *

g0 = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); g0 = g0[g0.cap_mw.gt(0)]
g = g0[g0.lat.notna() & ~g0.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))
FPF = os.path.join(PROC, 'plant_footprint_distances.parquet'); HAVE_FP = os.path.exists(FPF)  # written by 03d (needs the HISDAC-US rasters)
if not HAVE_FP: print('plant_footprint_distances.parquet not found (03d has not run): the same-year urban land columns are left empty; every other output is complete')
else: check_footprint_file(FPF, pl)
fp = pd.read_parquet(FPF).drop(columns=['lat', 'lon', 'd_ua_km']) if HAVE_FP else pl[['plant_id']].assign(d_built_none=np.nan)
G = g.merge(pl, on='plant_id', suffixes=('', '_p')).merge(fp, on='plant_id')
gen = pd.read_csv(os.path.join(PROC, 'plant_generation.csv'))

# ---- national generation by source (million kWh = GWh) ----
mer = pd.read_csv(os.path.join(RAW, 'mer_t0702a.csv')); mer = mer[mer.YYYYMM % 100 == 13]
mer = mer.assign(year=mer.YYYYMM // 100, v=pd.to_numeric(mer.Value, errors='coerce').fillna(0)).pivot_table(index='year', columns='MSN', values='v', aggfunc='sum')
NAT = pd.DataFrame({'coal': mer.CLETPUS, 'oil': mer.PAETPUS, 'gas_all': mer.NGETPUS + mer.OJETPUS, 'nuclear': mer.NUETPUS, 'hydro': mer.HVETPUS,
                    'wind': mer.WYETPUS, 'solar': mer.SOETPUS, 'other': mer.WDETPUS + mer.WSETPUS + mer.GEETPUS})
c05 = operating(g0, 2005).groupby('fuel').cap_mw.sum(); o05 = gen[gen.year == 2005].groupby('fuel').net_gen_mwh.sum()
R = (o05['gas_peaker'] / c05['gas_peaker']) / (o05['gas'] / c05['gas'])     # peaker capacity factor relative to steam / combined cycle, 2005
print(f'2005 capacity factors: gas {o05["gas"] / c05["gas"] / 8760:.3f}, gas peakers {o05["gas_peaker"] / c05["gas_peaker"] / 8760:.3f}, ratio {R:.3f}')

BY = sorted(set(YEARS) | {2005, 2015})
cf = []
for y in BY:
    cap = operating(g0, y).groupby('fuel').cap_mw.sum().reindex(FUELS).fillna(0)
    n = NAT.loc[y] * 1000.0     # MWh
    c = {f: (n[f] / (cap[f] * 8760) if cap[f] > 0 else 0.0) for f in ['coal', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'other']}
    c['gas'] = n['gas_all'] / ((cap['gas'] + R * cap['gas_peaker']) * 8760) if cap['gas'] + cap['gas_peaker'] > 0 else 0.0
    c['gas_peaker'] = R * c['gas']; c['storage'] = 0.0
    for f in FUELS: cf.append(dict(year=y, fuel=f, capacity_gw=cap[f] / 1000, capacity_factor=c[f], generation_twh=cap[f] * 8760 * c[f] / 1e6))
CF = pd.DataFrame(cf); CF.to_csv(os.path.join(OUT, 'c1_capacity_factors.csv'), index=False)
cfm = CF.set_index(['year', 'fuel']).capacity_factor

# ---- same by state, 1960-2025 (EIA State Energy Data System) ----
# fossil: state share of fuel burned by the power sector. nuclear, hydro, wind, solar: share of net generation.
# solar: power-sector generation (SOEGP), the total SOTGP adds rooftop units that the fleet does not hold
# other fuels keep the national factor, 2025 uses the 2024 shares
sb = pd.read_csv(os.path.join(RAW, 'eia_seds', 'use_all_btu.csv')); sp = pd.read_csv(os.path.join(RAW, 'eia_seds', 'use_all_phy.csv'))
SEDS = {'coal': (sb, 'CLEIB'), 'gas_all': (sb, 'NGEIB'), 'oil': (sb, 'PAEIB'), 'nuclear': (sp, 'NUETP'), 'hydro': (sp, 'HYTCP'), 'wind': (sp, 'WYTCP'), 'solar': (sp, 'SOEGP')}
def state_share(f, y):
    t, msn = SEDS[f]; v = pd.to_numeric(t[t.MSN == msn].set_index('State')[str(min(y, 2024))], errors='coerce').fillna(0).clip(lower=0)
    return v[(v.index.str.len() == 2) & ~v.index.isin(['US', 'X3', 'X5'])]
def state_factors(share):
    scf, lost = [], []
    for y in [b for b in BY if b >= 1960]:
        st = operating(g0, y); cap = st.groupby(['state', 'fuel']).cap_mw.sum().unstack(fill_value=0).reindex(columns=FUELS, fill_value=0)
        n = NAT.loc[y] * 1000.0
        for f in ['coal', 'gas_all', 'oil', 'nuclear', 'hydro', 'wind', 'solar']:
            den = (cap['gas'] + R * cap['gas_peaker']) if f == 'gas_all' else cap[f]
            sh = share(f, y).reindex(den.index).fillna(0); ok = den > 0
            lost.append(dict(year=y, fuel=f, share_of_output_in_states_without_capacity=float(sh[~ok].sum() / sh.sum()) if sh.sum() > 0 else 0.0))
            sh = sh.where(ok, 0); sh = sh / sh.sum() if sh.sum() > 0 else sh
            fac = (n[f] * sh / (den * 8760)).where(ok, 0.0)
            for s_, v in fac.items():
                if f == 'gas_all': scf += [dict(year=y, state=s_, fuel='gas', capacity_factor=v), dict(year=y, state=s_, fuel='gas_peaker', capacity_factor=R * v)]
                else: scf.append(dict(year=y, state=s_, fuel=f, capacity_factor=v))
    return pd.DataFrame(scf), pd.DataFrame(lost)
SCF, L = state_factors(state_share)
SCF.to_csv(os.path.join(OUT, 'c1_capacity_factors_state.csv'), index=False)
scm = SCF.set_index(['year', 'state', 'fuel']).capacity_factor.to_dict()
print('largest share of a fuel\'s output in states with no reconstructed capacity of that fuel:'); print(L.sort_values(L.columns[-1]).tail(4).round(3).to_string(index=False))

# ---- check: fossil output shared among states by reported net generation in place of fuel burned ----
# plants on EIA-906/920/923 (2005-2025, all producers) and utility plants on Form EIA-759 (1970-1990, industrial plants
# left out); 1960 and 2000 keep the shares of fuel burned. Unit output under these shares -> gen_state_reported
import geopandas as gpd
FAM = {'coal': 'coal', 'gas': 'gas_all', 'gas_peaker': 'gas_all', 'oil': 'oil'}
ps = g0.drop_duplicates('plant_id').set_index('plant_id').state
REP = {y: gen[gen.year == y].assign(state=lambda d: d.plant_id.map(ps), f=lambda d: d.fuel.map(FAM)).dropna(subset=['state', 'f']).groupby(['f', 'state']).net_gen_mwh.sum()
       for y in sorted(set(gen.year))}
FIPS = gpd.read_file(os.path.join(PROC, 'states_2020.gpkg'), ignore_geometry=True).assign(fp=lambda d: d.STATEFP.astype(int)).set_index('fp').STUSPS
R759 = {'BIT': 'coal', 'LIG': 'coal', 'ANT': 'coal', 'SUB': 'coal', 'NG': 'gas_all', 'SNG': 'gas_all', 'OIL': 'oil', 'FO2': 'oil', 'FO4': 'oil', 'FO5': 'oil',
        'FO6': 'oil', 'PC': 'oil', 'CRU': 'oil', 'KER': 'oil', 'JF': 'oil'}
for y in (1970, 1980, 1990):
    f = os.path.join(RAW, 'eia759', f'f759{y}u.xls')
    if not os.path.exists(f): print(f'{f} not found -> {y} keeps the shares of fuel burned'); continue
    e = pd.read_excel(f); e = e[~e.MULTIST.astype(str).str.strip().eq('I')]
    e = e.assign(mwh=e[[f'GEN{m:02d}' for m in range(1, 13)]].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1),
                 f=e.FUELDESC.astype(str).str.strip().map(R759), state=pd.to_numeric(e.FIPST, errors='coerce').map(FIPS))
    if e.mwh.sum() > 1e10: e['mwh'] /= 1000.0                                 # the 1970 and 1980 files are in kWh
    REP[y] = e.dropna(subset=['f', 'state']).groupby(['f', 'state']).mwh.sum()
def reported_share(f, y):
    if y not in REP or f not in REP[y].index.get_level_values(0): return state_share(f, y)
    v = REP[y].loc[f].clip(lower=0); return v[v.index.str.len() == 2]
SCFr, Lr = state_factors(reported_share)
scmr = SCFr.set_index(['year', 'state', 'fuel']).capacity_factor.to_dict()

def output(st, y):
    """Estimated output of each unit in year y (MWh) = nameplate x 8760 x capacity factor, national and by state"""
    nat = st.fuel.map(lambda f: cfm[(y, f)]).values
    sta = np.array([scm.get((y, s_, f), n_) for s_, f, n_ in zip(st.state.values, st.fuel.values, nat)]) if y >= 1960 else nat
    rep = np.array([scmr.get((y, s_, f), n_) for s_, f, n_ in zip(st.state.values, st.fuel.values, nat)]) if y >= 1960 else nat
    return st.assign(gen=st.cap_mw * 8760 * nat, gen_state=st.cap_mw * 8760 * sta, gen_state_reported=st.cap_mw * 8760 * rep)

U = pd.concat([output(operating(g0, y), y).assign(year=y)[['unit_id', 'plant_id', 'year', 'state', 'fuel', 'cap_mw', 'gen', 'gen_state', 'gen_state_reported']] for y in BY])
U.to_parquet(os.path.join(PROC, 'unit_output_estimates.parquet'), index=False)
# state, fuel and year with a factor above one, and the output they carry
hi = U[(U.year >= 1960) & ~U.state.isin(['AK', 'HI'])]; tot = hi.groupby('year').gen_state.sum() / 1e3
hi = hi.groupby(['year', 'state', 'fuel']).agg(units=('cap_mw', 'size'), capacity_mw=('cap_mw', 'sum'), output_gwh=('gen_state', lambda x: x.sum() / 1e3)).reset_index()
hi['capacity_factor'] = hi.output_gwh * 1e3 / (hi.capacity_mw * 8760); hi['share_of_us_output_pct'] = 100 * hi.output_gwh / hi.year.map(tot)
hi = hi[hi.capacity_factor > 1]; hi.to_csv(os.path.join(OUT, 'c1_capacity_factors_above_one.csv'), index=False)
print('output in state-fuel cells with a factor above one, % of US output:'); print(hi.groupby('year').share_of_us_output_pct.sum().round(2).to_string())
print(U.groupby('year')[['gen', 'gen_state']].sum().div(1e6).round(0).T.to_string())

def popy(y): return min(max(1950, (y // 10) * 10), 2020)
def cols(y): return {'d_ua': 'd_ua_km', 'd_built_same_year': f'd_built_{min((y // 10) * 10 if y < 2015 else 2015, 2015)}' if HAVE_FP else 'd_built_none', 'pop50': f'pop50_{popy(y)}'}
GROUPS = [('all', FUELS), ('all_ex_hydro', [f for f in FUELS if f != 'hydro']), ('fossil', ['coal', 'gas', 'gas_peaker', 'oil'])]
rows, Fy = [], []
for y in BY:
    st = output(operating(G, y), y)
    for grp, fl in GROUPS:
        s = st[st.fuel.isin(fl)]
        for wname, w in [('capacity', s.cap_mw), ('generation (fuel-year capacity factor)', s.gen), ('generation (state-fuel-year capacity factor)', s.gen_state)]:
            if w.sum() <= 0: continue
            rows.append(dict(year=y, group=grp, weight=wname, **{k: np.average(s[c], weights=w) for k, c in cols(y).items()},
                             share_within_25km_ua=np.average(s.d_ua_km <= 25, weights=w)))
    for wname, wc in [('capacity', 'cap_mw'), ('generation (fuel-year capacity factor)', 'gen'), ('generation (state-fuel-year capacity factor)', 'gen_state')]:
        tot = st[wc].sum()
        for f in FUELS:
            s = st[st.fuel == f]
            if len(s) and s[wc].sum() > 0:
                Fy.append(dict(year=y, weight=wname, fuel=f, share=s[wc].sum() / tot, **{k: np.average(s[c], weights=s[wc]) for k, c in cols(y).items()}))
    if y in set(gen.year):          # plant output as published
        gy = gen[(gen.year == y) & (gen.net_gen_mwh > 0)].merge(pl, on='plant_id').merge(fp, on='plant_id')
        gy = gy[gy.plant_id.isin(set(g.plant_id))]
        for grp, fl in GROUPS:
            s = gy[gy.fuel.isin(fl)]
            rows.append(dict(year=y, group=grp, weight='generation (EIA-923 plant output)', **{k: np.average(s[c], weights=s.net_gen_mwh) for k, c in cols(y).items()},
                             share_within_25km_ua=np.average(s.d_ua_km <= 25, weights=s.net_gen_mwh)))
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, 'c1_generation_weighted_series.csv'), index=False)
for y in sorted(set(gen.year)):       # fuel shares and within-fuel distances from published plant output
    gy = gen[(gen.year == y) & (gen.net_gen_mwh > 0)].merge(pl, on='plant_id').merge(fp, on='plant_id'); gy = gy[gy.plant_id.isin(set(g.plant_id))]
    for f, q in gy.groupby('fuel'):
        Fy.append(dict(year=y, weight='generation (EIA-923 plant output)', fuel=f, share=q.net_gen_mwh.sum() / gy.net_gen_mwh.sum(),
                       **{k: np.average(q[c], weights=q.net_gen_mwh) for k, c in cols(y).items()}))
Fy = pd.DataFrame(Fy)

def kitagawa(F, y0, y1, m):
    a = F[F.year == y0].set_index('fuel'); b = F[F.year == y1].set_index('fuel'); fu = sorted(set(a.index) | set(b.index))
    s0 = a.share.reindex(fu).fillna(0); s1 = b.share.reindex(fu).fillna(0)
    d0 = a[m].reindex(fu).fillna(0); d1 = b[m].reindex(fu).fillna(0); low = (s0 < 0.001) | (s1 < 0.001)   # under 0.1% in either year -> mix term only
    return (s0 * d0).sum(), (s1 * d1).sum(), ((s1 - s0) * (d0 + d1) / 2).where(~low, s1 * d1 - s0 * d0).sum(), ((d1 - d0) * (s0 + s1) / 2).where(~low, 0.0).sum()
D = []
for wname, F in Fy.groupby('weight'):
    for y0, y1 in [(1950, 2025), (1970, 2025), (1970, 1990), (1990, 2010), (2010, 2025), (2005, 2025)]:
        if not {y0, y1} <= set(F.year): continue
        t0, t1, mix, within = kitagawa(F, y0, y1, 'd_ua')
        D.append(dict(weight=wname, metric='d_ua', y0=y0, y1=y1, mean0=t0, mean1=t1, change=t1 - t0, fuel_mix=mix, within_fuel=within,
                      within_share=within / (t1 - t0) if t1 != t0 else np.nan))
D = pd.DataFrame(D); D.to_csv(os.path.join(OUT, 'c1_generation_decomposition.csv'), index=False)
pd.set_option('display.width', 250)
print(CF.pivot(index='year', columns='fuel', values='capacity_factor').round(3).to_string())
for m in ['d_ua', 'd_built_same_year', 'pop50']:
    print(m); print(S[S.group == 'all'].pivot(index='year', columns='weight', values=m).round(4 if m == 'pop50' else 1).to_string())
print(S[S.group == 'all_ex_hydro'].pivot(index='year', columns='weight', values='d_ua').round(1).to_string())
print(D.round(2).to_string(index=False))

# fossil output shared by reported generation: coverage of the reports and the output-weighted distance
cov = [dict(year=y, fuel=f, source='EIA-759 utility plants' if y < 2000 else 'EIA-906/920/923 plants', reported_twh=REP[y].get(f, pd.Series(dtype=float)).clip(lower=0).sum() / 1e6,
            us_twh=NAT.loc[y, f] / 1e3, share_in_states_without_capacity=float(Lr[(Lr.year == y) & (Lr.fuel == f)].iloc[0, -1]))
       for y in sorted(REP) if y in BY for f in ['coal', 'gas_all', 'oil']]
pd.DataFrame(cov).to_csv(os.path.join(OUT, 'c1_reported_fossil_coverage.csv'), index=False)
RW = []
for y in BY:
    st = output(operating(G, y), y)
    for grp, fl in [GROUPS[0], GROUPS[2]]:
        s = st[st.fuel.isin(fl)]
        RW.append(dict(year=y, group=grp, d_ua_fuel_burned=np.average(s.d_ua_km, weights=s.gen_state), d_ua_reported_generation=np.average(s.d_ua_km, weights=s.gen_state_reported)))
RW = pd.DataFrame(RW); RW.to_csv(os.path.join(OUT, 'c1_generation_weighted_reported_fossil.csv'), index=False)
print(pd.DataFrame(cov).round(3).to_string(index=False)); print(RW.round(2).to_string(index=False))
