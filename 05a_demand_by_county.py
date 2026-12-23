"""
County electricity demand by customer class, 1960-2024

State sales (EIA SEDS) are shared among counties by population (residential, commercial, transportation) and by
manufacturing + mining jobs (industrial, County Business Patterns).
Checks: zone loads 2019-2023; the change in zone loads (CAISO 2000-2023, PJM 2019-2023, with each PJM zone left out in
turn), with the PJM workbook's own growth rates against its totals (zone data from Feng and You, Data-Center-Equality
v1.0.0); and state surplus against SEDS net interstate flows.
"""
import os, sys, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

SEDS = os.path.join(RAW, 'eia_seds'); CBP = os.path.join(RAW, 'cbp'); ZL = os.path.join(RAW, 'zone_loads')
YRS = [str(y) for y in range(1960, 2025)]
AB = {'01': 'AL', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC', '12': 'FL', '13': 'GA', '16': 'ID',
      '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN',
      '28': 'MS', '29': 'MO', '30': 'MT', '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND',
      '39': 'OH', '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT', '50': 'VT',
      '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY'}

# ---- state sales by class ----
u = pd.read_csv(os.path.join(SEDS, 'use_all_phy.csv'))
CLS = {'ESRCP': 'res', 'ESCCP': 'com', 'ESICP': 'ind', 'ESACP': 'trn'}
s = u[u.MSN.isin(CLS)].melt(id_vars=['State', 'MSN'], value_vars=YRS, var_name='year', value_name='mkwh')
s['cls'] = s.MSN.map(CLS); s['year'] = s.year.astype(int)
S = s.pivot_table(index=['State', 'year'], columns='cls', values='mkwh').reset_index()

# ---- county population, every year ----
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cp['st'] = cp.fips.str[:2].map(AB); cp = cp[cp.st.notna()].reset_index(drop=True)      # contiguous states and DC
dec = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020]
P = cp[[f'pop{y}' for y in dec]].fillna(0).values
years = np.arange(1960, 2025)
POP = pd.DataFrame(np.column_stack([[np.interp(y, dec, P[i]) for i in range(len(P))] for y in years]), index=cp.fips, columns=years)
share = POP.div(POP.groupby(cp.set_index('fips').st).transform('sum'))

# ---- manufacturing + mining jobs (CBP) ----
MID = {'A': 10, 'B': 60, 'C': 175, 'E': 375, 'F': 750, 'G': 1750, 'H': 3750, 'I': 7500, 'J': 17500, 'K': 37500, 'L': 75000, 'M': 150000}
FILES = {1986: ('cbp86co', 'sic', ['20--', '10--']), 1990: ('cbp90co', 'sic', ['20--', '10--']),
         2000: ('cbp00co', 'naics', ['31----', '21----']), 2010: ('cbp10co', 'naics', ['31----', '21----']),
         2019: ('cbp19co', 'naics', ['31----', '21----'])}
jobs = {}
for y, (f, col, codes) in FILES.items():
    with zipfile.ZipFile(os.path.join(CBP, f + '.zip')) as z:
        name = [n for n in z.namelist() if n.lower().endswith('.txt')][0]
        d = pd.read_csv(z.open(name), dtype=str)
    d.columns = [c.lower() for c in d.columns]
    d = d[d[col].isin(codes)].copy()
    d['emp'] = pd.to_numeric(d.emp, errors='coerce').fillna(0)
    if 'empflag' in d:
        fl = d.empflag.fillna('')
        d.loc[(d.emp == 0) & fl.isin(list(MID)), 'emp'] = fl.map(MID)
    d = d[d.fipscty != '999']
    jobs[y] = d.groupby(d.fipstate + d.fipscty).emp.sum()
# older files use county codes since replaced (Dade County FL, 12025, is 12086 from 1997): map them to the 2020 codes
LEG = pd.read_csv(os.path.join(PROC, 'county_fips_legacy_direct_map.csv'), dtype=str).set_index('legacy_fips').fips
J = pd.DataFrame(jobs).fillna(0); J = J.groupby(J.index.map(lambda f: LEG.get(f, f))).sum().reindex(cp.fips).fillna(0)
ys = sorted(FILES)
JOBS = pd.DataFrame(np.column_stack([[np.interp(min(max(y, ys[0]), ys[-1]), ys, J.loc[f, ys].values) for f in J.index] for y in years]),
                    index=J.index, columns=years)
jshare = JOBS.div(JOBS.groupby(cp.set_index('fips').st).transform('sum'))

# ---- county demand ----
rows = []
for y in years:
    sy = S[S.year == y].set_index('State')
    d = pd.DataFrame({'fips': cp.fips.values, 'st': cp.st.values, 'year': y, 'pop': POP[y].values})
    for c in ['res', 'com', 'ind', 'trn']: d[c] = share[y].values * d.st.map(sy[c]).fillna(0).values
    js = jshare[y].values
    d['ind_jobs'] = np.where(np.isfinite(js), js * d.st.map(sy['ind']).fillna(0).values, d.ind)
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D['total'] = D[['res', 'com', 'ind', 'trn']].sum(axis=1)                 # industry placed by population
D['total_jobs'] = D[['res', 'com', 'ind_jobs', 'trn']].sum(axis=1)       # industry placed by jobs (main estimate)
D.to_parquet(os.path.join(PROC, 'county_demand_1960_2024.parquet'), index=False)

# ---- check 1: zone loads, 2019-2023 ----
mp = pd.read_csv(os.path.join(ZL, 'county_to_iso_or_city.csv'))
mp = mp[mp.iso.isin(['PJM', 'MISO', 'ERCOT', 'CAISO'])].copy(); mp['fips'] = mp.county_fips.astype(int).astype(str).str.zfill(5)
SHEET = {'PJM_ComEd': 'COMED', 'PJM_DAYTON': 'DAY', 'PJM_EKPC': 'EKPC PJM'}
mp['sheet'] = mp.zone.map(lambda z: SHEET.get(z, z if z.startswith('MISO') else (z.split('_', 1)[1].upper() if z.startswith('PJM') else z.split('_', 1)[1])))
zl = []
for iso in ['PJM', 'MISO', 'ERCOT', 'CAISO']:
    x = pd.ExcelFile(os.path.join(ZL, iso, '02_load_by_zone_and_class.xlsx'))
    for sh in x.sheet_names:
        t = x.parse(sh); tot = [c for c in t.columns if str(c).startswith('Total')][0]
        t = t[['Year', 'Residential (GWh)', 'Commercial (GWh)', 'Industrial (GWh)', tot]].copy()
        t.columns = ['year', 'res', 'com', 'ind', 'total']
        if t.total.isna().all(): t['total'] = t[['res', 'com', 'ind']].sum(axis=1)
        t['iso'] = iso; t['sheet'] = sh; zl.append(t)
Z = pd.concat(zl)
e = D[D.year.between(2000, 2023)].merge(mp[['fips', 'sheet', 'frac', 'iso']], on='fips')
for c in ['res', 'com', 'ind', 'ind_jobs', 'total', 'total_jobs']: e[c] = e[c] * e.frac
E = e.groupby(['iso', 'sheet', 'year'])[['res', 'com', 'ind', 'ind_jobs', 'total', 'total_jobs']].sum().reset_index()
V = Z[Z.year.between(2019, 2023) & (Z.total > 1000)].merge(E, on=['iso', 'sheet', 'year'], suffixes=('_rep', '_est'))
V.to_csv(os.path.join(OUT, 'validation_demand_zone_detail.csv'), index=False)
rows = []
for lab, rep, est in [('total, industry by jobs (main)', 'total_rep', 'total_jobs'), ('total, industry by population', 'total_rep', 'total_est'),
                      ('residential', 'res_rep', 'res_est'), ('commercial', 'com_rep', 'com_est'),
                      ('industrial, by jobs', 'ind_rep', 'ind_jobs'), ('industrial, by population', 'ind_rep', 'ind_est')]:
    m = (V[rep] > 0) & (V[est] > 0); v = V[m]
    shr = v[rep] / v.groupby('year')[rep].transform('sum'); she = v[est] / v.groupby('year')[est].transform('sum')
    rows.append(dict(estimate=lab, zones=v.sheet.nunique(), zone_years=len(v), log_corr=np.corrcoef(np.log(v[rep]), np.log(v[est]))[0, 1],
                     median_abs_error_pct=100 * (v[est] / v[rep] - 1).abs().median(), share_corr=np.corrcoef(shr, she)[0, 1]))
# the county-to-zone table splits a county by area, and the part outside the listed zones goes to no zone -> total with whole counties
w = D[D.year.between(2019, 2023)].merge(mp[['fips', 'sheet', 'iso', 'frac']], on='fips').sort_values('frac', ascending=False, kind='stable').drop_duplicates(['fips', 'year'])
w = Z[Z.year.between(2019, 2023) & (Z.total > 1000)].merge(w.groupby(['iso', 'sheet', 'year']).total_jobs.sum().reset_index(), on=['iso', 'sheet', 'year'])
sh = lambda c: w[c] / w.groupby('year')[c].transform('sum')
rows.append(dict(estimate='total, industry by jobs, whole counties', zones=w.sheet.nunique(), zone_years=len(w), log_corr=np.corrcoef(np.log(w.total), np.log(w.total_jobs))[0, 1],
                 median_abs_error_pct=100 * (w.total_jobs / w.total - 1).abs().median(), share_corr=np.corrcoef(sh('total'), sh('total_jobs'))[0, 1]))
print('estimate over reported load, all zones:', round(V.total_jobs.sum() / V.total_rep.sum(), 3), 'with area shares,', round(w.total_jobs.sum() / w.total.sum(), 3), 'with whole counties')
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'validation_demand_zone_loads.csv'), index=False)
print(R.round(3).to_string(index=False), '\n')

# ---- check 2: zone trends ----
rows, detail = [], []
# PJM from 2019: in the PJM workbook the zone totals step up between 2018 and 2019 while the workbook's own growth rates for 2019
# do not (they agree with the levels in every other year), so the change test starts after that break
for iso, y0 in [('CAISO', 2000), ('PJM', 2019)]:
    v = Z[(Z.iso == iso) & Z.year.between(y0, 2023)].merge(E, on=['iso', 'sheet', 'year'], suffixes=('_rep', '_est'))
    f0, f1 = v[v.year == y0].set_index('sheet'), v[v.year == 2023].set_index('sheet')
    for cls, rep, est in [('total', 'total_rep', 'total_jobs'), ('residential', 'res_rep', 'res_est'), ('commercial', 'com_rep', 'com_est'),
                          ('industrial', 'ind_rep', 'ind_jobs')]:
        ch_r = 100 * (f1[rep] / f0[rep] - 1); ch_e = 100 * (f1[est] / f0[est] - 1)
        rows.append(dict(iso=iso, years=f'{y0}-2023', cls=cls, zones=len(ch_r),
                         change_corr=np.corrcoef(ch_r, ch_e)[0, 1] if len(ch_r) > 3 else np.nan,
                         change_rank_corr=ch_r.rank().corr(ch_e.rank()) if len(ch_r) > 3 else np.nan,
                         change_rep_median_pct=ch_r.median(), change_est_median_pct=ch_e.median(),
                         change_rep_all_zones_pct=100 * (f1[rep].sum() / f0[rep].sum() - 1), change_est_all_zones_pct=100 * (f1[est].sum() / f0[est].sum() - 1)))
        if cls == 'total':
            detail.append(pd.DataFrame({'iso': iso, 'zone': ch_r.index, 'reported_change_pct': ch_r.values, 'estimated_change_pct': ch_e.values}))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'validation_demand_zone_trends.csv'), index=False)
pd.concat(detail).to_csv(os.path.join(OUT, 'validation_demand_zone_trends_detail.csv'), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False), '\n')
# the PJM correlation of change with each zone left out in turn
z = pd.concat(detail); z = z[z.iso == 'PJM']; r_all = np.corrcoef(z.reported_change_pct, z.estimated_change_pct)[0, 1]
loo = {zz: np.corrcoef(z[z.zone != zz].reported_change_pct, z[z.zone != zz].estimated_change_pct)[0, 1] for zz in z.zone}
lo = min(loo, key=loo.get)
pd.DataFrame([dict(zones=len(z), r_all=r_all, r_lowest_leaving_one_out=loo[lo], zone_left_out=lo, r_without_DOM=loo.get('DOM', np.nan))]).to_csv(
    os.path.join(OUT, 'validation_demand_zone_trends_loo.csv'), index=False)
# the workbook's own growth rates against the growth implied by its totals, for the zones of the change test:
# the two agree in every year from 2016 to 2023 except 2019, which is why the PJM change test starts in 2019
gf = []
x = pd.ExcelFile(os.path.join(ZL, 'PJM', '02_load_by_zone_and_class.xlsx'))
for sh in sorted(set(z.zone)):
    t = x.parse(sh)[['Year', 'Total (GWh)', 'Total YoY%']].dropna(subset=['Year']).set_index('Year').loc[2015:2023]
    gf.append(pd.DataFrame({'zone': sh, 'year': t.index, 'implied_pct': 100 * t['Total (GWh)'].pct_change().values,
                            'listed_pct': 100 * t['Total YoY%'].values}).dropna())
gf = pd.concat(gf); gf['difference_pct'] = gf.implied_pct - gf.listed_pct
gf.to_csv(os.path.join(OUT, 'validation_pjm_growth_field.csv'), index=False)
print(gf.groupby('year')[['implied_pct', 'listed_pct', 'difference_pct']].median().round(2).to_string(),
      '\nlargest difference outside 2019:', gf[gf.year != 2019].difference_pct.abs().max(), '\n')

# ---- check 3: rebuilt fleet vs SEDS net interstate flows ----
b = pd.read_csv(os.path.join(SEDS, 'use_all_btu.csv'))
def series(f, m): return f[f.MSN == m].set_index('State')[YRS].apply(pd.to_numeric, errors='coerce')
flow, sales, loss = series(b, 'ELISB'), series(b, 'ESTCB'), series(b, 'LOTCB'); sales_kwh = series(u, 'ESTCP')
ST = sorted(set(AB.values()))
need = (sales + loss).loc[ST]
g = pd.read_parquet(os.path.join(PROC, 'generators.parquet')); g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
fu = os.path.join(PROC, 'unit_output_estimates.parquet'); UO = pd.read_parquet(fu) if os.path.exists(fu) else None
rows = []
for y in [1970, 1980, 1990, 2000, 2010, 2020, 2024]:
    cap = operating(g, y).groupby('state').cap_mw.sum().reindex(ST).fillna(0)
    dem = sales_kwh.loc[ST, str(y)]
    surplus = cap / cap.sum() - dem / dem.sum(); nf = flow.loc[ST, str(y)] / need[str(y)].sum()
    keep = nf.abs() > 0.001
    r = dict(year=y, states=len(ST), sign_agreement=(np.sign(surplus) == np.sign(-nf))[keep].mean(),
             corr_surplus_vs_net_exports=np.corrcoef(surplus, -nf)[0, 1])
    # same with estimated output (03e) in place of nameplate
    if UO is not None:
        o = UO[UO.year == (2025 if y == 2024 else y)].groupby('state').gen.sum().reindex(ST).fillna(0); so = o / o.sum() - dem / dem.sum()
        r.update(sign_agreement_output=(np.sign(so) == np.sign(-nf))[keep].mean(), corr_output_surplus_vs_net_exports=np.corrcoef(so, -nf)[0, 1])
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(os.path.join(OUT, 'validation_state_flows.csv'), index=False)
print(F.round(3).to_string(index=False))
