"""
Rebuilt nameplate capacity vs EIA net summer capacity (Monthly Energy Review Table 7.7a, 1949-2024)
for fossil, hydro and nuclear, with and without the 1990s backfill.
Nameplate runs 5-10% above net summer capacity -> a ratio well below 1.05 means missing units.
Also the headline distance without backfilled units, and the non-utility units operating in 1970.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
mer = pd.read_csv(os.path.join(RAW, 'mer_t0707a.csv'))
mer = mer[mer.YYYYMM % 100 == 13].assign(year=lambda d: d.YYYYMM // 100, v=lambda d: pd.to_numeric(d.Value, errors='coerce'))
mp = mer.pivot_table(index='year', columns='Description', values='v') * 1000  # MW
mp.columns = [c.split(',')[0].strip() for c in mp.columns]
grp = {'fossil': ['coal', 'gas', 'gas_peaker', 'oil'], 'hydro': ['hydro'], 'nuclear': ['nuclear'], 'coal': ['coal']}
mcol = {'fossil': 'Fossil Fuels', 'hydro': 'Conventional Hydroelectric Power', 'nuclear': 'Nuclear Electric Power', 'coal': 'Coal'}
rows = []
for y in range(1950, 2025):
    st = operating(g, y)
    for k, fl in grp.items():
        # before 1989 EIA's conventional hydro includes pumped storage
        s = st[st.fuel.isin(fl + ['storage'] if k == 'hydro' and y < 1989 else fl)]
        rec = dict(year=y, group=k, recon_mw=s.cap_mw.sum(), recon_no_backfill_mw=s[~s.backfilled].cap_mw.sum(),
                   eia_summer_mw=mp.loc[y, mcol[k]] if y in mp.index else np.nan)
        rows.append(rec)
r = pd.DataFrame(rows)
r['ratio'] = r.recon_mw / r.eia_summer_mw
r['ratio_no_backfill'] = r.recon_no_backfill_mw / r.eia_summer_mw
r.to_csv(os.path.join(OUT, 'validation_capacity_vs_eia.csv'), index=False)
print(r[r.year.isin(YEARS + [2024])].pivot(index='year', columns='group', values=['ratio', 'ratio_no_backfill']).round(2))

# ============ like with like before 1989, and what a shortfall would do to the headline ============
# EIA's series is utilities only through 1988 and all sectors from 1989. Before 1989 only the units known from
# the utility files (EIA-860A 1990-1997) are compared, with the 1988 ratio as the benchmark for full coverage
util = g.first_obs.le(1997) | g.source.astype(str).str.startswith('EIA-860A')
pm = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'd_ua_km']]
gd = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])].merge(pm, on='plant_id')
FOS = grp['fossil']; rows = []
for y in range(1950, 2025):
    st = operating(g, y); f = st[st.fuel.isin(FOS)]; e = mp.loc[y, 'Fossil Fuels']
    rows.append(dict(year=y, eia_series='electric utilities' if y < 1989 else 'all sectors', eia_summer_mw=e, recon_all_mw=f.cap_mw.sum(),
                     recon_utility_files_mw=f[util.reindex(f.index)].cap_mw.sum()))
c = pd.DataFrame(rows); c['like_for_like_ratio'] = np.where(c.year < 1989, c.recon_utility_files_mw, c.recon_all_mw) / c.eia_summer_mw
b_util = float(c.loc[c.year == 1988, 'like_for_like_ratio'].iloc[0]); post = c[c.year >= 1989].like_for_like_ratio
c['benchmark'] = np.where(c.year < 1989, b_util, post.median()); c['shortfall'] = (1 - c.like_for_like_ratio / c.benchmark).clip(lower=0)
d25 = np.average(operating(gd, 2025).d_ua_km, weights=operating(gd, 2025).cap_mw)
for y in YEARS:
    s = operating(gd, y); bf = s[s.backfilled]
    if not len(bf): continue
    d = np.average(s.d_ua_km, weights=s.cap_mw); dbf = np.average(bf.d_ua_km, weights=bf.cap_mw)
    sf = float(c.loc[c.year == min(y, 2024), 'shortfall'].iloc[0])   # share of full coverage that is missing, sf / (1 - sf) of what is there
    sh = sf / (1 - sf) * s[s.fuel.isin(FOS)].cap_mw.sum() / s.cap_mw.sum()  # missing fossil capacity as share of the whole fleet
    c.loc[c.year == y, ['distance_km', 'distance_backfilled_units_km', 'distance_if_missing_like_backfilled_km']] = [d, dbf, (d + sh * dbf) / (1 + sh)]
c.to_csv(os.path.join(OUT, 'validation_coverage_like_for_like.csv'), index=False)
print(f'benchmark ratio: utilities 1988 = {b_util:.3f}; all sectors 1989-2024 = {post.min():.3f} to {post.max():.3f}')
print(c[c.year.isin(YEARS + [1988, 1989])].round(3).to_string(index=False))
# ============ non-utility units operating in 1970 ============
pm2 = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'd_ua_km', 'in_ua']]
gu = g.assign(utility=util)
gu = gu[gu.lat.notna() & gu.cap_mw.gt(0) & ~gu.state.isin(['AK', 'HI'])].merge(pm2, on='plant_id')
s = operating(gu, 1970); gw = s.cap_mw.sum() / 1000; d0 = np.average(s.d_ua_km, weights=s.cap_mw)
rows = []
for lab, x in [('utility', s[s.utility]), ('non-utility', s[~s.utility])]:
    w = x.cap_mw
    rows.append(dict(group=lab, gw=w.sum() / 1000, mean_d_ua_km=np.average(x.d_ua_km, weights=w), share_in_ua=w[x.in_ua == 1].sum() / w.sum()))
nu = pd.DataFrame(rows)
dn = float(nu.loc[nu.group == 'non-utility', 'mean_d_ua_km'].iloc[0])
nu['change_1970_mean_per_10gw_km'] = (gw * d0 + 10 * dn) / (gw + 10) - d0  # what 10 GW of uncounted capacity at the non-utility mean does to the 1970 mean
nu.to_csv(os.path.join(OUT, 'validation_nonutility_1970.csv'), index=False)
print(nu.round(3).to_string(index=False))
