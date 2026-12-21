"""
Intervals for the changes between benchmark years

Plants are resampled with replacement (2,000 draws, same draw in both years). The fleet is close to a full count,
an interval shows how much a change depends on which plants are in it.

Output: results/c1_change_intervals.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from common import *

B = 2000
g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))
FPF = os.path.join(PROC, 'plant_footprint_distances.parquet'); HAVE_FP = os.path.exists(FPF)  # written by 03d (needs the HISDAC-US rasters)
if not HAVE_FP: print('plant_footprint_distances.parquet not found (03d has not run): intervals for the same-year urban land are left out')
else: check_footprint_file(FPF, pl)
fp = pd.read_parquet(FPF).drop(columns=['lat', 'lon', 'd_ua_km']) if HAVE_FP else pl[['plant_id']]
U = pd.read_parquet(os.path.join(PROC, 'unit_output_estimates.parquet'))[['unit_id', 'year', 'gen_state']]
G = g.merge(pl, on='plant_id', suffixes=('', '_p')).merge(fp, on='plant_id')
pid = np.sort(G.plant_id.unique()); n = len(pid); pos = pd.Series(np.arange(n), index=pid)
rng = np.random.default_rng(2025)
C = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)      # draws x plants

def popy(y): return min(max(1950, (y // 10) * 10), 2020)
def builty(y): return min((y // 10) * 10 if y < 2015 else 2015, 2015)
def censy(y): return min(max((y // 10) * 10, 1990), 2010)
METRICS = {'distance to 2020 urban areas, km': lambda y: 'd_ua_km', 'distance to same-year built-up urban land, km': lambda y: f'd_built_{builty(y)}',
           'distance to the Census urbanized areas of the same census, km': lambda y: f'd_census_{censy(y)}',
           'share of US population within 50 km, %': lambda y: f'pop50_{popy(y)}'}
CENSUS_ONLY = 'distance to the Census urbanized areas of the same census, km'   # 1990 to 2010 only: the 2020 areas follow new criteria
if not HAVE_FP: METRICS.pop('distance to same-year built-up urban land, km'); METRICS.pop(CENSUS_ONLY)
GROUPS = {'all': FUELS, 'all_ex_hydro': [f for f in FUELS if f != 'hydro'], 'fossil': ['coal', 'gas', 'gas_peaker', 'oil']}
WEIGHTS = {'capacity': 'cap_mw', 'output (state-fuel-year capacity factor)': 'gen_state'}

_S = {}
def stock(y):
    if y not in _S: _S[y] = operating(G, y).merge(U[U.year == y][['unit_id', 'gen_state']], on='unit_id', how='left').fillna({'gen_state': 0.0})
    return _S[y]

def sums(st, wcol, vcol):
    """Per-plant sum of weights and of weight x value, on the common plant index."""
    i = pos[st.plant_id.values].values; w = st[wcol].values
    return np.bincount(i, weights=w, minlength=n), np.bincount(i, weights=w * st[vcol].values, minlength=n)

def draws(st, wcol, vcol):
    W, X = sums(st, wcol, vcol); return X.sum() / W.sum(), (C @ X) / (C @ W)

def kit(s0, s1, d0, d1):
    """Within-fuel part of the change. Arrays are fuels x draws (or fuels x 1). A fuel under 0.1% of the weight counts as absent"""
    d0 = np.where(s0 >= 0.001, d0, np.nan); d1 = np.where(s1 >= 0.001, d1, np.nan)
    d0 = np.where(np.isnan(d0), d1, d0); d1 = np.where(np.isnan(d1), d0, d1); d0 = np.nan_to_num(d0); d1 = np.nan_to_num(d1)
    return ((d1 - d0) * (s0 + s1) / 2).sum(0)

def fuel_tables(st, wcol, vcol):
    Wf, Xf = zip(*[sums(st[st.fuel == f], wcol, vcol) for f in FUELS]); Wf = np.stack(Wf); Xf = np.stack(Xf)
    wb = Wf @ C.T; xb = Xf @ C.T                                             # fuels x draws
    with np.errstate(invalid='ignore', divide='ignore'):
        s = Wf.sum(1, keepdims=True) / Wf.sum(); d = Xf.sum(1, keepdims=True) / Wf.sum(1, keepdims=True)
        return s, d, wb / wb.sum(0), xb / wb

def ci(a): return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
rows = []
for y0, y1 in [(1950, 2025), (1970, 2025), (1970, 1990), (1990, 2010), (2010, 2025), (2005, 2025)]:
    a, b = stock(y0), stock(y1)
    for wname, wcol in WEIGHTS.items():
        for grp, fl in GROUPS.items():
            for mname, col in METRICS.items():
                if mname == CENSUS_ONLY and not (1990 <= y0 and y1 <= 2010): continue
                k = 100.0 if '%' in mname else 1.0
                e0, b0 = draws(a[a.fuel.isin(fl)], wcol, col(y0)); e1, b1 = draws(b[b.fuel.isin(fl)], wcol, col(y1))
                lo, hi = ci((b1 - b0) * k); l0, h0 = ci(b0 * k); l1, h1 = ci(b1 * k)
                r = dict(y0=y0, y1=y1, weight=wname, group=grp, metric=mname, value0=e0 * k, value0_lo=l0, value0_hi=h0, value1=e1 * k, value1_lo=l1, value1_hi=h1,
                         change=(e1 - e0) * k, change_lo=lo, change_hi=hi, share_of_draws_with_opposite_sign=float(np.mean(np.sign(b1 - b0) != np.sign(e1 - e0))))
                if grp == 'all' and mname.startswith('distance to 2020'):
                    s0, d0, sb0, db0 = fuel_tables(a, wcol, col(y0)); s1, d1, sb1, db1 = fuel_tables(b, wcol, col(y1))
                    w = float(kit(s0, s1, d0, d1)[0]); wb = kit(sb0, sb1, db0, db1); wl, wh = ci(wb); sl, sh = ci(wb / (b1 - b0))
                    r.update(within_fuel=w, within_fuel_lo=wl, within_fuel_hi=wh, within_share=w / (e1 - e0), within_share_lo=sl, within_share_hi=sh)
                rows.append(r)
    print(y0, y1, 'done', flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'c1_change_intervals.csv'), index=False)
pd.set_option('display.width', 250)
q = R[R.group == 'all']
print(q[['y0', 'y1', 'weight', 'metric', 'value0', 'value1', 'change', 'change_lo', 'change_hi', 'within_fuel', 'within_fuel_lo', 'within_fuel_hi', 'within_share', 'within_share_lo', 'within_share_hi']]
      .assign(weight=q.weight.str[:8], metric=q.metric.str[:34]).round(2).to_string(index=False))
