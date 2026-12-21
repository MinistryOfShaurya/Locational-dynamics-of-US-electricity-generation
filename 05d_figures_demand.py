"""
Figures for the demand-weighted measures

fig27  distance to demand, estimated vs reported zone loads
S21    PJM zone trends
"""
import os, sys, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
for f in glob.glob(os.path.join(FONTS, 'source-sans-3-latin-*.ttf')): fm.fontManager.addfont(f)
from figstyle import STYLE, W1, W15, W2, finish, save_all, ACCENT, ACCENT_LIGHT, CONTRAST, TEAL, OCHRE, PURPLE, INK, GREY, LIGHT, NEAR_FAR
plt.rcParams.update(STYLE)
ISO_COL = {'PJM': ACCENT, 'MISO': TEAL, 'CAISO': OCHRE}
SUPP = os.path.join(FIG, 'supp'); os.makedirs(SUPP, exist_ok=True)
R = lambda f: pd.read_csv(os.path.join(OUT, f))

def save(fig, name, d=FIG):
    finish(fig, name); save_all(fig, os.path.join(d, name), vector=(d == FIG))

# ============ fig27: distance to electricity demand ============
M, Z, V = R('c1_demand_weighted_metrics.csv'), R('validation_demand_zone_detail.csv'), R('validation_demand_zone_loads.csv')
fig, ax = plt.subplots(1, 2, figsize=(W2, 3.3), gridspec_kw={'width_ratios': [1.2, 1]})
for w, c, lab, lw in [('population', INK, 'Population', 2.0), ('demand, industry by jobs', ACCENT, 'Total electricity demand', 2.0),
                      ('commercial', OCHRE, 'Commercial demand', 1.1), ('industrial', TEAL, 'Industrial demand', 1.1)]:
    d = M[M.weight == w]
    ax[0].plot(d.year, d.relative_shift_since_1970, '-o', color=c, lw=lw, ms=2.8, label=lab)
    ax[0].annotate(f'{d.relative_shift_since_1970.iloc[-1]:.1f}', (d.year.iloc[-1], d.relative_shift_since_1970.iloc[-1]),
                   xytext=(4, 0), textcoords='offset points', va='center', fontsize=7, color=c)
ax[0].axhline(0, color=GREY, lw=0.7); ax[0].set_xlim(1966, 2031); ax[0].set_xticks(range(1970, 2030, 10))
ax[0].set_ylabel('Relative shift since 1970 (km)')
ax[0].set_title('a  Relative shift by weighting variable', loc='left'); ax[0].legend(fontsize=7.5, loc='upper left')
for iso, c in ISO_COL.items():
    d = Z[Z.iso == iso]
    ax[1].scatter(d.total_rep / 1000, d.total_jobs / 1000, s=14, color=c, alpha=0.8, linewidths=0.3, edgecolors='white', label=iso)
lim = (5, 300)
ax[1].plot(lim, lim, color=GREY, lw=0.8, ls='--'); ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
for axis in (ax[1].xaxis, ax[1].yaxis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')); axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].set_xticks([10, 30, 100, 300]); ax[1].set_yticks([10, 30, 100, 300])
ax[1].set_xlabel('Reported zone load (TWh)'); ax[1].set_ylabel('Estimated zone demand (TWh)')
v = V.iloc[0]; _r = Z.total_jobs / Z.total_rep          # estimate divided by reported load, per zone-year
_ek = Z[Z.sheet.str.startswith('EKPC')]
ax[1].annotate('EKPC', (_ek.total_rep.max() / 1000, _ek.total_jobs.max() / 1000), xytext=(-4, 4), textcoords='offset points', ha='right', va='bottom', fontsize=6.5, color='#333')
ax[1].text(0.97, 0.04, f'{int(v.zone_years)} zone-years\nr (log) = {v.log_corr:.2f}\nmedian error {v.median_abs_error_pct:.0f}%\nestimate ÷ reported {_r.min():.2f}–{_r.max():.2f}',
           transform=ax[1].transAxes, ha='right', va='bottom', fontsize=7.2, color='#333')
ax[1].set_title('b  Validation of the demand estimate', loc='left'); ax[1].legend(fontsize=7.2, loc='upper left', handletextpad=0.2)
fig.tight_layout()
fig.text(0.01, -0.15, 'Relative shift: change since 1970 in the capacity-weighted distance to the nearest 2020 urban area (≥50,000) minus the change in the\n'
         'weighted mean distance of population or demand. Demand: state retail sales by class (EIA SEDS) shared to counties by population; industrial sales\n'
         'by manufacturing and mining employment (County Business Patterns). (b) Annual zone loads, 2019–2023 (Feng and You, MIT); dashed line 1:1;\n'
         'the points well above the line are the East Kentucky (EKPC) zone, whose counties are assigned to it whole.',
         fontsize=6.5, color='#444')
save(fig, 'fig27_distance_to_demand')

# ============ S21: change in PJM zone loads, reported vs estimated ============
T = R('validation_demand_zone_trends_detail.csv'); T = T[T.iso == 'PJM']
s = R('validation_demand_zone_trends.csv'); s = s[(s.iso == 'PJM') & (s.cls == 'total')].iloc[0]; YRS = s.years.replace('-', '–')
fig, ax = plt.subplots(figsize=(W1 * 1.3, 3.9))
ax.scatter(T.reported_change_pct, T.estimated_change_pct, s=22, color=ACCENT, alpha=0.85, linewidths=0.4, edgecolors='white')
# label the zone that grew most and the two at each end of the reported change, offset away from their neighbours
lab = T.set_index('zone').reported_change_pct.sort_values(); LABEL = list(dict.fromkeys(list(lab.index[:2]) + list(lab.index[-2:])))
for _, r in T[T.zone.isin(LABEL)].iterrows():
    right = r.reported_change_pct < lab.median()
    ax.annotate(r.zone.replace(' PJM', ''), (r.reported_change_pct, r.estimated_change_pct), xytext=(5 if right else -5, 3), textcoords='offset points',
                fontsize=7, color='#444', ha='left' if right else 'right')
v = np.r_[T.reported_change_pct, T.estimated_change_pct]; lim = (np.floor(v.min() / 5) * 5 - 2, np.ceil(v.max() / 5) * 5 + 2)
ax.plot(lim, lim, color=GREY, lw=0.8, ls='--'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(f'Reported change in zone load, {YRS} (%)'); ax.set_ylabel(f'Estimated change in zone demand, {YRS} (%)')
ax.text(0.97, 0.04, f'{int(s.zones)} zones\nr = {s.change_corr:.2f}, rank r = {s.change_rank_corr:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5)
save(fig, 'S21_zone_trends_pjm', SUPP)
below = int((T.estimated_change_pct < T.reported_change_pct).sum()); top = T.loc[T.reported_change_pct.idxmax()]
cap_file = os.path.join(SUPP, 'captions.json')
caps = json.load(open(cap_file)) if os.path.exists(cap_file) else []
caps = [c for c in caps if c['file'] != 'S21_zone_trends_pjm.png'] + [{'file': 'S21_zone_trends_pjm.png', 'cap':
        f'Reported (Feng and You, MIT) against estimated change in annual load for the PJM transmission zones, {YRS}; dashed line 1:1. '
        f'{top.zone.replace(" PJM", "")} had the largest reported change ({top.reported_change_pct:+.1f}%; estimated {top.estimated_change_pct:+.1f}%). '
        f'The estimate lies below the reported change in {below} of {int(s.zones)} zones.'}]
json.dump(caps, open(cap_file, 'w'), indent=1)
print('written: fig27_distance_to_demand, supp/S21_zone_trends_pjm')
