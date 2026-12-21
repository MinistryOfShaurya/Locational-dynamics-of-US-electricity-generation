"""
Figures for 13_extensions (fig21-fig23) and the supplementary map atlas (figures/supp/S01-S12, S14, S15 and S20; S21 is drawn by 05d)

File names are fixed, figure_manifest.csv has each file's number in the paper and figures/supp/captions.json the
atlas captions. Maps are EPSG:5070 with one symbol scale (1,000 MW = 22 pt^2).
"""
import os, sys, warnings
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, ListedColormap
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from matplotlib import font_manager as _fm
for _f in __import__('glob').glob(os.path.join(FONTS, 'source-sans-3-latin-*.ttf')): _fm.fontManager.addfont(_f)

from figstyle import STYLE, W1, W15, W2, finish, save_all, ACCENT, ACCENT_LIGHT, CONTRAST, TEAL, OCHRE, PURPLE, INK, GREY, LIGHT, NEAR_FAR
plt.rcParams.update(STYLE)
SUPP = os.path.join(FIG, 'supp'); os.makedirs(SUPP, exist_ok=True)
SRC = 'Sources: EIA-860 (2025, 2013–24, 860A/B); Census 2020 urban areas. EPSG:5070.'
def save(fig, name, d=FIG, dpi=300):
    finish(fig, name); save_all(fig, os.path.join(d, name), vector=(d == FIG), dpi=dpi)

states = gpd.read_file(os.path.join(PROC, 'states_2020.gpkg')).to_crs(5070)
states = states[~states.STUSPS.isin(['AK', 'HI', 'PR'])]
ua = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')).to_crs(5070); ua = ua[ua.pop2020 >= 50000]
ua_s = ua.copy(); ua_s['geometry'] = ua_s.geometry.simplify(500)
g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & ~g.state.isin(['AK', 'HI', 'PR']) & g.cap_mw.gt(0)]
pm = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))
xy = gpd.GeoSeries(gpd.points_from_xy(pm.lon, pm.lat), crs=4326).to_crs(5070)
pm['x'] = xy.x.values; pm['y'] = xy.y.values
PXY = pm.set_index('plant_id')[['x', 'y', 'd_ua_km']]

def basemap(ax, ext=None, ua_on=True, lw=0.35):
    states.plot(ax=ax, color='#f4f2ef', edgecolor='#a9a39b', linewidth=lw, zorder=0)
    if ua_on: ua_s.plot(ax=ax, color='#d8d2ca', edgecolor='none', zorder=1)
    ax.set_axis_off()
    if ext is None: ax.set_xlim(-2.4e6, 2.27e6); ax.set_ylim(2.6e5, 3.2e6)
    else: ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3])
def scalebar(ax, km, ext=None):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    xs = x0 + 0.05 * (x1 - x0); ys = y0 + 0.05 * (y1 - y0)
    ax.plot([xs, xs + km * 1000], [ys, ys], color=INK, lw=1.6, solid_capstyle='butt', zorder=9)
    ax.text(xs + km * 500, ys + 0.015 * (y1 - y0), f'{km} km', ha='center', fontsize=6.5, zorder=9)
def north(ax):
    ax.annotate('N', xy=(0.96, 0.93), xytext=(0.96, 0.83), xycoords='axes fraction', ha='center', fontsize=7,
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8), zorder=9)
def size(mw, k=45.0): return np.clip(mw, 0, None) / k
def plants_at(y, fuels=None):
    st = operating(g, y)
    if fuels is not None: st = st[st.fuel.isin(fuels)]
    a = st.groupby(['plant_id', 'fuel'], as_index=False).cap_mw.sum().rename(columns={'cap_mw': 'cap'})
    a = a.join(PXY, on='plant_id').dropna(subset=['x'])
    return a.sort_values('cap', ascending=False)
def draw_plants(ax, a, k=45.0, alpha=0.7, color=None):
    for fu in FUELS:
        s = a[a.fuel == fu]
        if len(s): ax.scatter(s.x, s.y, s=size(s.cap, k), c=color or FUEL_COLOR[fu], alpha=alpha, linewidths=0.2, edgecolors='white', zorder=3)
def fuel_legend(ax, fuels=FUELS, loc='lower right', k=45.0, sizes=(100, 1000, 3000), **kw):
    h = [Line2D([], [], marker='o', ls='', color=FUEL_COLOR[f], label=FUEL_LABEL[f], markersize=5) for f in fuels]
    h += [plt.scatter([], [], s=size(m, k), color='#999', alpha=0.6, label=f'{m:,} MW') for m in sizes]
    ax.legend(handles=h, loc=loc, fontsize=6, ncol=1, labelspacing=0.9, **kw)

res = pd.read_csv(os.path.join(OUT, 'c1_capacity_weighted_metrics.csv'))
# =====================================================================================================  MAIN FIGS
# ---- fig21 plants minus residents ----
R = pd.read_csv(os.path.join(OUT, 'c1_relative_shift.csv'))
fig, axes = plt.subplots(1, 2, figsize=(W2, 3.0))
ax = axes[0]
for grp, col, lab in [('all', INK, 'Capacity, all fuels'), ('all_ex_hydro', ACCENT, 'Capacity, excluding hydro')]:
    s = R[R.group == grp]; ax.plot(s.year, s.cap_d_ua, color=col, marker='o', ms=3, lw=1.5, label=lab)
s = R[R.group == 'all']; ax.plot(s.year, s.pop_d_ua, color=CONTRAST, marker='s', ms=3, lw=1.5, ls='--', label='Population (same census year; 2020 for 2025)')
ax.axvline(1970, color=GREY, lw=0.7, ls=':'); ax.set_ylabel('Mean distance to nearest 2020\nurban area (km)'); ax.set_ylim(0, None)
ax.legend(loc='lower left', fontsize=6.5, labelspacing=0.35); ax.set_title('a  Capacity vs population', loc='left')
ax = axes[1]
for grp, col, lab in [('all', INK, 'All fuels'), ('all_ex_hydro', ACCENT, 'Excluding hydro')]:
    s = R[(R.group == grp) & (R.year >= 1970)]; ax.plot(s.year, s.relative_shift_since_1970, color=col, marker='o', ms=3, lw=1.5, label=lab)
ax.axhline(0, color=GREY, lw=0.7); ax.set_ylabel('Relative shift since 1970 (km)\n= Δ capacity distance − Δ population distance')
ax.legend(loc='upper left', fontsize=6.8); ax.set_title('b  Relative shift', loc='left')
ax.text(0.98, 0.075, '2025 uses the 2020 population', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.3, color='#555')
fig.tight_layout(); save(fig, 'fig21_relative_shift')

# ---- fig22 CDF capacity vs population, 1970 vs 2025 ----
cp = pd.read_csv(os.path.join(PROC, 'county_pop_1950_2020.csv'), dtype={'fips': str})
cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
cen['fips'] = cen.STATEFP + cen.COUNTYFP
cp = cp.merge(cen[['fips', 'LATITUDE', 'LONGITUDE']], on='fips').query("state_fips not in [2, 15, 72]")
cpg = gpd.GeoDataFrame(cp, geometry=gpd.points_from_xy(cp.LONGITUDE, cp.LATITUDE), crs=4326).to_crs(5070)
j = gpd.sjoin_nearest(cpg[['fips', 'geometry']], ua_s[['UACE', 'geometry']], distance_col='dkm').drop_duplicates('fips')
cp['d_ua_km'] = cp.fips.map(j.set_index('fips').dkm / 1000)
def wcdf(x, w):
    # counties with no population in a census year get zero weight
    x = np.asarray(x, float); w = np.nan_to_num(np.asarray(w, float)); m = np.isfinite(x)
    o = np.argsort(x[m]); c = np.cumsum(w[m][o]) / w[m].sum()
    assert abs(c[-1] - 1) < 1e-9; return x[m][o], c
fig, axes = plt.subplots(1, 2, figsize=(W2, 3.0), sharey=True)
for ax, ex, ttl in [(axes[0], False, 'a  All capacity'), (axes[1], True, 'b  Excluding hydro')]:
    for y, ls in [(1970, '--'), (2025, '-')]:
        a = plants_at(y); a = a[a.fuel != 'hydro'] if ex else a
        xx, cc = wcdf(a.d_ua_km.values, a.cap.values); ax.plot(xx, cc, color=ACCENT, ls=ls, lw=1.5, label=f'Capacity {y}')
        py = min(y, 2020); xx, cc = wcdf(cp.d_ua_km.values, cp[f'pop{py}'].values)
        ax.plot(xx, cc, color=CONTRAST, ls=ls, lw=1.2, label=f'Population {py}')
    ax.set_xscale('symlog', linthresh=1); ax.set_xlim(0, 400); ax.set_xticks([0, 1, 5, 10, 25, 50, 100, 200, 400]); ax.set_xticklabels(['0', '1', '5', '10', '25', '50', '100', '200', '400'])
    ax.set_xlabel('Distance to nearest urban area (km)\nlinear scale to 1 km, logarithmic beyond'); ax.set_title(ttl, loc='left')
axes[0].set_ylabel('Cumulative share of capacity or residents'); axes[0].legend(fontsize=6.8, loc='lower right')
fig.text(0.01, -0.03, 'The 1970 population lay slightly farther from urban areas than the 2020 population. Population at county population-weighted centroids (CenPop 2020); counties\n'
         'inside an urban area have distance 0; the six counties created after 1970 carry no 1970 population.', fontsize=6, color='#555')
fig.tight_layout(); save(fig, 'fig22_cdf_capacity_population')

# ---- fig23 plants vs people (Shapley) ----
P = pd.read_csv(os.path.join(OUT, 'c1_plants_vs_people.csv'))
P = P[P.group.isin(['all', 'all_ex_hydro']) & (P.y0 >= 1970)]          # 1970 is the baseline, the 1950 fleet is the least complete
P = P.assign(_o=P.y1 - P.y0 + (P.y0 == 1990) * 0.5).sort_values(['group', '_o'])          # 1970-1990, 1990-2020, 1970-2020 within each group
fig, ax = plt.subplots(figsize=(W2, 2.9))
lab = [f"{r.group.replace('all_ex_hydro', 'Excluding hydro').replace('all', 'All fuels')}\n{r.y0}–{r.y1}" for r in P.itertuples()]
xx = np.arange(len(P)); a_ = P.fleet_change.values * 100; b_ = P.population_redistribution.values * 100          # Shapley averages, a_ + b_ = total change
ax.bar(xx, a_, 0.55, color=ACCENT, label='Fleet change: openings and retirements (Shapley term)', edgecolor='white', linewidth=0.6)
ax.bar(xx, b_, 0.55, bottom=np.where(np.sign(b_) == np.sign(a_), a_, 0), color=CONTRAST, label='Population redistribution (Shapley term)', edgecolor='white', linewidth=0.6)
for x_, t_ in zip(xx, P.change.values * 100):
    ax.text(x_, t_ - 0.015, f'{t_:.2f}'.replace('-', '−'), ha='center', va='top', fontsize=6.5, color=INK)
ax.axhline(0, color=GREY, lw=0.7); ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylim(min(P.change.min() * 100 - 0.1, ax.get_ylim()[0]), 0.02)
ax.set_ylabel('Change in share of US population\nwithin 50 km of the average MW (percentage points)'); ax.legend(fontsize=6.5, loc='lower left')
fig.tight_layout(); save(fig, 'fig23_plants_vs_people')

print('main figs done')

# =====================================================================================================  SUPPLEMENT
SUPP_CAP = []
def cap(name, text): SUPP_CAP.append(dict(file=name + '.png', cap=text))
# ---- S01-S06 per-fuel decade small multiples ----
yrs = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2025]
for i, fu in enumerate(['coal', 'gas', 'nuclear', 'hydro', 'wind', 'solar']):
    fig, axes = plt.subplots(3, 3, figsize=(W2, 5.4)); axes = axes.ravel()
    for ax, y in zip(axes, yrs):
        basemap(ax, lw=0.25); a = plants_at(y, [fu])
        if len(a): ax.scatter(a.x, a.y, s=size(a.cap), c=FUEL_COLOR[fu], alpha=0.7, linewidths=0.2, edgecolors='white', zorder=3)
        r = res[(res.kind == 'stock') & (res.fuel == fu) & (res.year == y)]
        t = f'{a.cap.sum() / 1000:,.1f} GW' + (f' · {r.d_ua.iloc[0]:.0f} km' if len(r) and a.cap.sum() > 500 else '')
        ax.set_title(str(y), loc='left', fontsize=8.5); ax.text(0.99, 1.02, t, transform=ax.transAxes, ha='right', va='bottom', fontsize=6, color='#444')
    hs = [plt.scatter([], [], s=size(m), color=FUEL_COLOR[fu], alpha=0.6, label=f'{m:,} MW') for m in (100, 1000, 3000)]
    fig.legend(handles=hs, loc='lower center', ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1)); n = f'S{i + 1:02d}_decades_{fu}'; save(fig, n, SUPP, 220)
    cap(n, f'{FUEL_LABEL[fu]}: operating capacity in each benchmark year, 1950–2025. Circles sized by plant capacity of that fuel (same scale in every panel and in every supplementary national map). Grey: 2020 urban areas ≥50k. Panel labels give operating GW and capacity-weighted mean distance to the nearest urban area (shown when ≥0.5 GW).')

# ---- S07-S12 regional close-ups ----
def ll_ext(w, s, e, n):
    b = gpd.GeoSeries(gpd.points_from_xy([w, e, w, e], [s, s, n, n]), crs=4326).to_crs(5070)
    return (b.x.min(), b.y.min(), b.x.max(), b.y.max())
REG = [('NE_corridor', 'Northeast corridor (Boston–Washington)', (-78.5, 37.8, -69.8, 43.2), 50, None, 'Older urban coal/oil/gas plants inside the corridor retire; new gas and offshore-wind projects sit at its edges.'),
       ('Chicago_OhioValley', 'Chicago and the Ohio Valley coal belt', (-91.5, 36.8, -79.5, 43.0), 100, None, 'The 1970 coal fleet clusters on rivers and near Chicago, Cincinnati, Pittsburgh; by 2025 much of the urban coal has closed while gas and wind fill in.'),
       ('Texas', 'Texas', (-106.7, 25.8, -93.5, 36.6), 100, None, 'Gas plants near Houston and Dallas; West Texas and Panhandle wind, and solar in the Permian and around San Antonio, add capacity far from cities.'),
       ('California', 'California', (-124.5, 32.4, -114.0, 42.0), 100, None, 'Coastal gas and oil plants near Los Angeles and the Bay Area retire; utility solar fills the Central Valley and Mojave.'),
       ('Plains_wind', 'Great Plains wind belt (Kansas–Dakotas)', (-104.5, 36.5, -94.0, 49.0), 100, ['wind', 'coal', 'gas', 'gas_peaker'], 'Wind capacity sits tens to hundreds of kilometres from urban areas.'),
       ('Southeast_solar', 'Southeast (Georgia–Carolinas–Florida)', (-87.8, 25.0, -75.3, 36.7), 100, None, 'Nuclear and coal on rivers and coasts; solar since 2015 mostly in rural counties.')]
for i, (key, title, bb, km, fuels, note) in enumerate(REG):
    ext = ll_ext(*bb); kk = 15.0
    asp = (ext[3] - ext[1]) / (ext[2] - ext[0]); fig, axes = plt.subplots(1, 2, figsize=(W2, min(3.0 * asp + 0.7, 8.5)))
    for ax, y in zip(axes, [1970, 2025]):
        basemap(ax, ext, lw=0.5); a = plants_at(y, fuels)
        a = a[(a.x > ext[0]) & (a.x < ext[2]) & (a.y > ext[1]) & (a.y < ext[3])]
        draw_plants(ax, a, k=kk); ax.set_title(f'{y}   ({a.cap.sum() / 1000:,.0f} GW in frame)', loc='left', fontsize=8.5)
        scalebar(ax, km); north(ax)
        for r in ua[ua.pop2020 > 400000].itertuples():
            c = r.geometry.representative_point()
            if ext[0] < c.x < ext[2] and ext[1] < c.y < ext[3]: ax.text(c.x, c.y, r.NAME.split('--')[0].split(',')[0], fontsize=5, color='#555', ha='center', zorder=6)
    fl = fuels or [f for f in FUELS if f in set(plants_at(2025).fuel)]
    fuel_legend(axes[1], fl, loc='center left', k=kk, sizes=(50, 500, 2000), bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(); n = f'S{7 + i:02d}_closeup_{key}'; save(fig, n, SUPP, 220)
    cap(n, f'{title}: operating capacity by fuel in 1970 and 2025. {note} Symbol scale is larger than in national maps (1,000 MW = 67 pt²) and identical in both panels. Grey: 2020 urban areas ≥50k; labels: urban areas >400k.')

# ---- S14 distance-band maps ----
bands = [0, 0.001, 10, 25, 50, 100, 1e4]; blab = ['inside UA', '0–10 km', '10–25', '25–50', '50–100', '>100 km']
bcol = NEAR_FAR
fig, axes = plt.subplots(1, 2, figsize=(W2, 3.3))
for ax, y in zip(axes, [1970, 2025]):
    basemap(ax, lw=0.25); a = plants_at(y); a = a[a.fuel != 'hydro'].groupby('plant_id', as_index=False).agg(cap=('cap', 'sum'), x=('x', 'first'), y=('y', 'first'), d=('d_ua_km', 'first'))
    b = np.digitize(a.d, bands[1:-1], right=False)
    for k in range(6):
        s = a[b == k]; ax.scatter(s.x, s.y, s=size(s.cap), c=bcol[k], alpha=0.75, linewidths=0.2, edgecolors='white', zorder=3)
    sh = [a.cap[b == k].sum() / a.cap.sum() for k in range(6)]
    ax.set_title(str(y), loc='left', fontsize=10, fontweight='bold')
    ax.text(0.5, -0.03, 'Share of capacity: ' + ', '.join(f'{l} {v:.0%}' for l, v in zip(['inside', '0–10 km', '10–25'], sh[:3])) + '\n' + ', '.join(f'{l} {v:.0%}' for l, v in zip(['25–50', '50–100', '>100 km'], sh[3:])), transform=ax.transAxes, ha='center', va='top', fontsize=7, color='#333', linespacing=1.15)
fig.tight_layout(rect=(0, 0.2, 1, 1))
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=c, label=l, markersize=6) for c, l in zip(bcol, ['inside urban area', '0–10 km', '10–25 km', '25–50 km', '50–100 km', '>100 km'])],
           loc='lower center', ncol=6, fontsize=8, title='Distance from plant to nearest 2020 urban area (≥50,000 people)', title_fontsize=8, bbox_to_anchor=(0.5, -0.03))
save(fig, 'S14_distance_bands', SUPP, 220)
cap('S14_distance_bands', 'Plants excluding hydro coloured by distance band to the nearest 2020 urban area (≥50k). Shares of capacity by band are given under each map. The share inside or within 10 km of an urban area falls between 1970 and 2025, and the share beyond 50 km rises.')

# ---- S15 2025 fleet by opening decade ----
st = operating(g, 2025).copy(); st['dec'] = (st.open_year // 10 * 10).clip(1940, 2020)
a = st.groupby('plant_id').apply(lambda d: pd.Series({'cap': d.cap_mw.sum(), 'dec': np.average(d.dec, weights=d.cap_mw)})).reset_index().join(PXY, on='plant_id').dropna(subset=['x'])
cm = plt.get_cmap('viridis_r', 9)
fig, ax = plt.subplots(figsize=(W2, 4.4)); basemap(ax)
sc = ax.scatter(a.x, a.y, s=size(a.cap), c=a.dec, cmap=cm, vmin=1935, vmax=2025, alpha=0.75, linewidths=0.2, edgecolors='white', zorder=3)
cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01); cb.set_label('Capacity-weighted opening decade', fontsize=7); cb.ax.tick_params(labelsize=6)
scalebar(ax, 500); ax.set_title('Operating fleet 2025 by opening decade', loc='left')
fig.tight_layout(); save(fig, 'S15_fleet2025_by_vintage', SUPP, 220)
cap('S15_fleet2025_by_vintage', 'Plants operating in 2025 coloured by the capacity-weighted opening decade of their units. Older capacity (yellow) is located in and near the older industrial cities, whereas post-2010 capacity (purple) is spread across the Plains, Texas, the Southwest and the rural Southeast.')

# ---- S20 county density change ----
cnt = gpd.read_file(os.path.join(PROC, 'counties_2020.gpkg')).to_crs(5070)
fcol = [c for c in cnt.columns if c.lower() in ('geoid', 'fips')][0]
cnt = cnt.merge(cp[['fips', 'pop1970', 'pop2020']], left_on=fcol, right_on='fips', how='inner')
cnt['geometry'] = cnt.geometry.simplify(1500)
cnt['chg'] = np.log(cnt.pop2020.clip(lower=1) / cnt.pop1970.clip(lower=1))
fig, ax = plt.subplots(figsize=(W2, 4.4))
cn = BoundaryNorm([-5, -0.4, -0.15, 0, 0.15, 0.4, 0.8, 5], 7); cmp = ListedColormap(['#7a3b00', '#c47a2c', '#ecc58b', '#d4e6d0', '#8cc38a', '#3d8f4e', '#0b5226'])
cnt.plot(ax=ax, column='chg', cmap=cmp, norm=cn, lw=0, zorder=0); states.boundary.plot(ax=ax, color='white', lw=0.4, zorder=1)
a = plants_at(2025); a = a[(a.fuel != 'hydro') & (a.cap >= 100)]
ax.scatter(a.x, a.y, s=size(a.cap), facecolor='none', edgecolor='#222', lw=0.3, zorder=3)
ax.set_axis_off(); ax.set_xlim(-2.4e6, 2.27e6); ax.set_ylim(2.6e5, 3.2e6)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=cn, cmap=cmp), ax=ax, shrink=0.55, pad=0.01, ticks=[-0.4, -0.15, 0, 0.15, 0.4, 0.8]); cb.set_label('Log ratio of population, 2020 to 1970', fontsize=7); cb.ax.tick_params(labelsize=6)
fig.tight_layout(); save(fig, 'S20_county_pop_change', SUPP, 220)
cap('S20_county_pop_change', 'County population change 1970–2020 (2020 counties, with the counties created after 1970 left blank) with 2025 plants ≥100 MW excluding hydro (open circles). Population grew in the Sun Belt metros and suburbs and fell across the rural Plains and Appalachia, where much new wind capacity and the remaining coal capacity are located. This redistribution is the population term of the plants-versus-people split.')

import json; json.dump(SUPP_CAP, open(os.path.join(SUPP, 'captions.json'), 'w'), indent=1)
print('supp figs', len(SUPP_CAP))
