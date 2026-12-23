"""
Each year's fleet against the urban land of that same year, in place of the 2020 urban areas

(1) Census urbanized areas of 1990-2020
(2) HISDAC-US built-up footprints, 1950-2015. A 1 km cell is urban when at least T of the land within 2.5 km is
    built up and its patch is at least A km2. T and A are fitted to the 2010 urbanized areas.
(3) Centres of the 2020 urban areas and of each year's patches, edges of 2020 areas over one million
Distance to a footprint is approximate (nearest cell centre less 500 m), the exact distance is compared in
results/validation_raster_distance.csv
Needs data_raw/hisdac/BUA/BUA_<year>.tif and data_raw/socio/urban_areas/ua99_d90_shp.zip, ua99_d00_shp.zip
"""
import os, sys, zipfile, tempfile
import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio import features
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__)); from common import *

g = pd.read_parquet(os.path.join(PROC, 'generators.parquet'))
g = g[g.lat.notna() & g.cap_mw.gt(0) & ~g.state.isin(['AK', 'HI'])]
pl = pd.read_parquet(os.path.join(PROC, 'plant_geometry_metrics.parquet'))[['plant_id', 'lat', 'lon', 'd_ua_km']]
pts = gpd.GeoSeries(gpd.points_from_xy(pl.lon, pl.lat), crs=4326).to_crs(5070)
px, py_ = pts.x.values, pts.y.values

# ============ (1) Census urbanized areas of each census ============
def old_ua(zname, shp):
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(os.path.join(RAW, 'socio', 'urban_areas', zname)).extractall(td)
        u = gpd.read_file(os.path.join(td, shp))
    return u.set_crs(4269, allow_override=True)
ua90 = old_ua('ua99_d90_shp.zip', 'ua99_d90.shp')            # 1990 urbanized areas (all are >= 50,000 by definition)
ua00 = old_ua('ua99_d00_shp.zip', 'ua99_d00.shp')            # 2000 urbanized areas and urban clusters
ua00 = ua00[ua00.LSAD.astype(str) == '75']                       # urbanized areas (>= 50,000); 76 = urban clusters
ua10 = gpd.read_file(os.path.join(PROC, 'urban_areas_2010.gpkg'))
ua10 = ua10[ua10['type'].astype(str).str.contains('Urbanized', case=False, na=False)] if 'type' in ua10 else ua10
ua20 = gpd.read_file(os.path.join(PROC, 'urban_areas_2020.gpkg')); ua20 = ua20[ua20.pop2020 >= 50000]
CENSUS = {1990: ua90, 2000: ua00, 2010: ua10, 2020: ua20}
for y, u in CENSUS.items():
    u = u.to_crs(5070); u = u[~u.geometry.is_empty & u.geometry.notna()]
    uu = u.geometry.buffer(0).union_all()
    pl[f'd_census_{y}'] = pts.distance(uu).values / 1000.0
    print(f'Census urbanized areas {y}: {len(u)} polygons, {uu.area / 1e6:,.0f} km2')

# ============ (2) HISDAC-US built-up footprints ============
BUA = os.path.join(RAW, 'hisdac', 'BUA'); K = 4          # 4 x 4 cells of 250 m = 1 km
def built_share(y):
    with rasterio.open(os.path.join(BUA, f'BUA_{y}.tif')) as r:
        a = (r.read(1) == 1); tr = r.transform
    h, w = (a.shape[0] // K) * K, (a.shape[1] // K) * K
    f = a[:h, :w].reshape(h // K, K, w // K, K).mean(axis=(1, 3)).astype('float32')
    return f, tr * tr.scale(K, K)
def footprint(f, T, A, centres=False):
    dens = ndimage.uniform_filter(f, size=5, mode='constant')          # share built up within about 2.5 km
    lab, n = ndimage.label(dens >= T, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    keep = size >= A; keep[0] = False
    if not centres: return keep[lab]
    ids = np.nonzero(keep)[0]
    return keep[lab], np.array(ndimage.center_of_mass(keep[lab], lab, ids))   # (row, col) centre of each patch
f10, tr1 = built_share(2010)
# calibration target = the 2010 Census urbanized areas on the same 1 km grid
ua10_r = features.rasterize([(geom, 1) for geom in ua10.to_crs(5070).geometry], out_shape=f10.shape, transform=tr1, fill=0, dtype='uint8').astype(bool)
cal = []
for T in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    for A in (25, 50, 100, 200):
        fp = footprint(f10, T, A); tp = (fp & ua10_r).sum()
        cal.append(dict(T=T, A_km2=A, footprint_km2=int(fp.sum()), census_ua_km2=int(ua10_r.sum()), precision=tp / fp.sum(), recall=tp / ua10_r.sum(),
                        f1=2 * tp / (fp.sum() + ua10_r.sum())))
cal = pd.DataFrame(cal); best = cal.sort_values('f1', ascending=False).iloc[0]; T, A = float(best['T']), int(best.A_km2)
cal['chosen'] = (cal['T'] == T) & (cal.A_km2 == A); cal.to_csv(os.path.join(OUT, 'c1_footprint_calibration.csv'), index=False)
print(cal.round(3).to_string(index=False)); print(f'chosen: built share >= {T} within 2.5 km, patch >= {A} km2')

HALF = 500.0  # half the width of a 1 km cell (m)
def exact_cell_distance(cx, cy, tree, d_centre):
    """Exact distance (m) from each plant to the nearest square cell (side 2 * HALF); every centre within
    (sqrt(2) - 1) * HALF = 207.1 m of the nearest centre is tried."""
    near = tree.query_ball_point(np.c_[px, py_], r=d_centre + (np.sqrt(2) - 1) * HALF + 0.1)
    out = np.empty(len(px))
    for i, idx in enumerate(near):
        dx = np.maximum(np.abs(cx[idx] - px[i]) - HALF, 0); dy = np.maximum(np.abs(cy[idx] - py_[i]) - HALF, 0)
        out[i] = np.hypot(dx, dy).min()
    return out

HY = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2015]
area, npatch, exact_km = {}, {}, {}
for y in HY:
    f, tr = (f10, tr1) if y == 2010 else built_share(y)
    fp, cen = footprint(f, T, A, centres=True); area[y] = int(fp.sum()); npatch[y] = len(cen)
    r, c = np.nonzero(fp); x, yy = rasterio.transform.xy(tr, r, c, offset='center')
    cells = cKDTree(np.c_[x, yy]); d, _ = cells.query(np.c_[px, py_])
    # approximate distance to occupied cells = nearest centre minus half a cell width
    pl[f'd_built_{y}'] = np.maximum(d - 500.0, 0) / 1000.0
    exact_km[y] = exact_cell_distance(np.asarray(x), np.asarray(yy), cells, d) / 1000.0
    cx, cy = rasterio.transform.xy(tr, cen[:, 0], cen[:, 1], offset='center')
    pl[f'd_builtcentre_{y}'] = cKDTree(np.c_[cx, cy]).query(np.c_[px, py_])[0] / 1000.0
    fp5 = footprint(f, 0.5, A); r, c = np.nonzero(fp5); x, yy = rasterio.transform.xy(tr, r, c, offset='center')
    pl[f'd_built5_{y}'] = np.maximum(cKDTree(np.c_[x, yy]).query(np.c_[px, py_])[0] - 500.0, 0) / 1000.0   # same approximation
    print(f'built-up footprint {y}: {area[y]:,} km2 in {npatch[y]} patches (T = 0.5: {int(fp5.sum()):,} km2)')
# calibration repeated for each census that has urbanized-area polygons, and the distance under it
calY = []
for y, u in [(1990, ua90), (2000, ua00), (2010, ua10)]:
    f, tr = (f10, tr1) if y == 2010 else built_share(y)
    tgt = features.rasterize([(geom, 1) for geom in u.to_crs(5070).geometry if geom is not None and not geom.is_empty], out_shape=f.shape, transform=tr, fill=0, dtype='uint8').astype(bool)
    bestf = None
    for T_ in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        for A_ in (25, 50, 100, 200):
            fp = footprint(f, T_, A_); tp = (fp & tgt).sum(); f1 = 2 * tp / (fp.sum() + tgt.sum())
            calY.append(dict(year=y, T=T_, A_km2=A_, footprint_km2=int(fp.sum()), census_ua_km2=int(tgt.sum()), precision=tp / fp.sum(), recall=tp / tgt.sum(), f1=f1))
            if bestf is None or f1 > bestf[0]: bestf = (f1, T_, A_, fp)
    r, c = np.nonzero(bestf[3]); x, yy = rasterio.transform.xy(tr, r, c, offset='center')
    pl[f'd_builtcal_{y}'] = np.maximum(cKDTree(np.c_[x, yy]).query(np.c_[px, py_])[0] - 500.0, 0) / 1000.0   # same approximation
    print(f'{y}: best rule T = {bestf[1]}, A = {bestf[2]} km2, F1 = {bestf[0]:.3f}, footprint {int(bestf[3].sum()):,} km2 against {int(tgt.sum()):,} km2 of urbanized areas')
calY = pd.DataFrame(calY); calY['best'] = calY.f1 == calY.groupby('year').f1.transform('max'); calY.to_csv(os.path.join(OUT, 'c1_footprint_calibration_by_year.csv'), index=False)
# centres and large cities of the fixed 2020 map
u20 = ua20.to_crs(5070)
pl['d_centre_2020'] = cKDTree(np.c_[u20.geometry.centroid.x, u20.geometry.centroid.y]).query(np.c_[px, py_])[0] / 1000.0
pl['d_ua1m_km'] = pts.distance(u20[u20.pop2020 >= 1e6].geometry.buffer(0).union_all()).values / 1000.0
print('2020 urban areas of at least 1 million:', int((u20.pop2020 >= 1e6).sum()))
pl.to_parquet(os.path.join(PROC, 'plant_footprint_distances.parquet'), index=False)

# ============ other built-up rules: share and patch size varied together, and the urban land of 1970 held fixed ============
Gq = g.merge(pl[['plant_id']].assign(k=np.arange(len(pl))), on='plant_id'); OPS = {y: operating(Gq, y) for y in (1970, 1990, 2010, 2025)}
SH = {y: (f10 if y == 2010 else built_share(y)[0]) for y in (1970, 1990, 2010, 2015)}
DENS = {y: ndimage.uniform_filter(f, size=5, mode='constant') for y, f in SH.items()}; rows = []
def plant_km(keep):
    r, c = np.nonzero(keep); x, yy = rasterio.transform.xy(tr1, r, c, offset='center')
    return np.maximum(cKDTree(np.c_[x, yy]).query(np.c_[px, py_])[0] - 500.0, 0) / 1000.0
for T_ in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    LAB = {y: ndimage.label(DENS[y] >= T_, structure=np.ones((3, 3)))[0] for y in DENS}
    for A_ in (5, 10, 25, 50, 100, 200):
        km = {}
        for y, lab in LAB.items():
            keep = np.bincount(lab.ravel()) >= A_; keep[0] = False; km[y] = keep[lab]
        fp = km[2010]; f1 = 2 * (fp & ua10_r).sum() / (fp.sum() + ua10_r.sum()); km = {y: plant_km(k) for y, k in km.items()}
        m = lambda fleet, land: float(np.average(km[land][OPS[fleet].k], weights=OPS[fleet].cap_mw))
        rows.append(dict(T=T_, patch_km2=A_, f1_2010=f1, km_1970=m(1970, 1970), km_1990=m(1990, 1990), km_2010=m(2010, 2010), km_2025=m(2025, 2015), change_1970_2025=m(2025, 2015) - m(1970, 1970),
                         change_1990_2010=m(2010, 2010) - m(1990, 1990), km_2025_land_of_1970=m(2025, 1970), change_1970_2025_land_of_1970=m(2025, 1970) - m(1970, 1970)))
PR = pd.DataFrame(rows); PR.to_csv(os.path.join(OUT, 'c1_footprint_patch_size.csv'), index=False); print(PR.round(3).to_string(index=False))

# ============ series ============
G = g.merge(pl.drop(columns=['lat', 'lon']), on='plant_id')
FU = ['coal', 'gas', 'gas_peaker', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
GROUPS = [('all', FU), ('all_ex_hydro', [f for f in FU if f != 'hydro']), ('fossil', ['coal', 'gas', 'gas_peaker', 'oil'])]
def built_year(y): return min(y, 2015)
def census_year(y): return min(max((y // 10) * 10, 1990), 2020)
rows, Fy = [], []
for y in YEARS:
    st = operating(G, y)
    cols = {'fixed 2020 urban areas (main series)': 'd_ua_km', 'built-up footprint of the same year (HISDAC-US)': f'd_built_{built_year(y)}',
            'built-up footprint fixed at 2010 (HISDAC-US)': 'd_built_2010',
            'built-up footprint of the same year, wider definition (HISDAC-US, T = 0.5)': f'd_built5_{built_year(y)}',
            'centres of the fixed 2020 urban areas': 'd_centre_2020', 'centres of the built-up patches of the same year (HISDAC-US)': f'd_builtcentre_{built_year(y)}',
            'fixed 2020 urban areas of at least 1 million people': 'd_ua1m_km'}
    if y >= 1990: cols['Census urbanized areas of the same census'] = f'd_census_{census_year(y)}'
    if y in (1990, 2000, 2010): cols['built-up footprint of the same year, rule fitted to that census (HISDAC-US)'] = f'd_builtcal_{y}'
    if y >= 1990: cols['Census urbanized areas fixed at 2010'] = 'd_census_2010'
    for name, col in cols.items():
        for grp, fl in GROUPS:
            s = st[st.fuel.isin(fl)]; w = s.cap_mw
            rows.append(dict(year=y, footprint=name, footprint_year=(2020 if '2020' in name else 2010 if 'fixed at 2010' in name else y if 'fitted' in name else built_year(y) if 'HISDAC' in name else census_year(y)),
                             group=grp, gw=w.sum() / 1000, mean_km=np.average(s[col], weights=w), median_km=wmedian(s[col], w),
                             share_within_25km=np.average(s[col] <= 25, weights=w), share_inside=np.average(s[col] <= 0, weights=w)))
        tot = st.cap_mw.sum()
        for f in FU:
            s = st[st.fuel == f]
            if len(s): Fy.append(dict(year=y, footprint=name, fuel=f, share=s.cap_mw.sum() / tot, d=np.average(s[col], weights=s.cap_mw)))
S = pd.DataFrame(rows); S['urban_area_km2'] = S.footprint_year.map(area).where(S.footprint.str.contains('HISDAC') & ~S.footprint.str.contains('T = 0.5|fitted'))
S['urban_patches'] = S.footprint_year.map(npatch).where(S.footprint.str.contains('HISDAC') & ~S.footprint.str.contains('T = 0.5|fitted'))
S.to_csv(os.path.join(OUT, 'c1_same_year_footprints.csv'), index=False)
Fy = pd.DataFrame(Fy)

# ============ fuel mix vs within-fuel siting, under each footprint ============
def kitagawa(F, y0, y1):
    a = F[F.year == y0].set_index('fuel'); b = F[F.year == y1].set_index('fuel'); fu = sorted(set(a.index) | set(b.index))
    s0 = a.share.reindex(fu).fillna(0); s1 = b.share.reindex(fu).fillna(0)
    d0 = a.d.reindex(fu).where(s0 >= 0.001); d1 = b.d.reindex(fu).where(s1 >= 0.001)  # under 0.1% of capacity -> counted as absent
    d0 = d0.fillna(d1); d1 = d1.fillna(d0)
    return (s0 * d0).sum(), (s1 * d1).sum(), ((s1 - s0) * (d0 + d1) / 2).sum(), ((d1 - d0) * (s0 + s1) / 2).sum()
D = []
for name, F in Fy.groupby('footprint'):
    for y0, y1 in [(1950, 2025), (1970, 2025), (1970, 2010), (1990, 2020), (1990, 2025)]:
        if y0 not in set(F.year) or y1 not in set(F.year): continue
        t0, t1, mix, within = kitagawa(F, y0, y1)
        D.append(dict(footprint=name, y0=y0, y1=y1, mean0_km=t0, mean1_km=t1, change_km=t1 - t0, fuel_mix_km=mix, within_fuel_km=within,
                      fuel_mix_share=mix / (t1 - t0) if t1 != t0 else np.nan))
D = pd.DataFrame(D); D.to_csv(os.path.join(OUT, 'c1_same_year_decomposition.csv'), index=False)

# ============ cell-centre approximation vs the exact distance to the square cells ============
X = g.merge(pl[['plant_id'] + [f'd_built_{y}' for y in HY]].assign(**{f'd_exact_{y}': exact_km[y] for y in HY}), on='plant_id')
chk = []
for y in YEARS:
    st = operating(X, y); w = st.cap_mw; a = st[f'd_built_{built_year(y)}']; e = st[f'd_exact_{built_year(y)}']
    chk.append(dict(year=y, footprint_year=built_year(y), gw=w.sum() / 1000, mean_km_approximate=np.average(a, weights=w), mean_km_exact=np.average(e, weights=w),
                    difference_km=np.average(a - e, weights=w), largest_plant_difference_km=(a - e).max(), smallest_plant_difference_km=(a - e).min(),
                    share_inside_approximate=np.average(a <= 0, weights=w), share_inside_exact=np.average(e <= 0, weights=w)))
chk = pd.DataFrame(chk); chk.to_csv(os.path.join(OUT, 'validation_raster_distance.csv'), index=False)
pd.set_option('display.width', 250)
print(S[S.group == 'all'].pivot(index='year', columns='footprint', values='mean_km').round(1).to_string())
print(S[S.group == 'all_ex_hydro'].pivot(index='year', columns='footprint', values='mean_km').round(1).to_string())
print(S[S.group == 'all'].pivot(index='year', columns='footprint', values='share_within_25km').round(3).to_string())
print(D.round(2).to_string(index=False))
print(chk.round(4).to_string(index=False))
