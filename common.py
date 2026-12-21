"""
Shared helpers: paths, fuel labels/colours, great-circle nearest-neighbour and radius queries.
"""
import os, numpy as np, pandas as pd
from sklearn.neighbors import BallTree

import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, ROOT_PATH, RAW, PROC, FIG, OUT, FONTS
R_EARTH = 6371.0088

FUELS = ['coal', 'gas', 'gas_peaker', 'oil', 'nuclear', 'hydro', 'wind', 'solar', 'storage', 'other']
FUEL_LABEL = {'coal': 'Coal', 'gas': 'Gas (CC/steam)', 'gas_peaker': 'Gas peakers (CT/IC)', 'oil': 'Oil',
              'nuclear': 'Nuclear', 'hydro': 'Hydro', 'wind': 'Wind', 'solar': 'Solar', 'storage': 'Storage',
              'other': 'Other (bio/geo/waste)'}
# Colour-blind-aware, muted, fixed per fuel across every figure
FUEL_COLOR = {'coal': '#3b3b3b', 'gas': '#c0782b', 'gas_peaker': '#d98ca6', 'oil': '#7b2588', 'nuclear': '#d02943',
              'hydro': '#2f6fa7', 'wind': '#3aa876', 'solar': '#e0b020', 'storage': '#46acfc', 'other': '#9a9a9a'}
YEARS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2025]

def tree(lat, lon):
    return BallTree(np.radians(np.c_[lat, lon]), metric='haversine')

def nearest_km(t, lat, lon, k=1):
    d, i = t.query(np.radians(np.c_[lat, lon]), k=k)
    return d * R_EARTH, i

def radius_sum(t, weights, lat, lon, r_km):
    """Sum of weights of tree points within r_km of each query point."""
    ind = t.query_radius(np.radians(np.c_[lat, lon]), r=r_km / R_EARTH)
    w = np.asarray(weights)
    return np.array([w[i].sum() for i in ind])

def gravity(t, weights, lat, lon, sigma_km=50.0, cutoff_km=300.0):
    ind, dist = t.query_radius(np.radians(np.c_[lat, lon]), r=cutoff_km / R_EARTH, return_distance=True)
    w = np.asarray(weights)
    return np.array([(w[i] * np.exp(-d * R_EARTH / sigma_km)).sum() for i, d in zip(ind, dist)])

_PANEL = {}
def at_year(g, year):
    """Fuel class and nameplate of each unit as listed in the EIA file nearest to `year` (a tie goes to the earlier
    file); before 1990 the first listing is used."""
    f = os.path.join(PROC, 'unit_panel.parquet')
    if 'unit_id' not in g.columns: return g
    if not os.path.exists(f):
        raise FileNotFoundError(f'{f} is missing: run 01_build_plants.py first (it writes the fuel class and nameplate of each unit by file year)')
    if 'p' not in _PANEL: _PANEL['p'] = pd.read_parquet(f, columns=['unit_id', 'obs_year', 'fuel', 'cap_mw'])
    if year not in _PANEL:
        p = _PANEL['p']
        q = p.assign(d=(p.obs_year - year).abs() + 0.5 * (p.obs_year > year)).sort_values('d', kind='stable')
        _PANEL[year] = q.groupby('unit_id').agg(fuel=('fuel', 'first'), cap_mw=('cap_mw', 'first'))   # first non-missing value
    v = _PANEL[year]; g = g.copy()
    g['fuel'] = g.unit_id.map(v.fuel).fillna(g.fuel); g['cap_mw'] = g.unit_id.map(v.cap_mw).fillna(g.cap_mw)
    return g

def queue_class(types, tmap):
    """Resource class of each queue request from its listed type; a hybrid type not in `tmap` takes the class of its
    first resource (Solar+Wind+Battery as solar), and anything else is 'other'."""
    t = pd.Series(types).astype(str)
    return t.map(tmap).fillna(t.str.split('+').str[0].str.strip().map(tmap)).fillna('other')

def operating(g, year, as_listed=True):
    """Units operating at end of `year`, with the fuel class and nameplate listed nearest to that year
    (as_listed=False keeps each unit's latest fuel class and nameplate)."""
    oy = g.open_year; ry = g.retire_year
    live = g.status_class.isin(['operable', 'retired']) & (oy <= year) & (ry.isna() | (ry > year))
    return at_year(g[live], year) if as_listed else g[live]

def wmedian(x, w):
    """Weighted median: the smallest value at which the cumulative weight reaches half the total (exact weights)."""
    x = np.asarray(x, float); w = np.asarray(w, float); m = np.isfinite(x) & (w > 0)
    if not m.any(): return np.nan
    o = np.argsort(x[m], kind='stable'); c = np.cumsum(w[m][o])
    return x[m][o][np.searchsorted(c, 0.5 * c[-1])]

def wmean_ci(x, w, groups=None, n_boot=500, seed=1):
    """Weighted mean with percentile bootstrap CI, resampling clusters (plants) if groups given."""
    x = np.asarray(x, float); w = np.asarray(w, float); m = np.isfinite(x) & (w > 0)
    x, w = x[m], w[m]
    if len(x) == 0: return np.nan, np.nan, np.nan
    est = np.average(x, weights=w)
    rng = np.random.default_rng(seed)
    if groups is None:
        bs = [np.average(x[s], weights=w[s]) for s in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    else:
        gr = np.asarray(groups)[m]; u, inv = np.unique(gr, return_inverse=True)
        sx = np.bincount(inv, weights=x * w); sw = np.bincount(inv, weights=w)
        bs = []
        for _ in range(n_boot):
            s = rng.integers(0, len(u), len(u)); bs.append(sx[s].sum() / sw[s].sum())
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def check_footprint_file(path, plants):
    """Stop if the footprint distances written by 03d were computed for other plants or coordinates than `plants`."""
    fp = pd.read_parquet(path, columns=['plant_id', 'lat', 'lon']).set_index('plant_id')
    same = (len(fp) == len(plants) and fp.index.isin(plants.plant_id).all()
            and np.array_equal(fp.reindex(plants.plant_id)[['lat', 'lon']].values, plants[['lat', 'lon']].values))
    if not same:
        raise SystemExit(f'{path} was written for a different set of plants or coordinates. '
                         'Run 03d_same_year_footprints.py again, or delete the file to leave the same-year columns empty.')
