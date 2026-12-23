"""
Tests of the shared helpers and of the generator joins.
Run from the project folder:   python -m pytest tests   (or: python tests/test_common.py)
One test reads data_processed/unit_panel.parquet and is skipped when 01_build_plants.py has not been run.
"""
import ast, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT_DIR = os.path.dirname(HERE)
sys.path.insert(0, ROOT_DIR)
import common as C


def build_helpers():
    """The small functions at the top of 01_build_plants.py, without running the script."""
    src = open(os.path.join(ROOT_DIR, '01_build_plants.py'), encoding='utf-8').read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ('fuel_class', 'norm_gen', 'raw_gen', 'keep_apart'))
            or (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') in ('COAL', 'GAS', 'OIL', 'NUC') for t in n.targets))]
    ns = {'re': __import__('re'), 'np': np, 'pd': pd}
    exec(compile(ast.Module(body=keep, type_ignores=[]), '01_build_plants.py', 'exec'), ns)
    return ns


# ---- distances ----
def test_nearest_km_one_degree_of_latitude():
    t = C.tree([40.0], [-100.0])
    d, i = C.nearest_km(t, [41.0], [-100.0])
    assert abs(d[0, 0] - 111.195) < 0.01 and i[0, 0] == 0

def test_nearest_km_zero_at_the_same_point():
    t = C.tree([35.0, 45.0], [-90.0, -80.0])
    d, i = C.nearest_km(t, [45.0], [-80.0])
    assert d[0, 0] < 1e-9 and i[0, 0] == 1

def test_radius_sum_counts_points_inside_the_radius():
    t = C.tree([40.0, 40.5, 42.0], [-100.0, -100.0, -100.0])
    s = C.radius_sum(t, [1.0, 2.0, 4.0], [40.0], [-100.0], 60.0)   # 40.5 N is 55.6 km away, 42 N is 222 km away
    assert s[0] == 3.0


# ---- weighted median ----
def test_wmedian_equal_weights():
    assert C.wmedian([3, 1, 2], [1, 1, 1]) == 2

def test_wmedian_heavy_weight_wins():
    assert C.wmedian([1, 2, 3], [3, 1, 1]) == 1

def test_wmedian_drops_missing_values_and_zero_weights():
    assert C.wmedian([np.nan, 5, 7, 100], [10, 1, 1, 0]) == 5
    assert np.isnan(C.wmedian([np.nan], [1]))


# ---- operating fleet ----
def fleet():
    return pd.DataFrame({'status_class': ['operable', 'retired', 'retired', 'proposed', 'operable'],
                         'open_year': [1960, 1950, 1950, 2020, 1990], 'retire_year': [np.nan, 1980, 1990, np.nan, np.nan],
                         'fuel': ['coal'] * 5, 'cap_mw': [100.0, 50, 50, 10, 20]})

def test_operating_counts_a_unit_in_its_opening_year_and_not_in_its_retirement_year():
    g = fleet()
    assert C.operating(g, 1980).cap_mw.sum() == 150    # unit 2 retired in 1980 is out, unit 3 is in
    assert C.operating(g, 1990).cap_mw.sum() == 120    # unit 3 retired in 1990 is out, unit 5 opened in 1990 is in

def test_operating_never_counts_proposed_units():
    assert C.operating(fleet(), 2025).cap_mw.sum() == 120


# ---- queue resource class ----
TMAP = {'Solar': 'solar', 'Wind': 'wind', 'Battery': 'storage', 'Gas': 'gas', 'Solar+Battery': 'solar+storage'}

def test_queue_class_listed_types_and_hybrids():
    out = C.queue_class(['Solar', 'Solar+Battery', 'Solar+Wind+Battery', 'Gas+Battery', 'Other', 'nan'], TMAP).tolist()
    assert out == ['solar', 'solar+storage', 'solar', 'gas', 'other', 'other']


# ---- fuel class and generator IDs (01_build_plants.py) ----
def test_fuel_class():
    H = build_helpers(); f = H['fuel_class']
    assert f('BIT', 'ST') == 'coal' and f('NG', 'CT') == 'gas' and f('NG', 'GT') == 'gas_peaker'
    assert f('WAT', 'HY') == 'hydro' and f('WAT', 'PS') == 'storage' and f('WH', 'CA') == 'gas'
    assert f('SUN', 'PV') == 'solar' and f('WND', 'WT') == 'wind' and f('NUC', 'ST') == 'nuclear' and f('XYZ', '') == 'other'

def test_generator_ids_lose_leading_zeros_but_clashes_are_kept_apart():
    H = build_helpers()
    assert H['norm_gen'](' 01 ') == '1' and H['norm_gen']('0') == '0' and H['norm_gen'](3.0) == '3'
    o = pd.DataFrame({'plant_id': [1, 1, 2], 'gen_id_raw': ['01', '1', '01']})
    o['gen_id'] = o.gen_id_raw.map(H['norm_gen'])
    o = H['keep_apart'](o)
    assert o.gen_id.tolist() == ['01', '1', '1']    # one file lists 01 and 1 at plant 1: two units


# ---- joins ----
def test_a_joined_unit_is_never_listed_twice_in_one_file():
    """Rule 1 of 01_build_plants.py may join two generator IDs only if no EIA file lists both (the fault fixed in
    the join rule). Each unit then has one plant code and generator ID per file year."""
    f = os.path.join(ROOT_DIR, 'data_processed', 'unit_panel.parquet')
    if not os.path.exists(f):
        try:
            import pytest; pytest.skip('run 01_build_plants.py first')
        except ImportError:
            print('needs 01_build_plants.py to have run'); return 'skipped'
    p = pd.read_parquet(f, columns=['unit_id', 'obs_year', 'plant_id', 'gen_id'])
    n = p.drop_duplicates().groupby(['unit_id', 'obs_year']).size()
    assert (n == 1).all(), n[n > 1].head()


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    skipped = 0
    for t in tests:
        try: r = t()
        except BaseException as e:
            if type(e).__name__ != 'Skipped': raise
            r = 'skipped'
        skipped += r == 'skipped'; print('skipped' if r == 'skipped' else 'ok', t.__name__)
    print(len(tests) - skipped, 'tests passed,', skipped, 'skipped')
