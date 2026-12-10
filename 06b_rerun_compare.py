"""
Compare the result tables of a re-run with those of an earlier run

Usage:
    python 06b_rerun_compare.py <earlier_results_dir> [--rtol 1e-9] [--atol 1e-10]
    python 06b_rerun_compare.py --selftest

Cells are compared as written ('001' and '1' differ, empty differs from 'NA'). The tolerance applies to decimal
columns only. Exit status 1 unless every table is identical or within tolerance.
Not compared: validation_rerun.csv, run_inputs.csv (compared on its own), validation_figure_captions.csv
c1_supply_demand_by_fuel.csv can differ between machines, the least-distance assignment is not unique.
Writes results/validation_rerun.csv and results/rerun_check.json (both are in .gitignore)
"""
import os, sys, json, glob, argparse, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# tables that describe a run, left out of the comparison
SKIP = {'validation_rerun.csv', 'run_inputs.csv', 'validation_figure_captions.csv'}
# a plainly written number. Codes like '001' or '+5' do not qualify
WHOLE = r'-?(?:0|[1-9]\d*)'
NUMBER = r'-?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|-?inf|nan'


def read_raw(path):
    """Read a CSV with every cell as the text in the file; an empty cell is the empty string."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)


def kind(*columns):
    """'whole' if every non-empty cell is a whole number, 'decimal' if every one is a number, otherwise 'text'."""
    cells = pd.concat(columns)
    cells = cells[cells != '']
    if len(cells) == 0 or not cells.str.fullmatch(NUMBER).all():
        return 'text'
    return 'whole' if cells.str.fullmatch(WHOLE).all() else 'decimal'


def compare(f_old, f_new, rtol, atol):
    """Return (status, detail, largest numeric difference) for one pair of files."""
    x, y = read_raw(f_old), read_raw(f_new)
    if list(x.columns) != list(y.columns):
        return 'different', f'columns differ: {sorted(set(x.columns) ^ set(y.columns)) or "order"}', np.nan
    if len(x) != len(y):
        return 'different', f'{len(x)} vs {len(y)} rows', np.nan
    worst, exact, notes = 0.0, True, []
    for i, c in enumerate(x.columns):
        u, v = x.iloc[:, i], y.iloc[:, i]
        if (u == v).all():
            continue
        empty_u, empty_v = (u == '').to_numpy(), (v == '').to_numpy()
        if (empty_u != empty_v).any():
            return 'different', f'empty cells differ in {c} ({int((empty_u != empty_v).sum())} cells)', np.nan
        k = kind(u, v)
        if k != 'decimal':
            what = 'text differs' if k == 'text' else 'whole numbers differ'
            return 'different', f'{what} in {c} ({int((u != v).sum())} cells)', np.nan
        p, q = u[~empty_u].astype(float).to_numpy(), v[~empty_v].astype(float).to_numpy()
        both_nan = np.isnan(p) & np.isnan(q)
        if (np.isnan(p) != np.isnan(q)).any():
            return 'different', f'nan on one side only in {c}', np.nan
        exact = False  # text differs, even if the values turn out equal (1.0 and 1)
        with np.errstate(invalid='ignore'):
            d = np.abs(p - q)[~both_nan]
        d = np.where(np.isnan(d), np.inf, d)            # inf against a finite number, or +inf against -inf
        worst = max(worst, float(d.max()))
        if not np.all(d <= atol + rtol * np.abs(q[~both_nan])):
            notes.append(f'{c}: max diff {d.max():.3g}')
    if notes:
        return 'different', '; '.join(notes[:3]), worst
    return ('identical', '', 0.0) if exact else ('within tolerance', '', worst)


def same_inputs(earlier, rerun):
    """True if both runs list the same input files with the same hashes; None if either run has no list."""
    a, b = os.path.join(earlier, 'run_inputs.csv'), os.path.join(rerun, 'run_inputs.csv')
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    return read_raw(a).equals(read_raw(b))


def compare_folders(earlier, rerun, rtol, atol):
    old_files = {os.path.basename(f): f for f in glob.glob(os.path.join(earlier, '*.csv'))}
    new_files = {os.path.basename(f): f for f in glob.glob(os.path.join(rerun, '*.csv'))}
    rows = []
    for n in sorted((set(old_files) | set(new_files)) - SKIP):
        if n not in new_files:
            rows.append((n, 'missing in re-run', '', np.nan))
        elif n not in old_files:
            rows.append((n, 'new in re-run', '', np.nan))
        else:
            rows.append((n, *compare(old_files[n], new_files[n], rtol, atol)))
    return pd.DataFrame(rows, columns=['file', 'status', 'detail', 'max_abs_diff'])


def selftest():
    """Focused cases for the comparison rules. Each writes two one-column files and checks the verdict."""
    cases = [  # name, old cells, new cells, expected status
        ('same text', ['a', 'b'], ['a', 'b'], 'identical'),
        ('zero-prefixed code against a number', ['001', '002'], ['1', '2'], 'different'),
        ('zero-prefixed code unchanged', ['001', '002'], ['001', '002'], 'identical'),
        ('text NA against an empty cell', ['NA', 'x'], ['', 'x'], 'different'),
        ('text NA against text N/A', ['NA', 'x'], ['N/A', 'x'], 'different'),
        ('empty cell on both sides', ['', '1.5'], ['', '1.5'], 'identical'),
        ('empty cell against a number', ['', '1.5'], ['0', '1.5'], 'different'),
        ('number within tolerance', ['1.0000000000', '2'], ['1.0000000000001', '2'], 'within tolerance'),
        ('number beyond tolerance', ['1.0', '2'], ['1.001', '2'], 'different'),
        ('same number written two ways', ['1.0', '2'], ['1', '2'], 'within tolerance'),
        ('identifiers one apart, inside the relative tolerance', ['36061000100', '7'], ['36061000101', '7'], 'different'),
        ('year changed', ['2020', '2025'], ['2021', '2025'], 'different'),
        ('text that only looks alike', ['True', 'x'], ['true', 'x'], 'different'),
        ('nan on both sides', ['nan', '1'], ['nan', '1'], 'identical'),
        ('nan against a number', ['nan', '1'], ['0', '1'], 'different'),
        ('trailing space in text', ['a ', 'b'], ['a', 'b'], 'different'),
    ]
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, old, new, expected in cases:
            f_old, f_new = os.path.join(tmp, 'old.csv'), os.path.join(tmp, 'new.csv')
            for path, cells in ((f_old, old), (f_new, new)):
                with open(path, 'w') as fh:
                    fh.write('k,v\n' + ''.join(f'r{i},{cell}\n' for i, cell in enumerate(cells)))
            got = compare(f_old, f_new, 1e-9, 1e-10)[0]
            ok = got == expected
            failed += not ok
            print(f'{"ok  " if ok else "FAIL"} {name}: {got}' + ('' if ok else f' (expected {expected})'))
        for path, cells in ((f_old, 'k,v\na,1\n'), (f_new, 'k,v\na,1\nb,2\n')):
            open(path, 'w').write(cells)
        got = compare(f_old, f_new, 1e-9, 1e-10)[0]
        failed += got != 'different'
        print(f'{"ok  " if got == "different" else "FAIL"} extra row: {got}')
        for path, cells in ((f_old, 'k,v\na,1\n'), (f_new, 'k,w\na,1\n')):
            open(path, 'w').write(cells)
        got = compare(f_old, f_new, 1e-9, 1e-10)[0]
        failed += got != 'different'
        print(f'{"ok  " if got == "different" else "FAIL"} renamed column: {got}')
    print('self-test passed' if not failed else f'self-test FAILED: {failed} case(s)')
    return failed


def main():
    ap = argparse.ArgumentParser(description='Compare the result tables of a re-run with an earlier run.')
    ap.add_argument('earlier', nargs='?', help='folder holding the result tables of the earlier run')
    ap.add_argument('--rtol', type=float, default=1e-9)
    ap.add_argument('--atol', type=float, default=1e-10)
    ap.add_argument('--selftest', action='store_true', help='run the focused cases for the comparison rules and stop')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(1 if selftest() else 0)
    if not a.earlier:
        ap.error('give the folder that holds the result tables of the earlier run')
    if not glob.glob(os.path.join(a.earlier, '*.csv')):
        sys.exit(f'No CSV tables in {a.earlier}')
    from common import OUT
    import provenance
    R = compare_folders(a.earlier, OUT, a.rtol, a.atol)
    R.to_csv(os.path.join(OUT, 'validation_rerun.csv'), index=False)
    n = len(R); n_id = int((R.status == 'identical').sum()); n_tol = int((R.status == 'within tolerance').sum())
    summary = (f'{n_id} of {n} result tables were identical and {n_tol} agreed within the tolerance '
               f'(relative {a.rtol:g}, absolute {a.atol:g}); {n - n_id - n_tol} differed or were missing.')
    inputs = same_inputs(a.earlier, OUT)
    json.dump(dict(summary=summary, compared=provenance.now(), earlier_results=a.earlier, rerun_results='results', rtol=a.rtol, atol=a.atol,
                   same_input_files=inputs, command=' '.join(sys.argv), rerun=provenance.describe()),
              open(os.path.join(OUT, 'rerun_check.json'), 'w'), indent=1)
    pd.set_option('display.width', 200); print(R.to_string(index=False)); print(summary)
    print({True: 'Both runs list the same input files (run_inputs.csv).',
           False: 'The two runs list different input files: compare run_inputs.csv in the two folders before reading the differences above.',
           None: 'The input files of the two runs could not be compared: run_inputs.csv is missing on one side.'}[inputs])
    sys.exit(0 if n_id + n_tol == n else 1)


if __name__ == '__main__':
    main()
