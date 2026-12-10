"""Record what a run was made from: code version, input files, software and command.

    python provenance.py start "<command>"     begin a run: opens the manifest (results/run_manifest.json)
    python provenance.py stage <name> <status> <seconds>
    python provenance.py finish <status>       close the manifest and list the input files (results/run_inputs.csv)
    python provenance.py report                print what the run did and did not do

run_all.sh calls these. describe() returns the same facts for other scripts (06b_rerun_compare.py).
"""
import glob, hashlib, json, os, platform, re, subprocess, sys, time
from datetime import datetime, timezone
from importlib import metadata
import pandas as pd
from paths import RAW, OUT

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(OUT, 'run_manifest.json')
INPUTS = os.path.join(OUT, 'run_inputs.csv')


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def code_version():
    """Commit of the code and whether tracked files differ from it (None if this is not a git checkout)."""
    def git(*args):
        try:
            return subprocess.run(['git', '-C', HERE, *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    changed = git('status', '--porcelain', '--untracked-files=no')
    return dict(commit=git('rev-parse', 'HEAD'), uncommitted_changes=None if changed is None else bool(changed))


def software():
    """Python, platform and the installed version of each package pinned in requirements.txt."""
    packages = {}
    for line in open(os.path.join(HERE, 'requirements.txt')):
        name = re.split(r'[=<>~!;\s]', line.strip(), maxsplit=1)[0]
        if name and not name.startswith('#'):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = None
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages)


def input_files():
    """One row per file under data_raw: path, size in bytes and SHA-256 of the content."""
    rows = []
    for folder, _, files in os.walk(RAW, followlinks=True):
        for f in files:
            path = os.path.join(folder, f)
            h = hashlib.sha256()
            with open(path, 'rb') as fh:
                for block in iter(lambda: fh.read(1 << 20), b''):
                    h.update(block)
            rows.append((os.path.relpath(path, RAW).replace(os.sep, '/'), os.path.getsize(path), h.hexdigest()))
    return pd.DataFrame(sorted(rows), columns=['file', 'bytes', 'sha256'])


def inputs_digest(table):
    """One SHA-256 for the whole input folder, from the per-file rows."""
    return hashlib.sha256('\n'.join(f'{r.file}\t{r.bytes}\t{r.sha256}' for r in table.itertuples()).encode()).hexdigest()


def describe(hash_inputs=True):
    d = dict(code=code_version(), software=software())
    if hash_inputs:
        t = input_files()
        d['inputs'] = dict(folder='data_raw', files=len(t), bytes=int(t.bytes.sum()), sha256=inputs_digest(t))
    return d


def main(argv):
    os.makedirs(OUT, exist_ok=True)
    if argv[0] == 'start':
        m = dict(status='running', command=argv[1] if len(argv) > 1 else '', started=now(), started_epoch=time.time(), finished=None,
                 code=code_version(), software=software(), inputs=None, compared_with_earlier_run=False, stages=[])
    else:
        m = json.load(open(MANIFEST))
        if argv[0] == 'stage':
            m['stages'].append(dict(script=argv[1], status=argv[2], seconds=round(float(argv[3]), 1)))
        elif argv[0] == 'finish':
            # listed at the end, to include files downloaded during the run
            t = input_files()
            t.to_csv(INPUTS, index=False)
            # result tables older than the start of the run were not written by it
            old = sorted(os.path.basename(f) for f in glob.glob(os.path.join(OUT, '*.csv')) if os.path.getmtime(f) < m['started_epoch'])
            m.update(status=argv[1], finished=now(), result_tables_not_written_by_this_run=old,
                     inputs=dict(folder='data_raw', files=len(t), bytes=int(t.bytes.sum()), sha256=inputs_digest(t), listing='results/run_inputs.csv'))
        elif argv[0] == 'report':
            ran = [x['script'] for x in m['stages'] if x['status'] == 'ran']
            skipped = [x['script'] for x in m['stages'] if x['status'] == 'skipped']
            old = m.get('result_tables_not_written_by_this_run', [])
            print(f"Run {m['status']}: {len(ran)} scripts ran, {len(skipped)} skipped" + (f" ({', '.join(skipped)})" if skipped else '') + '.')
            if old:
                print(f'{len(old)} result table(s) in results/ were not written by this run and come from an earlier one: ' + ', '.join(old))
            print('Tables are in results/, figures in figures/, the record of this run in results/run_manifest.json.')
            print('The tables were not compared with an earlier run; for that, run 06b_rerun_compare.py.')
            return
        else:
            raise SystemExit(__doc__)
    json.dump(m, open(MANIFEST, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
