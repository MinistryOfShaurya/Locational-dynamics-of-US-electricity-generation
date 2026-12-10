"""
Check the figure files against figure_manifest.csv (kept by hand), stops if they do not match

Writes results/validation_figure_captions.csv with the SHA-256 of each PNG and the caption check on record.
A figure redrawn since its caption was checked is flagged.
"""
import glob, hashlib, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FIG, OUT
import review_records

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(os.path.join(HERE, 'figure_manifest.csv'), dtype=str, keep_default_na=False)
assert M.file.is_unique, 'figure_manifest.csv lists a file twice'
numbered = M.paper_figure[M.paper_figure != 'not in the paper']
assert numbered.is_unique, 'figure_manifest.csv gives one paper number to two files'

on_disk = {os.path.relpath(p, FIG).replace(os.sep, '/') for p in glob.glob(os.path.join(FIG, '*.png')) + glob.glob(os.path.join(FIG, 'supp', '*.png'))}
absent, unlisted = sorted(set(M.file) - on_disk), sorted(on_disk - set(M.file))
if absent or unlisted:
    raise SystemExit('figure_manifest.csv and figures/ disagree.\n  in the manifest, not on disk: ' + (', '.join(absent) or 'none') +
                     '\n  on disk, not in the manifest: ' + (', '.join(unlisted) or 'none'))

def sha256(path):
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()
M['sha256'] = [sha256(os.path.join(FIG, f)) for f in M.file]

removed = os.path.join(FIG, 'figure_text_removed.csv')
if os.path.exists(removed):
    T = pd.read_csv(removed, dtype=str, keep_default_na=False)
    n = T.groupby(['figure', 'kind']).size().unstack(fill_value=0).reindex(columns=['note', 'title'], fill_value=0)
    name = M.file.map(lambda f: os.path.basename(f)[:-4])
    M['notes_removed'] = name.map(n.note).fillna(0).astype(int); M['titles_replaced'] = name.map(n.title).fillna(0).astype(int)
else:
    M['notes_removed'] = ''; M['titles_replaced'] = ''  # figures were not drawn by this version of figstyle

rec = review_records.load('figure_caption_review', 'file')
assert 'figure_sha256' in rec.columns, 'review/figure_caption_review.csv needs a figure_sha256 column'
out = review_records.attach(M[['file', 'paper_figure', 'script', 'caption_in', 'sha256', 'notes_removed', 'titles_replaced']], 'figure_caption_review', 'file')
checked = out.file.map(rec.set_index('file').figure_sha256)
out['figure_changed_since_review'] = [(c != s) if st == 'reviewed' else '' for c, s, st in zip(checked, out.sha256, out.review_status)]
out.to_csv(os.path.join(OUT, 'validation_figure_captions.csv'), index=False)
print(f'{len(M)} figures match figure_manifest.csv;', review_records.tally(out),
      '| redrawn since the caption was checked:', int((out.figure_changed_since_review == True).sum()))
