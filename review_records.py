"""
Review records = decisions a person made after checking a record against an outside source

The tables in review/ are filled in by hand and only read by the pipeline. A row counts as reviewed only when it
names the reviewer, the source and the decision. Every other row is 'unreviewed'.
"""
import os
import pandas as pd
from paths import REVIEW

RECORD = ['review_status', 'decision', 'source_url', 'reviewer', 'reason']
STATUSES = ('unreviewed', 'reviewed')
DECISIONS = ('accepted', 'rejected', 'unresolved')


def load(name, key):
    """Read review/<name>.csv as text and stop if a row claims a review it does not document."""
    path = os.path.join(REVIEW, name + '.csv')
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t = t.apply(lambda s: s.str.strip())
    absent = [c for c in [key] + RECORD if c not in t.columns]
    if absent:
        raise SystemExit(f'{path}: missing column(s) {absent}')
    problems = []
    if t[key].eq('').any():
        problems.append(f'{int(t[key].eq("").sum())} row(s) with no {key}')
    for k in sorted(set(t[key][t[key].duplicated() & t[key].ne('')])):
        problems.append(f'{key} {k} appears more than once')
    for r in t.itertuples(index=False):
        row = r._asdict(); k = row[key]
        if row['review_status'] not in STATUSES:
            problems.append(f'{k}: review_status must be one of {STATUSES}, found "{row["review_status"]}"')
        elif row['review_status'] == 'unreviewed':
            filled = [c for c in RECORD[1:] if row[c]]
            if filled:
                problems.append(f'{k}: marked unreviewed but {filled} filled in')
        else:
            blank = [c for c in ('decision', 'source_url', 'reviewer') if not row[c]]
            if blank:
                problems.append(f'{k}: marked reviewed but {blank} empty')
            if row['decision'] and row['decision'] not in DECISIONS:
                problems.append(f'{k}: decision must be one of {DECISIONS}, found "{row["decision"]}"')
            if row['decision'] in ('rejected', 'unresolved') and not row['reason']:
                problems.append(f'{k}: a {row["decision"]} decision needs a reason')
    if problems:
        raise SystemExit(f'{path}: review record not usable\n  ' + '\n  '.join(problems))
    return t


def attach(candidates, name, key):
    """Add the review record of each candidate; a candidate with no record is unreviewed."""
    rec = load(name, key)[[key] + RECORD]
    out = candidates.assign(**{key: candidates[key].astype(str)}).merge(rec, on=key, how='left')
    out['review_status'] = out.review_status.fillna('unreviewed')
    out[RECORD[1:]] = out[RECORD[1:]].fillna('')
    return out


def rejected(name, key):
    """Keys a reviewer rejected. Builds leave these automated decisions out."""
    t = load(name, key)
    return set(t.loc[(t.review_status == 'reviewed') & (t.decision == 'rejected'), key])


def tally(table):
    """Counts by review status and decision, for a printed summary."""
    reviewed = table.review_status == 'reviewed'
    return dict(candidates=len(table), reviewed=int(reviewed.sum()), unreviewed=int((~reviewed).sum()),
                accepted=int((reviewed & (table.decision == 'accepted')).sum()),
                rejected=int((reviewed & (table.decision == 'rejected')).sum()),
                unresolved=int((reviewed & (table.decision == 'unresolved')).sum()))
