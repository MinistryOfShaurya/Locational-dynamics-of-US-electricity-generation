"""
How the figures are finished and saved

Journal widths (90, 140, 190 mm), Helvetica or Arial at 5.5 to 7 pt, thin lines, no gridlines.
No notes, sources or descriptive titles on a figure. A panel keeps its letter and a small multiple its short label.
Saved as PNG and PDF.
"""
import os, re, csv
import logging
import matplotlib.pyplot as plt
from paths import FIG
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)  # machine without Helvetica or Arial falls back to the next family, silently

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM          # figure widths in inches
# colours: an accent and a contrast for the two things compared, three more for further series, neutral greys
ACCENT, CONTRAST, TEAL, OCHRE, PURPLE = '#C8442C', '#2B6CA3', '#2E9C8F', '#D49A2A', '#7A5FA8'
ACCENT_LIGHT, INK, GREY, LIGHT = '#EDA998', '#1A1A1A', '#8C8C8C', '#D0D0D0'
NEAR_FAR = ['#7F2010', '#C8442C', '#E88B6E', '#F6CDB8', '#9EC3DC', '#2B6CA3']          # six distance bands, from inside an urban area to over 100 km
STYLE = {'font.family': ['Helvetica Neue', 'Helvetica', 'Arial', 'Source Sans 3', 'DejaVu Sans'], 'font.size': 7,
         'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.titlesize': 8, 'axes.titlepad': 5, 'axes.labelsize': 7,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'legend.frameon': False, 'legend.handlelength': 1.6,
         'figure.dpi': 100, 'savefig.dpi': 400, 'axes.grid': False, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
         'lines.linewidth': 1.1, 'lines.markersize': 2.6, 'patch.linewidth': 0.4, 'axes.axisbelow': True, 'pdf.fonttype': 42}

REMOVED = os.path.join(FIG, 'figure_text_removed.csv')

def _record(name, removed):
    """Keep the text taken off figure `name` in figures/figure_text_removed.csv (one row per note or title)."""
    rows = []
    if os.path.exists(REMOVED):
        with open(REMOVED, newline='', encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['figure'] != name]
    rows += [dict(figure=name, kind=k, text=t) for k, t in removed]
    os.makedirs(FIG, exist_ok=True)
    with open(REMOVED, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['figure', 'kind', 'text'], lineterminator='\n'); w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r['figure']))

def finish(fig, name, keep_titles=False):
    """Take the notes and descriptive titles off a figure (fig.text, suptitle, supxlabel, supylabel).
    Tag a text with `text._keep = True` to leave it on. Removed text is printed and written to
    figures/figure_text_removed.csv."""
    removed = []
    for t in list(fig.texts):
        if getattr(t, '_keep', False): continue
        if t.get_text().strip():
            print(f'NOTE {name}: ' + ' '.join(t.get_text().split())); removed.append(('note', ' '.join(t.get_text().split())))
        t.remove()
    for t in fig.findobj(lambda o: hasattr(o, 'get_fontsize') and hasattr(o, 'get_text')):          # type between 5.5 and 7 pt at the printed size
        if t.get_fontsize() > 7.01: t.set_fontsize(7)
        elif t.get_fontsize() < 5.5: t.set_fontsize(5.5)
    for ax in fig.axes:
        for ln in ax.lines:
            if ln.get_linewidth() > 1.3: ln.set_linewidth(1.3)
            if ln.get_markersize() > 3.2: ln.set_markersize(3.2)
    titled = [] if keep_titles else [ax for ax in fig.axes if any(ax.get_title(loc=l) for l in ('left', 'center', 'right'))]
    for ax in titled:
        for l in ('left', 'center', 'right'):
            t = ax.get_title(loc=l)
            if not t: continue
            if getattr(ax, '_keep_title', False): continue          # a place name on a map inset
            m = re.match(r'^([a-z])\s\s', t)
            if m: ax.set_title(m.group(1), loc=l, fontsize=8, fontweight='bold'); print(f'TITLE {name}: {t}'); removed.append(('title', t))          # the panel letter stays
            elif len(titled) == 1: ax.set_title('', loc=l); print(f'TITLE {name}: {t}'); removed.append(('title', t))  # a single panel needs no title
            # otherwise it is a short label of a small multiple (a year, a fuel) -> kept
    _record(name, removed)

def save_all(fig, path_no_ext, vector=True, **kw):
    fig.savefig(path_no_ext + '.png', bbox_inches='tight', **kw)
    if vector:
        fig.savefig(path_no_ext + '.pdf', bbox_inches='tight')
    plt.close(fig)
