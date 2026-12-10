"""
Project paths. Defaults to this file's directory.

PROJECT_DIR overrides P5_ROOT; P5_ROOT overrides the default.
"""
import os
from pathlib import Path

PROJECT_DIR = None

_here = Path(__file__).resolve().parent
_root = PROJECT_DIR or os.environ.get('P5_ROOT') or _here
ROOT_PATH = Path(os.path.expanduser(str(_root))).resolve()

ROOT  = str(ROOT_PATH)
RAW   = str(ROOT_PATH / 'data_raw')         # downloaded source files, untouched
PROC  = str(ROOT_PATH / 'data_processed')   # cleaned inputs built by the 01/02 scripts
OUT   = str(ROOT_PATH / 'results')          # result tables (the numbers in the paper)
FIG   = str(ROOT_PATH / 'figures')          # figures
FONTS = str(ROOT_PATH / 'assets' / 'fonts') # Source Sans 3 (SIL Open Font Licence) used in every figure
REVIEW = str(_here / 'review')  # review records, filled in by hand (the pipeline never writes here)
