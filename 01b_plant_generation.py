"""
Plant net generation by fuel class and year

Input : EIA-906/920 (2005), EIA-923 (2010, 2015, 2020, 2025)
Output: data_processed/plant_generation.csv
"""
import os, glob, re, sys
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import RAW, PROC
# fuel_class is declared again here (importing 01_build_plants would rebuild the whole dataset)
COAL = {'BIT','SUB','LIG','RC','ANT','WC','SC','COL','SGC'}
GAS = {'NG','BFG','OG','PG','SG','COG'}
OIL = {'DFO','RFO','JF','KER','PC','WO','RG'}
def fc(es, pm):
    es = str(es).strip().upper(); pm = str(pm).strip().upper()
    if pm in ('BA', 'ES', 'FW', 'CE', 'PS'): return 'storage'
    if es in ('WAT',) or pm in ('HY', 'HC'): return 'hydro'
    if es == 'WND': return 'wind'
    if es == 'SUN': return 'solar'
    if es == 'NUC': return 'nuclear'
    if es in COAL: return 'coal'
    if es in GAS: return 'gas_peaker' if pm in ('GT', 'IC', 'JE') else 'gas'
    if es in OIL: return 'oil'
    return 'other'

files = {2005: ('f2005/f906920_2005.xls', 7), 2010: ('f923_2010/EIA923 SCHEDULES 2_3_4_5 Final 2010.xls', 7),
         2015: (None, 5), 2020: (None, 5), 2025: (None, 5)}
out = []
for y, (f, hdr) in files.items():
    if f is None:
        f = glob.glob(os.path.join(RAW, 'eia923', f'f923_{y}', 'EIA923_Schedules_2_3_4_5*'))[0]
    else:
        f = os.path.join(RAW, 'eia923', f)
    d = pd.read_excel(f, sheet_name='Page 1 Generation and Fuel Data', skiprows=hdr)
    d.columns = [re.sub(r'\s+', ' ', str(c)).strip().lower() for c in d.columns]
    pid = next(c for c in d.columns if c.startswith('plant id'))
    pm = next(c for c in d.columns if 'prime mov' in c); es = next(c for c in d.columns if 'reported fuel type' in c)
    ng = next(c for c in d.columns if c.startswith('net generation') and 'megawatthours' in c)
    d = d[pd.to_numeric(d[pid], errors='coerce').notna()]
    d = d[d[pid].astype(int) != 99999]  # state-level fuel increments, no location
    d['fuel'] = [fc(e, p) for e, p in zip(d[es], d[pm])]
    a = d.groupby([d[pid].astype(int), 'fuel'])[ng].sum().reset_index()
    a.columns = ['plant_id', 'fuel', 'net_gen_mwh']; a['year'] = y
    out.append(a); print(y, f'{a.net_gen_mwh.sum()/1e6:.0f} TWh')
pd.concat(out).to_csv(os.path.join(PROC, 'plant_generation.csv'), index=False)
