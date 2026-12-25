"""
Build the generator table: every US unit in the EIA files (retired ones too), with fuel class, capacity,
opening + retirement year and coordinates

Reads EIA-860A 1990-1997, EIA-860B 1998, EIA-860 2001-2025 and the EIA-860M retired list.
A unit = plant code + generator ID. Two rules join records of the same unit under a new ID or a new plant code.
Every join goes to results/validation_link_review_queue.csv, a join rejected in review/generator_link_review.csv is not made.
No retirement record -> retired in last year listed + 1
No coordinates       -> the county's 2020 population-weighted centroid
"""
import re, glob, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, RAW, PROC as OUT, OUT as RES
import review_records
os.makedirs(OUT, exist_ok=True); os.makedirs(RES, exist_ok=True)

COAL = {'BIT','SUB','LIG','RC','ANT','WC','SC','COL','SGC','CLG'}
GAS = {'NG','BFG','OG','PG','SG','LFG_X','GAS','PRG','COG','LPG','NGS','BG'}
OIL = {'DFO','RFO','JF','KER','PC','WO','FO1','FO2','FO3','FO4','FO5','FO6','PET','OO','CRU','RG','TOP','WOC','PCD','OIL'}
NUC = {'NUC','UR','TH','PU'}
def fuel_class(es, pm, tech=''):
    es = str(es or '').strip().upper(); pm = str(pm or '').strip().upper(); tech = str(tech or '')
    if pm in ('BA','ES','FW','CE') or 'Batter' in tech or 'Flywheel' in tech or es in ('MWH',): return 'storage'
    if pm in ('PS', 'HR') or 'Pumped Storage' in tech: return 'storage'  # HR = reversible hydraulic turbine (pumped storage), 1990-1994 files
    if es == 'WAT' or pm in ('HY','HC','HL'): return 'hydro'
    if es == 'WH':  # waste heat: steam part of a combined cycle is gas, any other waste-heat unit goes to 'other'
        return 'gas' if pm in ('CA','CW','CS','CC') else 'other'
    if es == 'WND' or pm in ('WT','WS'): return 'wind'
    if es in ('SUN','SOL') or pm in ('PV','ST_SOLAR','CP'): return 'solar'
    if es in NUC: return 'nuclear'
    if es in COAL: return 'coal'
    if es in GAS: return 'gas_peaker' if pm in ('GT','IC','CE','JE','IG') else 'gas'
    if es in OIL: return 'oil'
    return 'other'
FAMILY = {'coal': 'thermal', 'gas': 'thermal', 'gas_peaker': 'thermal', 'oil': 'thermal', 'other': 'thermal'}   # fuels a boiler or turbine can switch between

def norm_gen(g):
    g = str(g).strip().upper()
    g = re.sub(r'\.0$', '', g)
    return g.lstrip('0') or '0'

def raw_gen(g):
    return re.sub(r'\.0$', '', str(g).strip().upper())

def keep_apart(o):
    """IDs that differ only in leading zeros (same plant, same file) are separate units, keep the original IDs"""
    clash = o.duplicated(['plant_id', 'gen_id'], keep=False) & ~o.duplicated(['plant_id', 'gen_id_raw'], keep=False)
    if clash.any():
        print('generator IDs kept as written to avoid a clash:', o.loc[clash, ['plant_id', 'gen_id_raw']].values.tolist()[:6])
        o.loc[clash, 'gen_id'] = o.loc[clash, 'gen_id_raw']
    return o

def num(s): return pd.to_numeric(s, errors='coerce')
def code(s): return pd.Series(s).astype(str).str.strip().str.upper().replace({'NAN': '', 'NONE': ''}).values
LIVE = {'OP', 'SB', 'OS', 'OA', 'OR', 'SC', 'CS', 'TS', 'BU'}  # existing capacity = operating, standby, out of service, testing

OBS = []
def add(year, src, kind, d, plant, gen, pm, es, cap, status, oy, ry=None, tech=None, summer=None, name=None, state=None,
        county=None, planned=None, cap_div=1.0, rank=0):
    """One file or sheet -> rows of the unit panel. kind is 'live' (existing) or 'ret' (retirement record)"""
    g = lambda c: d[c].values if (c is not None and c in d) else np.full(len(d), None, dtype=object)
    o = pd.DataFrame({'year': year, 'src': src, 'kind': kind, 'rank': rank,
                      'plant_id': num(d[plant]).values, 'gen_id': [norm_gen(x) for x in d[gen]], 'gen_id_raw': [raw_gen(x) for x in d[gen]],
                      'pm': code(g(pm)), 'es': code(g(es)), 'tech': g(tech), 'cap_mw': num(g(cap)).astype(float) / cap_div,
                      'summer_mw': num(g(summer)).astype(float), 'status': code(g(status)), 'open_year': num(g(oy)).astype(float),
                      'ret_year': num(g(ry)).astype(float), 'planned_ret': num(g(planned)).astype(float),
                      'name': g(name), 'state': g(state), 'county': g(county)})
    o = o[o.plant_id.notna()]; o['plant_id'] = o.plant_id.astype(int)
    o = keep_apart(o.reset_index(drop=True)).drop_duplicates(['plant_id', 'gen_id'])
    OBS.append(o); return o

# ============ 1. EIA-860A 1990-1997 (utility) ============
c90 = dict(plant='Plant Code', gen='Generator Code', pm='Prime Mover', cap='Nameplate Capacity', es='Energy Source 1',
           inyr='In-Service Year', status='Status Code', pstatus='Status Code.1', ret='Retire/Cancel Year')
cN = dict(plant='PLNTCODE', gen='GENCODE', pm='PRIMEMOVER', cap='NAMEPLATE', es='OPENSRC1', inyr='INSERVYR',
          status='STATUSCODE', pstatus='PRSTATUSCD', ret='RETIREYR')
files = {1990: ('a1990/GENTYPE3Y90.xls', c90), 1991: ('a1991/GENTYPE3Y91.xls', c90),
         1992: ('a1992/TYPE392.xls', cN), 1993: ('a1993/TYPE393.xls', cN), 1994: ('a1994/TYPE394.xls', cN),
         1995: ('a1995/TYPE3Y95.xls', cN), 1996: ('a1996/TYPE3Y96.xls', cN), 1997: ('a1997/GENERTOR.xls', cN)}
for y, (f, c) in files.items():
    d = pd.read_excel(os.path.join(RAW, 'eia860a', f)); c = dict(c)
    if c['es'] not in d: c['es'] = 'ENERGYSCE1'
    d = d[num(d[c['plant']]).notna()]
    st = pd.Series(code(d[c['status']]), index=d.index); pst = pd.Series(code(d[c['pstatus']]), index=d.index)
    live = st.isin(LIVE); ret = ~live & ((pst == 'RE') | (st == 'RE'))   # RE is in the second status column to 1994, in the first from 1995
    if not ret.any(): raise SystemExit(f'{f}: no retirement record read, check the status columns')
    add(y, f'EIA-860A {y}', 'live', d[live], c['plant'], c['gen'], c['pm'], c['es'], c['cap'], c['status'], c['inyr'], cap_div=1000.0)
    r = d[ret].copy(); r[c['pstatus']] = 'RE'; r[c['ret']] = num(r[c['ret']]).where(lambda s: s > 1800)
    add(y, f'EIA-860A {y}', 'ret', r, c['plant'], c['gen'], c['pm'], c['es'], c['cap'], c['pstatus'], c['inyr'], ry=c['ret'], cap_div=1000.0)
    print('read', y, int(live.sum()), 'existing,', int(ret.sum()), 'retired')

# ============ 2. EIA-860B 1998 (non-utility, capacity in kW, fuel from the generator energy-source file) ============
B98 = os.path.join(RAW, 'eia860b', 'b1998')
b = pd.read_excel(glob.glob(os.path.join(B98, '[Gg]enerator.xls'))[0])
fac = pd.read_excel(os.path.join(B98, 'nuppfac.xls')).drop_duplicates('FACLCD').set_index('FACLCD')
ge = pd.read_excel(os.path.join(B98, 'genenergy.xls')); ge = ge[ge.PRIFUEL.astype(str).str.upper() == 'Y']
ge['fac_fuel'] = ge.FACLCD.map(fac.PRIFUEL); ge['is_fac'] = (ge.ENGYSRC == ge.fac_fuel); ge['is_sun'] = ge.ENGYSRC.astype(str).str.strip().str.upper().eq('SL')
ge = ge.sort_values(['is_sun', 'is_fac'], ascending=False, kind='stable').drop_duplicates(['FACLCD', 'GENCD'])  # solar if listed (SEGS: facility fuel is gas), else main fuel of the facility, else the first one
# codes of this file: SL = solar, SU = sulphur (acid plants), AC / BG = anthracite culm / bituminous gob (waste coal)
B_ES = {'GAS': 'NG', 'COL': 'BIT', 'WT': 'WAT', 'WN': 'WND', 'SL': 'SUN', 'SU': 'OTH', 'AC': 'WC', 'BG': 'WC', 'DI': 'DFO', 'KE': 'KER', 'GE': 'GEO', 'PL': 'LPG'}
b['es'] = pd.Series(list(zip(b.FACLCD, b.GENCD))).map(dict(zip(zip(ge.FACLCD, ge.GENCD), ge.ENGYSRC))).values
b['es'] = b.es.fillna(b.FACLCD.map(fac.PRIFUEL)).replace(B_ES)
b['oy'] = pd.to_datetime(b.GENSTDATE, errors='coerce', format='%d-%b-%y').dt.year
b.loc[b.oy > 1998, 'oy'] -= 100  # 2-digit years, '49' -> 1949
b['state'] = b.FACLCD.map(fac.FACLSTATE); b['name'] = b.FACLCD.map(fac.FACLNAME)
cc = pd.Series(code(b.PMCOMBCYL), index=b.index).eq('Y'); pm98 = pd.Series(code(b.PRIMOVER), index=b.index)
b['pm'] = pm98.mask(cc & pm98.eq('GT'), 'CT').mask(cc & pm98.eq('ST'), 'CA')  # combined-cycle flag -> codes of the later files (CT turbine part, CA steam part)
add(1998, 'EIA-860B 1998', 'live', b[pd.Series(code(b.GENSTATUS), index=b.index).isin(LIVE)], 'FACLCD', 'GENCD', 'pm', 'es',
    'NMPLATERTG', 'GENSTATUS', 'oy', name='name', state='state', cap_div=1000.0)
print('read 1998 non-utility', len(OBS[-1]))

# ============ 3. EIA-860 2001-2010 (utilities and non-utilities in one file) ============
H = os.path.join(RAW, 'eia860_hist')
def old_860(y, d, p, cols, ret_sheet=None):
    d = d.merge(p, on=cols['plant'], how='left', suffixes=('', '_p')) if p is not None else d
    st = pd.Series(code(d[cols['status']]), index=d.index)
    kw = dict(name=cols.get('name'), state=cols.get('state'), county=cols.get('county'))
    add(y, f'EIA-860 {y}', 'live', d[st.isin(LIVE)], cols['plant'], cols['gen'], cols['pm'], cols['es'], cols['cap'], cols['status'], cols['oy'], **kw)
    r = d[st == 'RE'] if ret_sheet is None else ret_sheet[pd.Series(code(ret_sheet[cols['status']]), index=ret_sheet.index) == 'RE']
    if len(r): add(y, f'EIA-860 {y}', 'ret', r, cols['plant'], cols['gen'], cols['pm'], cols['es'], cols['cap'], cols['status'], cols['oy'], ry=cols['ry'], rank=1, **kw)
    print('read', y, int(st.isin(LIVE).sum()), 'existing,', len(r), 'retired')

import pyogrio
d = pd.DataFrame(pyogrio.read_dataframe(os.path.join(H, 'e2001', 'GENY01.dbf'))).drop(columns='geometry', errors='ignore')
p = pd.DataFrame(pyogrio.read_dataframe(os.path.join(H, 'e2001', 'PLANTY01.DBF'))).drop(columns='geometry', errors='ignore')[['PLNTCODE', 'PLNTNAME', 'CNTYNAME', 'PLNTSTATE']].drop_duplicates('PLNTCODE')
old_860(2001, d, p, dict(plant='PLNTCODE', gen='GENCODE', pm='PRIMEMOVER', es='ENSOURCE1', cap='NAMEPLATE', status='STATUS', oy='INSVYEAR',
                         ry='RETIREYEAR', name='PLNTNAME', state='PLNTSTATE', county='CNTYNAME'))
d = pd.read_excel(os.path.join(H, 'e2005', 'GenY05.xls')); p = pd.read_excel(os.path.join(H, 'e2005', 'PlantY05.xls'))[['PLNTCODE', 'CNTYNAME']].drop_duplicates('PLNTCODE')
old_860(2005, d, p, dict(plant='PLNTCODE', gen='GENCODE', pm='PRIMEMOVER', es='ENERGY_SOURCE_1', cap='NAMEPLATE', status='STATUS', oy='INSVYEAR',
                         ry='RETIREYEAR', name='PLNTNAME', state='STATE', county='CNTYNAME'))
d = pd.read_excel(os.path.join(H, 'e2008', 'GenY08.xls')); p = pd.read_excel(os.path.join(H, 'e2008', 'PlantY08.xls'))[['PLNTCODE', 'COUNTY']].drop_duplicates('PLNTCODE')
old_860(2008, d, p, dict(plant='PLNTCODE', gen='GENCODE', pm='PRIMEMOVER', es='ENERGY_SOURCE_1', cap='NAMEPLATE', status='STATUS', oy='OPERATING_YEAR',
                         ry='RETIREMENT_YEAR', name='PLNTNAME', state='STATE', county='COUNTY'))
x = pd.ExcelFile(os.path.join(H, 'e2010', 'GeneratorsY2010.xls'))
old_860(2010, x.parse('Exist'), None, dict(plant='PLANT_CODE', gen='GENERATOR_ID', pm='PRIME_MOVER', es='ENERGY_SOURCE_1', cap='NAMEPLATE', status='STATUS',
                                           oy='OPERATING_YEAR', ry='RETIREMENT_YEAR', name='PLANT_NAME', state='STATE', county='COUNTY'), ret_sheet=x.parse('Ret_IP'))

# ============ 4. EIA-860 2013-2025 ============
def read_860(path, sheet):
    d = pd.read_excel(path, sheet_name=sheet, skiprows=1)
    return d[num(d['Plant Code']).notna()]
M = dict(plant='Plant Code', gen='Generator ID', pm='Prime Mover', es='Energy Source 1', cap='Nameplate Capacity (MW)', status='Status',
         oy='Operating Year', tech='Technology', summer='Summer Capacity (MW)', name='Plant Name', state='State', county='County')
def modern(y, f):
    op = read_860(f, 'Operable')
    add(y, f'EIA-860 {y}', 'live', op, M['plant'], M['gen'], M['pm'], M['es'], M['cap'], M['status'], M['oy'], tech=M['tech'], summer=M['summer'],
        name=M['name'], state=M['state'], county=M['county'], planned='Planned Retirement Year')
    rt = read_860(f, 'Retired and Canceled'); re_ = rt[rt['Status'].astype(str).str.upper().str.startswith('RE', na=False)]
    add(y, f'EIA-860 {y}', 'ret', re_, M['plant'], M['gen'], M['pm'], M['es'], M['cap'], M['status'], M['oy'], ry='Retirement Year', tech=M['tech'],
        summer=M['summer'], name=M['name'], state=M['state'], county=M['county'], rank=2)
    print('read', y, len(op), 'operable,', len(re_), 'retired')
    return rt
for y in [2013, 2016, 2019, 2022, 2024]:
    modern(y, glob.glob(os.path.join(H, f'e{y}', '3_1_Generator*'))[0])
f25 = os.path.join(RAW, 'eia860_2025', '3_1_Generator_Y2025.xlsx')
rt25 = modern(2025, f25); pr25 = read_860(f25, 'Proposed')

# EIA-860M list of retired generators (retirements since 2002, has coordinates)
f860m = sorted(glob.glob(os.path.join(RAW, 'eia860m', '*generator*.xlsx')))[-1]
m_ret = pd.read_excel(f860m, sheet_name='Retired', skiprows=2); m_ret = m_ret[num(m_ret['Plant ID']).notna()]
add(2026, 'EIA-860M retired inventory', 'ret', m_ret, 'Plant ID', 'Generator ID', 'Prime Mover Code', 'Energy Source Code', 'Nameplate Capacity (MW)', None,
    'Operating Year', ry='Retirement Year', tech='Technology', summer='Net Summer Capacity (MW)', name='Plant Name', state='Plant State', county='County', rank=3)
print('read EIA-860M retired inventory', len(OBS[-1]))

O = pd.concat(OBS, ignore_index=True)
O['open_year'] = O.open_year.where((O.open_year > 1800) & (O.open_year <= O.year.clip(upper=2025)))
O['cap_mw'] = O.cap_mw.where(O.cap_mw > 0)
# the 2001 file codes the steam part of many gas plants as a waste-heat steam turbine (WH, ST) -> energy source and prime mover
# of the next file that lists the same generator
wh = O.index[(O.year == 2001) & (O.kind == 'live') & (O.es == 'WH') & (O.pm == 'ST')]
nxt = O[(O.kind == 'live') & (O.year > 2001)].sort_values('year', kind='stable').drop_duplicates(['plant_id', 'gen_id']).set_index(['plant_id', 'gen_id'])[['es', 'pm']]
nxt = nxt.reindex(pd.MultiIndex.from_frame(O.loc[wh, ['plant_id', 'gen_id']])); ok = nxt.es.notna().values
O.loc[wh[ok], ['es', 'pm']] = nxt[ok].values
print(f'waste-heat steam units of the 2001 file: {len(wh)}, {O.loc[wh].cap_mw.sum() / 1000:.1f} GW, {ok.sum()} of them read with the codes of their next listing')
O['fuel'] = [fuel_class(e, p, t) for e, p, t in zip(O.es, O.pm, O.tech.fillna(''))]
O['fam'] = O.fuel.map(FAMILY).fillna(O.fuel)
# a generator ID that comes back with another fuel family and an opening year after its earlier listings -> another unit
Lk = O[O.kind == 'live'].sort_values('year', kind='stable'); pv = Lk.groupby(['plant_id', 'gen_id'])[['fam', 'year']].shift()
for r in Lk[pv.fam.notna() & (Lk.fam != pv.fam) & (Lk.open_year > pv.year)].itertuples():
    O.loc[(O.plant_id == r.plant_id) & (O.gen_id == r.gen_id) & (O.year < r.year), 'gen_id'] += ' (earlier unit)'   # the earlier records get an ID of their own
    print(f'generator ID reused for another unit: plant {r.plant_id}, ID {r.gen_id}, from the {r.year} file on')
L = O[O.kind == 'live']; Rr = O[O.kind == 'ret']
print('unit-year records:', len(L), '| retirement records:', len(Rr))
print('existing capacity by file, GW:', L.groupby('year').cap_mw.sum().div(1000).round(0).to_dict())

# ============ 5. one row per plant code + generator ID ============
key = ['plant_id', 'gen_id']
last = lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan
Ls = L.sort_values('year', kind='stable')
K = Ls.groupby(key).agg(first_live=('year', 'min'), last_live=('year', 'max'), n_live=('year', 'size'), cap=('cap_mw', last), oy=('open_year', last),
                        oy_min=('open_year', 'min'), fam=('fam', 'last'), state=('state', last), county=('county', last), name=('name', last))
Rs = Rr.sort_values(['rank', 'year'], kind='stable')
KR = Rs.groupby(key).agg(ret_year=('ret_year', last), ret_src=('src', 'last'), ret_rank=('rank', 'max'), ret_first=('year', 'min'), r_cap=('cap_mw', last),
                         r_oy=('open_year', last), r_fam=('fam', 'last'), r_state=('state', last), r_county=('county', last), r_name=('name', last))
K = K.join(KR, how='outer')
K['has_live'] = K.first_live.notna(); K['has_ret'] = K.ret_src.notna()
for c in ['cap', 'oy', 'fam', 'state', 'county', 'name']: K[c] = K[c].where(K[c].notna(), K['r_' + c])
K = K.reset_index()
# state and county of a plant, from any record of it
pst = O.dropna(subset=['state']).sort_values('year', kind='stable').groupby('plant_id').state.last()
pco = pd.Series(dtype=object)   # county of each plant in the 1997 and 1990 plant files (the generator files before 2001 have none)
for f, pc, sc, kc in [('a1990/PLANTY90.xls', 'Plant Code', 'Plant State', 'County Name'), ('a1997/PLANTY97.xls', 'PLNTCODE', 'PLANTSTATE', 'COUNTYNAME')]:
    d = pd.read_excel(os.path.join(RAW, 'eia860a', f)); d = d[num(d[pc]).notna()]
    s = pd.Series(d[sc].values, index=d[pc].astype(int)); pst = pst.combine_first(s[~s.index.duplicated()])
    s = pd.Series(d[kc].values, index=d[pc].astype(int)).dropna(); s = s[~s.astype(str).str.upper().str.contains('NOT IN FILE')]
    pco = s[~s.index.duplicated()].combine_first(pco)   # the later file first
K['state'] = K.state.where(K.state.notna(), K.plant_id.map(pst)); K['county'] = K.county.where(K.county.notna(), K.plant_id.map(pco))
def ckey(s): return re.sub(r'[^A-Z]', '', str(s).upper().replace('SAINT', 'ST').replace('COUNTY', '').replace('PARISH', '').replace('CITY', ''))
K['ck'] = K.county.map(lambda s: ckey(s) if pd.notna(s) else '')
K['digits'] = K.gen_id.map(lambda s: re.sub(r'\D', '', s).lstrip('0'))

# --- union-find over (plant, generator) keys ---
parent = {}
def find(a):
    while parent.get(a, a) != a: a = parent[a]
    return a
def union(a, b): parent[find(a)] = find(b)

# (1) same plant, other generator ID: never listed in the same file, same opening year (+/-1), nameplate (+/-15%)
# and fuel family, no conflicting retirement record. IDs with the same unit number (GEN3 and 3) go first,
# with +/-3 years and +/-25%, or same nameplate within 2%
yrs = O.groupby(key).src.agg(frozenset).to_dict()  # every file that lists the ID, operating or retired
K['ret_y'] = K.ret_year.where(K.has_ret & ~(K.last_live > K.ret_year))  # a final retirement (not listed again after)
c1 = key + ['cap', 'oy', 'fam', 'digits', 'first_live', 'last_live', 'ret_y']
P = K[c1].merge(K[c1], on='plant_id', suffixes=('', '_b'))
P = P[(P.gen_id < P.gen_id_b) & (P.fam == P.fam_b)]
P['dcap'] = (P.cap - P.cap_b).abs() / np.maximum(P.cap, P.cap_b).clip(lower=1); P['dyr'] = (P.oy - P.oy_b).abs()
P['same_digits'] = (P.digits == P.digits_b) & (P.digits != '')
P = P[((P.dyr <= 1) & (P.dcap <= 0.15)) | (P.same_digits & (((P.dyr <= 3) | P.dyr.isna()) & (P.dcap <= 0.25) | (P.dcap <= 0.02)))]
P = P[~((P.last_live_b > P.ret_y) | (P.last_live > P.ret_y_b) | ((P.ret_y - P.ret_y_b).abs() > 1))]  # listed after the other one was retired
P = P[~(P.first_live.isna() & P.first_live_b.isna() & (P.ret_y.isna() | P.ret_y_b.isna()))]
gap = np.minimum((P.first_live - P.last_live_b).abs(), (P.first_live_b - P.last_live).abs()).fillna(5)
P = P.assign(score=P.dcap + 0.1 * P.dyr.fillna(1) + 0.002 * gap).sort_values(['same_digits', 'score', 'plant_id', 'gen_id', 'gen_id_b'], ascending=[False, True, True, True, True], kind='stable')  # fixed tie-break
# skip the joins rejected in review/generator_link_review.csv
rejected_links = review_records.rejected('generator_link_review', 'link_id')
def link_id(rule, a, b): return f'{rule}:{a[0]}:{a[1]}~{b[0]}:{b[1]}'
not_made = []  # joins the rules proposed but a reviewer rejected
chain_years = {}
links1 = []; branch1 = []  # branch1 = which part of the rule each join satisfied
for r in P.itertuples():
    a = (r.plant_id, r.gen_id); b_ = (r.plant_id, r.gen_id_b); ra, rb = find(a), find(b_)
    if ra == rb: continue
    ya = chain_years.get(ra, yrs.get(a, frozenset())); yb = chain_years.get(rb, yrs.get(b_, frozenset()))
    if ya & yb: continue  # both listed in one file -> two units
    branch = ('same opening year (within 1) and capacity (within 15%)' if (r.dyr <= 1 and r.dcap <= 0.15) else
              'same unit number, opening years within 3 or one missing, capacity within 25%' if ((r.dyr <= 3 or r.dyr != r.dyr) and r.dcap <= 0.25) else
              'same unit number, nameplates within 2%, any opening year')
    if link_id(1, a, b_) in rejected_links: not_made.append((1, a, b_, r.last_live, min(r.cap, r.cap_b), branch)); continue
    union(a, b_); chain_years[find(a)] = ya | yb; links1.append((a, b_, r.last_live, min(r.cap, r.cap_b)))
    branch1.append(branch)
print(f'(1) same plant, another generator ID: {len(links1)} joins, {sum(l[3] for l in links1) / 1000:.1f} GW')

# (2) new plant code: plants are paired within a state (and county, where a file gives it for both) when at least half of the departing
# capacity of the old code and half the capacity of the new code match unit by unit, one to one
K['root'] = [find(k) for k in zip(K.plant_id, K.gen_id)]
ch = K.groupby('root').agg(c_last=('last_live', 'max'), c_first=('first_live', 'min'), c_ret=('has_ret', 'any'))
K = K.join(ch, on='root')
pl_first = O.groupby('plant_id').year.min(); K['pl_first'] = K.plant_id.map(pl_first)
A2 = K[K.has_live & (K.last_live == K.c_last) & (K.c_last < 2025) & ~K.c_ret]               # last ID of a chain that leaves with no record
B2 = K[K.has_live & (K.first_live == K.c_first) & (K.first_live == K.pl_first)]  # units already there when a plant code first appears
B2o = B2[B2.oy.notna()]
def plant_code_links(A2):
    """Pair units that leave (A2) with units there when a plant code first shows up (B2). Returns the joined units"""
    P = A2[key + ['state', 'ck', 'last_live', 'cap', 'oy', 'fam', 'name']].merge(
        B2[key + ['state', 'ck', 'first_live', 'cap', 'oy', 'fam', 'name']], on='state', suffixes=('', '_b'))
    P = P[(P.plant_id != P.plant_id_b) & (P.first_live > P.last_live) & (P.oy_b <= P.last_live) & (P.fam == P.fam_b)
          & ((P.ck == P.ck_b) | (P.ck == '') | (P.ck_b == ''))]
    P['dcap'] = (P.cap - P.cap_b).abs() / np.maximum(P.cap, P.cap_b).clip(lower=1); P['dyr'] = (P.oy - P.oy_b).abs()
    P = P[(P.dyr <= 1) & (P.dcap <= 0.15)].assign(score=lambda d: d.dcap + 0.1 * d.dyr).sort_values(['score', 'plant_id', 'gen_id', 'plant_id_b', 'gen_id_b'], kind='stable')
    capA = A2.groupby(['plant_id', 'last_live']).cap.sum()
    pairs = []
    for (pa, pb), grp in P.groupby(['plant_id', 'plant_id_b']):
        ua, ub, m = set(), set(), []
        for r in grp.itertuples():   # one to one within the pair of plants
            if r.gen_id in ua or r.gen_id_b in ub: continue
            ua.add(r.gen_id); ub.add(r.gen_id_b); m.append(((pa, r.gen_id), (pb, r.gen_id_b), r.cap, r.last_live))
        v = pd.Series([x[3] for x in m]).mode().iloc[0]; m = [x for x in m if x[3] == v]; mc = sum(x[2] for x in m)
        cb = B2o[(B2o.plant_id == pb) & (B2o.oy <= v)].cap.sum()
        pairs.append((pa, pb, mc, mc / capA[(pa, v)], mc / max(cb, mc), m, grp.name.iloc[0], grp.name_b.iloc[0], v, grp.first_live.iloc[0]))
    pairs = sorted([x for x in pairs if x[3] >= 0.5 and x[4] >= 0.5], key=lambda x: -x[2])
    usedPA, usedPB, out = set(), set(), []
    for pa, pb, mc, sa, sb, m, na, nb, v, w in pairs:
        if (pa, v) in usedPA or pb in usedPB: continue
        usedPA.add((pa, v)); usedPB.add(pb)
        out += [(a, b_, v, c, na, nb, w) for a, b_, c, _ in m]
    return out, len(usedPA)
links2, n_pl = plant_code_links(A2)
BRANCH2 = 'at least half of the capacity of each plant matches unit by unit'
dropped2 = [l for l in links2 if link_id(2, l[0], l[1]) in rejected_links]
if dropped2:
    not_made += [(2, a, b_, v, c, BRANCH2) for a, b_, v, c, *_ in dropped2]
    links2 = [l for l in links2 if link_id(2, l[0], l[1]) not in rejected_links]; n_pl = len({(l[0][0], l[2]) for l in links2})
for a, b_, *_ in links2: union(a, b_)
print(f'(2) new plant code: {n_pl} plants, {len(links2)} units joined, {sum(l[3] for l in links2) / 1000:.1f} GW')

# ============ review queue for the joins ============
# one row per join, largest capacity first. 'made' is False for a rejected join
info = K.set_index(key)[['name', 'state', 'oy', 'cap']]
def queue_row(rule, a, b, last_listed, cap, branch, made):
    A_, B_ = info.loc[a], info.loc[b]
    return dict(link_id=link_id(rule, a, b), rule='another generator ID of the same plant' if rule == 1 else 'new plant code', rule_part=branch,
                plant_id_a=a[0], gen_id_a=a[1], plant_id_b=b[0], gen_id_b=b[1], plant_name_a=A_['name'], plant_name_b=B_['name'], state=A_['state'],
                capacity_mw=cap, nameplate_mw_a=A_['cap'], nameplate_mw_b=B_['cap'], opening_year_a=A_['oy'], opening_year_b=B_['oy'],
                last_listed_under_old_id=last_listed, made=made)
queue = pd.DataFrame([queue_row(1, a, b_, v, c, br, True) for (a, b_, v, c), br in zip(links1, branch1)] +
                     [queue_row(2, a, b_, v, c, BRANCH2, True) for a, b_, v, c, *_ in links2] +
                     [queue_row(rule, a, b_, v, c, br, False) for rule, a, b_, v, c, br in not_made])
queue = review_records.attach(queue, 'generator_link_review', 'link_id').sort_values(['capacity_mw', 'link_id'], ascending=[False, True], kind='stable')
queue.insert(0, 'rank', range(1, len(queue) + 1))
# joins to check first: the 100 largest + up to 15 of each rule part drawn from the rest, larger joins more likely.
# Once a full list has been reviewed the reviewed joins stay the list, so a changed build does not swap them for unchecked ones
rng, pick = np.random.default_rng(1), []
for _, d in queue[queue['rank'] > 100].groupby('rule_part', sort=True):
    w = d.capacity_mw.fillna(0).to_numpy(); k = min(15, int((w > 0).sum()))
    if k: pick += list(rng.choice(d.link_id.to_numpy(), size=k, replace=False, p=w / w.sum()))
reviewed = queue.review_status == 'reviewed'
queue['check_first'] = reviewed if reviewed.sum() >= 100 else (queue['rank'] <= 100) | queue.link_id.isin(pick)
queue.to_csv(os.path.join(RES, 'validation_link_review_queue.csv'), index=False)
rev = reviewed
lsum = queue.assign(mw_reviewed=queue.capacity_mw.where(rev, 0), reviewed=rev, accepted=rev & (queue.decision == 'accepted'),
                    rejected=rev & (queue.decision == 'rejected'), unresolved=rev & (queue.decision == 'unresolved')).groupby(['rule', 'rule_part'], sort=True).agg(
    joins=('link_id', 'size'), capacity_gw=('capacity_mw', 'sum'), joins_reviewed=('reviewed', 'sum'), capacity_reviewed_gw=('mw_reviewed', 'sum'),
    accepted=('accepted', 'sum'), rejected=('rejected', 'sum'), unresolved=('unresolved', 'sum')).reset_index()
lsum['capacity_gw'] = (lsum.capacity_gw / 1000).round(2); lsum['capacity_reviewed_gw'] = (lsum.capacity_reviewed_gw / 1000).round(2)
lsum['share_of_capacity_reviewed'] = (lsum.capacity_reviewed_gw / lsum.capacity_gw).round(3)
lsum.to_csv(os.path.join(RES, 'validation_link_review_summary.csv'), index=False)
print(lsum.to_string(index=False)); print('joins:', review_records.tally(queue))

# ============ placebo test of the joining rules ============
# 'RE' records of the 1990 file retired before 1990 -> any join a rule makes for them is false
z = O[(O.kind == 'ret') & (O.src == 'EIA-860A 1990')][key].drop_duplicates()
Z = K.merge(z, on=key); Z = Z[~Z.has_live & Z.cap.notna() & Z.oy.notna() & Z.state.notna()].assign(last_live=1997.0)
def share(hit): return dict(placebo_units=len(Z), placebo_gw=round(Z.cap.sum() / 1000, 1), joined_units=int(hit.sum()),
                            share_of_units=round(hit.mean(), 4), share_of_capacity=round(Z.cap[hit].sum() / Z.cap.sum(), 4))
mod = K[(K.last_live >= 2013) | (K.ret_rank == 2)][['state', 'oy', 'cap']].dropna()      # units of the 2013-2025 files
cand = pd.concat([Z[key + ['state', 'oy', 'cap']].assign(oy_m=Z.oy + k) for k in (-1, 0, 1)]).merge(
    mod.rename(columns={'oy': 'oy_m', 'cap': 'cap_m'}), on=['state', 'oy_m'])
cand = cand[(cand.cap - cand.cap_m).abs() <= 0.15 * cand.cap.clip(lower=1)]
hit_old = Z[key].apply(tuple, axis=1).isin(set(zip(cand.plant_id, cand.gen_id)))
pz, _ = plant_code_links(Z)
hit2 = Z[key].apply(tuple, axis=1).isin({a for a, *_ in pz})
c2 = key + ['cap', 'oy', 'fam', 'digits']
Pz = Z[c2].merge(K[K.first_live > 1997][c2], on='plant_id', suffixes=('', '_b'))
Pz['dcap'] = (Pz.cap - Pz.cap_b).abs() / np.maximum(Pz.cap, Pz.cap_b).clip(lower=1); Pz['dyr'] = (Pz.oy - Pz.oy_b).abs()
sd = (Pz.digits == Pz.digits_b) & (Pz.digits != '')
Pz = Pz[(Pz.fam == Pz.fam_b) & (Pz.oy_b <= 1997) & (((Pz.dyr <= 1) & (Pz.dcap <= 0.15)) | (sd & ((Pz.dyr <= 3) & (Pz.dcap <= 0.25) | (Pz.dcap <= 0.02))))]
hit1 = Z[key].apply(tuple, axis=1).isin(set(zip(Pz.plant_id, Pz.gen_id)))
plc = pd.DataFrame([dict(rule='First version: any unit of the 2013-2025 files in the same state, opening year +/-1, nameplate +/-15%', **share(hit_old)),
                    dict(rule='This version, rule 1: another generator ID of the same plant first listed after 1997', **share(hit1)),
                    dict(rule='This version, rule 2: a plant code that first appears after 1997 (half of the capacity on each side)', **share(hit2))])
plc.to_csv(os.path.join(RES, 'validation_link_placebo.csv'), index=False)
print(plc.to_string(index=False))
K = K.drop(columns=['root', 'c_last', 'c_first', 'c_ret'])

# ============ 6. assemble units ============
K['root'] = [find(k) for k in zip(K.plant_id, K.gen_id)]
K['unit_id'] = K.groupby('root', sort=False).ngroup()
uid = dict(zip(zip(K.plant_id, K.gen_id), K.unit_id))
O['unit_id'] = [uid[k] for k in zip(O.plant_id, O.gen_id)]
L = O[O.kind == 'live'].sort_values('year', kind='stable'); Rr = O[O.kind == 'ret'].sort_values(['rank', 'year'], kind='stable')
allrec = pd.concat([Rr.assign(o=0), L.assign(o=1)]).sort_values(['unit_id', 'o', 'year'], kind='stable')  # latest operating record last, retirement records first
allrec['planned_ret'] = allrec.planned_ret.where(allrec.year == 2025)   # planned retirements: the dates in the 2025 file only (a date in an older file that the 2025 file leaves blank no longer counts)
U = allrec.groupby('unit_id').agg(plant_id=('plant_id', 'last'), gen_id=('gen_id', 'last'), gen_id_raw=('gen_id_raw', 'last'), plant_name=('name', last),
                                  state=('state', last), county=('county', last), technology=('tech', last), prime_mover=('pm', 'last'),
                                  energy_source=('es', 'last'), cap_mw=('cap_mw', last), summer_mw=('summer_mw', last), fuel=('fuel', 'last'),
                                  open_year=('open_year', last), open_year_min=('open_year', 'min'), status=('status', 'last'),
                                  planned_retire_year=('planned_ret', 'last'), n_ids=('gen_id', 'nunique'), n_plant_codes=('plant_id', 'nunique'))
Ul = L.groupby('unit_id').agg(first_obs=('year', 'min'), last_obs=('year', 'max'), n_files=('year', 'nunique'), fuel_first=('fuel', 'first'), last_src=('src', 'last'))
Ur = Rr.groupby('unit_id').agg(ret_rep=('ret_year', last), ret_src=('src', 'last'), ret_rank=('rank', 'max'), ret_file=('year', 'min'))
U = U.join(Ul).join(Ur).reset_index()
# unit already operating when first listed -> cannot have opened after that file
late = U.first_obs.notna() & (U.open_year > U.first_obs)
U.loc[late, 'open_year'] = U.loc[late, 'open_year_min'].where(U.loc[late, 'open_year_min'] <= U.loc[late, 'first_obs'], U.loc[late, 'first_obs'])
print('opening year later than first listing, set to the earliest report:', int(late.sum()))
U['status_class'] = np.where(U.last_obs == 2025, 'operable', 'retired')
U['planned_retire_year'] = U.planned_retire_year.where(U.status_class == 'operable')
ret = U.status_class == 'retired'
rep = ret & U.ret_rep.notna()
U['retire_year'] = np.where(rep, U.ret_rep, np.nan)
U['retire_basis'] = np.where(~ret, '', np.where(rep, 'reported', np.where(U.ret_src.notna(), 'retirement record without a year', 'last listed + 1')))
# reported retirement not after the last listing -> keep the listing
clash = rep & U.last_obs.notna() & (U.retire_year <= U.last_obs)
U.loc[clash, 'retire_year'] = U.loc[clash, 'last_obs'] + 1; U.loc[clash, 'retire_basis'] = 'last listed + 1 (reported year earlier than last listing)'
inf = ret & U.ret_src.isna()
U.loc[inf, 'retire_year'] = U.loc[inf, 'last_obs'] + 1
# retirement record with no year -> retired by the year of the first file with the record
noyr = ret & U.ret_src.notna() & U.ret_rep.isna()
U.loc[noyr, 'retire_year'] = np.where(U.loc[noyr, 'last_obs'].notna(), U.loc[noyr, 'last_obs'] + 1, U.loc[noyr, 'ret_file'].clip(upper=2025))
U['retire_year_imputed'] = ret & (U.retire_basis != 'reported')
U['status'] = np.where(~ret, U.status, np.where(U.ret_src.notna(), 'RE', 'RE (inferred)'))
U['source'] = np.where(~ret, 'EIA-860 2025', np.where(U.ret_src.notna(), U.ret_src, U.last_src))
# units found only in the pre-2013 files
U['backfilled'] = ret & ~(U.ret_rank >= 2) & ~(U.last_obs >= 2013)
print('retired units by basis of the retirement year (units, GW):')
print(U[ret].groupby('retire_basis').cap_mw.agg(['count', 'sum']).assign(sum=lambda d: (d['sum'] / 1000).round(1)).to_string())
print('units with no opening year in any file (never counted as operating):', int(U.open_year.isna().sum()), 'GW', round(U.loc[U.open_year.isna(), 'cap_mw'].sum() / 1000, 1))

# proposed and cancelled units of the 2025 file (not part of the fleet)
def extra(df, cls):
    o = pd.DataFrame({'plant_id': num(df['Plant Code']).astype(int), 'gen_id': df['Generator ID'].map(norm_gen), 'gen_id_raw': df['Generator ID'].map(raw_gen),
                      'plant_name': df.get('Plant Name'), 'state': df.get('State'), 'county': df.get('County'), 'technology': df.get('Technology'),
                      'prime_mover': df.get('Prime Mover'), 'energy_source': df.get('Energy Source 1'), 'cap_mw': num(df.get('Nameplate Capacity (MW)')),
                      'summer_mw': num(df.get('Summer Capacity (MW)')), 'status_class': cls, 'status': df.get('Status'), 'source': 'EIA-860 2025'})
    o['open_year'] = num(df['Operating Year']) if 'Operating Year' in df else (num(df['Current Year']) if 'Current Year' in df else np.nan)
    o['fuel'] = [fuel_class(e, p, t) for e, p, t in zip(o.energy_source, o.prime_mover, o.technology.fillna(''))]
    return keep_apart(o)
cn = rt25[~rt25['Status'].astype(str).str.upper().str.startswith('RE', na=False)]
g = pd.concat([U, extra(pr25, 'proposed'), extra(cn, 'canceled')], ignore_index=True)

# ============ 7. coordinates ============
coords = []
pf = {2025: os.path.join(RAW, 'eia860_2025', '2___Plant_Y2025.xlsx')}
for y in [2024, 2022, 2019, 2016, 2013]:
    fs = glob.glob(os.path.join(H, f'e{y}', '2___Plant*'))
    if fs: pf[y] = fs[0]
for y, f in pf.items():
    d = pd.read_excel(f, skiprows=1)
    d = d[num(d['Plant Code']).notna()]
    coords.append(pd.DataFrame({'plant_id': d['Plant Code'].astype(int), 'lat': num(d['Latitude']), 'lon': num(d['Longitude']), 'p_state': d['State'],
                                'p_county': d['County'], 'p_name': d['Plant Name'], 'cvint': y, 'csrc': 'EIA plant file'}))
for sh in ['Retired', 'Operating']:  # EIA-860M has coordinates for plants that left the annual files
    d = m_ret if sh == 'Retired' else pd.read_excel(f860m, sheet_name=sh, skiprows=2)
    d = d[num(d['Plant ID']).notna()]
    coords.append(pd.DataFrame({'plant_id': d['Plant ID'].astype(int), 'lat': num(d['Latitude']), 'lon': num(d['Longitude']), 'p_state': d['Plant State'],
                                'p_county': d['County'], 'p_name': d['Plant Name'], 'cvint': 2000, 'csrc': 'EIA-860M inventory'}))
C = pd.concat(coords).dropna(subset=['lat', 'lon']).sort_values('cvint', ascending=False, kind='stable').drop_duplicates('plant_id')
# county + state of plants that are in no file with coordinates
hp = [O.dropna(subset=['county']).sort_values('year', kind='stable').drop_duplicates('plant_id', keep='last')[['plant_id', 'county', 'state', 'name']]
      .rename(columns={'county': 'h_county', 'state': 'h_state', 'name': 'h_name'})]
for y, f, cols in [(1997, 'a1997/PLANTY97.xls', ('PLNTCODE', 'COUNTYNAME', 'PLANTSTATE', 'PLNTNAME')),
                   (1990, 'a1990/PLANTY90.xls', ('Plant Code', 'County Name', 'Plant State', 'Plant Name')),
                   (2000, 'a2000/Plant2000.xls', ('PLANT_CODE', 'COUNTY_NAME', 'STATE', 'PLANT_CODE.1'))]:
    d = pd.read_excel(os.path.join(RAW, 'eia860a', f))
    d = d[num(d[cols[0]]).notna()]
    hp.append(pd.DataFrame({'plant_id': d[cols[0]].astype(int), 'h_county': d[cols[1]], 'h_state': d[cols[2]], 'h_name': d[cols[3]]}))
for y in (1998, 1999, 2000):
    fs = glob.glob(os.path.join(RAW, 'eia860b', f'b{y}', 'nuppfac.xls'))
    if fs:
        d = pd.read_excel(fs[0]); cl = {c.upper(): c for c in d.columns}
        pc = next((cl[k] for k in ('FACLCD', 'FACILITYCODE', 'PLANTCODE') if k in cl), None)
        cn_ = next((cl[k] for k in ('CNTYNAME', 'COUNTY', 'COUNTYNAME', 'FACLCNTY') if k in cl), None)
        stc = next((cl[k] for k in ('FACLSTATE', 'STATE', 'ST') if k in cl), None)
        nm = next((cl[k] for k in ('FACLNAME', 'FACILITYNAME', 'NAME') if k in cl), None)
        if pc and stc:
            hp.append(pd.DataFrame({'plant_id': num(d[pc]), 'h_county': d[cn_] if cn_ else None, 'h_state': d[stc],
                                    'h_name': d[nm] if nm else None}).dropna(subset=['plant_id']).astype({'plant_id': int}))
HP = pd.concat(hp).drop_duplicates('plant_id', keep='first')

g = g.merge(C.drop(columns='cvint'), on='plant_id', how='left').merge(HP, on='plant_id', how='left')
g['coord_source'] = g.csrc
g['state'] = g['state'].fillna(g.p_state).fillna(g.h_state)
g['county'] = g['county'].fillna(g.p_county).fillna(g.h_county)
g['plant_name'] = g['plant_name'].fillna(g.p_name).fillna(g.h_name)

cen = pd.read_csv(os.path.join(RAW, 'census', 'CenPop2020_Mean_CO.txt'), encoding='utf-8-sig', dtype={'STATEFP': str, 'COUNTYFP': str})
ab = {'Alabama':'AL','Alaska':'AK','Arizona':'AZ','Arkansas':'AR','California':'CA','Colorado':'CO','Connecticut':'CT','Delaware':'DE','District of Columbia':'DC','Florida':'FL','Georgia':'GA','Hawaii':'HI','Idaho':'ID','Illinois':'IL','Indiana':'IN','Iowa':'IA','Kansas':'KS','Kentucky':'KY','Louisiana':'LA','Maine':'ME','Maryland':'MD','Massachusetts':'MA','Michigan':'MI','Minnesota':'MN','Mississippi':'MS','Missouri':'MO','Montana':'MT','Nebraska':'NE','Nevada':'NV','New Hampshire':'NH','New Jersey':'NJ','New Mexico':'NM','New York':'NY','North Carolina':'NC','North Dakota':'ND','Ohio':'OH','Oklahoma':'OK','Oregon':'OR','Pennsylvania':'PA','Rhode Island':'RI','South Carolina':'SC','South Dakota':'SD','Tennessee':'TN','Texas':'TX','Utah':'UT','Vermont':'VT','Virginia':'VA','Washington':'WA','West Virginia':'WV','Wisconsin':'WI','Wyoming':'WY','Puerto Rico':'PR'}
cen['st'] = cen.STNAME.map(ab)
cen['k'] = cen.st + '|' + cen.COUNAME.map(ckey)
cmap = cen.drop_duplicates('k').set_index('k')[['LATITUDE', 'LONGITUDE']]
miss = g.lat.isna()
k = g.loc[miss, 'state'].astype(str) + '|' + g.loc[miss, 'county'].map(ckey)
g.loc[miss, 'lat'] = k.map(cmap.LATITUDE).values; g.loc[miss, 'lon'] = k.map(cmap.LONGITUDE).values
g.loc[miss & g.lat.notna(), 'coord_source'] = 'county pop-weighted centroid (2020)'
fl = g.status_class.isin(['operable', 'retired'])
print('coordinate sources (fleet units):\n', g[fl].groupby('coord_source', dropna=False).cap_mw.agg(['count', 'sum']))

g['open_year'] = num(g.open_year); g['retire_year'] = num(g.retire_year)
for c in ['backfilled', 'retire_year_imputed']: g[c] = g[c].fillna(False).astype(bool)
g = g.drop(columns=[c for c in ['p_state', 'p_county', 'p_name', 'h_county', 'h_state', 'h_name', 'csrc', 'open_year_min', 'ret_rep', 'ret_src',
                                'ret_rank', 'ret_file', 'last_src'] if c in g])
g = g[~g.state.isin(['PR'])]
g['unit_id'] = g.unit_id.fillna(-1).astype(int)  # -1 = proposed or cancelled, not a fleet unit
for c in ['gen_id', 'gen_id_raw', 'plant_name', 'state', 'county', 'technology', 'prime_mover', 'energy_source', 'status', 'source', 'coord_source',
          'fuel_first', 'retire_basis']:
    g[c] = g[c].astype(str)
g.to_parquet(os.path.join(OUT, 'generators.parquet'), index=False)
g.to_csv(os.path.join(OUT, 'generators.csv'), index=False)

# unit x file panel: fuel class and nameplate as listed each year
keep = set(g.unit_id[g.unit_id >= 0])
Pn = L[['unit_id', 'year', 'fuel', 'cap_mw', 'es', 'pm', 'plant_id', 'gen_id']].rename(columns={'year': 'obs_year'})
only = Rr[~Rr.unit_id.isin(set(L.unit_id))].drop_duplicates('unit_id', keep='last')[['unit_id', 'year', 'fuel', 'cap_mw', 'es', 'pm', 'plant_id', 'gen_id']].rename(columns={'year': 'obs_year'})
Pn = pd.concat([Pn, only], ignore_index=True); Pn = Pn[Pn.unit_id.isin(keep)]
Pn.to_parquet(os.path.join(OUT, 'unit_panel.parquet'), index=False)

# audit: how each unit was put together
la = pd.DataFrame([(uid[a], 'another generator ID', f'{a[0]}:{a[1]} = {b_[0]}:{b_[1]}', v) for a, b_, v, c in links1] +
                  [(uid[a], 'new plant code', f'{a[0]}:{a[1]} ({na}) -> {b_[0]}:{b_[1]} ({nb})', v) for a, b_, v, c, na, nb, w in links2],
                  columns=['unit_id', 'link', 'joined', 'last_listed_under_old_id'])
aud = g[fl][['unit_id', 'plant_id', 'gen_id', 'plant_name', 'state', 'fuel', 'fuel_first', 'cap_mw', 'open_year', 'retire_year', 'status_class', 'retire_basis',
             'first_obs', 'last_obs', 'n_files', 'n_ids', 'n_plant_codes', 'source', 'backfilled']].merge(
    la.groupby('unit_id').agg(link=('link', lambda s: '; '.join(sorted(set(s)))), joined=('joined', '; '.join)).reset_index(), on='unit_id', how='left')
aud.to_csv(os.path.join(OUT, 'fleet_reconstruction_audit.csv'), index=False)
F = g[fl]; rr = F.status_class == 'retired'
rows = [('Units in the fleet table', len(F), F.cap_mw.sum()), ('  operating at the end of 2025', int((~rr).sum()), F[~rr].cap_mw.sum()),
        ('  retired', int(rr.sum()), F[rr].cap_mw.sum())]
for b_, s in F[rr].groupby('retire_basis'): rows.append((f'    retirement year: {b_}', len(s), s.cap_mw.sum()))
rows += [('Records joined across a change of generator ID (same plant)', len(links1), sum(l[3] for l in links1)),
         *[(f'    of which: {k}', sum(1 for x in branch1 if x == k), sum(l[3] for l, x in zip(links1, branch1) if x == k)) for k in dict.fromkeys(sorted(branch1))],
         ('Units joined across a change of plant code', len(links2), sum(l[3] for l in links2)),
         ('Units whose fuel class changed between files', int((F.fuel != F.fuel_first).sum()), F[F.fuel != F.fuel_first].cap_mw.sum()),
         ('Units recovered from files before 2013 only (backfilled)', int(F.backfilled.sum()), F[F.backfilled].cap_mw.sum()),
         ('Units with no opening year in any file', int(F.open_year.isna().sum()), F[F.open_year.isna()].cap_mw.sum())]
pd.DataFrame(rows, columns=['item', 'units', 'capacity_gw']).assign(capacity_gw=lambda d: (d.capacity_gw / 1000).round(1)).to_csv(
    os.path.join(RES, 'validation_fleet_reconstruction.csv'), index=False)
print(pd.DataFrame(rows, columns=['item', 'units', 'mw']).assign(gw=lambda d: (d.mw / 1000).round(1)).drop(columns='mw').to_string(index=False))
print(g.groupby(['status_class', 'fuel']).cap_mw.sum().div(1000).round(1).unstack(0))
print('rows', len(g), 'missing coords', g.lat.isna().sum(), 'cap GW missing coords', g.loc[g.lat.isna(), 'cap_mw'].sum() / 1000)
