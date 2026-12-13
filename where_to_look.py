"""
where_to_look.py — "Where to look today" at the top of the scanner, and its nightly log (MRS 8.23.0, 13 Dec 2026)
==================================================================================================================
Fabio (16:49–17:05): a section that points first to where to look every day, top-down (regime and state first), with
single-name outliers; at the top of the scanner; logged every night from day one so its lists can be tested later.
His choices: leaders list without a per-group cap (confluence, then RS rating); sectors as "leading industries per
sector"; four outlier lists (holding up, volume, fastest, breaking in leaders).

Rows: 1 state · 2 sectors · 3 industries · 4 names (state list + leaders) · 5 outliers · 6 changed since the last scan.
Every list opens in the scanner below (two-way component, key 'W|<list>': All stocks + that list).

The lists use the nightly definitions only (no scanner filters), so the page and the log show the same names:
  liquid     50-day volume >= 500K (unknown passes) and ADR% >= 3 (the setup scans' rule, sector_view.liquid)
  setups     Deep dip trigger (today / yesterday, >= 25% above the 52-week low), pullback, live base, breakout
             (the scanner's rules, app.py; checked against the scanner's counts in the 8.23.0 smoke test)
  pocket     bottom 40% of the scanned universe by 6-month RS (RS1-b': the tested where-to-look rule in the DIP ZONE)
  confluence a count of 5 checks: in a leading list industry (industry_universe) · in a leading NASDAQ group · leader
             of its group · on the momentum list · in a live setup. A count, not a score; untested.
Evidence: the pocket line is Tested (RS1-b', DIP ZONE only); everything else is Descriptive.
"""
import html as _html
from pathlib import Path

import numpy as np
import pandas as pd

import industry_universe

BASES = ['Cup w/ handle', 'Cup', 'Flat base', 'VCP', 'Tight area', 'Double bottom', 'Base-on-base', 'Ascending base',
         'High tight flag', 'IPO base']                       # as app.py _BASES (scanner v4)
BO_TYPES = BASES + ['52-week high', '52-week low']
LEAD_LABELS = ('STRUCTURAL LEADER', 'OUTPERFORMING')
POCKET_PCT = 0.40                                             # RS1-b': bottom two fifths by 6-month return
RVOL_MIN = 3.0
FAST_PCT = 0.02                                               # fastest: top 2% of the liquid names by RS 1M
HOLD_DAYS = 5                                                 # holding up: new 52-week closing high within 5 sessions
SHOW = dict(pocket=10, leaders=10, holding=5, volume=5, fastest=5, breaking=5, dd0=8, bo0=8, hi0=8, lo0=8)
TITLES = {'pocket': 'Beaten-down pocket', 'leaders': 'Leaders in leading industries with a setup',
          'holding': 'Holding up', 'volume': 'Volume', 'fastest': 'Fastest', 'breaking': 'Breaking in leaders',
          'dd0': 'New Deep dip triggers', 'bo0': 'Breakouts today', 'hi0': 'New 52-week highs',
          'lo0': 'New 60-day lows'}
LOG_COLS = ['date', 'phase_code', 'phase', 'stance', 'f200', 'spy_e', 'list', 'rank', 'n_list', 'ticker', 'close',
            'atr_pct', 'rs_rating', 'rs_6m', 'rs_1m', 'rvol_d', 'setups', 'confluence', 'version']
PHASE_NAME = {0: 'DIP ZONE', 1: 'A open', 2: 'B open', 3: 'no ticket'}     # as state_view (the scan strip)
NONE = 'No list'
TEAL, ORANGE, COPPER, INK, MUTED, DIM = '#85cac5', '#f4a062', '#e3b48e', '#f3ece2', '#a89f95', '#6e675f'


def _e(s):
    return _html.escape(str(s))


def _num(df, c):
    return pd.to_numeric(df[c], errors='coerce') if c in df.columns else pd.Series(np.nan, index=df.index)


def _txt(df, c):
    return df[c].fillna('').astype(str) if c in df.columns else pd.Series('', index=df.index)


def _bool(df, c):
    return _txt(df, c).str.strip().str.lower().isin(['true', '1', '1.0'])


# ── masks and lists ─────────────────────────────────────────────────────────────────────────────────────────────────
def masks(scan: pd.DataFrame, ind: pd.DataFrame = None, hold: pd.DataFrame = None) -> dict:
    """Boolean Series over the scan rows (index = scan.index)."""
    d = scan
    if 'adr_pct' in d.columns:
        adr, av = _num(d, 'adr_pct'), _num(d, 'avg_vol50')
    else:                                                       # scans before 7 Nov 2026 (as sector_view.liquid)
        adr, av = _num(d, 'atr_pct') * 100, _num(d, 'avg_volume_50d')
    liq = (av.isna() | (av >= 500_000)) & (adr >= 3)
    mom = _bool(d, 'mom_list') & liq
    rs70 = _num(d, 'rs_rating') >= 70
    bt, bst = _txt(d, 'base_type'), _txt(d, 'base_state')
    m = dict(liq=liq, mom=mom)
    m['dd'] = liq & (_num(d, 'off_lo252') >= 25) & (_txt(d, 'dd_trig') != '') & (_num(d, 'dd_days') <= 1)
    m['ddw'] = liq & (_num(d, 'off_lo252') >= 25) & (_txt(d, 'dd_watch') != '')   # the scanner's watch rule
    m['pb'] = mom & (_txt(d, 'pb_setup') != '')
    m['base'] = mom & rs70 & bt.isin(BASES) & bst.isin(['In base', 'Near pivot'])
    m['bo'] = mom & rs70 & bt.isin(BO_TYPES) & bst.str.startswith('Broke out')
    m['setup'] = m['dd'] | m['pb'] | m['base'] | m['bo']
    m['pocket'] = liq & (_num(d, 'rs_6m').rank(pct=True) <= POCKET_PCT)
    lead_etfs = []
    if ind is not None and len(ind) and {'ETF', 'Label'} <= set(ind.columns):
        lead_etfs = ind.loc[ind['Label'].astype(str).isin(LEAD_LABELS), 'ETF'].astype(str).tolist()
    m['in_lead_ind'] = industry_universe.member_mask(d, hold, lead_etfs) if lead_etfs else pd.Series(False, index=d.index)
    m['grp_lead'] = _bool(d, 'ind_leading')
    m['grp_leader'] = _bool(d, 'ind_leader')
    m['leaders'] = m['grp_leader'] & m['grp_lead'] & m['setup']
    ph = _txt(d, 'phase').replace({'Breaking down': '60-day lows'})
    m['holding'] = liq & ph.eq('At highs') & (_num(d, 'hi252_age') <= HOLD_DAYS)
    m['volume'] = liq & (_num(d, 'rvol_d') >= RVOL_MIN)
    r1 = _num(d, 'rs_1m').where(liq)
    m['fastest'] = liq & (r1 >= r1.quantile(1 - FAST_PCT)) if r1.notna().any() else pd.Series(False, index=d.index)
    m['breaking'] = liq & ph.eq('60-day lows') & m['in_lead_ind']
    m['dd0'] = m['dd'] & (_num(d, 'dd_days') == 0)
    m['bo0'] = m['bo'] & (_num(d, 'base_days_since_bo') == 0)
    m['hi0'] = liq & (_num(d, 'hi252_age') == 0)
    m['lo0'] = liq & (_num(d, 'lo60_age') == 0)
    return m


def confluence(m: dict) -> pd.Series:
    """Count of 5 checks (0-5): leading list industry, leading group, group leader, momentum list, live setup."""
    return sum(m[k].astype(int) for k in ('in_lead_ind', 'grp_lead', 'grp_leader', 'mom', 'setup'))


def setup_codes(m: dict, idx) -> str:
    return '|'.join(c for k, c in (('dd', 'DD'), ('pb', 'PB'), ('base', 'BASE'), ('bo', 'BO'), ('mom', 'MOM'))
                    if bool(m[k].loc[idx]))


def lists(scan: pd.DataFrame, ind: pd.DataFrame = None, hold: pd.DataFrame = None) -> dict:
    """{list key: DataFrame of members in display order, with a 'rank' column (1 = first)}."""
    d = scan.copy()                                    # one contiguous frame (the nightly file is wide)
    m = masks(d, ind, hold)
    cf = confluence(m)
    out = {}

    def take(key, mask, by, asc):
        keys = {f'_s{i}': (cf[mask] if c == '_cf' else _num(d, c)[mask]) for i, c in enumerate(by)}
        x = d[mask].assign(**keys).sort_values(list(keys), ascending=asc, na_position='last')
        out[key] = x.assign(rank=np.arange(1, len(x) + 1))

    # the state list: pocket names with a Deep dip trigger or watch, or a live setup, first; then by 6-month RS
    pk = m['pocket']
    m['pk_live'] = pk & (m['dd'] | m['ddw'] | m['setup'])
    x = d[pk].assign(_s0=(~m['pk_live'][pk]).astype(int), _s1=_num(d, 'rs_6m')[pk])
    out['pocket'] = x.sort_values(['_s0', '_s1']).assign(rank=lambda t: np.arange(1, len(t) + 1))
    take('leaders', m['leaders'], ['_cf', 'rs_rating'], [False, False])
    take('holding', m['holding'], ['rs_1m'], [False])
    take('volume', m['volume'], ['rvol_d'], [False])
    take('fastest', m['fastest'], ['rs_1m'], [False])
    take('breaking', m['breaking'], ['lo60_age', 'rs_1m'], [True, True])
    take('dd0', m['dd0'], ['dd_rvol'], [False])
    take('bo0', m['bo0'], ['rs_rating'], [False])
    take('hi0', m['hi0'], ['rs_rating'], [False])
    take('lo0', m['lo0'], ['rs_rating'], [True])
    for k, v in out.items():
        out[k] = v.assign(_cf=cf.reindex(v.index), _codes=[setup_codes(m, i) for i in v.index])
    out['_masks'] = m
    return out


def tickers(ls: dict, key: str) -> set:
    v = ls.get(key)
    return set() if v is None or not len(v) else set(v['ticker'].astype(str).str.strip())


def rank_map(ls: dict, key: str) -> dict:
    """{ticker: rank} of one list (the scanner keeps the list's order when the list is chosen)."""
    v = ls.get(key)
    return {} if v is None or not len(v) else dict(zip(v['ticker'].astype(str).str.strip(), v['rank'].astype(int)))


def options(ls: dict) -> list:
    """The scanner's Where-to-look selectbox: NONE, then the lists in the section's order."""
    return [NONE] + [k for k in TITLES]


def option_label(ls: dict, k: str) -> str:
    if k == NONE:
        return NONE
    v = ls.get(k)
    return f'{TITLES.get(k, k)}  ·  {0 if v is None else len(v)}'


# ── industries and sectors (industry_rs.csv) ────────────────────────────────────────────────────────────────────────
def industry_rows(ind: pd.DataFrame, n: int = 6):
    """(leaders by RS 3M, labels changed in the last session, labels about to change)."""
    if ind is None or not len(ind):
        return [], [], []
    i = ind.copy()
    lead = i[i['Label'].astype(str).isin(LEAD_LABELS)].sort_values('RS 3M', ascending=False).head(n)
    new = i[pd.to_numeric(i.get('DaysInLabel'), errors='coerce') <= 1] if 'DaysInLabel' in i.columns else i.iloc[:0]
    pend = i[i['PendingLabel'].notna() & ~i['PendingLabel'].astype(str).isin(['', 'nan'])] \
        if 'PendingLabel' in i.columns else i.iloc[:0]
    return lead.to_dict('records'), new.to_dict('records'), pend.to_dict('records')


def sector_counts(ind: pd.DataFrame):
    """[(sector, leading or outperforming industries, industries)], most leading first (Fabio's choice for row 2)."""
    if ind is None or not len(ind) or 'Sector' not in ind.columns:
        return []
    g = ind.groupby('Sector')['Label'].apply(lambda s: (int(s.astype(str).isin(LEAD_LABELS).sum()), len(s)))
    rows = [(k, a, b) for k, (a, b) in g.items()]
    return sorted(rows, key=lambda r: (-r[1], -r[1] / max(r[2], 1), r[0]))


# ── HTML (rendered in the sector_table two-way component: checkbox 'mck' + data-k 'W|<list>' opens the list) ────────
CSS = (
    '<style>'
    '.wt{font-family:Barlow,system-ui,sans-serif;color:#f3ece2;}'
    '.wt .mck{display:none;}'
    '.wt .card{background:#121212;border:1px solid #2a2724;border-radius:8px;}'
    '.wt .row{display:flex;border-bottom:1px solid #1f1d1b;} .wt .row:last-child{border-bottom:0;}'
    '.wt .rk{width:150px;flex:none;padding:10px 12px;font-size:0.68rem;letter-spacing:0.12em;color:#e3b48e;'
    'font-weight:600;border-right:1px solid #1f1d1b;}'
    '.wt .rs{letter-spacing:0;color:#6e675f;font-weight:400;font-size:0.66rem;margin-top:3px;line-height:1.35;}'
    '.wt .rb{flex:1;padding:8px 12px;font-size:0.80rem;line-height:1.55;min-width:0;} .wt .m{color:#a89f95;}'
    '.wt .ev{display:inline-block;border:1px solid;border-radius:3px;font-size:0.58rem;letter-spacing:0.08em;'
    'padding:0 5px;margin-left:6px;vertical-align:1px;}'
    '.wt .ch{display:inline-block;border:1px solid;border-radius:3px;font-size:0.6rem;'
    'font-family:"IBM Plex Mono",monospace;padding:0 4px;margin-left:4px;}'
    '.wt .cols{display:flex;gap:20px;} .wt .col{flex:1;min-width:0;}'
    '.wt .ct{font-size:0.74rem;color:#a89f95;margin-bottom:3px;} .wt .ct b{color:#f3ece2;}'
    '.wt .nm{display:flex;align-items:baseline;gap:6px;white-space:nowrap;overflow:hidden;padding:1px 0;font-size:0.76rem;}'
    '.wt .nm b{min-width:44px;} .wt .nm .m{font-size:0.70rem;max-width:160px;overflow:hidden;text-overflow:ellipsis;}'
    '.wt .nm .x{margin-left:auto;padding-left:8px;color:#a89f95;font-family:"IBM Plex Mono",monospace;font-size:0.68rem;}'
    '.wt .dots{color:#85cac5;letter-spacing:1px;margin-right:6px;} .wt .ind{display:inline-block;margin:0 14px 1px 0;}'
    '.wt .go{color:#e3b48e;font-size:0.70rem;margin-left:8px;cursor:pointer;border-bottom:1px dotted #e3b48e88;}'
    '.wt .go:hover{color:#f8d6b4;} .wt .mck:checked+.go{color:#0a0a0a;background:#e3b48e;border-radius:3px;padding:0 4px;}'
    '.wt .cg{display:inline-block;margin:0 20px 1px 0;}'
    '.wt .pill{display:inline-block;border-radius:4px;padding:0 7px;margin-right:6px;font-weight:700;font-size:0.78rem;}'
    '.wt .foot{font-size:0.66rem;color:#6e675f;padding:6px 12px;border-top:1px solid #1f1d1b;}'
    '</style>')


def _ev(t):
    c = {'TESTED': TEAL, 'DESCRIPTIVE': MUTED, 'PROVISIONAL': COPPER}.get(t, MUTED)
    return f'<span class="ev" style="color:{c};border-color:{c}88;">{t}</span>'


def _go(key, text, n=None):
    lbl = f'{text}{"" if n is None else f" ({n})"} →'
    return (f'<input type="checkbox" class="mck" id="wtl-{_e(key)}" data-k="W|{_e(key)}">'
            f'<label for="wtl-{_e(key)}" class="go" title="Show this list in the scanner below (All stocks + this list); '
            f'click again to clear">{_e(lbl)}</label>')


def _chips(codes: str) -> str:
    return ''.join(f'<span class="ch" style="color:{TEAL if c != "MOM" else DIM};border-color:'
                   f'{(TEAL if c != "MOM" else DIM)}66;">{_e(c)}</span>' for c in str(codes or '').split('|') if c)


def _name_rows(df: pd.DataFrame, n: int, extra) -> str:
    if df is None or not len(df):
        return '<div class="m" style="font-size:0.72rem;">none today</div>'
    h = ''
    for _, r in df.head(n).iterrows():
        h += (f'<div class="nm"><b>{_e(r.get("ticker"))}</b><span class="m">{_e(str(r.get("name", ""))[:26])}</span>'
              f'{_chips(r.get("_codes"))}<span class="x">{extra(r)}</span></div>')
    return h


def _f(v, fmt):
    try:
        v = float(v)
        return '—' if v != v else format(v, fmt)
    except (TypeError, ValueError):
        return '—'


def section_html(ls: dict, ind: pd.DataFrame, state: dict = None, scan_date: str = '', strip_html: str = '') -> str:
    """The whole section. state: dict(code, stance, f200 ('F-UP'/'F-MIX'/'F-DN' or None), vb, close, e) or None."""
    st_ = state or {}
    code = st_.get('code')
    dip = code == 0
    # 1 · state
    if code is None:
        s1 = ('<span class="m">The SPY state is not available right now (price feed); the lists below do not depend on '
              'it.</span>')
    else:
        f = st_.get('f200')
        f = f.get('state') if isinstance(f, dict) else f
        f_txt = ({'F-UP': ('200-day filter ON', TEAL), 'F-MIX': ('200-day filter OFF', ORANGE),
                  'F-DN': ('200-day filter OFF', ORANGE)}.get(f, ('200-day filter —', MUTED)) if not st_.get('risk')
                 else (st_['risk'], st_.get('risk_col') or MUTED))
        ph_col = ORANGE if dip else TEAL
        bits = [x for x in [f'SPY {_f(st_.get("close"), ",.2f")}' if st_.get('close') is not None else '',
                            (f'{_f(abs(st_["e"]), ".1f")} ATR {"under" if st_["e"] < 0 else "over"} the 50-day'
                             if st_.get('e') is not None and st_.get('e') == st_.get('e') else ''),
                            f'VIX {st_["vb"]}' if st_.get('vb') else ''] if x]
        s1 = (f'<div><span class="pill" style="background:{ph_col};color:#0a0a0a;">{_e(PHASE_NAME.get(code, "?"))}</span>'
              f'<span class="pill" style="background:#2a2724;">{_e(st_.get("stance") or "—")}</span>'
              f'<span class="pill" style="background:#2a2724;color:{f_txt[1]};">{_e(f_txt[0])}</span>'
              f'<span class="m">{_e(" · ".join(bits))}</span></div>')
        if dip:
            s1 += ('<div style="margin-top:4px;"><b>Look at beaten-down names</b> (bottom 40% by 6-month return), not '
                   'prior leaders: in the DIP ZONE itself they did better, +0.31R a trade (2001–08, same direction '
                   f'2009–26). {_ev("TESTED")}</div>')
        else:
            s1 += ('<div style="margin-top:4px;"><b>No RS edge either way</b> outside the DIP ZONE; the setups frame the '
                   f'trade, the state carries it. {_ev("TESTED")} <span class="m">The lists below are where to look, '
                   'not signals.</span></div>')
    if strip_html:
        s1 += f'<div style="margin-top:4px;">{strip_html}</div>'
    # 2 · sectors
    sc = sector_counts(ind)
    s2 = (' · '.join(f'<b>{_e(k)}</b> {a} of {b}' for k, a, b in sc if a) or '<span class="m">no leading industries</span>')
    s2 += f' <span class="m">· leading or outperforming industries per sector</span> {_ev("DESCRIPTIVE")}'
    # 3 · industries
    lead, new, pend = industry_rows(ind)
    s3 = ''.join(f'<span class="ind"><b>{_e(r["Industry"])}</b> <span class="m">{_e(r["ETF"])}</span> '
                 f'<span style="color:{TEAL};">{_f(100 * float(r["RS 3M"]), "+.0f")}%</span></span>' for r in lead)
    s3 = (s3 or '<span class="m">no leading industries</span>') + _ev('DESCRIPTIVE')
    chg = ''.join(f'<span class="ind"><b style="color:{TEAL if str(r.get("Label")) in LEAD_LABELS else ORANGE};">NEW'
                  f'</b> {_e(r["Industry"])} <span class="m">{_e(str(r["Label"]).title())}</span></span>' for r in new)
    chg += ''.join(f'<span class="ind">{_e(r["Industry"])} <span class="m">→ {_e(str(r["PendingLabel"]).title())} · '
                   f'day {int(float(r.get("PendingDays") or 0))} of 3</span></span>' for r in pend)
    if chg:
        s3 += f'<div>{chg}</div>'
    s3 += ('<div class="m" style="font-size:0.68rem;">Click an industry name in the Leading / Laggards lists (Market '
           'detail) to see all its stocks in the scanner.</div>')
    # 4 · names
    pk = ls.get('pocket')
    m = ls.get('_masks') or {}
    n_pk = 0 if pk is None else len(pk)
    pk_set = pk[m['pk_live'].reindex(pk.index).fillna(False).values] if pk is not None and len(pk) and m else pk
    left_t = (f'<div class="ct"><b>{"State list · " if dip else ""}Beaten-down pocket</b> '
              f'{_ev("TESTED" if dip else "DESCRIPTIVE")} <span class="m">{n_pk} liquid names'
              f'{"; with a Deep dip trigger, watch or setup: " + str(0 if pk_set is None else len(pk_set)) if n_pk else ""}'
              f'</span>{_go("pocket", "open the pocket", n_pk)}</div>')
    ext_pk = lambda r: (('trigger' if bool(m['dd'].get(r.name, False)) else ('watch' if bool(m['ddw'].get(r.name, False))
                                                                                else 'setup'))
                        + f' · RS 6M {_f(100 * float(r.get("rs_6m", np.nan)), "+.0f")}%')
    left = left_t + _name_rows(pk_set, SHOW['pocket'], ext_pk)
    left += ('<div class="m" style="font-size:0.68rem;margin-top:3px;">' + (
        'Pullbacks, bases and breakouts need the momentum list, so few of them sit in the pocket; the order inside '
        'the pocket is untested.' if dip else 'The pocket is the tested place to look only inside the DIP ZONE.')
        + '</div>')
    ld = ls.get('leaders')
    right = (f'<div class="ct"><b>Leaders in leading industries with a setup</b> {_ev("DESCRIPTIVE")} '
             f'<span class="m">{0 if ld is None else len(ld)} names · by confluence, then RS rating</span>'
             f'{_go("leaders", "open", 0 if ld is None else len(ld))}</div>')
    dots = lambda n: f'<span class="dots">{"●" * int(n)}<span style="color:#3a3632;">{"●" * (5 - int(n))}</span></span>'
    right += _name_rows(ld, SHOW['leaders'], lambda r: f'{dots(r["_cf"])}RS {_f(r.get("rs_rating"), ".0f")}')
    right += ('<div class="m" style="font-size:0.68rem;margin-top:3px;">Confluence ● = in a leading list industry · in '
              'a leading group · leader of its group · momentum list · live setup. A count, not a score; untested.</div>')
    s4 = f'<div class="cols"><div class="col">{left}</div><div class="col">{right}</div></div>'
    if not dip:                                        # outside the DIP ZONE the leaders list comes first
        s4 = f'<div class="cols"><div class="col">{right}</div><div class="col">{left}</div></div>'
    # 5 · outliers
    hold_t = ('new 52-week high in the last 5 sessions while SPY is in the DIP ZONE' if dip
              else 'new 52-week high in the last 5 sessions')
    oc = [('holding', 'Holding up', hold_t,
           lambda r: f'high {_f(r.get("hi252_age"), ".0f")}d ago · RS 1M {_f(100 * float(r.get("rs_1m", np.nan)), "+.0f")}%'),
          ('volume', 'Volume', f'RVOL {RVOL_MIN:.0f}× or more today',
           lambda r: f'RVOL {_f(r.get("rvol_d"), ".1f")}× · 5-day {_f(r.get("ret_5d"), "+.1f")}%'),
          ('fastest', 'Fastest', 'top 2% by RS 1M',
           lambda r: f'RS 1M {_f(100 * float(r.get("rs_1m", np.nan)), "+.0f")}%'),
          ('breaking', 'Breaking in leaders', '60-day lows inside leading list industries',
           lambda r: f'low {_f(r.get("lo60_age"), ".0f")}d ago · RS 1M {_f(100 * float(r.get("rs_1m", np.nan)), "+.0f")}%')]
    s5 = '<div class="cols">'
    for k, t, sub, ex in oc:
        v = ls.get(k)
        n = 0 if v is None else len(v)
        s5 += (f'<div class="col"><div class="ct"><b>{t}</b>: {_e(sub)} · {n}{_go(k, "open", n)}</div>'
               f'{_name_rows(v, SHOW[k], ex)}</div>')
    s5 += ('</div><div class="m" style="font-size:0.68rem;margin-top:3px;">Single names that stand out today. '
           f'Strength during a correction marked calmer stocks, not the next leaders (NL1). {_ev("DESCRIPTIVE")}</div>')
    # 6 · changed
    s6 = ''
    for k in ('dd0', 'bo0', 'hi0', 'lo0'):
        v = ls.get(k)
        n = 0 if v is None else len(v)
        nm = '' if not n else ', '.join(v['ticker'].astype(str).head(SHOW[k]).tolist()) + (' …' if n > SHOW[k] else '')
        s6 += (f'<span class="cg"><b>{n}</b> {_e(TITLES[k].lower() if k != "dd0" else "new Deep dip triggers")} '
               f'<span class="m">{_e(nm)}</span>{_go(k, "open") if n else ""}</span>')
    _sd = str(scan_date or '').strip()
    _sd = _sd[:-6] if _sd.lower().endswith(' close') else _sd     # the app's date already says 'close'
    row = lambda k, sub, body: (f'<div class="row"><div class="rk">{k}<div class="rs">{sub}</div></div>'
                                f'<div class="rb">{body}</div></div>')
    head = (f'<div style="font-size:0.66rem;letter-spacing:0.16em;color:{COPPER};font-weight:600;">WHERE TO LOOK TODAY'
            f'</div><div class="m" style="font-size:0.74rem;margin:2px 0 8px;">Scan of the {_e(_sd)} close · state '
            'first, then sectors, industries, names. Each “open →” shows that list in the scanner below.</div>')
    return (CSS + '<div class="wt">' + head + '<div class="card">'
            + row('1 · STATE', 'decides where to look', s1)
            + row('2 · SECTORS', 'leading industries per sector', s2)
            + row('3 · INDUSTRIES', 'leaders, new, turning', s3)
            + row('4 · NAMES', 'state list first', s4)
            + row('5 · OUTLIERS', 'single names that stand out', s5)
            + row('6 · CHANGED', 'since the last scan', s6)
            + '<div class="foot">Logged every night (StockScanner/output/shortlist_log.csv). After 60+ sessions each list '
            'is compared with random entries in the same state (20 sessions forward, R and P(≥ 3R)); lists that do '
            'not earn their place are dropped.</div></div></div>')


# ── nightly log ─────────────────────────────────────────────────────────────────────────────────────────────────────
def log_rows(ls: dict, date: str, state: dict = None, version: str = '') -> pd.DataFrame:
    """One row per name shown in the section (the first SHOW[k] of each list; for the pocket, its Deep dip names first)."""
    st_ = state or {}
    rows = []
    m = ls.get('_masks') or {}
    for k in SHOW:
        v = ls.get(k)
        if v is None or not len(v):
            continue
        if k == 'pocket' and m:
            v = v[m['pk_live'].reindex(v.index).fillna(False).values]
        for _, r in v.head(SHOW[k]).iterrows():
            cl = pd.to_numeric(r.get('close'), errors='coerce')
            rows.append(dict(date=date, phase_code=st_.get('code'), phase=PHASE_NAME.get(st_.get('code'), ''),
                             stance=st_.get('stance') or '', f200=st_.get('f200') or '', spy_e=st_.get('e'),
                             list=k, rank=int(r['rank']), n_list=len(ls[k]), ticker=str(r.get('ticker')),
                             close=cl, atr_pct=pd.to_numeric(r.get('atr_pct'), errors='coerce'),
                             rs_rating=pd.to_numeric(r.get('rs_rating'), errors='coerce'),
                             rs_6m=pd.to_numeric(r.get('rs_6m'), errors='coerce'),
                             rs_1m=pd.to_numeric(r.get('rs_1m'), errors='coerce'),
                             rvol_d=pd.to_numeric(r.get('rvol_d'), errors='coerce'),
                             setups=r.get('_codes', ''), confluence=int(r.get('_cf', 0)), version=version))
    return pd.DataFrame(rows, columns=LOG_COLS)


def append_log(path, rows: pd.DataFrame) -> pd.DataFrame:
    """Append, replacing earlier rows of the same date (a rerun of the same session changes nothing twice)."""
    path = Path(path)
    old = pd.read_csv(path, dtype={'date': str}) if path.exists() and path.stat().st_size > 0 else pd.DataFrame(columns=LOG_COLS)
    if len(rows):
        old = old[~old['date'].astype(str).isin(set(rows['date'].astype(str)))]
    out = pd.concat([old, rows], ignore_index=True)[LOG_COLS] if len(old) else rows[LOG_COLS]
    out = out.sort_values(['date', 'list', 'rank'], kind='stable').reset_index(drop=True)
    out.to_csv(path, index=False)
    return out


def spy_close_e(spy: pd.DataFrame):
    """(last close, E = (close - SMA 50) / ATR(14)) from SPY daily OHLC, or (None, None)."""
    try:
        s = spy.rename(columns=str.lower)
        c = s['close'].astype(float)
        pc = c.shift()
        tr = pd.concat([s['high'] - s['low'], (s['high'] - pc).abs(), (s['low'] - pc).abs()], axis=1).max(axis=1)
        e = float((c.iloc[-1] - c.rolling(50).mean().iloc[-1]) / tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
        return float(c.iloc[-1]), (round(e, 3) if e == e else None)
    except Exception:
        return None, None


def spy_state(spy: pd.DataFrame) -> dict:
    """The state fields for the log from SPY daily OHLC (the app's rules: chart_view.spy_phase, exposure_guide)."""
    try:
        import chart_view
        import exposure_guide
        ph = chart_view.spy_phase(spy)
        code = int(ph.iloc[-1]) if ph is not None and len(ph) else None
        f = exposure_guide.filter200(spy)
        close, e = spy_close_e(spy)
        return dict(code=code, f200=f.get('state') if isinstance(f, dict) else None, vb=None,
                    stance=exposure_guide.stance(code, f) if code is not None else None, e=e, close=close)
    except Exception as ex:                             # the log still gets the lists, with blank state fields
        print(f'[where_to_look] SPY state not available: {ex}')
        return {}
