"""
scan_view.py — HTML table for the Momentum & Trend scanner (rendered with components.html, sortable)
======================================================================================================
Rows come from StockScanner/output/scan_results.csv (nightly). The table is descriptive: the momentum list
uses the dashboard's RS label and trend rules; the Ext-Mom zones are the 50-day SMA study's definitions,
whose odds were measured on SPY and QQQ, not on single stocks.
"""
import html as _html
import etf_names                                       # 8.16.2: ETF ticker next to the sector
import math
import re

import pandas as pd

from market_state import EXT_COL, MOM_COL, chip, ev
from state_view import RS_MODE_TIP
import heat_score

TEAL, TEAL_M, ORANGE, ORANGE_M, COPPER, DIM = '#85cac5', '#649995', '#f4a062', '#b9805a', '#e3b48e', '#9b958f'


def _e(s):
    return _html.escape(str(s), quote=True)


def _nan(v):
    try:
        return v is None or math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _sv(v):
    return -999 if _nan(v) else float(v)


def _pct(v, dec=1):
    return '—' if _nan(v) else f'{"+" if float(v) > 0 else ""}{float(v) * 100:.{dec}f}%'


def _col(v):
    return DIM if _nan(v) else TEAL if float(v) > 0 else ORANGE if float(v) < 0 else DIM


def _score_col(v):
    if _nan(v):
        return DIM
    v = float(v)
    return TEAL if v >= 1.0 else TEAL_M if v >= 0.5 else ORANGE if v <= -1.0 else ORANGE_M if v <= -0.5 else DIM


# v8.1.0 (15 Nov 2026): RS colours follow the market state (state_view.rs_mode; set by app.py before build_html).
#   'invert'  dip window (IN DIP or <= 20 sessions after): laggards did best, leaders worst (RS1, S3 rerun) -> flipped
#   'neutral' calm trend: leaders = laggards (RS1-a failed) -> grey
#   'normal'  as before
RS_MODE = 'normal'
RS_GREY = '#8a847c'


def _rs_col(v):
    """Colour of an RS score (held label score) under RS_MODE."""
    if _nan(v):
        return DIM
    if RS_MODE == 'neutral':
        return RS_GREY
    return _score_col(-float(v) if RS_MODE == 'invert' else v)


def _rr_col(rr):
    """Colour of the RS rating (1-99) under RS_MODE."""
    if _nan(rr):
        return DIM
    rr = float(rr)
    if RS_MODE == 'neutral':
        return RS_GREY
    if RS_MODE == 'invert':
        return COPPER if rr >= 80 else '#e8dccb' if rr >= 50 else TEAL
    return TEAL if rr >= 80 else '#e8dccb' if rr >= 50 else COPPER


def _s(v):
    return '' if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) == 'nan' else str(v)


# Squeeze (Bollinger inside Keltner): dot colours (orange = High, red = Mid, black = Low, green = none) and momentum colours
SQZ_COL = {'High': '#f4a062', 'Mid': '#e0605a', 'Low': '#b9b2a9'}
SQZ_RANK = {'High': 3, 'Mid': 2, 'Low': 1}
MOM_SQZ_COL = {'aqua': '#4dd0e1', 'blue': '#2962ff', 'red': '#ef5350', 'yellow': '#fdd835'}
MOM_SQZ_TIP = {'aqua': 'momentum > 0 and rising', 'blue': 'momentum > 0 and falling',
               'red': 'momentum < 0 and falling', 'yellow': 'momentum < 0 and rising'}


def squeeze_cell(r):
    """(html, sort key) for the Squeeze column. Falls back to the old True/False flag for older CSVs."""
    lvl = _s(r.get('sqz_level'))
    if not lvl:
        on = str(r.get('bb_kc_squeeze')).lower() == 'true'
        return (f'<span style="color:{COPPER};">⚡</span>' if on else '<span style="color:#6e675f;">—</span>'), int(on)
    mc = _s(r.get('sqz_mom_color'))
    dot = (f' <span title="{_e(MOM_SQZ_TIP.get(mc, ""))}" style="display:inline-block;width:7px;height:7px;'
           f'border-radius:1px;background:{MOM_SQZ_COL.get(mc, "#6e675f")};vertical-align:middle;"></span>') if mc else ''
    fired = str(r.get('sqz_fired')).lower() == 'true'
    if fired:
        up = mc in ('aqua', 'blue')
        return (chip('Fired ' + ('↑' if up else '↓'), TEAL if up else ORANGE, True) + dot), 0.5
    if lvl in SQZ_RANK:
        b = r.get('sqz_bars')
        bars = '' if _nan(b) else f' <span class="sub">{int(float(b))}d</span>'
        return chip(lvl, SQZ_COL[lvl], lvl != 'Low') + bars + dot, SQZ_RANK[lvl] + min(float(b or 0), 99) / 1000
    return '<span style="color:#6e675f;">—</span>' + dot, 0


# 8.19.0 (8 Dec 2026, Fabio): Phase chip. Rules in StockScanner/momentum.phase_fields (nightly scan columns phase,
# hi252_age, lo60_age); what survived the SA1 stage-analysis work. No stage numbers. Descriptive.
# 8.20.0 (9 Dec 2026, Fabio): 'Breaking down' renamed '60-day lows' (the rule is unchanged). Scan files written before
# 8.20.0 still say 'Breaking down' and are read through PHASE_LEGACY.
PHASE_LO = '60-day lows'
PHASE_LEGACY = {'Breaking down': PHASE_LO}
PHASE_COL = {'At highs': TEAL, PHASE_LO: ORANGE}
PHASE_OPTS = ['Any', 'At highs', PHASE_LO, 'Neither']
PHASE_TIP = {'At highs': 'At highs: a new 52-week closing high within the last 20 sessions, close 4% or more above the '
                         '50-day SMA, 50-day above the 200-day.',
             PHASE_LO: '60-day lows: a new 60-session closing low within the last 20 sessions, close 5% or more '
                       'below the 50-day SMA.'}
PHASE_EV = ('Descriptive: these two conditions matched chart reads on blind charts (9 of 9 and 7 of 10; small samples). '
            'They sort charts; they are not a tested edge.')


def norm_phase(v) -> str:
    """8.20.0: the phase label of a scan row; the pre-8.20.0 'Breaking down' reads as '60-day lows'."""
    s = _s(v)
    return PHASE_LEGACY.get(s, s)


def phase_cell(r):
    """8.19.0: (html, sort key) for the Phase column. '—' when neither condition holds or the scan predates 8.19.0.
    Sort: At highs first (most recent high first), 60-day lows last (most recent low last)."""
    ph = norm_phase(r.get('phase'))
    if ph not in PHASE_COL:
        return '<span style="color:#6e675f;">—</span>', 0
    hi = ph == 'At highs'
    age = r.get('hi252_age' if hi else 'lo60_age')
    when = '' if _nan(age) else (' today' if int(float(age)) == 0 else f' {int(float(age))} sessions ago')
    cl, s50 = r.get('close'), r.get('sma50')
    m50 = '' if _nan(cl) or _nan(s50) or not float(s50) else \
        f' Close {float(cl) / float(s50) - 1:+.1%} vs the 50-day.'
    tip = (PHASE_TIP[ph] + (f' Last new {"high" if hi else "low"}{when}.' if when else '') + m50 + ' ' + PHASE_EV)
    key = (2 if hi else -2) + (0 if _nan(age) else (20 - float(age)) / 100 * (1 if hi else -1))
    return f'<span title="{_e(tip)}">{chip(ph, PHASE_COL[ph], True)}</span>', round(key, 3)


def phase_mask(df: pd.DataFrame, opt: str) -> pd.Series:
    """8.19.0: rows of the Phase filter (Any / At highs / 60-day lows / Neither). No phase column: none match."""
    if 'phase' not in df.columns:
        return pd.Series(opt in ('Any', 'Neither'), index=df.index)
    ph = df['phase'].fillna('').astype(str).replace(PHASE_LEGACY)
    if opt in PHASE_COL:
        return ph == opt
    if opt == 'Neither':
        return ~ph.isin(list(PHASE_COL))
    return pd.Series(True, index=df.index)


def phase_counts_html(n_uni: int, hi_u: int, bd_u: int, n_mom: int, hi_m: int, bd_m: int) -> str:
    """8.19.0: one line under the scanner header: Phase counts in the universe and on the momentum list."""
    a_u, b_u = chip(f'At highs {hi_u:,}', TEAL, True), chip(f'{PHASE_LO} {bd_u:,}', ORANGE, True)
    a_m, b_m = chip(f'{hi_m:,}', TEAL, True), chip(f'{bd_m:,}', ORANGE, True)
    tip = PHASE_TIP['At highs'] + ' ' + PHASE_TIP[PHASE_LO] + ' ' + PHASE_EV
    return (f'<div style="font-size:0.78rem;color:#a89f95;margin:-2px 0 8px 0;" title="{_e(tip)}">Phase &nbsp;{a_u} '
            f'{b_u} of {n_uni:,} in the universe · {a_m} {b_m} of {n_mom:,} on the momentum list &nbsp;'
            + ev('Descriptive') + '</div>')


HEAD = [('Ticker', 'l'), ('Setups', 'l'), ('Heat', 'c'), ('Sector', 'l'), ('Close', ''), ('% 52W Hi', ''), ('Phase', 'c'), ('RS label (held)', 'l'),
        ('RS 3M', ''), ('RS 1M', ''), ('RS rtg', ''), ('Ext vs SMA50', ''), ('Momentum', 'c'), ('5-day', ''), ('RVOL', ''), ('Growth', 'c'),
        ('EPS QoQ', ''), ('Setup', 'l'), ('Squeeze', 'c'), ('Base / pivot', 'l'), ('Breakout', 'c'), ('Earnings', ''),
        ('Industry (rank · state)', 'l')]

BASE_ABBR = {'Cup w/ handle': 'Cup·H', 'Flat base': 'Flat', 'High tight flag': 'HTF', 'VCP': 'VCP',
             'Tight area': 'Tight', 'Double bottom': 'DB', 'Base-on-base': 'BoB', 'Ascending base': 'Asc',
             'IPO base': 'IPO', 'Cup': 'Cup', '52-week high': '52W hi', '52-week low': '52W lo'}   # v4: Cup, 52W
# bases v3 (8 Nov 2026): short labels for the fault chips (full text in the tooltip)
FAULT_ABBR = [('wedging handle', 'wedge'), ('V: straight up', 'V'), ('left side', 'long left'), ('late stage', 'late'),
              ('light-volume', 'light vol'), ('distribution', 'distrib'), ('wide and loose', 'loose'),
              ('deeper than the market', 'too deep')]


def _truthy(v):
    return str(v).strip().lower() in ('true', '1', '1.0')


def quality_html(r):
    """bases v3: 'Q k/7' chip (teal 5+, copper 3-4, grey 0-2) and orange fault chips; tooltips carry the detail.
    '' for scans before 8 Nov 2026."""
    q, qm = r.get('base_q'), r.get('base_q_max')
    if _nan(q) or _nan(qm):
        return ''
    q, qm = int(float(q)), int(float(qm))
    col = TEAL if q >= 5 else COPPER if q >= 3 else DIM
    detail = _s(r.get('base_q_detail'))
    out = f' <span title="{_e("Base quality checks (descriptive, untested): " + detail)}">{chip(f"Q {q}/{qm}", col, q >= 5)}</span>'
    fl = [f for f in _s(r.get('base_faults')).split('; ') if f and f != 'None']
    for f in fl[:2]:
        ab = next((a for k, a in FAULT_ABBR if k in f), f)
        out += f' <span title="{_e("Fault: " + f)}">{chip(ab, ORANGE, False)}</span>'
    if len(fl) > 2:
        out += f' <span class="sub" title="{_e("; ".join(fl))}">+{len(fl) - 2}</span>'
    if _truthy(r.get('base_bo_ftd')):
        out += (' <span title="Breakout within 20 sessions after a follow-through day on SPY. Commentary only: in C2 '
                '(15 Nov 2026) waiting for a follow-through day did not help (early entries after one +0.03R vs +0.22R '
                'without).">' + chip('FTD', DIM, False) + '</span>')
    if _truthy(r.get('db_sk3')):
        lv = r.get('db_sk3_level')
        out += (f' <span title="{_e("Shakeout+3: the close cleared 10% above the double-bottom shakeout low " + ("" if _nan(lv) else f"({float(lv):,.2f})") + " in the last 3 sessions")}">'
                + chip('SK+3', TEAL, True) + '</span>')
    return out


def short_base_cell(r):
    """7 Nov 2026: bear base (bases.detect_short): pattern under a pivot LOW; distance = close vs that low."""
    bt = _s(r.get('sb_type'))
    if not bt or bt == 'None':
        return '<span style="color:#6e675f;">—</span>', -1
    st_ = _s(r.get('sb_state'))
    pv, dist = r.get('sb_pivot'), r.get('sb_dist_pct')
    broke = st_.startswith('Broke down')
    col = ORANGE if broke else COPPER if st_ == 'Near breakdown' else DIM
    da = r.get('sb_dist_atr')
    txt = _e(st_.replace('Broke down ', 'down ')) if broke else (
        f'{float(da):+.1f} ATR' if not _nan(da) else '' if _nan(dist) else f'{float(dist) * 100:+.1f}%')   # v4: ATR
    pv_txt = '' if _nan(pv) else f' <span class="sub">to {float(pv):,.2f}</span>'
    w = r.get('sb_weeks')
    wk = '' if _nan(w) else f' <span class="sub">{float(w):.0f}w</span>'
    rank = {'Broke down today': 4}.get(st_, 3 if broke else 2 if st_ == 'Near breakdown' else 1)
    sk = rank * 1000 - (0 if _nan(dist) else float(dist) * 100)
    title = _e(f"Bear {bt.lower()} (mirrored rules): breakdown level {pv}")
    return (f'<span title="{title}">{chip(BASE_ABBR.get(bt, bt) + " ↓", col, broke or st_ == "Near breakdown")}{wk} '
            f'<span style="color:{col};">{txt}</span>{pv_txt}</span>'), sk


def rvol_cell(r) -> str:
    """9 Nov 2026: RVOL (Epistruct RVOL at Time, daily): today's volume / the average of the last 20 sessions (anchor =
    chart timeframe). Tooltip: week-to-date vs the same weekday over 20 weeks (anchor 1W, cumulative)."""
    v, w = r.get('rvol_d'), r.get('rvol_w')
    if _nan(v):
        return '<td class="num" data-s="-999"><span style="color:#6e675f;">—</span></td>'
    v = float(v)
    col, fw, zone = ((ORANGE, 700, 'extreme') if v >= 2 else (COPPER, 700, 'heavy') if v >= 1.5
                     else ('#6e675f', 400, 'quiet') if v < 0.8 else ('#e8dccb', 400, 'normal'))
    tip = (f'RVOL {v:.2f}x ({zone}): today\'s volume vs the average of the last 20 sessions. '
           + ('' if _nan(w) else f'Week to date vs the same weekday over the last 20 weeks: {float(w):.2f}x. ')
           + 'Quiet < 0.8, heavy >= 1.5, extreme >= 2. Same rules as the Epistruct RVOL at Time indicator. Descriptive.')
    return (f'<td class="num" data-s="{v}" title="{_e(tip)}" style="color:{col};font-weight:{fw};">{v:.2f}×</td>')


def depth_chip(r) -> str:
    """9 Nov 2026: depth of the sell-off on Deep dip rows = close vs its 50-day SMA in ATR(14) (ext_atr). Teal bold at
    -3 ATR or deeper (ETF rebound-window study: wider upside than the VIX implies, Provisional), copper -2 to -3,
    grey shallower. The tooltip carries the evidence and SPY's own stretch."""
    x = r.get('ext_atr')
    if _nan(x):
        return ''
    x = float(x)
    col, bold = (TEAL, True) if x <= -3 else (COPPER, True) if x <= -2 else (DIM, False)
    spy = r.get('_spy_ext')
    spy_txt = '' if _nan(spy) else (f' SPY now {float(spy):+.1f} ATR vs its 50-day'
                                    + (' (also stretched).' if float(spy) < -1 else ' (not stretched).'))
    tip = (f'Depth of the sell-off: the close is {x:+.1f} ATR vs its 50-day SMA. In the 13 Deep dip ETFs (2005-26), '
           'below -3 ATR the next 20 sessions gained more than 5% in 34% of cases vs 24% at the same VIX level (+10 pp, '
           'Provisional), mostly when SPY was stretched too (37% vs 26%; on its own 19% vs 14%). -1 to -2 ATR added '
           'nothing beyond the VIX, and the end-of-month downside was not larger at any depth. Not tested on single '
           'stocks.' + spy_txt)
    return f' <span title="{_e(tip)}">{chip(f"{x:+.1f} ATR", col, bold)}</span>'


def _setup_cell_raw(r):
    """7 Nov 2026: pullback to a rising 20 / 50-day SMA (long) or rally to a falling one (short), from momentum.py."""
    mode = _s(r.get('_dd_mode'))
    if mode:                                 # 8 Nov 2026: Deep dip / Deep rip triggers and watch list
        sh = r.get('_side') == 'short'
        pre = 'dr' if sh else 'dd'
        col = ORANGE if sh else TEAL
        if mode == 'watch':
            w, xa = _s(r.get(f'{pre}_watch')), r.get(f'{pre}_watch_atr')
            if not w:
                return '<span style="color:#6e675f;">—</span>', 0
            d = '' if _nan(xa) else f' <span class="sub">{float(xa):.1f} ATR</span>'
            return (f'<span title="{_e(w + " SMA: no trigger yet")}">{chip(w.replace("Near ", "≈"), col, False)}{d}</span>'
                    + ('' if sh else depth_chip(r))), 1
        tg = _s(r.get(f'{pre}_trig'))
        if not tg:
            return '<span style="color:#6e675f;">—</span>', 0
        k, sma, days = r.get(f'{pre}_k'), _s(r.get(f'{pre}_sma')), r.get(f'{pre}_days')
        stop, risk, rv = r.get(f'{pre}_stop'), r.get(f'{pre}_risk_pct'), r.get(f'{pre}_rvol')
        ab = (not sh and r.get('ema21_above') in (True, 'True', 1)) or (sh and r.get('ema21_above') in (False, 'False', 0))
        short_t = {'Undercut': 'UC', 'Reclaim': 'RC', 'Overcut': 'OC', 'Lost reclaim': 'LR'}.get(tg, tg)
        lab = f'{short_t} {sma}' + ('' if _nan(k) or int(float(k)) == 0 else f' ·{int(float(k))}')
        dtxt = '' if _nan(days) else ('today' if int(float(days)) == 0 else f'{int(float(days))}d ago')
        sub = ' '.join(x for x in [dtxt, '' if _nan(stop) else f'stop {float(stop):,.2f}',
                                    '' if _nan(risk) else f'({float(risk):.1f}%)',
                                    '' if _nan(rv) else f'vol {float(rv):.1f}×', ('↓21' if sh else '↑21') if ab else ''] if x)
        title = (f'{tg} of the {sma} SMA' + ('' if _nan(k) or int(float(k)) == 0 else f' after {int(float(k))} close(s) beyond')
                 + f', {dtxt}. Entry ref = trigger close {r.get(f"{pre}_entry")}; stop = trigger-day '
                 + ('close + 2 ATR(14)' if sh else 'close − 2 ATR(14)') + '. vol = trigger-day volume ÷ the 10 sessions before.')
        rank = 10 - (0 if _nan(days) else int(float(days)))
        return (f'<span title="{_e(title)}">{chip(lab, col, True)} <span class="sub">{_e(sub)}</span></span>'
                + ('' if sh else depth_chip(r))), rank
    dp = _s(r.get('_dip'))
    if dp:                                   # 7 Nov 2026 (c): Deep dip / Deep rip scans (old proximity version)
        col = TEAL if r.get('_side') != 'short' else ORANGE
        return f'<span title="{_e(_s(r.get("_dip_t")))}">{chip(dp, col, True)}</span>', 3
    s_ = _s(r.get('pb_setup')) if r.get('_side') != 'short' else _s(r.get('rally_setup'))
    if not s_ or s_ == 'None':
        return '<span style="color:#6e675f;">—</span>', 0
    is50 = '50' in s_
    col = TEAL if r.get('_side') != 'short' else ORANGE
    lab = ('PB ' if s_.startswith('Pullback') else 'Rally ') + ('50d' if is50 else '20d')
    return chip(lab, col, is50), (2 if is50 else 1)


def base_cell(r):
    """(html, sort key) for the Base / pivot column (bases.py fields; '—' for older CSVs)."""
    if r.get('_side') == 'short':
        return short_base_cell(r)
    bt = _s(r.get('base_type'))
    if not bt or bt == 'None':
        return '<span style="color:#6e675f;">—</span>', -1
    st_ = _s(r.get('base_state'))
    pv, dist = r.get('base_pivot'), r.get('base_dist_pct')
    broke = st_.startswith('Broke out')
    col = TEAL if broke else COPPER if st_ == 'Near pivot' else DIM
    q = r.get('base_quality')
    stars = quality_html(r)
    if not stars:                                   # scans before bases v3 (8 Nov 2026): the old 0-3 stars
        stars = '' if _nan(q) else ' <span class="sub" title="Quality: volume dry-up, tight closes, RS rating ≥ 80">' + \
            '★' * int(float(q)) + '☆' * (3 - int(float(q))) + '</span>'
    da = r.get('base_dist_atr')
    extra = ''
    if broke:
        bv = r.get('base_bo_vol')
        if _truthy(r.get('base_bo_light')):        # v3: a light-volume breakout reads grey (not a buy)
            col = DIM
        vtxt = '' if _nan(bv) else (f' <span style="color:{TEAL if float(bv) >= 1.4 else DIM};">'
                                    f'{float(bv):.1f}× vol</span>')
        # v4 (9 Nov 2026): how far above the pivot in ATR (orange beyond 1.5 = extended)
        atxt = '' if _nan(da) else (f' <span style="color:{ORANGE if float(da) > 1.5 else TEAL};">'
                                    f'+{float(da):.1f} ATR</span>')
        txt = f'{_e(st_.replace("Broke out ", "out "))}{vtxt}{atxt}'
    else:
        # v4: distance below the pivot in ATR (near = within 1.5 ATR); % in the tooltip
        txt = (f'{float(da):+.1f} ATR' if not _nan(da) else '' if _nan(dist) else f'{float(dist) * 100:+.1f}%')
    oh, oha = r.get('overhead'), r.get('overhead_atr')
    if (not _nan(oh) and not _nan(oha) and float(oha) <= 2.0       # v4: overhead pivot high close above,
            and (_nan(pv) or float(oh) > 1.005 * float(pv))):     # when it is above the pivot itself
        extra = f' <span class="sub" title="Next overhead pivot high {float(oh):,.2f}, {float(oha):.1f} ATR above the close">↑{float(oh):,.2f}</span>'
    pv_txt = '' if _nan(pv) else f' <span class="sub">to {float(pv):,.2f}</span>'
    w = r.get('base_weeks')
    wk = '' if _nan(w) else f' <span class="sub">{float(w):.0f}w</span>'
    vc = _s(r.get('vcp_contractions'))
    if bt == 'VCP' and vc and vc != 'None':           # e.g. "VCP 3T 18% · 9% · 4%"
        n_ = r.get('vcp_n')
        wk += (f' <span class="sub">{"" if _nan(n_) else f"{int(float(n_))}T "}{_e(vc)}</span>')
    rank = {'Broke out today': 4}.get(st_, 3 if broke else 2 if st_ == 'Near pivot' else 1)
    sk = rank * 1000 + (0 if _nan(dist) else float(dist) * 100)
    dep = r.get('base_depth')
    cl = r.get('base_bo_cl')
    title = _e(f"{bt}: pivot {pv}" + ('' if _nan(dep) else f", depth {float(dep) * 100:.0f}%")
               + ('' if not _s(r.get('base_start')) else f", from {_s(r.get('base_start'))}")
               + ('' if _nan(dist) else f", close {float(dist) * 100:+.1f}% vs pivot")
               + ('' if not broke or _nan(cl) else f", breakout day closed at {float(cl) * 100:.0f}% of its range")
               + ('' if _nan(oh) else f", next overhead pivot high {float(oh):,.2f}"))
    return (f'<span title="{title}">{chip(BASE_ABBR.get(bt, bt), col, broke or st_ == "Near pivot")}{wk} '
            f'<span style="color:{col};">{txt}</span>{pv_txt}{stars}{extra}</span>'), sk


def ind_cell(r, etf=''):
    """(html, sort key): industry group from the scanned stocks (industry_groups.py, 4 Nov 2026): RS-rating rank inside
    the group, leader chip, and the group's held MRS state without the stock. Falls back to the ETF holding."""
    g = _s(r.get('ind_group'))
    if not g or g == 'None':
        return (chip(etf, TEAL, True) if etf else '<span style="color:#6e675f;">—</span>'), (1 if etf else 0)
    rk, n = r.get('ind_rank'), r.get('ind_n')
    role = _s(r.get('ind_role'))
    sc = r.get('ind_score')
    lab = _s(r.get('ind_label')).title()
    short = g if len(g) <= 26 else g[:25] + '…'
    rk_txt = '' if _nan(rk) or _nan(n) else f' <span class="sub">{int(float(rk))}/{int(float(n))}</span>'
    if role.startswith('Leader'):
        ccol = TEAL if 'leading' in role else ORANGE if 'lagging' in role else COPPER
        lead = chip('LEADER', ccol, 'leading' in role) + ' '
    else:
        lead = ''
    st_txt = '' if _nan(sc) else f' <span style="color:{_score_col(sc)};">{float(sc):+.1f}</span>'
    title = _e(f"{g} · rank {'' if _nan(rk) else int(float(rk))} of {'' if _nan(n) else int(float(n))} by RS rating · "
               f"industry without this stock: {lab or 'n/a'} ({_s(r.get('ind_trend')).title()})"
               + (f" · {role}" if role else ''))
    rank_k = {'Leader · leading industry': 3, 'Leader': 2, 'Leader · lagging industry': 1}.get(role, 0)
    sk = rank_k * 1000 + (0 if _nan(sc) else float(sc) * 100) - (0 if _nan(rk) else float(rk))
    return f'<span title="{title}">{lead}{_e(short)}{rk_txt}{st_txt}</span>', sk


def _breakout_cell_raw(r):
    """(html, sort key): today's close above the prior 21-session / 252-session high, with today's volume ratio."""
    b21 = str(r.get('bo21')).lower() == 'true'
    b52 = str(r.get('bo52')).lower() == 'true'
    bpv = str(r.get('piv_bo')).lower() == 'true'      # v2: close above the active 10/10 pivot high
    if not (b21 or b52 or bpv):
        return '<span style="color:#6e675f;">—</span>', 0
    vr = r.get('vol_ratio')
    vtxt = '' if _nan(vr) else (f' <span class="sub" style="color:{TEAL if float(vr) >= 1.4 else DIM};">'
                                f'{float(vr):.1f}×</span>')
    ph = r.get('piv_hi')
    ptitle = '' if _nan(ph) else f' title="Above the 10/10 pivot high {float(ph):,.2f} ({_e(_s(r.get("piv_date")))})"'
    chips = ((chip('52W', COPPER, True) + ' ' if b52 else '') + (chip('21D', TEAL, True) + ' ' if b21 else '')
             + (f'<span{ptitle}>{chip("PIV", TEAL, True)}</span>' if bpv else ''))
    return chips + vtxt, (2 if b52 else 1 if b21 else 0.5) + (0 if _nan(vr) else min(float(vr), 9) / 10)


# ── v6.3 (13 Nov 2026): stop-width grey-out and "chasing" tag (studies S1 / S2, 12 Nov 2026) ──────────────────
MAX_STOP = 10.0     # % below the entry; Fabio's rule, supported with the 21 EMA exit in S1


def stop_width(r):
    """Stop distance in % of price for the row's setup: the Deep dip stop when there is one (trigger close - 2 ATR(14)),
    else 2 x ATR(14) % from the scan (atr_pct is a fraction). NaN when unknown."""
    if _s(r.get('_dd_mode')) and r.get('_side') != 'short':
        rp = r.get('dd_risk_pct')
        if not _nan(rp):
            return float(rp)
    ap = r.get('atr_pct')
    return float('nan') if _nan(ap) else 2 * float(ap) * 100


def _grey(html, w):
    tip = (f'Stop 2 ATR(14) = {w:.1f}% below the entry, wider than {MAX_STOP:.0f}%: skip, or size for it. In S1 these '
           'trades did worse than the rest and than random entries in equally volatile stocks (21 EMA exit).')
    return (f'<span style="opacity:0.38;" title="{_e(tip)}">{html}</span> '
            f'<span class="sub" style="color:{DIM};">stop {w:.0f}%</span>')


def _p50_os_chip(r) -> str:
    """v6.4 (14 Nov 2026): a reclaim / undercut of the 50-day (the Deep dip rule on the 50-day SMA, today or yesterday)
    after RSI(14) fell below 35 in the 10 sessions before. R1 (survivorship-free, 2009-26): -0.02R vs +0.19R for the other
    50-day reclaims, difference -0.26R (95% range -0.47 to -0.04), same sign in both eras and with survivors only.
    Provisional: avoid."""
    if str(r.get('p50_os')).lower() != 'true':
        return ''
    rv = r.get('p50_rsi10')
    tip = ('50-day reclaim after an oversold dip' + ('' if _nan(rv) else f' (lowest RSI(14) of the 10 sessions before: '
           f'{float(rv):.0f})') + '. In R1 these lost: -0.02R vs +0.19R for other 50-day reclaims (-0.26R, range -0.47 '
           'to -0.04; both eras). A pullback that turned into an oversold sell-off is no longer a pullback. Provisional: avoid.')
    return (f' <span title="{_e(tip)}" style="font-size:0.62rem;font-weight:700;color:#0a0a0a;background:{ORANGE};'
            f'padding:0 4px;border-radius:3px;">✕ oversold</span>')


# 8.22.0 (13 Dec 2026, Fabio): the scans can be combined, so each row says which scans of its side it is in
SETUP_CHIPS = {'DD': (TEAL, 'Deep dip (trigger, or on watch when the scan shows the watch list)'),
               'PB': (TEAL, 'Pullback to a rising 20- or 50-day SMA (momentum list)'),
               'BASE': (TEAL, 'Live base: in the base or near the pivot (momentum list, RS rating 70+)'),
               'BO': (TEAL, 'Breakout in the last 5 sessions, still above the pivot (momentum list, RS rating 70+)'),
               'MOM': (DIM, 'On the momentum list'),
               'SHORT': (ORANGE, 'On the short list'),
               'BASE↓': (ORANGE, 'Live bear base'),
               'BD': (ORANGE, 'Breakdown in the last 5 sessions'),
               'RALLY': (ORANGE, 'Rally to a falling 20- or 50-day SMA (short list)')}


def setups_codes(masks: dict, index) -> pd.Series:
    """8.22.0: per row, the codes of every scan mask it is in, in the dict's order, joined with '|' ('' = none)."""
    out = pd.Series('', index=index, dtype=object)
    for code, m in masks.items():
        m = pd.Series(m, index=index).fillna(False).astype(bool)
        out = out.where(~m, out.where(out == '', out + '|') + code)
    return out


def setups_cell(r):
    """8.22.0: chips for the row's '_setups' codes; sort value = number of setups (the list chip counts a tenth)."""
    codes = [c for c in _s(r.get('_setups')).split('|') if c in SETUP_CHIPS]
    if not codes:
        return '<span style="color:#6e675f;">—</span>', 0
    h = ''.join(f'<span title="{_e(SETUP_CHIPS[c][1])}" style="display:inline-block;border:1px solid {SETUP_CHIPS[c][0]}66;'
                f'color:{SETUP_CHIPS[c][0]};border-radius:3px;padding:0 4px;margin-right:3px;font-size:0.64rem;'
                f'font-family:IBM Plex Mono,monospace;">{_e(c)}</span>' for c in codes)
    k = sum(1.0 if c not in ('MOM', 'SHORT') else 0.1 for c in codes)
    return h, round(k, 1)


# 8.22.0: previous / next bar above the scan chart. It steps the scan table (scan_table/index.html exposes
#    __mrsScanStep / __mrsScanPos on the page), so it follows the table's current sort, like the arrow keys.
NAV_HTML = """<div id="nv" style="display:flex;align-items:center;gap:10px;font-family:Barlow,system-ui,sans-serif;
font-size:13px;color:#a89f95;margin:0;">
<button id="pv" title="Previous name (← key)">&#9664;</button><span id="ps" style="min-width:64px;text-align:center;
font-family:'IBM Plex Mono',monospace;color:#f3ece2;">&ndash;</span><button id="nx" title="Next name (→ key)">&#9654;</button>
<span style="font-size:11px;color:#6e675f;">← / → keys · the table's order</span></div>
<style>body{margin:0;background:transparent;} button{background:#121212;color:#f3ece2;border:1px solid #6e675f;
border-radius:6px;padding:1px 12px;font-size:12px;cursor:pointer;} button:hover{border-color:#e3b48e;color:#e3b48e;}</style>
<script>
var P = window.parent;
function upd() { try { var r = P.__mrsScanPos && P.__mrsScanPos();
  document.getElementById('ps').textContent = r ? (r[0] + 1) + ' of ' + r[1] : '\u2013'; } catch (e) {} }
function go(d) { try { if (P.__mrsScanStep) P.__mrsScanStep(d); } catch (e) {} setTimeout(upd, 60); }
document.getElementById('pv').onclick = function () { go(-1); };
document.getElementById('nx').onclick = function () { go(1); };
setInterval(upd, 400); upd();
</script>"""


def setup_cell(r):
    html, rank = _setup_cell_raw(r)
    os_ = _p50_os_chip(r)
    w = stop_width(r)
    if rank and not _nan(w) and w > MAX_STOP:
        return _grey(html, w) + os_, rank - 0.5
    if os_:
        return (html if rank else '') + os_, rank - 0.25 if rank else -1
    return html, rank


def breakout_cell(r):
    html, rank = _breakout_cell_raw(r)
    if not rank:
        return html, rank
    l5, cl = r.get('low_5d'), r.get('close')
    if not _nan(l5) and not _nan(cl) and float(cl) > 0 and r.get('_side') != 'short':
        p5 = (float(cl) - float(l5)) / float(cl) * 100
        html += (f' <span class="sub" title="Breakout stop under the 5-day low: +0.06R per trade vs a 2 ATR stop in S2 '
                 f'(both eras). Tested.">stop {float(l5):,.2f} ({p5:.1f}%)</span>')
    w = stop_width(r)
    if str(r.get('_chase')).lower() == 'true' and r.get('_side') != 'short':
        html += (' <span title="SPY is in the dip zone or the recovery phase: 21-day breakouts did worse than a random '
                 'entry then (S2: -0.06R with the rebound ticket open). Deep dips and pullbacks were the better location." '
                 f'style="font-size:0.62rem;font-weight:700;color:#0a0a0a;background:{COPPER};padding:0 4px;border-radius:3px;">'
                 'chasing</span>')
    if not _nan(w) and w > MAX_STOP:
        return _grey(html, w), rank - 0.5
    return html, rank

CSS = """
<style>
body{margin:0;background:transparent;font-family:Barlow,system-ui,sans-serif;}
.wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;min-width:1490px;}
th{background:#2a2724;color:#a89f95;font-size:0.70rem;font-weight:600;padding:7px 6px;text-align:right;white-space:nowrap;cursor:pointer;user-select:none;position:sticky;top:0;}
th.l,td.l{text-align:left;} th.c,td.c{text-align:center;}
th:first-child,td:first-child{position:sticky;left:0;z-index:2;box-shadow:inset -1px 0 0 #2a2724;}
th:first-child{z-index:3;}
th:hover{color:#e3b48e;}
td{background:#121212;color:#f3ece2;font-size:0.76rem;padding:6px 6px;text-align:right;border-bottom:1px solid #1a1918;white-space:nowrap;}
td.num{font-family:'IBM Plex Mono',monospace;font-size:0.76rem;}
tr:hover td{background:#1a1918;}
tr[data-t]{cursor:pointer;} tr.sel td{background:#2a2420 !important;} tr.sel td:first-child{box-shadow:inset 3px 0 0 #e3b48e;}
.sub{color:#a89f95;font-size:0.68rem;}
.sarr{margin-left:3px;font-size:0.62rem;}
</style>
"""

JS = """
<script>
var _c=-1,_a=false;
function srt(th){var col=+th.dataset.col;if(_c===col){_a=!_a}else{_c=col;_a=false}
document.querySelectorAll('.sarr').forEach(function(s){s.textContent=''});
document.getElementById('sa'+col).textContent=_a?'↑':'↓';
var tb=document.querySelector('#mt tbody');var rs=Array.from(tb.rows);
var num=rs.length&&!isNaN(parseFloat(rs[0].cells[col].dataset.s));
rs.sort(function(x,y){var a=x.cells[col].dataset.s,b=y.cells[col].dataset.s;
if(num){a=parseFloat(a);b=parseFloat(b);if(a===-999&&b===-999)return 0;if(a===-999)return 1;if(b===-999)return -1;}
return a<b?(_a?-1:1):a>b?(_a?1:-1):0});rs.forEach(function(r){tb.appendChild(r)})}
</script>
"""


def _row(r, today, sec_label, sec_score, leader_hold, yf_to_sector, clickable=False) -> str:
    """One table row (<tr>...</tr>) of the scan table."""
    h = ''
    t = _s(r.get('ticker'))
    sect = yf_to_sector.get(_s(r.get('sector')), _s(r.get('sector')))
    ssc = sec_score.get(sect)
    # RS label (held) + days + 1M chip
    hs = r.get('held_score')
    lab = _s(r.get('held_label')).title()
    days = r.get('days_in_label')
    tag = _s(r.get('tag_1m'))
    if tag == '1M ↓':                               # dropped 8 Nov 2026 (audit v2: Null); older scans may carry it
        tag = ''
    tag_html = chip(tag, TEAL, True) if tag else ''
    pend = _s(r.get('pending_label'))
    pend_html = f' <span style="color:#e3b48e;font-size:0.66rem;">→ {_e(pend.title())}</span>' if pend else ''
    rs_html = (f'<b style="color:{_rs_col(hs)};" title="{_e(RS_MODE_TIP.get(RS_MODE, ""))}">{"" if _nan(hs) else f"{float(hs):+.1f}"} {_e(lab)}</b>'
               f' <span class="sub">{"" if _nan(days) else str(int(float(days))) + "d"}</span> {tag_html}{pend_html}')
    ext = r.get('ext_atr')
    ez = _s(r.get('ext_zone'))
    ez = {'Stretched': 'Above', 'Extreme': 'Far above'}.get(ez, ez)   # labels before 28 Oct 2026
    mz = _s(r.get('mom_zone'))
    r5 = r.get('ret_5d')
    pb = _s(r.get('pullback'))
    pb_txt = '' if pb in ('', 'None') else f' <span class="sub">{_e(pb.lower())}</span>'
    mode = _s(r.get('pass_mode'))
    cs = chip(mode, TEAL if mode == 'STRICT' else COPPER, True) if mode else '<span style="color:#6e675f;">—</span>'
    eps = r.get('eps_qtr_yoy')
    atr_c = str(r.get('atr_compressed')).lower() == 'true'
    sq_html, sq_sort = squeeze_cell(r)
    ne = pd.to_datetime(_s(r.get('next_earnings')) or None, errors='coerce')
    if pd.isna(ne):
        e_html, e_sort = '<span style="color:#6e675f;">—</span>', 99999
    else:
        dd = (ne - today).days
        soon = 0 <= dd <= 7
        e_html = (f'<span style="color:{ORANGE if soon else "#a89f95"};font-weight:{700 if soon else 400};">'
                  f'{ne:%b %d}{" · " + str(dd) + "d" if 0 <= dd <= 14 else ""}</span>')
        e_sort = dd
    etf = leader_hold.get(t, '')
    p52 = r.get('pct_from_52w_high')
    if _nan(p52):
        p52 = r.get('pct_52w')
    p52c = DIM if _nan(p52) else TEAL if float(p52) > -0.05 else COPPER if float(p52) > -0.15 else ORANGE_M
    h += f'<tr data-t="{_e(t)}">' if clickable else '<tr>'
    h += f'<td class="l" data-s="{_e(t)}" title="{_e(_s(r.get("name")))}"><b>{_e(t)}</b></td>'
    su_c, su_k = setups_cell(r)                     # 8.22.0: every chosen-side scan the stock is in
    h += f'<td class="l" data-s="{su_k}">{su_c}</td>'
    hs_ = r.get('heat_score')                       # heat score 1-100 (heat_score.py, 4 Nov 2026)
    if _nan(hs_):
        h += '<td class="c" data-s="-999"><span style="color:#6e675f;">—</span></td>'
    else:
        hn_, hc_ = heat_score.band(float(hs_))
        h += (f'<td class="c" data-s="{float(hs_)}" title="Heat score {int(float(hs_))}/100 ({hn_}): RS rating, RS label '
              f'and trend tag, industry (group state + leader), sector, 52-week high, trend. Describes leadership, not a return '
              f'forecast: 2009–26, top-quartile heat earned the same as the universe (±0.3 pp a month). Descriptive.">'
              f'<span style="display:inline-block;min-width:30px;border-radius:3px;padding:0 5px;font-family:IBM Plex Mono,'
              f'monospace;font-weight:700;color:{hc_};background:#24211e;border:1px solid #3a3632;">'
              f'{int(float(hs_))}</span></td>')   # v8.1.0: muted (describes leadership, no edge)
    h += (f'<td class="l" data-s="{_e(sect)}"><span style="color:{_score_col(ssc)};">{etf_names.html(sect)}</span>'
          f'{" <span class=sub>" + _e(sec_label.get(sect, "").title()) + "</span>" if sec_label.get(sect) else ""}</td>')
    cl = r.get('close')
    cl_txt = '—' if _nan(cl) else '${:,.2f}'.format(float(cl))
    h += f'<td class="num" data-s="{_sv(cl)}">{cl_txt}</td>'
    h += f'<td class="num" data-s="{_sv(p52)}" style="color:{p52c};">{_pct(p52)}</td>'
    ph_html, ph_sort = phase_cell(r)                # 8.19.0: Phase chip, next to % 52W Hi
    h += f'<td class="c" data-s="{ph_sort}">{ph_html}</td>'
    h += f'<td class="l" data-s="{_sv(hs) * 1000 + (0 if _nan(days) else float(days))}">{rs_html}</td>'
    for k in ('rs_3m', 'rs_1m'):
        h += f'<td class="num" data-s="{_sv(r.get(k))}" style="color:{_col(r.get(k))};">{_pct(r.get(k))}</td>'
    # RS rating (3 Nov 2026): percentile 1-99 across the scanned universe; >= 80 = the Growth screen's RS gate
    rr = r.get('rs_rating')
    rr_c = _rr_col(rr)
    h += (f'<td class="num" data-s="{_sv(rr)}" style="color:{rr_c};" title="RS rating: weighted 12-month performance '
          f'(last quarter x2) ranked 1-99 across the scanned universe; 80+ = top 20%. {_e(RS_MODE_TIP.get(RS_MODE, ""))}">'
          f'{"—" if _nan(rr) else int(float(rr))}</td>')
    h += (f'<td class="num" data-s="{_sv(ext)}">{"—" if _nan(ext) else f"{float(ext):+.2f}"} '
          f'{chip(ez, EXT_COL.get(ez, DIM), ez in ("Near", "Just below"))}</td>')
    h += f'<td class="c" data-s="{_e(mz)}">{chip(mz, MOM_COL.get(mz, DIM), mz in ("Persistent", "Building"))}</td>'
    h += f'<td class="num" data-s="{_sv(r5)}" style="color:{_col(r5)};">{"—" if _nan(r5) else f"{float(r5):+.1f}%"}{pb_txt}</td>'
    h += rvol_cell(r)                               # 9 Nov 2026: RVOL column (sortable)
    h += f'<td class="c" data-s="{ {"STRICT": 2, "RELAXED": 1}.get(mode, 0) }">{cs}</td>'
    low = str(r.get('eps_low_base')).lower() == 'true'
    low_html = (' <span class="sub" title="Growth from a loss or a near-zero base a year ago (or above +300%): not '
                'counted for the Growth screen" style="color:#e3b48e;">low base</span>') if low else ''
    h += f'<td class="num" data-s="{_sv(eps)}" style="color:{DIM if low else _col(eps)};">{_pct(eps, 0)}{low_html}</td>'
    su_html, su_sort = setup_cell(r)                # 7 Nov 2026: replaces the ATR-compression column
    h += f'<td class="l" data-s="{su_sort}">{su_html}</td>'
    h += f'<td class="c" data-s="{sq_sort}">{sq_html}</td>'
    b_html, b_sort = base_cell(r)
    h += f'<td class="l" data-s="{b_sort}">{b_html}</td>'
    o_html, o_sort = breakout_cell(r)
    h += f'<td class="c" data-s="{o_sort}">{o_html}</td>'
    h += f'<td class="num" data-s="{e_sort}">{e_html}</td>'
    i_html, i_sort = ind_cell(r, etf)
    h += f'<td class="l" data-s="{i_sort}">{i_html}</td>'
    h += '</tr>'
    return h


# 8.7.2: the page shows all columns (22 from 8.19.0; the ticker column stays fixed while scrolling); this list is kept
# for callers. v6.4 (14 Nov 2026): 12 default columns in this order (page inventory, Fabio's choice): Ticker, Setup,
# Base / pivot, Breakout, RS rtg, Ext vs SMA50, RVOL, Earnings, % 52W Hi, then Squeeze, Industry, Heat; 8.19.0: Phase
# after % 52W Hi (indices from 5 on moved up by one).
# 8.22.0: + the Setups column at 1 (indices from 1 on moved up by one; the list itself is unchanged)
DEFAULT_COLS = [0, 17, 19, 20, 10, 11, 14, 21, 5, 6, 18, 22, 2]


def build_html(df: pd.DataFrame, sec_label: dict, sec_score: dict, leader_hold: dict, yf_to_sector: dict,
               clickable: bool = False, cols: list = None) -> str:
    """df: filtered scan rows. sec_label/sec_score: display sector -> held label / score.
    leader_hold: ticker -> industry ETF on the buy-leaders list whose top 10 holds it.
    cols: indices into HEAD to show, in this order (None = all 23; 8.22.0: + Setups)."""
    today = pd.Timestamp.today().normalize()
    idx = list(range(len(HEAD))) if cols is None else list(cols)
    css = CSS if cols is None else CSS.replace('min-width:1490px', 'min-width:%dpx' % max(700, 70 * len(idx)))
    h = css + '<div class="wrap"><table id="mt"><thead><tr>'
    for i, k in enumerate(idx):
        lbl, cls = HEAD[k]
        h += f'<th class="{cls}" data-col="{i}" onclick="srt(this)">{lbl}<span class="sarr" id="sa{i}"></span></th>'
    h += '</tr></thead><tbody>'
    for _, r in df.iterrows():
        row = _row(r, today, sec_label, sec_score, leader_hold, yf_to_sector, clickable)
        if cols is not None:
            tr = re.match(r'<tr[^>]*>', row).group(0)
            tds = re.findall(r'<td\b.*?</td>', row, flags=re.S)
            row = tr + ''.join(tds[k] for k in idx) + '</tr>'
        h += row
    h += '</tbody></table></div>' + ('' if clickable else JS)
    return h


VCSS = """
<style>
.vt{width:100%;border-collapse:collapse;font-family:Barlow,system-ui,sans-serif;}
.vt th{background:transparent;color:#a89f95;font-size:0.70rem;font-weight:600;text-align:left;padding:4px 10px 4px 0;
       white-space:nowrap;vertical-align:top;cursor:default;position:static;width:1%;}
.vt td{background:transparent;color:#f3ece2;font-size:0.76rem;padding:4px 0;text-align:left !important;
       border-bottom:1px solid #1a1918;white-space:normal;}
.vt td.num{font-family:'IBM Plex Mono',monospace;}
.vt .sub{color:#a89f95;font-size:0.68rem;}
</style>
"""


def vertical_html(r, sec_label: dict, sec_score: dict, leader_hold: dict, yf_to_sector: dict) -> str:
    """The same cells as one scan-table row, as a label / value list (watchlist side panel, 4 Nov 2026)."""
    row = _row(r, pd.Timestamp.today().normalize(), sec_label, sec_score, leader_hold, yf_to_sector)
    tds = re.findall(r'<td\b.*?</td>', row, flags=re.S)
    pairs = list(zip([lbl for lbl, _ in HEAD], tds))
    half = (len(pairs) + 1) // 2
    h = VCSS + '<div style="display:flex;flex-wrap:wrap;gap:0 18px;">'
    for part in (pairs[:half], pairs[half:]):        # two columns side by side (one column on a narrow screen)
        h += '<table class="vt" style="flex:1 1 240px;width:auto;">'
        for lbl, td in part:
            h += f'<tr><th>{lbl}</th>{td}</tr>'
        h += '</table>'
    return h + '</div>'
