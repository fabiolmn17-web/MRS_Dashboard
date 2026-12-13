"""
sector_view.py — Sector -> industry -> top-10-holdings drill-down table
========================================================================
Builds the HTML for the dashboard's sector table. Click a sector to open its
industries (industry ETFs, same RS metrics and score as the sector row); click
an industry to open its top 10 holdings (scanner-style metrics).

Sector rows are computed live in app.py (build_sector_table). Industry and
holdings rows come from the nightly job (StockScanner/run_industry.py).

8.17.0 (1 Dec 2026): a Momentum list column on the right. Sector rows: names of the sector on the scanner's momentum
list / names of the sector in the scan. Industry rows: names among the ETF's top-10 holdings on the list / holdings.
Clicking the number opens the names under the row (hidden checkbox + label, pure CSS).
8.17.1: the table runs in a small two-way component (sector_table/index.html): opening a list also sends its row to the
app, which sets the scanner to the Momentum list for that sector / ETF basket (one list open at a time).
"""
import html as _html
import math

import pandas as pd
from scan_view import squeeze_cell

# ── palette (same as the rest of the dashboard) ───────────────────────────────
GREEN, LGREEN, RED, LRED, ORANGE, GREY = '#85cac5', '#649995', '#f4a062', '#b9805a', '#b9805a', '#9b958f'

TREND_CFG = {
    'IMPROVING': ('↑ IMPROVING', '#85cac5', 'rgba(133,202,197,0.18)'),
    'FADING':    ('↓ FADING',    '#f4a062', 'rgba(244,160,98,0.18)'),
    'STABLE+':   ('→ STABLE',    '#649995', 'rgba(0,0,0,0)'),
    'STABLE-':   ('→ STABLE',    '#b9805a', 'rgba(0,0,0,0)'),
    'NEUTRAL':   ('— NEUTRAL',   '#9b958f', 'rgba(0,0,0,0)'),
}


def _nan(v):
    try:
        return v is None or math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _pct(v, dec=1):
    if _nan(v):
        return '—'
    v = float(v)
    return f'{"+" if v > 0 else ""}{v * 100:.{dec}f}%'


def _col(v):
    if _nan(v):
        return GREY
    v = float(v)
    return GREEN if v > 0 else RED if v < 0 else GREY


def _score_col(v):
    if _nan(v):
        return GREY
    v = float(v)
    if v >= 1.0:  return GREEN
    if v >= 0.5:  return LGREEN
    if v <= -1.0: return RED
    if v <= -0.5: return ORANGE
    return GREY


def _e(s):
    return _html.escape(str(s), quote=True)


GRID = 'grid-template-columns:minmax(190px,2.2fr) 0.55fr 0.95fr repeat(9,minmax(56px,0.72fr)) 1.05fr minmax(190px,1.9fr);'

CSS = (
    '<style>'
    '.sv{overflow-x:auto;margin-top:6px;font-size:0.80rem;}'
    '.sv .in{min-width:1290px;}'
    '.sv .g{display:grid;' + GRID + 'align-items:center;}'
    '.sv .g>div{padding:6px 10px;text-align:right;white-space:nowrap;color:#f3ece2;}'
    '.sv .g>div.l{text-align:left;} .sv .g>div.c{text-align:center;}'
    '.sv .hd{background:#2a2724;border-bottom:1px solid #2a2724;}'
    '.sv .hd>div{color:#a89f95 !important;font-size:0.72rem;font-weight:600;padding:7px 10px;}'
    '.sv .sr{background:#121212;border-bottom:1px solid #1a1918;}'
    '.sv details>summary{list-style:none;cursor:pointer;}'
    '.sv details>summary::-webkit-details-marker{display:none;}'
    '.sv details>summary::marker{content:"";}'
    '.sv details.sec>summary:hover{background:#1a1918;}'
    '.sv .ir{background:#0a0a0a;border-bottom:1px solid #1a1918;font-size:0.77rem;}'
    '.sv details.ind>summary:hover{background:#121212;}'
    '.sv .ir>div.l{padding-left:30px;}'
    '.sv .car{display:inline-block;width:16px;color:#a89f95;font-size:0.85rem;}'
    '.sv .car::before{content:"▸";}'
    '.sv details[open]>summary .car::before{content:"▾";}'
    '.sv .sub{font-size:0.70rem;}'
    '.sv .cnt{color:#9b958f;font-size:0.68rem;font-weight:400;margin-left:6px;}'
    '.sv .hp{background:#0a0a0a;padding:4px 10px 10px 30px;border-bottom:1px solid #1a1918;}'
    '.sv table.hold{width:100%;border-collapse:collapse;margin:2px 0 0 0;}'
    '.sv table.hold th{background:#121212;color:#a89f95;font-size:0.68rem;font-weight:600;padding:5px 8px;'
    'text-align:right;border-bottom:1px solid #2a2724;white-space:nowrap;}'
    '.sv table.hold th.l{text-align:left;} .sv table.hold th.c{text-align:center;}'
    '.sv table.hold td{background:#0a0a0a;font-size:0.75rem;padding:5px 8px;border-bottom:1px solid #121212;'
    'text-align:right;white-space:nowrap;color:#f3ece2;}'
    '.sv table.hold td.l{text-align:left;} .sv table.hold td.c{text-align:center;}'
    '.sv table.hold,.sv table.hold th,.sv table.hold td{border-left:none;border-right:none;border-top:none;}'
    '.sv .ctl{font-size:0.72rem;color:#a89f95;margin:2px 0 6px 0;}'
    '.sv .note{font-size:0.70rem;color:#9b958f;margin-top:6px;line-height:1.5;white-space:normal;}'
    '.sv .meta{font-weight:400;font-size:0.68rem;}'
    '.sv .dl{color:#a89f95;font-family:"IBM Plex Mono",monospace;}'
    '.sv .pend{color:#e3b48e;margin-left:4px;}'
    '.chip{display:inline-block;border:1px solid;border-radius:3px;padding:0 4px;margin-left:4px;font-size:0.66rem;'
    'font-weight:700;line-height:1.35;}'
    # 8.17.0: momentum-list column and the inline names list
    '.sv.wm .in{min-width:1390px;}'
    '.sv.wm .g{grid-template-columns:minmax(190px,2.2fr) 0.55fr 0.95fr repeat(9,minmax(56px,0.72fr)) 1.05fr minmax(190px,1.9fr) minmax(96px,0.8fr);}'
    '.sv .mck{display:none;}'
    '.sv .mlist{display:none;background:#0a0a0a;border-bottom:1px solid #2a2724;padding:8px 10px 10px 30px;}'
    # names right under the row: inside the <details> when it is open, after it when it is closed
    '.sv .sw>.mck:checked~details:not([open])~.mlist,.sv .sw>.mck:checked~.g~.mlist,'
    '.sv .iw>.mck:checked~details:not([open])~.mlist,'
    '.sv .sw>.mck:checked~details>.mlist,.sv .iw>.mck:checked~details>.mlist{display:block;}'
    '.sv .iw>.mlist{padding-left:46px;}'
    '.sv .mbtn{display:inline-block;cursor:pointer;border:1px solid #649995;border-radius:4px;padding:1px 8px;'
    'color:#85cac5;font-weight:700;font-family:"IBM Plex Mono",monospace;font-size:0.76rem;line-height:1.5;}'
    '.sv .mbtn:hover{background:rgba(133,202,197,0.14);}'
    '.sv .mbtn .of{color:#6e675f;font-weight:400;margin-left:1px;}'
    '.sv .sw>.mck:checked~details>summary .mbtn,.sv .sw>.mck:checked~.g .mbtn,'
    '.sv .iw>.mck:checked~details>summary .mbtn{background:#85cac5;color:#0a0a0a;border-color:#85cac5;}'
    '.sv .sw>.mck:checked~details>summary .mbtn .of,.sv .sw>.mck:checked~.g .mbtn .of,'
    '.sv .iw>.mck:checked~details>summary .mbtn .of{color:#2a2724;}'
    '.sv .m0{color:#6e675f;font-family:"IBM Plex Mono",monospace;font-size:0.76rem;}'
    '.sv .mhd{font-size:0.70rem;color:#a89f95;margin:0 0 6px 0;white-space:normal;}'
    '.sv .mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:4px 6px;}'
    '.sv .mc{display:flex;align-items:baseline;gap:6px;background:#121212;border:1px solid #1a1918;border-radius:4px;'
    'padding:3px 7px;font-size:0.74rem;white-space:nowrap;overflow:hidden;}'
    '.sv .mc b{color:#f3ece2;min-width:44px;} .sv .mc .rt{color:#a89f95;font-family:"IBM Plex Mono",monospace;font-size:0.70rem;}'
    '.sv .mc .r3{font-family:"IBM Plex Mono",monospace;font-size:0.70rem;}'
    '.sv .mc .pb{color:#e3b48e;font-size:0.62rem;border:1px solid #b9805a;border-radius:3px;padding:0 3px;}'
    '.sv .go{color:#e3b48e;cursor:pointer;margin-left:6px;font-weight:600;white-space:nowrap;}'
    '.sv .go:hover{text-decoration:underline;}'
    '</style>'
)


def _metric_cells(r, score_txt=True):
    """The ten numeric/trend/score cells shared by sector and industry rows."""
    out = ''
    if _nan(r.get('Close')):
        out += '<div>—</div>'
    else:
        dc = r.get('DailyChg')
        dcc = GREEN if (not _nan(dc) and float(dc) >= 0) else LRED
        dct = '' if _nan(dc) else f'<br><span class="sub" style="color:{dcc};">{"+" if float(dc) >= 0 else ""}{float(dc) * 100:.2f}%</span>'
        out += f'<div>${float(r["Close"]):,.2f}{dct}</div>'
    for k in ['YTD', '1Y', '6M', '3M', '1M', 'RS 1Y', 'RS 6M', 'RS 3M', 'RS 1M']:
        out += f'<div style="color:{_col(r.get(k))};">{_pct(r.get(k))}</div>'
    t_lbl, t_col, t_bg = TREND_CFG.get(r.get('Trend', 'NEUTRAL'), TREND_CFG['NEUTRAL'])
    bg = '' if t_bg == 'rgba(0,0,0,0)' else f'background:{t_bg};'
    out += f'<div class="c" style="{bg}color:{t_col};font-weight:700;font-size:0.75rem;align-self:stretch;display:flex;align-items:center;justify-content:center;">{t_lbl}</div>'
    sc = r.get('Score')
    if _nan(sc):
        out += '<div style="color:#9b958f;">no data</div>'
    else:
        sc = float(sc)
        lbl = r.get('Label', '')
        out += (f'<div style="color:{_score_col(sc)};font-weight:700;">{"+" if sc > 0 else ""}{sc:.1f}&nbsp; {_e(lbl)}'
                f'{_label_meta(r)}</div>')
    return out


def _txt(v):
    return '' if _nan(v) and not isinstance(v, str) else str(v)


def chip_1m(tag: str) -> str:
    """RS 1M early-warning chip (shown, not scored)."""
    if tag == '1M ↓':                       # dropped 8 Nov 2026 (audit v2: Null); older CSVs may still carry it
        return ''
    if tag == '1M ↑':
        return ('<span class="chip" style="color:#85cac5;background:rgba(133,202,197,0.18);border-color:#85cac5;"'
                ' title="Outperforming name whose RS 1M is positive: the last month is leading SPY">1M ↑</span>')
    return ''


def _label_meta(r) -> str:
    """Second line of the Score cell: days in label, pending change, RS 1M chip."""
    parts = []
    d = r.get('DaysInLabel')
    if not _nan(d):
        capped = str(r.get('DaysCapped')).lower() == 'true'
        parts.append(f'<span class="dl" title="Sessions since the held label last changed">'
                     f'{"≥" if capped else ""}{int(float(d))}d</span>')
    pl = _txt(r.get('PendingLabel'))
    if pl:
        pdays = r.get('PendingDays')
        k = 0 if _nan(pdays) else int(float(pdays))
        parts.append(f'<span class="pend" title="Raw label differs; it replaces the held label after 3 sessions in a row">'
                     f'→ {_e(pl.title())} {k}/3</span>')
    c = chip_1m(_txt(r.get('Tag1M')))
    if c:
        parts.append(c)
    return ('<br><span class="meta">' + ' '.join(parts) + '</span>') if parts else ''


def _holdings_table(h: pd.DataFrame, mom_on=None) -> str:
    if h is None or h.empty:
        return '<div class="note" style="margin:4px 0;">Holdings not available for this ETF.</div>'
    s = '<table class="hold"><thead><tr>'
    cols = [('#', 'c'), ('Ticker', 'l'), ('Name', 'l'), ('Weight', ''), ('Close', ''), ('% 52W Hi', ''),
            ('RS Score', ''), ('RS 1Y', ''), ('RS 6M', ''), ('RS 3M', ''), ('RS 1M', ''), ('ATR', 'c'), ('Squeeze', 'c')]
    if mom_on is not None:                      # 8.17.0: on the scanner's momentum list
        cols.append(('Momentum list', 'c'))
    for lbl, cls in cols:
        s += f'<th class="{cls}">{lbl}</th>'
    s += '</tr></thead><tbody>'
    for _, r in h.sort_values('rank').iterrows():
        w = r.get('weight')
        w_txt = '—' if _nan(w) else f'{float(w) * 100:.1f}%'
        close = r.get('close')
        if _nan(close):
            close_txt = '—'
        else:
            dc = r.get('daily_chg')
            dcc = GREEN if (not _nan(dc) and float(dc) >= 0) else LRED
            dct = '' if _nan(dc) else f' <span class="sub" style="color:{dcc};">{"+" if float(dc) >= 0 else ""}{float(dc) * 100:.2f}%</span>'
            close_txt = f'${float(close):,.2f}{dct}'
        ath = r.get('pct_from_52w_high')
        if _nan(ath):
            ath_txt, ath_col = '—', GREY
        else:
            ath = float(ath)
            ath_txt = f'{ath * 100:+.1f}%'
            ath_col = GREEN if ath > -0.05 else LRED if ath < -0.15 else '#e3b48e'
        rc = r.get('rs_composite')
        rc_txt = '—' if _nan(rc) else f'{float(rc):+.1f}'
        atr = str(r.get('atr_compressed')).lower() == 'true'
        s += '<tr>'
        s += f'<td class="c" style="color:#9b958f;">{int(r["rank"])}</td>'
        s += f'<td class="l"><b style="color:#f3ece2;">{_e(r["ticker"])}</b></td>'
        s += f'<td class="l" style="color:#a89f95;">{_e(str(r.get("name", ""))[:30])}</td>'
        s += f'<td style="color:#a89f95;">{w_txt}</td>'
        s += f'<td>{close_txt}</td>'
        s += f'<td style="color:{ath_col};font-weight:600;">{ath_txt}</td>'
        s += f'<td style="color:{_score_col(rc)};font-weight:700;">{rc_txt}</td>'
        for k in ['rs_1y', 'rs_6m', 'rs_3m', 'rs_1m']:
            s += f'<td style="color:{_col(r.get(k))};">{_pct(r.get(k))}</td>'
        s += f'<td class="c" style="color:{"#e8dccb" if atr else "#6e675f"};">{"●" if atr else "—"}</td>'
        s += f'<td class="c">{squeeze_cell(r)[0]}</td>'
        if mom_on is not None:
            on = str(r['ticker']).strip() in mom_on
            s += f'<td class="c" style="color:{"#85cac5" if on else "#6e675f"};">{"●" if on else "—"}</td>'
        s += '</tr>'
    s += '</tbody></table>'
    return s


# ── 8.17.0: momentum list by sector and by industry ETF ──────────────────────────────────────────────────
def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(['true', '1', 'yes'])


def _str(v) -> str:
    return v.strip() if isinstance(v, str) else ''


def liquid(df: pd.DataFrame) -> pd.Series:
    """The scanner's liquidity rule (7 Nov 2026), one definition for the scanner and the sector table: 50-day average
    volume >= 500K (unknown passes) and ADR% >= 3. Scans before 7 Nov 2026: ADR% approximated by ATR% of price."""
    num = lambda c: pd.to_numeric(df[c], errors='coerce') if c in df.columns else pd.Series(float('nan'), index=df.index)
    if 'adr_pct' in df.columns:
        adr, av = num('adr_pct'), num('avg_vol50')
    else:
        adr, av = num('atr_pct') * 100, num('avg_volume_50d')
    return (av.isna() | (av >= 500_000)) & (adr >= 3)


def momentum_map(scan_df, hold_df, yf_map=None) -> dict:
    """Names on the scanner's momentum list (nightly `mom_list` column), by display sector and by industry ETF.

    Same list as the scanner shows: mom_list AND the scanner's liquidity rule (liquid()).
    Returns {'sec': {sector: dict(n, tot, names)}, 'etf': {ETF: dict(n, tot, names)}, 'on': set of tickers}, where
    names are dicts (ticker, name, group, rating, rs3m, ext, pb) sorted by RS 3M, strongest first. Sector: n of tot
    liquid scanned names in the sector. ETF: n of its top-10 holdings (tot = holdings listed). Empty dict without a scan."""
    if scan_df is None or len(scan_df) == 0 or 'mom_list' not in scan_df.columns or 'ticker' not in scan_df.columns:
        return {}
    yf_map = yf_map or {}
    d = scan_df.copy()
    d['ticker'] = d['ticker'].astype(str).str.strip()
    if 'sector' in d.columns:
        d['_sec'] = d['sector'].map(lambda x: yf_map.get(_str(x), _str(x)))
    else:
        d['_sec'] = ''
    d['_r3'] = pd.to_numeric(d['rs_3m'], errors='coerce') if 'rs_3m' in d.columns else float('nan')
    liq = liquid(d)
    on = d[_true(d['mom_list']) & liq].sort_values('_r3', ascending=False, na_position='last')

    def rows(x):
        out = []
        for _, r in x.iterrows():
            g = _str(r.get('ind_group')) or _str(r.get('industry'))
            out.append(dict(ticker=r['ticker'], name=_str(r.get('name')), group=g, rating=r.get('rs_rating'),
                            rs3m=r.get('_r3'), ext=r.get('ext_atr'), pb=_str(r.get('pb_setup'))))
        return out

    sec = {}
    tot = d[liq].groupby('_sec').size().to_dict()
    for k, g in on.groupby('_sec', sort=False):
        if k:
            sec[k] = dict(n=len(g), tot=int(tot.get(k, len(g))), names=rows(g))
    etf = {}
    if hold_df is not None and len(hold_df) and {'ETF', 'ticker'} <= set(hold_df.columns):
        on_set = set(on['ticker'])
        for e, h in hold_df.groupby('ETF'):
            tk = [t for t in h['ticker'].astype(str).str.strip() if t]
            x = on[on['ticker'].isin([t for t in tk if t in on_set])]
            etf[e] = dict(n=len(x), tot=len(tk), names=rows(x))
    return dict(sec=sec, etf=etf, on=set(on['ticker']))


def _mom_cell(key: str, m) -> str:
    """Last cell of a row: 'n /tot' as a label for the row's hidden checkbox (opens the names), or a dim count."""
    if not m or not m.get('tot'):
        return '<div class="c"><span class="m0">—</span></div>'
    if m['n'] == 0:
        return f'<div class="c"><span class="m0">0 /{m["tot"]}</span></div>'
    return (f'<div class="c"><label for="{_e(key)}" class="mbtn" title="Show the {m["n"]} names on the momentum list">'
            f'{m["n"]}<span class="of">/{m["tot"]}</span></label></div>')


def _mom_list(m, what: str) -> str:
    """The names under a row: compact tiles (ticker · RS rating · RS 3M · pullback tag), strongest RS 3M first."""
    if not m or not m.get('n'):
        return ''
    h = (f'<div class="mhd">{m["n"]} {what} on the momentum list, strongest RS 3M first · ticker · RS rating · '
         'RS 3M vs SPY · PB = on the Pullbacks scan. The scanner below now shows this list. '
         '<span class="go" title="Scroll down to the scanner">Go to the scanner ↓</span></div><div class="mgrid">')
    for r in m['names']:
        rt = '' if _nan(r.get('rating')) else f'{float(r["rating"]):.0f}'
        r3 = r.get('rs3m')
        r3t = '' if _nan(r3) else f'{float(r3) * 100:+.0f}%'
        ext = r.get('ext')
        tip = ' · '.join(x for x in [r.get('name', '')[:40], r.get('group', ''), (f'RS rating {rt}' if rt else ''),
                                      ('' if _nan(r3) else f'RS 3M {float(r3) * 100:+.1f}%'),
                                      ('' if _nan(ext) else f'{float(ext):+.1f} ATR vs the 50-day'), r.get('pb', '')] if x)
        h += (f'<span class="mc" title="{_e(tip)}"><b>{_e(r["ticker"])}</b><span class="rt">{rt}</span>'
              f'<span class="r3" style="color:{_col(r3)};">{r3t}</span>'
              + ('<span class="pb">PB</span>' if r.get('pb') else '') + '</span>')
    return h + '</div>'


def _sort(df: pd.DataFrame, col: str, asc: bool) -> pd.DataFrame:
    if df is None or df.empty or col not in df.columns:
        return df
    return df.sort_values(col, ascending=asc, na_position='last')


def build_drilldown_html(sec_df: pd.DataFrame, ind_df, hold_df, sort_col: str, sort_asc: bool,
                         ind_as_of: str = None, mom: dict = None, mom_as_of: str = None) -> str:
    """HTML for st.markdown(unsafe_allow_html=True): native <details> rows, no iframe, no JS.
    mom (8.17.0): momentum_map(); adds the Momentum list column and the names under each row
    (hidden checkbox per row + <label> on the count; CSS shows the names when the box is ticked).

    Single line (no blank lines / indentation) so the markdown parser passes it through.
    """
    have_ind = ind_df is not None and len(ind_df) > 0
    hold_by_etf = {}
    if hold_df is not None and len(hold_df) > 0 and 'ETF' in hold_df.columns:
        hold_by_etf = {etf: g for etf, g in hold_df.groupby('ETF')}
    wm = bool(mom)
    msec, metf, mon = (mom.get('sec', {}), mom.get('etf', {}), mom.get('on', set())) if wm else ({}, {}, None)

    h = CSS + f'<div class="sv{" wm" if wm else ""}"><div class="ctl">'
    h += ('Click a sector to see its industries, then an industry to see its top 10 holdings.' if have_ind
          else 'Industry drill-down not available yet: it is produced by the nightly scanner job.')
    if wm:
        h += ' Click a number under Momentum list to see those names here and in the scanner below.'
    h += '</div><div class="in"><div class="g hd">'
    hdr = [('Sector / Industry', 'l'), ('ETF', ''), ('Close', ''), ('YTD', ''), ('1Y', ''), ('6M', ''),
           ('3M', ''), ('1M', ''), ('RS 1Y', ''), ('RS 6M', ''), ('RS 3M', ''), ('RS 1M', ''), ('6M&#8594;3M Trend', 'c'), ('Score', '')]
    if wm:
        hdr.append(('Momentum list', 'c'))
    for lbl, cls in hdr:
        h += f'<div class="{cls}">{lbl}</div>'
    h += '</div>'

    for _, srow in sec_df.iterrows():
        inds = ind_df[ind_df['Sector'] == srow['Sector']] if have_ind else pd.DataFrame()
        inds = _sort(inds, sort_col, sort_asc)
        click = len(inds) > 0
        cnt = (f'<span class="cnt">{len(inds)} industr{"y" if len(inds) == 1 else "ies"}</span>' if click else '')
        cells = (f'<div class="l"><span class="car"></span><b style="color:#f3ece2;">{_e(srow["Sector"])}</b>{cnt}</div>'
                 if click else f'<div class="l"><span style="display:inline-block;width:14px;"></span>'
                               f'<b style="color:#f3ece2;">{_e(srow["Sector"])}</b></div>')
        cells += f'<div style="color:#a89f95;">{_e(srow["ETF"])}</div>' + _metric_cells(srow)
        skey = f'svm-{srow["ETF"]}'
        sm = msec.get(srow['Sector']) if wm else None
        if wm:
            cells += _mom_cell(skey, sm)
            h += f'<div class="sw"><input type="checkbox" class="mck" id="{_e(skey)}" data-k="{_e("S|" + str(srow["Sector"]))}">'
        if not click:
            h += f'<div class="g sr">{cells}</div>'
        else:
            h += f'<details class="sec"><summary class="g sr">{cells}</summary>'
            if wm:
                h += f'<div class="mlist">{_mom_list(sm, "names of the sector")}</div>'
            for _, irow in inds.iterrows():
                icells = (f'<div class="l"><span class="car"></span><span style="color:#a89f95;">{_e(irow["Industry"])}</span></div>'
                          f'<div style="color:#a89f95;">{_e(irow["ETF"])}</div>' + _metric_cells(irow))
                ikey = f'svm-i-{irow["ETF"]}'
                im = metf.get(irow['ETF']) if wm else None
                if wm:
                    icells += _mom_cell(ikey, im)
                    h += f'<div class="iw"><input type="checkbox" class="mck" id="{_e(ikey)}" data-k="{_e("E|" + str(irow["ETF"]))}">'
                h += (f'<details class="ind"><summary class="g ir">{icells}</summary>'
                      + (f'<div class="mlist">{_mom_list(im, "of its top-10 holdings")}</div>' if wm else '')
                      + f'<div class="hp">{_holdings_table(hold_by_etf.get(irow["ETF"]), mon)}</div></details>')
                if wm:
                    h += f'<div class="mlist">{_mom_list(im, "of its top-10 holdings")}</div></div>'
            h += '</details>'
        if wm:
            h += f'<div class="mlist">{_mom_list(sm, "names of the sector")}</div></div>'

    h += '</div>'
    note = ('RS = additive return differential vs SPY. Trend = direction of the label: ↑ IMPROVING / ↓ FADING = upgraded / downgraded in the last 21 sessions, → STABLE otherwise (v5.5). '
            'Score = sign-based composite of RS 1Y / 6M / 3M (range -1.5 to +1.5); RS 1M (21 sessions, same formula) is shown but not scored. '
            'Label hold: the label (and trend) change only after the new reading has held 3 sessions in a row; '
            'Nd = sessions in the current label, "→ X k/3" = a change in progress. '
            '1M ↑ = outperforming name with positive RS 1M (watch only, not scored; the 1M ↓ warning was dropped on 8 Nov 2026: '
            'leaders with a negative RS 1M did not do worse). '
            'Sector rows: live, cached hourly. ')
    if have_ind:
        note += (f'Industry rows (industry ETFs, same formula) and top 10 holdings: nightly'
                 f'{", as of " + _e(ind_as_of) if ind_as_of else ""}. '
                 'Holdings: weight in the ETF, % 52W Hi = distance from the 52-week closing high, '
                 'RS Score = same composite, ATR <span style="color:#e8dccb">●</span> = bottom 35th pctile, Squeeze = squeeze level (High / Mid / Low compression, Fired ↑/↓ today). '
                 'Some industry ETFs hold non-US listings.')
    if wm:
        note += (' Momentum list = the scanner\'s momentum list (held RS +1 or higher, above the 200-day, 50-day above the '
                 f'200-day; liquid names only, as in the scanner), nightly scan{" of " + _e(mom_as_of) if mom_as_of else ""}. '
                 'Sector rows: names on the list / liquid names of the sector in the scan. Industry rows: names on the list '
                 'among the ETF\'s top 10 holdings / holdings '
                 'listed. Descriptive: being on the list is not a tested edge outside the DIP ZONE.')
    h += f'<div class="note">{note}</div></div>'
    return h.replace('\n', ' ')


# ── 8.18.0 (2 Dec 2026, Fabio): the industry lists (market_state.leaders_html / avoid_html) get a count column like the
#    sector table: momentum-list names among the ETF's top 10 (leaders) and Deep dip setups among them (laggards).
DIP_SHOW = ('Triggers (today or yesterday)', 'Watch: within 1 ATR of the line')   # = the scanner's Deep dip "Show"


def deep_dip_map(scan_df, hold_df) -> dict:
    """Deep dip setups among each industry ETF's top-10 holdings, as the scanner's Deep dip scan defines them (liquid(),
    >= 25% above the 52-week low): triggers today or yesterday (dd_trig, dd_days <= 1) and the watch list (20 closes
    above the 200 / 250 SMA, now within 1 ATR above it, no trigger yet: dd_watch). The scanner's own optional filters
    (squeeze, earnings, depth) are not applied, as for the momentum counts.
    Returns {ETF: dict(n, tot, trig, watch, names)}; names = dicts (ticker, name, kind 'trig' / 'watch', what, risk,
    atr, rating), triggers first, then the watch list closest to the line. Empty dict without a scan or holdings."""
    if (scan_df is None or len(scan_df) == 0 or 'ticker' not in scan_df.columns or hold_df is None
            or len(hold_df) == 0 or not {'ETF', 'ticker'} <= set(hold_df.columns)):
        return {}
    d = scan_df.copy()
    d['ticker'] = d['ticker'].astype(str).str.strip()

    def num(c):
        return pd.to_numeric(d[c], errors='coerce') if c in d.columns else pd.Series(float('nan'), index=d.index)

    def txt(c):
        if c not in d.columns:
            return pd.Series('', index=d.index)
        return d[c].fillna('').astype(str).str.strip().replace('nan', '')

    base = liquid(d) & (num('off_lo252') >= 25)
    trig = base & (txt('dd_trig') != '') & (num('dd_days') <= 1)
    watch = base & (txt('dd_watch') != '') & ~trig
    d['_kind'] = ''
    d.loc[watch, '_kind'] = 'watch'
    d.loc[trig, '_kind'] = 'trig'
    d['_o'] = (d['_kind'] == 'watch').astype(int)
    d['_a'] = num('dd_watch_atr')
    cand = d[d['_kind'] != ''].sort_values(['_o', '_a'], na_position='last')
    out = {}
    for e, h in hold_df.groupby('ETF'):
        tk = [t for t in h['ticker'].astype(str).str.strip() if t]
        x = cand[cand['ticker'].isin(tk)]
        names = []
        for _, r in x.iterrows():
            if r['_kind'] == 'trig':
                dd = pd.to_numeric(r.get('dd_days'), errors='coerce')
                when = 'today' if dd == 0 else 'yesterday'
                sma = '' if _nan(r.get('dd_sma')) else f' {float(r["dd_sma"]):.0f}'
                what = f'{_str(r.get("dd_trig"))}{sma} · {when}'
                risk = r.get('dd_risk_pct')
            else:
                what, risk = _str(r.get('dd_watch')), None
            names.append(dict(ticker=r['ticker'], name=_str(r.get('name')), kind=r['_kind'], what=what, risk=risk,
                              atr=r.get('_a'), rating=r.get('rs_rating')))
        out[e] = dict(n=len(x), tot=len(tk), trig=int((x['_kind'] == 'trig').sum()),
                      watch=int((x['_kind'] == 'watch').sum()), names=names)
    return out


def count_cell(cid: str, k: str, m, what: str) -> str:
    """Count cell for an industry table row (market_state): hidden checkbox + 'n /tot' label that opens the names row
    (CSS :has) and, in the two-way component, sets the scanner. A dim count without names."""
    if not m or not m.get('tot'):
        return '<span class="m0">—</span>'
    if m['n'] == 0:
        return f'<span class="m0">0 /{m["tot"]}</span>'
    return (f'<input type="checkbox" class="mck" id="{_e(cid)}" data-k="{_e(k)}">'
            f'<label for="{_e(cid)}" class="mbtn" title="Show the {m["n"]} {_e(what)}">'
            f'{m["n"]}<span class="of">/{m["tot"]}</span></label>')


def name_cell(cid: str, k: str, name: str) -> str:
    """8.22.0 (Fabio): the industry name in the Leading / Laggards lists as a link: in the two-way component it sets
    the scanner to All stocks + this industry (k = 'I|<ETF>'). Class ick: it does not open the names row."""
    return (f'<input type="checkbox" class="mck ick" id="{_e(cid)}" data-k="{_e(k)}">'
            f'<label for="{_e(cid)}" class="ilink" title="Open every stock of this industry in the scanner '
            f'(All stocks), with or without a setup"><b>{_e(name)}</b></label>')


def dip_list(m) -> str:
    """The names under a laggard-industry row: Deep dip triggers first, then the watch list."""
    if not m or not m.get('n'):
        return ''
    parts = []
    if m.get('trig'):
        parts.append(f'{m["trig"]} trigger{"s" if m["trig"] != 1 else ""} today or yesterday')
    if m.get('watch'):
        parts.append(f'{m["watch"]} on watch (within 1 ATR above the 200 / 250 SMA, no trigger yet)')
    scan = 'the Deep dip triggers' if m.get('trig') else 'the Deep dip watch list'
    h = (f'<div class="mhd">{" · ".join(parts)} among its top-10 holdings · ticker · RS rating · setup · 1R % or ATR '
         f'above the line. The scanner below now shows {scan} for this basket. '
         '<span class="go" title="Scroll down to the scanner">Go to the scanner ↓</span></div><div class="mgrid">')
    for r in m['names']:
        rt = '' if _nan(r.get('rating')) else f'{float(r["rating"]):.0f}'
        if r['kind'] == 'trig':
            tail = '' if _nan(r.get('risk')) else f'1R {float(r["risk"]):.1f}%'
            col = '#85cac5'
        else:
            tail = '' if _nan(r.get('atr')) else f'+{float(r["atr"]):.1f} ATR'
            col = '#a89f95'
        tip = ' · '.join(x for x in [r.get('name', '')[:40], r.get('what', ''), tail] if x)
        h += (f'<span class="mc" title="{_e(tip)}"><b>{_e(r["ticker"])}</b><span class="rt">{rt}</span>'
              f'<span class="r3" style="color:{col};">{_e(r["what"])}</span><span class="rt">{_e(tail)}</span></span>')
    return h + '</div>'


def mom_names(m, what: str = 'of its top-10 holdings') -> str:
    """Public wrapper of the sector table's names list (momentum list), for market_state."""
    return _mom_list(m, what)
