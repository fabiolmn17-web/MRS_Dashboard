"""
market_state.py — "Market state" banner, momentum light and "Leaders to buy" shortlist
=======================================================================================
Turns the 25 Oct 2026 studies into desk lines. Every line carries an evidence tag:

  Tested       formal test, framework v2 (clustered bootstrap, p <= 0.005 or pre-registered, consistent across
               subperiods)
  Provisional  large enough to matter and consistent across checks, not yet statistically certain: act at
               reduced size and track it (framework v2, 8 Nov 2026)
  Descriptive  a historical regularity, context, not a rule
  Watch        not tested; cheap to watch
Labels and numbers follow the MRS evidence audit v2 (studies/_framework/audit/*, 8 Nov 2026).

Nothing here is a buy signal on its own. The shortlist says where to look first for longs.
"""
import html as _html
import etf_names                                       # 8.16.2: ETF ticker next to sector names
import math

import numpy as np
import pandas as pd

TEAL, TEAL_M, ORANGE, ORANGE_M = '#85cac5', '#649995', '#f4a062', '#b9805a'
COPPER, COPPER_L, INK, MUTED, DIM = '#e3b48e', '#f8d6b4', '#f3ece2', '#a89f95', '#9b958f'

EVIDENCE = {
    'Tested':      (COPPER, 'rgba(227,180,142,0.14)', 'solid',
                    'Formally tested (clustered bootstrap, p ≤ 0.005 or pre-registered, consistent across subperiods)'),
    'Provisional': (COPPER, 'rgba(227,180,142,0.06)', 'dashed',
                    'Large enough to matter and consistent across checks, not yet statistically certain: act at '
                    'reduced size and track it'),
    'Descriptive': (MUTED, 'rgba(0,0,0,0)', 'solid',
                    'Historical regularity, did not pass multiple-testing correction: context, not a rule'),
    'Watch':       (COPPER_L, 'rgba(0,0,0,0)', 'dashed',
                    'Not tested: an early warning worth watching'),
}

BAND_ACTION = {
    'RISK-ON':       '<b>Small swings both ways.</b> Normal size. Big runs are rare: profits are taken at the targets.',
    'MILD RISK-ON':  '<b>Fairly calm.</b> Normal size.',
    'NEUTRAL':       '<b>Average swings.</b> Normal size.',
    'MILD RISK-OFF': ('<b>Swings about as wide as NEUTRAL;</b> the widening comes in RISK-OFF. The stop stays where '
                      'the setup is wrong.'),
    'RISK-OFF':      ('<b>Widest swings, up and down.</b> No extra room for the stop: it sits where the setup is wrong, '
                      'and a hit stop ends the trade. A well-timed entry has the most upside here: winners run. '
                      '<b>Not a sell signal.</b>'),
}
REGIME_SUB = ('The MRS measures how wide the next weeks can be, not which way: RISK-OFF has not had a worse '
              'average return than RISK-ON.')


def band_ev(band: str) -> str:
    """Evidence tag of the band-width line (audit v2, 8 Nov 2026): RISK-OFF vs RISK-ON width is Tested; the middle
    bands (MILD RISK-OFF = NEUTRAL) are Descriptive."""
    return 'Tested' if band in ('RISK-OFF', 'RISK-ON') else 'Descriptive'


def sq_plain(desc: str) -> str:
    """One plain line from the signal-quality description (the full text stays in the tooltip)."""
    import re as _re
    out = []
    m = _re.search(r'driven by (.*?)\.\s', desc or '')
    if m:
        names = [x.strip() for x in _re.sub(r'\([^)]*\)', '', m.group(1)).split(',') if x.strip()]
        out.append('Driven by ' + ', '.join(names))
    b = _re.search(r'B20 Phi=([0-9.]+)', desc or '')
    if 'Breadth is not scoring' in (desc or '') and b:
        out.append(f'breadth does not confirm (B20 percentile {float(b.group(1)) * 100:.0f})')
    elif 'Breadth' in (desc or '') and 'confirm' in (desc or '').lower() and b:
        out.append(f'breadth percentile {float(b.group(1)) * 100:.0f}')
    if not out:
        first = (desc or '').split('. ')[0]
        return first[:140] + ('…' if len(first) > 140 else '')
    return '; '.join(out) + '.'

COMMODITY = 'SLX, COPX, XME, GDX, LIT, URA'

CSS = (
    '<style>'
    '.ms{background:#121212;border:1px solid #2a2724;border-left:3px solid #e3b48e;border-radius:6px;'
    'padding:12px 16px 10px 16px;margin:4px 0 10px 0;}'
    '.ms .k{font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;color:#e3b48e;font-weight:700;margin-bottom:6px;}'
    '.ms .ln{display:flex;align-items:baseline;gap:10px;padding:5px 0;border-top:1px solid #1a1918;font-size:0.84rem;'
    'color:#f3ece2;line-height:1.45;}'
    '.ms .ln:first-of-type{border-top:none;}'
    '.ms .h{min-width:118px;color:#a89f95;font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;}'
    '.ms .t{flex:1;}'
    '.ms .sub{color:#a89f95;font-size:0.76rem;}'
    '@media (max-width:760px){.ms .ln{flex-wrap:wrap;gap:4px 10px;}.ms .h{min-width:100%;}.ms .t .sub{display:none;}'
    '.ds .top .sm[title]{display:none;}}'
    '.ev{display:inline-block;border:1px solid;border-radius:3px;padding:0 5px;font-size:0.64rem;font-weight:700;'
    'letter-spacing:0.04em;white-space:nowrap;line-height:1.5;}'
    '.ml{display:inline-flex;align-items:center;gap:8px;font-weight:800;}'
    '.ml .dot{width:11px;height:11px;border-radius:50%;display:inline-block;}'
    '.ld{margin:6px 0 10px 0;overflow-x:auto;}'
    '.ld .hdr{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:6px;}'
    '.ld .ttl{font-size:0.95rem;font-weight:800;color:#f3ece2;}'
    '.ld table{width:100%;border-collapse:collapse;font-size:0.78rem;}'
    '.ld th{background:#1a1918;color:#a89f95;font-size:0.68rem;font-weight:600;padding:6px 9px;text-align:right;'
    'border-bottom:1px solid #2a2724;white-space:nowrap;}'
    '.ld th.l,.ld td.l{text-align:left;}'
    '.ld td{background:#0a0a0a;color:#f3ece2;padding:6px 9px;text-align:right;border-bottom:1px solid #1a1918;white-space:nowrap;}'
    '.ld td.num{font-family:"IBM Plex Mono",monospace;}'
    '.ld .note{font-size:0.70rem;color:#9b958f;margin-top:6px;line-height:1.5;}'
    '.ld table,.ld th,.ld td{border-left:none;border-right:none;border-top:none;}'
    '</style>'
)


def _e(s):
    return _html.escape(str(s), quote=True)


def _nan(v):
    try:
        return v is None or math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def ev(kind: str) -> str:
    import ui                       # 8.4.0: one evidence tag across the MRS
    return f'<span title="{_e(EVIDENCE.get(kind, ("", "", "", ""))[3])}">{ui.tag(kind)}</span>'
    c, bg, style, tip = EVIDENCE[kind]
    return (f'<span class="ev" title="{_e(tip)}" style="color:{c};border-color:{c};background:{bg};'
            f'border-style:{style};">{kind.upper()}</span>')


def _pct(v, dec=1):
    if _nan(v):
        return '—'
    v = float(v)
    return f'{"+" if v > 0 else ""}{v * 100:.{dec}f}%'


def light_html(light: dict) -> str:
    on = light['on']
    col = TEAL if on else ORANGE
    txt = 'Momentum ON' if on else 'Momentum CAUTION'
    glow = 'rgba(133,202,197,0.35)' if on else 'rgba(244,160,98,0.35)'
    return (f'<span class="ml" style="color:{col};"><span class="dot" style="background:{col};'
            f'box-shadow:0 0 0 3px {glow};"></span>{txt}</span>')


def light_detail(light: dict) -> str:
    r12 = light.get('spy_12m')
    r12_txt = '' if _nan(r12) else f'SPY 12-month {_pct(r12)}. '
    # audit v2 (8 Nov 2026, studies/_framework/audit/momentum_rs_persistence + heat_score_backtest): leaders matched
    # SPY; in CAUTION the leader-minus-laggard gap shrinks because laggards rebound. "Leaders reverse hard": not found.
    if light['on']:
        return (f'{r12_txt}{light["why"]}: normal momentum backdrop. Leaders have matched SPY (−0.1 pp a month) and '
                'beaten laggards by about +0.4 pp (not significant). Size by the MRS v8 card\'s swing budget.')
    # v8.3.1 (15 Nov 2026): the CAUTION text follows RS1 / R1 (the +0.6 pp industry rebound was not confirmed by R1).
    # 8.12.1 (25 Nov 2026): the stock-level result holds in the DIP ZONE only (RS1-b OOS); over the 20 sessions after it
    #    the gap was noise (RS1-b'' failed), so the text no longer applies it to the whole dip window.
    return (f'{r12_txt}{light["why"]}: momentum-crash state. In the DIP ZONE itself, prior-leader stocks did worst and '
            'beaten-down stocks best (RS1, confirmed 2001–08); in the 20 sessions after it, the gap was noise. At the '
            'industry-ETF level leaders and laggards did about the same after beta (R1). Read this list as context, not a '
            'buy list. Don\'t short laggards; size by the MRS v8 card\'s swing budget.')


def light_ev(light: dict) -> str:
    """CAUTION is Provisional (risk rule); ON is Descriptive (audit v2, 8 Nov 2026)."""
    return 'Descriptive' if light['on'] else 'Provisional'


def swing_line(band: str, bp: pd.DataFrame, h: int = 20) -> str:
    """Risk-dial line for today's band at h sessions (Report v7.0)."""
    try:
        b = bp[(bp['band'] == band) & (bp['horizon'] == h)].iloc[0]
        a = bp[(bp['band'] == 'ALL') & (bp['horizon'] == h)].iloc[0]
    except Exception:
        return BAND_ACTION.get(band, '')
    x = int(round(b['thresh'] * 100))
    return (f'{BAND_ACTION.get(band, "")} <span class="sub">Within {h} sessions SPY moved ≥{x}% against a new long in '
            f'{b["p_adverse"] * 100:.0f}% of {band} days (all days {a["p_adverse"] * 100:.0f}%) and ≥{x}% in favour in '
            f'{b["p_favorable"] * 100:.0f}% (all {a["p_favorable"] * 100:.0f}%).</span>')


def rotation_line(band: str) -> str:
    # audit v2 (8 Nov 2026, studies/_framework/audit/industry_by_mrs_band): RISK-OFF / RISK-ON metals Provisional;
    # "stronger in the deep state" not supported; sector leadership by band shrinks to 0 (informative null).
    if band == 'RISK-ON':
        return (f'Commodities &amp; metals ({COMMODITY}) lagged SPY in RISK-ON: −1.3 pp at 20 sessions, −3.5 pp at 60. '
                'A long there needs its own reason.')
    if band == 'RISK-OFF':
        return ('Defensives have given no edge in RISK-OFF (−0.2 pp vs SPY at 20 sessions). '
                f'Commodities &amp; metals ({COMMODITY}) have beaten SPY: +0.6 pp at 20 sessions, +2 to +3 pp at 60–90 '
                '(beat SPY 54% vs 44%). Wide tails both ways; deep RISK-OFF no different.')
    return ('Middle bands flip almost daily (median episode 1 session): do not rotate on a band change. '
            'Sector leadership by band shows no reliable pattern.')


def rotation_ev(band: str) -> str:
    return 'Provisional' if band in ('RISK-OFF', 'RISK-ON') else 'Descriptive'


def banner_html(light: dict, band: str, band_col: str, bp: pd.DataFrame, short: pd.DataFrame) -> str:
    h = CSS + '<div class="ms"><div class="k">Market state · what to do with it</div>'
    h += (f'<div class="ln"><div class="h">Momentum</div><div class="t">{light_html(light)} '
          f'<span class="sub">&nbsp;{_e(light_detail(light))}</span></div>{ev(light_ev(light))}</div>')
    h += (f'<div class="ln"><div class="h">Swing size</div><div class="t"><b style="color:{band_col};">{_e(band)}</b> · '
          f'{swing_line(band, bp)}</div>{ev(band_ev(band))}</div>')
    h += (f'<div class="ln"><div class="h">Rotation</div><div class="t">{rotation_line(band)}</div>'
          f'{ev(rotation_ev(band))}</div>')
    if short is not None and len(short):
        names = ', '.join(f'<b>{_e(r["Industry"])}</b> <span class="sub">({_e(r["ETF"])})</span>'
                          for _, r in short.head(4).iterrows())
        more = f' <span class="sub">+{len(short) - 4} more</span>' if len(short) > 4 else ''
        h += (f'<div class="ln"><div class="h">Leaders</div><div class="t">{len(short)} industr'
              f'{"y" if len(short) == 1 else "ies"} on the buy-leaders list: {names}{more}. '
              f'<span class="sub">See "Leaders to buy" in the sector section.</span></div>{ev("Descriptive")}</div>')
    else:
        h += ('<div class="ln"><div class="h">Leaders</div><div class="t"><span class="sub">No industry passes the '
              'leaders filter today.</span></div></div>')
    h += '</div>'
    return h.replace('\n', ' ')


# 8.18.0 (2 Dec 2026): count column in the industry lists (momentum list / Deep dip setups among the top-10 holdings).
#    A click on the number opens the names in a row under the industry (CSS :has, no rerun); in the two-way component
#    (sector_table/index.html) it also sets the scanner. Styles as the sector table's momentum column.
LIST_CSS = (
    '<style>'
    '.ld .mck{display:none;}'
    '.ld tr.mrow{display:none;}'
    '.ld tbody.lw:has(.mck:not(.ick):checked)>tr.mrow{display:table-row;}'
    '.ld .ilink{cursor:pointer;border-bottom:1px dotted #6e675f;}'                 # 8.22.0: name opens the scanner
    '.ld .ilink:hover b,.ld .ick:checked+.ilink b{color:#e3b48e;}'
    '.ld tr.mrow>td{background:#0a0a0a;padding:8px 10px 10px 30px;white-space:normal;text-align:left;'
    'border-bottom:1px solid #2a2724;}'
    '.ld .mbtn{display:inline-block;cursor:pointer;border:1px solid #649995;border-radius:4px;padding:1px 8px;'
    'color:#85cac5;font-weight:700;font-family:"IBM Plex Mono",monospace;font-size:0.76rem;line-height:1.5;}'
    '.ld .mbtn:hover{background:rgba(133,202,197,0.14);}'
    '.ld .mbtn .of{color:#6e675f;font-weight:400;margin-left:1px;}'
    '.ld tbody.lw:has(.mck:not(.ick):checked) .mbtn{background:#85cac5;color:#0a0a0a;border-color:#85cac5;}'
    '.ld tbody.lw:has(.mck:not(.ick):checked) .mbtn .of{color:#2a2724;}'
    '.ld .m0{color:#6e675f;font-family:"IBM Plex Mono",monospace;font-size:0.76rem;}'
    '.ld .mhd{font-size:0.70rem;color:#a89f95;margin:0 0 6px 0;white-space:normal;}'
    '.ld .mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));gap:4px 6px;}'
    '.ld .mc{display:flex;align-items:baseline;gap:6px;background:#121212;border:1px solid #1a1918;border-radius:4px;'
    'padding:3px 7px;font-size:0.74rem;white-space:nowrap;overflow:hidden;}'
    '.ld .mc b{color:#f3ece2;min-width:44px;}'
    '.ld .mc .rt{color:#a89f95;font-family:"IBM Plex Mono",monospace;font-size:0.70rem;}'
    '.ld .mc .r3{font-family:"IBM Plex Mono",monospace;font-size:0.70rem;}'
    '.ld .mc .pb{color:#e3b48e;font-size:0.62rem;border:1px solid #b9805a;border-radius:3px;padding:0 3px;}'
    '.ld .go{color:#e3b48e;cursor:pointer;margin-left:6px;font-weight:600;white-space:nowrap;}'
    '.ld .go:hover{text-decoration:underline;}'
    '.ld .dimw td:not(.mcol),.ld .dimw th:not(.mcol),.ld .dimw .note{opacity:0.55;}'
    '</style>')


def _strong_holdings(hold_df: pd.DataFrame, etf: str, n: int = 3) -> str:
    """Up to n holdings with RS score >= +1 and within 10% of the 52-week closing high, by RS 3M."""
    if hold_df is None or len(hold_df) == 0 or 'ETF' not in hold_df.columns:
        return '—'
    g = hold_df[hold_df['ETF'] == etf].copy()
    if g.empty:
        return '—'
    for c in ('rs_composite', 'pct_from_52w_high', 'rs_3m'):
        g[c] = pd.to_numeric(g[c], errors='coerce')
    g = g[(g['rs_composite'] >= 1.0) & (g['pct_from_52w_high'] >= -0.10)].sort_values('rs_3m', ascending=False)
    if g.empty:
        return '<span style="color:#9b958f;">none near highs</span>'
    return ', '.join(f'<b>{_e(t)}</b>' for t in g['ticker'].head(n))


def holdings_note(hold_df: pd.DataFrame) -> str:
    """8.19.1: one muted line when the top-10 holdings file is empty (the columns that use it are blank) or when some
    ETFs carry their list from an earlier run (the data source returned none). '' when every list is fresh."""
    if hold_df is None or len(hold_df) == 0 or not {'ETF', 'ticker'} <= set(hold_df.columns):
        return ('<div class="note" style="font-size:0.76rem;color:#f4a062;margin:0 0 6px 0;">Top-10 holdings: none in '
                'the latest nightly file (the data source returned none), so the holdings columns are blank until the '
                'next run.</div>')
    if 'holdings_asof' not in hold_df.columns:
        return ''
    a = hold_df.groupby('ETF')['holdings_asof'].first().fillna('').astype(str)
    run = (hold_df['as_of'].dropna().astype(str).max() if 'as_of' in hold_df.columns and hold_df['as_of'].notna().any()
           else max(a.tolist()))                                  # the run date; every list carried still shows
    newest = run
    old = sorted(e for e, v in a.items() if v != run)
    if not old:
        return ''
    when = sorted(set(a[old].tolist()))
    return (f'<div class="note" style="font-size:0.76rem;color:#a89f95;margin:0 0 6px 0;">Top-10 holdings carried from '
            f'an earlier run ({_e(", ".join(when))}) for {len(old)} of {len(a)} ETFs: the data source returned none for '
            f'them on {_e(newest)}.</div>')


def _earn_soon(hold_df: pd.DataFrame, etf: str, days: int = 10) -> str:
    """Top-10 holdings of this ETF reporting within `days` calendar days (from the nightly job)."""
    if hold_df is None or len(hold_df) == 0 or 'next_earnings' not in hold_df.columns:
        return '<span style="color:#6e675f;">—</span>'
    g = hold_df[hold_df['ETF'] == etf].copy()
    g['d'] = pd.to_datetime(g['next_earnings'], errors='coerce')
    today = pd.Timestamp.today().normalize()
    g = g[(g['d'] >= today) & (g['d'] <= today + pd.Timedelta(days=days))].sort_values('d')
    if g.empty:
        return '<span style="color:#6e675f;">none in 10 days</span>'
    parts = [f'<b>{_e(t)}</b> <span style="color:#e3b48e;">{d:%a %d}</span>' for t, d in zip(g['ticker'], g['d'])]
    return ', '.join(parts[:3]) + (f' <span style="color:#a89f95;">+{len(parts) - 3}</span>' if len(parts) > 3 else '')


def _how(summary: str, body: str) -> str:
    return (f'<details class="note" style="margin-top:6px;"><summary style="cursor:pointer;color:#a89f95;">{summary}</summary>'
            f'<div style="margin-top:4px;">{body}</div></details>')


def leaders_html(short: pd.DataFrame, light: dict, hold_df: pd.DataFrame = None, as_of: str = None,
                 dropped: pd.DataFrame = None, mom: dict = None) -> str:
    """mom (8.18.0): sector_view.momentum_map(...) -> 'Momentum list' column (n of the ETF's top 10 on the scanner's
    momentum list, click = names + scanner) in place of 'Strong holdings'. None = the 'Strong holdings' column as before."""
    ttl = ('Leaders to buy — industries first' if light.get('on') else
           'Leading industries — context in the dip window, not a buy list')     # v8.3.1
    h = CSS + LIST_CSS + f'<div class="ld"><div class="hdr"><span class="ttl">{ttl}</span>'
    h += light_html(light) + ev(light_ev(light)) + '</div>'
    metf = (mom or {}).get('etf', {}) if mom is not None else None
    # 8.12.1 (25 Nov 2026): in CAUTION the 'where to look' line follows the framework (beaten-down names in the DIP ZONE,
    #    RS1-b) instead of pointing to the leaders; in ON it keeps the replay result only (light_detail has the rest).
    _look = ('Where to look first for longs, not an edge: holding structural leaders as a group did not beat SPY in the '
             '2008–2026 replay.' if light.get('on') else
             'Where to look in the DIP ZONE: beaten-down names (bottom 40% by 6-month return), not prior leaders (tested, '
             'RS1-b). Outside it, structural leaders have matched SPY (−0.1 pp a month) and beaten laggards by +0.4 pp a '
             'month (not significant); holding them as a group did not beat SPY in the 2008–2026 replay.')
    h += (f'<div class="note" style="font-size:0.80rem;color:#e8dccb;margin:-2px 0 4px 0;">{_e(light_detail(light))}</div>'
          f'<div class="note" style="font-size:0.80rem;color:#e8dccb;margin:0 0 8px 0;">{_e(_look)}</div>')
    h += holdings_note(hold_df)                                                       # 8.19.1
    if short is None or len(short) == 0:
        h += ('<div class="note" style="font-size:0.78rem;">No industry ETF passes the filter today '
              '(structural leader, or outperforming with 3M stronger than 6M).</div></div>')
        return h.replace('\n', ' ')
    h += '<table><thead><tr>'
    for lbl, cls in [('Industry', 'l'), ('ETF', 'l'), ('Sector', 'l'), ('Label', 'l'), ('Days in label', ''),
                     ('RS 1M', ''), ('RS 3M vs SPY (sort)', 'l'), ('RS 6M', ''), ('RS 1Y', ''), ('Why on the list', 'l'),
                     ('Momentum list' if metf is not None else 'Strong holdings', 'l mcol' if metf is not None else 'l'),
                     ('Earnings, next 10 days', 'l')]:
        h += f'<th class="{cls}">{lbl}</th>'
    h += '</tr></thead>'
    for _, r in short.iterrows():
        sc = float(r['Score'])
        lc = TEAL if sc >= 1.0 else TEAL_M
        d = r.get('DaysInLabel')
        capped = str(r.get('DaysCapped')).lower() == 'true'
        d_txt = '—' if _nan(d) else f'{"≥" if capped else ""}{int(float(d))}d'
        pend = r.get('PendingLabel')
        pend = '' if _nan(pend) and not isinstance(pend, str) else str(pend)
        pend = '' if pend == 'nan' else pend
        pend_txt = (f'<br><span style="color:#e3b48e;font-size:0.68rem;font-weight:600;" title="Labels change only after '
                    f'3 sessions in a row at the new value">changing to {_e(pend.title())}: day '
                    f'{int(float(r.get("PendingDays") or 0))} of 3</span>') if pend else ''
        tag = str(r.get('Tag1M') or '')
        tag = '' if tag == 'nan' else tag
        why = _e(r['Why'])
        if tag == '1M ↑':
            why += ' · 1M ↑ ' + ev('Watch')
        new = ' <span class="ev" style="color:#85cac5;border-color:#85cac5;background:rgba(133,202,197,0.18);">NEW</span>' if bool(r.get('New', False)) else ''
        h += '<tbody class="lw"><tr>'
        import sector_view as _sv                          # 8.22.0: local import (as below), before the name link
        h += f'<td class="l">{_sv.name_cell("ldi-" + str(r["ETF"]), "I|" + str(r["ETF"]), r["Industry"])}{new}</td>'   # 8.22.0
        h += f'<td class="l" style="color:#a89f95;">{_e(r["ETF"])}</td>'
        h += f'<td class="l" style="color:#a89f95;">{etf_names.html(r["Sector"])}</td>'
        h += f'<td class="l" style="color:{lc};font-weight:700;">{"+" if sc > 0 else ""}{sc:.1f} {_e(r["Label"])}{pend_txt}</td>'
        h += f'<td class="num" style="color:#a89f95;">{d_txt}</td>'
        for k in ('RS 1M', 'RS 3M', 'RS 6M', 'RS 1Y'):
            v = r.get(k)
            if k == 'RS 3M':
                h += f'<td class="l">{_rs_bar(v)}</td>'
                continue
            c = DIM if _nan(v) else (TEAL if float(v) > 0 else ORANGE if float(v) < 0 else DIM)
            h += f'<td class="num" style="color:{c};">{_pct(v)}</td>'
        h += f'<td class="l" style="color:#e8dccb;">{why}</td>'
        if metf is not None:
            import sector_view as _sv                      # local import: sector_view -> scan_view -> market_state
            _m = metf.get(r['ETF'])
            h += (f'<td class="l mcol">{_sv.count_cell("ldm-" + str(r["ETF"]), "E|" + str(r["ETF"]), _m, "names of its top 10 on the momentum list")}</td>')
        else:
            h += f'<td class="l">{_strong_holdings(hold_df, r["ETF"])}</td>'
        h += f'<td class="l">{_earn_soon(hold_df, r["ETF"])}</td>'
        h += '</tr>'
        if metf is not None and _m and _m.get('n'):
            h += f'<tr class="mrow"><td class="mcol" colspan="12">{_sv.mom_names(_m)}</td></tr>'
        h += '</tbody>'
    h += '</table>'
    h += _how('How this list is built and what is tested',
              'Industry ETFs, held labels (a label changes only after 3 sessions in a row at the new value). On the list: '
              'structural leader (+1.5), or outperforming (+0.5) with 3M stronger than 6M (1Y+, 6M−, 3M+). '
              'Sorted by RS 3M. Sector rows are context only (sectors showed no reliable momentum since 2008). '
              f'{ev("Descriptive")} Leaders vs SPY: −0.1 pp a month (beat SPY in 50% of months). Leaders minus laggards: '
              '+0.4 / +0.8 / +1.5 pp at 1 / 3 / 6 months, not significant in the v2 audit (8 Nov 2026). Rule B, 3M stronger '
              'than 6M: +0.5 pp a month vs 3M weaker, not significant and sensitive to the window. '
              f'{ev("Provisional")} In Momentum CAUTION the leader-minus-laggard gap shrinks because laggards rebound. '
              'The RS 1M filter was dropped on 8 Nov 2026: leaders with a negative RS 1M did 0.6 pp a month better, not '
              f'worse. {ev("Descriptive")} '
              + ('Momentum list = names among the ETF\'s top 10 holdings that are on the scanner\'s momentum list (held RS '
                 '+1 or higher, above the 200-day, 50-day above the 200-day; liquid names only) / holdings listed, from the '
                 'nightly scan. A click on the number shows the names under the row and sets the scanner below to that '
                 'basket. Being on the list is not a tested edge outside the DIP ZONE.' if metf is not None else
                 'Strong holdings = top-10 holdings with RS score ≥ +1 within 10% of the 52-week closing high, by RS 3M: '
                 'where to start the chart work, not a buy list.')
              + (f' Industry data as of {_e(as_of)}.' if as_of else ''))
    h += '</div>'
    return h.replace('\n', ' ')


# ── chips for the scanner ────────────────────────────────────────────────────────
EXT_COL = {'Deep below': ORANGE, 'Below': ORANGE_M, 'Just below': TEAL_M, 'Near': TEAL, 'Above': COPPER, 'Far above': COPPER_L,
           'Stretched': COPPER, 'Extreme': COPPER_L}   # old labels kept for older CSVs
MOM_COL = {'Persistent': TEAL, 'Building': TEAL_M, 'Fading': COPPER, 'Falling': ORANGE_M, 'Weak': ORANGE}


def chip(txt: str, col: str, filled: bool = False, title: str = '') -> str:
    if not txt:
        return '<span style="color:#6e675f;">—</span>'
    bg = col + '2e' if filled else 'transparent'
    t = f' title="{_e(title)}"' if title else ''
    return (f'<span{t} style="display:inline-block;border:1px solid {col};color:{col};background:{bg};border-radius:3px;'
            f'padding:0 5px;font-size:0.68rem;font-weight:700;white-space:nowrap;">{_e(txt)}</span>')


# ── decision strip: score, regime, what changed, what to do ───────────────────────
def _deep_badge(deep: str, cut: float) -> str:
    """DEEP badge next to the band (8 Nov 2026). An overlay on the five bands, not a sixth band: the Tested line
    is estimated on the five bands, the deep state is exploratory (see the Deep state row)."""
    if deep not in ('DEEP RISK-OFF', 'DEEP RISK-ON'):
        return ''
    col = '#f4a062' if deep == 'DEEP RISK-OFF' else '#85cac5'
    side = '≤ P10' if deep == 'DEEP RISK-OFF' else '≥ P90'
    cut_txt = '' if _nan(cut) else f' = {cut:+.2f}'
    tip = (f'{deep}: score {side} of its own history{cut_txt}. An overlay on the band, not a separate band. '
           + ('Provisional rule for cutting risk: wider both ways, not a bottom call (see the Deep state row).'
              if deep == 'DEEP RISK-OFF' else 'Descriptive (see the Deep state row).'))
    return ('<span style="display:inline-block;vertical-align:middle;margin-left:8px;">'
            + chip('DEEP', col, True, tip).replace('font-size:0.68rem', 'font-size:0.72rem') + '</span>')


def decision_strip_html(mrs: float, band: str, band_col: str, sessions: int, pct_txt: str, sq_lbl: str, sq_col: str,
                        sq_desc: str, light: dict, bp: pd.DataFrame, short: pd.DataFrame, levels: dict,
                        changes: list, deep_line: str = '', fresh: str = '', show_stats: bool = True,
                        deep: str = '', deep_cut: float = float('nan'), show_sq: bool = True) -> str:
    """show_stats=False when the Risk today panel is on: it shows the same odds for today's exact state."""
    h = CSS + (
        '<style>'
        '.ds{background:#121212;border:1px solid #2a2724;border-left:3px solid #e3b48e;border-radius:6px;padding:12px 16px 8px 16px;margin:2px 0 12px 0;}'
        '.ds .top{display:grid;grid-template-columns:auto auto 1fr auto;gap:26px;align-items:start;padding-bottom:10px;border-bottom:1px solid #2a2724;}'
        '.ds .lab{font-size:0.64rem;letter-spacing:0.14em;text-transform:uppercase;color:#a89f95;margin-bottom:3px;}'
        '.ds .big{font-family:"IBM Plex Mono",monospace;font-size:2.1rem;font-weight:600;line-height:1;}'
        '.ds .reg{font-size:1.45rem;font-weight:800;line-height:1.05;}'
        '.ds .sm{font-size:0.74rem;color:#a89f95;}'
        '.ds .lv{font-family:"IBM Plex Mono",monospace;font-size:0.78rem;color:#f3ece2;line-height:1.55;text-align:right;}'
        '.ds .chg{display:flex;flex-wrap:wrap;gap:6px 18px;padding:9px 0 5px 0;font-size:0.82rem;color:#f3ece2;align-items:baseline;}'
        '.ds .chg .it{white-space:nowrap;}'
        '.ds .fresh{font-size:0.68rem;color:#6e675f;margin-top:4px;}'
        '@media (max-width:760px){.ds .top{grid-template-columns:1fr 1fr;}.ds .lv{text-align:left;}}'
        '</style>')
    h += '<div class="ds"><div class="k" style="font-size:0.68rem;letter-spacing:0.12em;text-transform:uppercase;color:#e3b48e;font-weight:700;margin-bottom:8px;">Today · what to do with it</div>'
    h += '<div class="top">' if show_sq else '<div class="top" style="grid-template-columns:auto 1fr auto;">'
    h += f'<div><div class="lab">MRS score</div><div class="big" style="color:{band_col};">{mrs:+.2f}</div><div class="sm">{_e(pct_txt)}</div></div>'
    _side = 'below' if mrs < 0 else 'above'
    _tip = (f'The score has been {_side} zero for {sessions} session(s) in a row. This is not the time in the band: the band '
            f'changes on the session the score crosses a threshold. See \'Band confirming\' for the 3-session hold.')
    h += (f'<div><div class="lab" title="{_e(_tip)}">Regime · {_side} zero {sessions} session{"s" if sessions != 1 else ""}'
          f' <span style="cursor:help;">ⓘ</span></div><div class="reg" style="color:{band_col};">{_e(band)}{_deep_badge(deep, deep_cut)}</div>'
          f'<div class="sm" style="color:#e8dccb;margin-top:4px;max-width:250px;">{REGIME_SUB}</div></div>')
    if show_sq:   # 8 Nov 2026: off on the dashboard (untested; shown in the Why tab instead)
        h += (f'<div><div class="lab">Signal quality</div>{chip(sq_lbl, sq_col, True, sq_desc)}'
              f'<div class="sm" style="margin-top:5px;" title="{_e(sq_desc)}">{_e(sq_plain(sq_desc))} '
              f'<span style="color:#6e675f;cursor:help;">ⓘ</span></div></div>')
    h += ('<div class="lv">' + '<br>'.join(f'<span style="color:#a89f95;">{_e(k)}</span> {_e(v)}' for k, v in levels.items()) + '</div>')
    h += '</div>'
    if changes:
        h += ('<div class="chg"><span class="lab" style="margin:0;">Since the last session</span>'
              + ''.join(f'<span class="it">{c}</span>' for c in changes) + '</div>')
    h += '<div class="ms" style="background:transparent;border:none;padding:0;margin:0;">'
    stats = ''
    if show_stats:
        try:
            b = bp[(bp['band'] == band) & (bp['horizon'] == 20)].iloc[0]
            a = bp[(bp['band'] == 'ALL') & (bp['horizon'] == 20)].iloc[0]
            x = int(round(b['thresh'] * 100))
            stats = (f' <span class="sub">Next 20 sessions: ≥{x}% against a new long {b["p_adverse"] * 100:.0f}% of days '
                     f'(all days {a["p_adverse"] * 100:.0f}%), ≥{x}% in favour {b["p_favorable"] * 100:.0f}% '
                     f'(all {a["p_favorable"] * 100:.0f}%).</span>')
        except Exception:
            stats = ''
    h += (f'<div class="ln"><div class="h">What to do</div><div class="t" style="font-size:0.90rem;">'
          f'{BAND_ACTION.get(band, "")}{stats}</div>{ev(band_ev(band))}</div>')
    h += f'<div class="ln"><div class="h">Rotation</div><div class="t">{rotation_line(band)}</div>{ev(rotation_ev(band))}</div>'
    if deep_line:
        _dk = 'Provisional' if deep == 'DEEP RISK-OFF' else 'Descriptive'
        h += f'<div class="ln"><div class="h">Deep state</div><div class="t">{deep_line}</div>{ev(_dk)}</div>'
    h += '</div>'
    if fresh:
        h += f'<div class="fresh">{fresh}</div>'
    h += '</div>'
    return h.replace('\n', ' ')


# ── Band hold (5 Nov 2026, display only) ─────────────────────────────────────────────────────────────────────────
# The band itself changes on the session the score crosses a threshold. Fabio's rule for reading a band change: it
# counts after 3 sessions in a row at the new band or beyond it in the same direction ("Mild Risk-Off or better"),
# the same 3-session hold the RS labels use. Not tested; it does not change the score, the band or any rule.
BAND_RANK = {'RISK-OFF': 0, 'MILD RISK-OFF': 1, 'NEUTRAL': 2, 'MILD RISK-ON': 3, 'RISK-ON': 4}
BAND_HOLD = 3


def band_hold(bands, hold: int = BAND_HOLD):
    """bands: band labels oldest -> newest. Returns held band, today's band and the pending run (k of hold)."""
    inv = {v: k for k, v in BAND_RANK.items()}
    r = [BAND_RANK[b] for b in bands if b in BAND_RANK]
    if not r:
        return None
    held, run = r[0], []
    for x in r[1:]:
        if x == held:
            run = []
            continue
        d = 1 if x > held else -1
        if run and (1 if run[0] > held else -1) != d:
            run = []
        run.append(x)
        if len(run) >= hold:
            held, run = (min(run) if d > 0 else max(run)), []
    if not run:
        return dict(held=inv[held], cur=inv[r[-1]], k=0, target='', direction=0)
    d = 1 if run[0] > held else -1
    target = inv[min(run)] if d > 0 else inv[max(run)]
    return dict(held=inv[held], cur=inv[r[-1]], k=len(run), target=target, direction=d)


def band_hold_line(info) -> str:
    """'Since the last session' item while a band change is confirming; '' when nothing is pending."""
    if not info or info['k'] == 0:
        return ''
    t = info['target'].title() + (' or better' if info['direction'] > 0 else ' or worse')
    tip = (f'Held band: {info["held"].title()}. A band change counts after {BAND_HOLD} sessions in a row at the new band '
           f'or beyond it in the same direction (same hold as the RS labels). Display only, not tested.')
    return (f'<span title="{_e(tip)}">Band confirming ({BAND_HOLD} sessions needed): {_e(info["held"].title())} → '
            f'{_e(t)} <b>{info["k"]}/{BAND_HOLD}</b> <span style="color:#a89f95;">ⓘ</span></span>')


# ── v5: Avoid list (laggards) ───────────────────────────────────────────────────
def _weak_holdings(hold_df: pd.DataFrame, etf: str, n: int = 3) -> str:
    """Up to n top-10 holdings with RS score <= -1, weakest RS 3M first."""
    if hold_df is None or len(hold_df) == 0 or 'ETF' not in hold_df.columns:
        return '—'
    g = hold_df[hold_df['ETF'] == etf].copy()
    if g.empty:
        return '—'
    for c in ('rs_composite', 'rs_3m'):
        g[c] = pd.to_numeric(g[c], errors='coerce')
    g = g[g['rs_composite'] <= -1.0].sort_values('rs_3m', ascending=True)
    if g.empty:
        return '<span style="color:#6e675f;">none ≤ −1</span>'
    return ', '.join(f'<b style="color:#f4a062;">{_e(t)}</b>' for t in g['ticker'].head(n))


def _rs_bar(v, lim: float = 0.20) -> str:
    """Diverging bar around zero: orange left (lagging SPY), teal right (leading)."""
    if _nan(v):
        return '—'
    v = float(v)
    w = min(abs(v) / lim, 1.0) * 50
    col = ORANGE if v < 0 else TEAL
    left = 50 - w if v < 0 else 50
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;">'
            f'<span style="position:relative;display:inline-block;width:90px;height:8px;background:#1a1918;border-radius:2px;">'
            f'<span style="position:absolute;left:50%;top:-2px;width:1px;height:12px;background:#6e675f;"></span>'
            f'<span style="position:absolute;left:{left:.1f}%;width:{w:.1f}%;height:8px;background:{col};border-radius:2px;"></span>'
            f'</span><span class="num" style="color:{col};min-width:46px;text-align:right;">{_pct(v)}</span></span>')


def avoid_html(lag: pd.DataFrame, hold_df: pd.DataFrame = None, crash: bool = False, dip: dict = None) -> str:
    """crash (v8.1.0): SPY in the dip window (IN DIP or <= 20 sessions after the last DIP ZONE day). The list was tested
    against the old RISK-OFF band; the dip window is its v8 stand-in. In the window the list is shown dimmed under a
    'rebound window' banner (laggards rebounded then; RS1: laggards did best in the dip zone). Nothing is hidden.
    dip (8.18.0): sector_view.deep_dip_map(...) -> 'Deep dip setups' column (triggers + watch among the ETF's top 10,
    click = names + the scanner's Deep dip scan for that basket); it stays at full strength in the rebound window."""
    if crash:
        h = CSS + LIST_CSS + ('<div class="ld" style="margin-top:14px;"><div class="hdr"><span class="ttl" style="color:#85cac5;">'
                   'Laggards: rebound window, not an avoid list today</span>' + ev('Tested') + '</div>'
                   '<div class="note" style="font-size:0.80rem;color:#e8dccb;margin:-2px 0 6px 0;">SPY is in the dip '
                   'window. In the DIP ZONE itself, laggard <b>stocks</b> were the better longs (RS1: +0.62R vs +0.19R for '
                   'leaders, 2009–26; confirmed 2001–08); in the 20 sessions after it, the gap was noise. Laggard '
                   '<b>industries</b> as a group did not beat leading ones after beta (R1, 15 Nov 2026), so look for '
                   'beaten-down names, not beaten-down sectors. Shorts from this list lost.</div>'
                   '<div class="dimw">')
    else:
        h = CSS + LIST_CSS + ('<div class="ld" style="margin-top:14px;"><div class="hdr"><span class="ttl" style="color:#f4a062;">'
                   'Avoid: laggards — don\'t buy them for a catch-up outside the dip window</span>' + ev('Tested') + '</div><div>')
    h += holdings_note(hold_df)                                                       # 8.19.1
    if lag is None or len(lag) == 0:
        h += '<div class="note" style="font-size:0.78rem;">No industry passes the laggard filter today.</div></div></div>'
        return h.replace('\n', ' ')
    h += '<table><thead><tr>'
    for lbl, cls in [('Industry', 'l'), ('ETF', 'l'), ('Sector', 'l'), ('Label', 'l'), ('RS 1M', ''),
                     ('RS 3M vs SPY (sort)', 'l'), ('Why on the list', 'l'), ('Weakest holdings', 'l')] + \
                    ([('Deep dip setups', 'l mcol')] if dip is not None else []):
        h += f'<th class="{cls}">{lbl}</th>'
    h += '</tr></thead>'
    for _, r in lag.iterrows():
        sc = float(r['Score'])
        lc = ORANGE if sc <= -1.0 else ORANGE_M
        v1 = r.get('RS 1M')
        c1 = DIM if _nan(v1) else (TEAL if float(v1) > 0 else ORANGE if float(v1) < 0 else DIM)
        h += '<tbody class="lw"><tr>'
        import sector_view as _sv                          # 8.22.0: local import (as below), before the name link
        h += f'<td class="l">{_sv.name_cell("lgi-" + str(r["ETF"]), "I|" + str(r["ETF"]), r["Industry"])}</td>'   # 8.22.0
        h += f'<td class="l" style="color:#a89f95;">{_e(r["ETF"])}</td>'
        h += f'<td class="l" style="color:#a89f95;">{etf_names.html(r["Sector"])}</td>'
        h += f'<td class="l" style="color:{lc};font-weight:700;">{sc:+.1f} {_e(r["Label"])}</td>'
        h += f'<td class="num" style="color:{c1};">{_pct(v1)}</td>'
        h += f'<td class="l">{_rs_bar(r.get("RS 3M"))}</td>'
        h += f'<td class="l" style="color:#e8dccb;">{_e(r["Why"])}</td>'
        h += f'<td class="l">{_weak_holdings(hold_df, r["ETF"])}</td>'
        _d = None
        if dip is not None:
            import sector_view as _sv                      # local import: sector_view -> scan_view -> market_state
            _d = dip.get(r['ETF'])
            h += (f'<td class="l mcol">{_sv.count_cell("lgd-" + str(r["ETF"]), "D|" + str(r["ETF"]), _d, "Deep dip setups among its top 10")}</td>')
        h += '</tr>'
        if _d and _d.get('n'):
            h += f'<tr class="mrow"><td class="mcol" colspan="9">{_sv.dip_list(_d)}</td></tr>'
        h += '</tbody>'
    h += '</table>'
    h += ('<div class="note" style="font-size:0.80rem;color:#f3ece2;margin-top:6px;"><b>Use: outside the dip window '
          'these industries lagged SPY by about 1 pp a month: don\'t buy them for a catch-up. In the dip window they '
          'rebounded with the market (+0.7 pp vs SPY a month) and outright shorts lost 2.7% a month, with a ≥5% squeeze in '
          '56% of months: no shorts from this list then; elsewhere only with a setup of its own and a tight stop.</b> '
          '<span style="color:#a89f95;">(Tested on the old RISK-OFF band; the v8 dip window stands in for it.)</span></div>')
    h += _how('How this list is built and what is tested',
              'Industry ETFs, held labels. On the list: structural laggard (−1.5) whose RS 1M is not positive, or '
              'underperforming (−0.5) with 3M weaker than 6M (1Y−, 6M+, 3M−). Sorted weakest RS 3M first. Weakest holdings = top-10 holdings with RS '
              f'score ≤ −1, by RS 3M. {ev("Tested")} In RISK-OFF the list beat SPY by +0.7 pp a month vs −1.0 pp in other '
              'bands (difference +1.7 pp, 95% CI +0.6 to +2.8). Outright shorts in RISK-OFF lost 2.7% a month (CI −4.5 to '
              '−1.0), with a ≥5% squeeze in 56% of months (every industry: 52%). Not beta-adjusted. '
              f'{ev("Provisional")} Across all bands laggards lag SPY slightly (0.3 pp a month, 1.0 pp over 3 months; CIs '
              'include 0). Shorting them vs shorting any industry: no edge shown (audit v2, 8 Nov 2026).'
              + (f' {ev("Descriptive")} Deep dip setups = top-10 holdings on the scanner\'s Deep dip scan: triggers today '
                 'or yesterday (undercut or reclaim of the 200 / 250 SMA after 20 closes above it, stop not hit) plus the '
                 'watch list (20 closes above, now within 1 ATR above the line, no trigger yet); liquid names 25%+ above '
                 'the 52-week low / holdings listed. A click shows them under the row and sets the scanner to the Deep dip '
                 'scan for that basket (triggers, or the watch list when there is no trigger). In the DIP ZONE, beaten-down '
                 'names were the better longs (RS1-b, tested); the Deep dip setup frames the entry, the state carries it.'
                 if dip is not None else ''))
    h += '</div></div>'
    return h.replace('\n', ' ')
