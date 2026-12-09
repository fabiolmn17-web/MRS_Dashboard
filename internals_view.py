"""
internals_view.py — Market internals section (MRS 8.20.0, 9 Dec 2026)
=======================================================================
Twelve like-for-like pairs in four groups of three tiles, a window switch (6 months / 1 year / 3 years / all history) and the
participation chart. Data: StockScanner/output/internals_history.csv (stocks; backfill + nightly scan) and
internals_groups.csv (industries, sectors), both from StockScanner/internals.py. Design v1 (frozen 9 Dec 2026).
Descriptive: breadth, not a tested signal; nothing here feeds the stance.
8.20.1 (9 Dec 2026): SPY in the chart and the read line comes from the app's own daily SPY frame (the card's split-only
prices) up to the latest close, so SPY's position is current even when the breadth log is behind; the stretch the log has
not reached yet is marked on the chart.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import atn_brand
import ui

T = atn_brand.T
TEAL, ORANGE, COPPER, INK, MUTED, LINE = T['right'], T['left'], T['copper'], T['ink'], T['muted'], T['line']
TILE = ui.T['tile']

WINDOWS = {'6 months': 126, '1 year': 252, '3 years': 756, 'All history': None}   # 8.20.1 (Fabio): was 6M / 2Y / all
DEFAULT_WINDOW = '1 year'
SMOOTH = 10            # sparkline of the daily pairs: 10-session average of the net (same rule, readable)
SPARK_MAX = 360        # sparkline points (longer windows are thinned)

GROUPS = ['Trend', 'Extremes', 'Relative to SPY', 'Session and sectors']
PAIRS = [
    dict(k='m50', g='Trend', t='Above vs below the 50-day', sub='close vs SMA50', s='a50', w='b50', lab=('above', 'below')),
    dict(k='m200', g='Trend', t='Above vs below the 200-day', sub='close vs SMA200', s='a200', w='b200', lab=('above', 'below')),
    dict(k='trend', g='Trend', t='50-day above vs below the 200-day', sub='SMA50 vs SMA200', s='gx', w='dx',
         lab=('above', 'below')),
    dict(k='nhl', g='Extremes', t='New 52-week closing highs vs lows', sub='that session', s='nh', w='nl',
         lab=('highs', 'lows'), smooth=True),
    dict(k='phase', g='Extremes', t='At highs vs At lows', sub='52-week extreme in 20 sessions, 4% from SMA50, trend agrees',
         s='ph_hi', w='ph_lo', lab=('at highs', 'at lows')),
    dict(k='ext', g='Extremes', t='Stretched from the 50-day', sub='2 ATR or more above vs below', s='x_up', w='x_dn',
         lab=('above', 'below')),
    dict(k='ldlg', g='Relative to SPY', t='Leaders vs laggards', sub='held RS score ≥ +1 vs ≤ −1', s='ld', w='lg',
         lab=('leaders', 'laggards')),
    dict(k='lists', g='Relative to SPY', t='Momentum list vs weakness list', sub='held RS ±1, trend rules mirrored',
         s='ml', w='wl', lab=('momentum', 'weakness')),
    dict(k='ind', g='Relative to SPY', t='Industries: leaders vs laggards', sub='industry ETFs, held RS ±1', s='ind_ld',
         w='ind_lg', lab=('leaders', 'laggards'), den='ind_n', src='groups'),
    dict(k='ad', g='Session and sectors', t='Advances vs declines', sub='close vs the previous close', s='adv', w='dec',
         lab=('up', 'down'), smooth=True),
    dict(k='vol', g='Session and sectors', t='Up vs down on volume', sub='closed up / down on more volume than the session before',
         s='uvn', w='dvn', lab=('up', 'down'), smooth=True),
    dict(k='sec', g='Session and sectors', t='Sectors above vs below the 200-day', sub='sector ETFs, close vs SMA200',
         s='sec_a200', w='sec_b200', lab=('above', 'below'), den='sec_n', src='groups'),
]
RULES = {
    'm50': ('close > SMA50', 'close < SMA50'),
    'm200': ('close > SMA200', 'close < SMA200'),
    'trend': ('SMA50 > SMA200', 'SMA50 < SMA200'),
    'nhl': ('close = highest close of 252 sessions', 'close = lowest close of 252 sessions'),
    'phase': ('new 252-session closing high within 20 sessions, close ≥ 4% above SMA50, SMA50 > SMA200',
              'new 252-session closing low within 20 sessions, close ≥ 4% below SMA50, SMA50 < SMA200'),
    'ext': ('close ≥ 2 ATR(14) above SMA50', 'close ≥ 2 ATR(14) below SMA50'),
    'ldlg': ('held RS score ≥ +1 (RS 1Y, 6M, 3M against SPY, 3-session hold)', 'held RS score ≤ −1'),
    'lists': ('held RS score ≥ +1, close > SMA200, SMA50 > SMA200 (scanner momentum list)',
              'held RS score ≤ −1, close < SMA200, SMA50 < SMA200 (scanner weakness list)'),
    'ind': ('industry ETF with held RS score ≥ +1', 'industry ETF with held RS score ≤ −1'),
    'ad': ('close > previous close', 'close < previous close'),
    'vol': ('close > previous close and volume > previous session', 'close < previous close and volume > previous session'),
    'sec': ('sector ETF close > SMA200', 'sector ETF close < SMA200'),
}


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(hist_path: Path, groups_path: Optional[Path] = None):
    """(H, G): date-indexed frames, or None for a missing / unreadable file."""
    def rd(p):
        try:
            if p is None or not Path(p).exists():
                return None
            d = pd.read_csv(p, parse_dates=['date']).dropna(subset=['date']).sort_values('date')
            return d.set_index('date') if len(d) else None
        except Exception as e:
            print(f'[internals] {p}: {e}')
            return None
    return rd(hist_path), rd(groups_path)


def window(df: Optional[pd.DataFrame], label: str) -> Optional[pd.DataFrame]:
    if df is None:
        return None
    n = WINDOWS.get(label, WINDOWS[DEFAULT_WINDOW])
    return df if n is None else df.iloc[-n:]


def live_spy(spy_src) -> Optional[pd.Series]:
    """8.20.1: SPY daily closes from the app's card frame (DataFrame with Close / close, or a Series), naive dates. None
    when missing or shorter than 221 sessions (the 200-day and its 20-session slope need them)."""
    try:
        if spy_src is None or len(spy_src) == 0:
            return None
        s = spy_src
        if isinstance(s, pd.DataFrame):
            col = 'Close' if 'Close' in s.columns else ('close' if 'close' in s.columns else None)
            if col is None:
                return None
            s = s[col]
        idx = pd.DatetimeIndex(pd.to_datetime(s.index))
        idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        s = pd.Series(pd.to_numeric(pd.Series(s.to_numpy()), errors='coerce').to_numpy(dtype=float), index=idx)
        s = s[~s.index.duplicated(keep='last')].dropna().sort_index()
        return s if len(s) >= 221 else None
    except Exception as e:
        print(f'[internals] live SPY: {e}')
        return None


def spy_state(s: pd.Series) -> pd.DataFrame:
    """Close, 200-day and the framework's 200-day filter (1 = ON: close > SMA200 and SMA200 above its level 20 sessions
    earlier), the same rule as StockScanner/internals.spy_columns."""
    sma = s.rolling(200).mean()
    on = ((s > sma) & (sma > sma.shift(20))).astype(float).where(sma.shift(20).notna())
    return pd.DataFrame({'spy': s, 'spy_sma200': sma, 'spy_filter': on})


def spy_frame(x: pd.DataFrame, spy_live=None) -> Optional[pd.DataFrame]:
    """SPY columns for the chart over the window of x: the app's live SPY where it has a full 200-day and slope, the
    log's SPY before that (long windows), extended past the log's last session to the latest live close."""
    cols = ['spy', 'spy_sma200', 'spy_filter']
    logged = x[cols] if all(c in x.columns for c in cols) else None
    s = live_spy(spy_live)
    if s is None:
        return logged
    st = spy_state(s).dropna(subset=['spy_filter'])
    st = st[st.index >= x.index[0]]
    if not len(st):
        return logged
    if logged is not None:
        st = pd.concat([logged[logged.index < st.index[0]], st])
    return st


def _src(p, H, G):
    return G if p.get('src') == 'groups' else H


def net(df: pd.DataFrame, p: dict) -> pd.Series:
    """Strong side minus weak side, points of the denominator (universe, total volume or the ETF count)."""
    den = df[p.get('den', 'n')].astype(float).replace(0, np.nan)
    return (df[p['s']].astype(float) - df[p['w']].astype(float)) / den * 100


def pctile(series: pd.Series, value: float) -> float:
    """Share of the window's sessions with a net at or below today's (0-100)."""
    s = series.dropna()
    if not len(s) or not np.isfinite(value):
        return np.nan
    return float((s <= value).mean() * 100)


def tile_data(H, G, p: dict, win: str, ind_df: Optional[pd.DataFrame] = None) -> Optional[dict]:
    """Today's sides, net, ratio and the window's net series for one pair. Industries fall back to the industry
    table's held scores (no history) when the groups file has none yet."""
    df = _src(p, H, G)
    den = p.get('den', 'n')
    if df is not None and all(c in df.columns for c in (p['s'], p['w'], den)):
        ok = df[df[den].astype(float) > 0].dropna(subset=[p['s'], p['w']])
        if len(ok):
            r = ok.iloc[-1]
            ser = net(window(ok, win), p)
            hi, lo, n = float(r[p['s']]), float(r[p['w']]), float(r[den])
            v = (hi - lo) / n * 100
            line = ser.rolling(SMOOTH, min_periods=1).mean() if p.get('smooth') else ser
            return dict(date=ok.index[-1], hi=hi, lo=lo, n=n, net=v, series=line, pct=pctile(ser, v), hist=True)
    if p['k'] == 'ind' and ind_df is not None and 'Score' in getattr(ind_df, 'columns', []):
        sc = pd.to_numeric(ind_df['Score'], errors='coerce').dropna()
        if len(sc):
            hi, lo, n = float((sc >= 1).sum()), float((sc <= -1).sum()), float(len(sc))
            d = pd.to_datetime(ind_df['as_of'].iloc[0]) if 'as_of' in ind_df.columns else None
            return dict(date=d, hi=hi, lo=lo, n=n, net=(hi - lo) / n * 100, series=None, pct=np.nan, hist=False)
    return None


# ── HTML ────────────────────────────────────────────────────────────────────────────────────────────────────────
def css() -> str:
    return f'''<style>
.mi-groups{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 18px;margin:4px 0 10px 0}}
@media (max-width:1800px){{.mi-groups{{grid-template-columns:minmax(0,1fr)}}}}
.mi-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}
.mi-tile{{background:{TILE};border:1px solid {LINE};border-radius:6px;padding:10px 12px 8px 12px}}
.mi-t{{font-size:13px;color:{INK};font-weight:600;line-height:17px}}
.mi-sub{{font-size:11.5px;color:{MUTED};line-height:15px;min-height:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mi-net{{display:flex;justify-content:space-between;align-items:baseline;font-family:'IBM Plex Mono',monospace;
         font-size:22px;margin:6px 0 2px 0}}
.mi-u{{font-size:11px;color:{MUTED};margin-left:4px}} .mi-r{{font-size:12.5px;color:{MUTED}}}
.mi-bar{{position:relative;display:flex;height:10px;margin:6px 0 5px 0;border-radius:2px}}
.mi-bar > div{{height:10px}}
.mi-mid{{position:absolute;left:50%;top:-4px;width:2px;height:18px;background:{T["pivot"]}}}
.mi-n{{display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:11.5px;margin-bottom:4px}}
.mi-foot{{display:flex;justify-content:space-between;font-size:11px;color:{MUTED};margin-top:2px}}
.mi-read{{font-size:13.5px;color:{T["c3"]};margin:2px 0 8px 0;line-height:20px}}
.mi-stamp{{font-size:11.5px;color:{MUTED};margin:0 0 6px 0}}
.mi-warn{{font-size:12px;color:{ORANGE};margin:0 0 6px 0}}
.mi-notes table{{border-collapse:collapse;font-size:12.5px;width:100%}}
.mi-notes td,.mi-notes th{{border-bottom:1px solid {LINE};padding:4px 8px;text-align:left;vertical-align:top;color:{INK}}}
.mi-notes th{{color:{COPPER};font-weight:500}}
</style>'''


def spark(series: Optional[pd.Series], w: int = 300, h: int = 46) -> str:
    """Inline SVG of the net over the window: teal fill above zero, orange below, symmetric scale."""
    if series is None or not len(series.dropna()):
        return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}"><text x="{w / 2}" y="{h / 2 + 4}" '
                f'text-anchor="middle" fill="{MUTED}" font-size="11" font-family="Barlow">history from the first nightly '
                f'run</text></svg>')
    v = series.to_numpy(dtype=float)
    if len(v) > SPARK_MAX:
        idx = np.linspace(0, len(v) - 1, SPARK_MAX).round().astype(int)
        v = v[idx]
    v = np.where(np.isfinite(v), v, 0.0)
    m = max(float(np.max(np.abs(v))), 1e-9)
    mid = h / 2
    ys = mid - v / m * (mid - 3)
    xs = np.linspace(2, w - 2, len(v)) if len(v) > 1 else np.array([2.0, w - 2.0])
    if len(v) == 1:
        ys = np.repeat(ys, 2)
    pts = ' '.join(f'{a:.1f},{b:.1f}' for a, b in zip(xs, ys))
    up = f'M{xs[0]:.1f},{mid} ' + ' '.join(f'L{a:.1f},{min(b, mid):.1f}' for a, b in zip(xs, ys)) + f' L{xs[-1]:.1f},{mid} Z'
    dn = f'M{xs[0]:.1f},{mid} ' + ' '.join(f'L{a:.1f},{max(b, mid):.1f}' for a, b in zip(xs, ys)) + f' L{xs[-1]:.1f},{mid} Z'
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none">'
            f'<path d="{up}" fill="{TEAL}" fill-opacity="0.28"/><path d="{dn}" fill="{ORANGE}" fill-opacity="0.28"/>'
            f'<line x1="2" x2="{w - 2}" y1="{mid}" y2="{mid}" stroke="{LINE}" stroke-width="1"/>'
            f'<polyline points="{pts}" fill="none" stroke="{COPPER}" stroke-width="1.2" vector-effect="non-scaling-stroke"/></svg>')


def _vol(x: float) -> str:
    return f'{x / 1e9:.1f}B' if x >= 1e9 else f'{x / 1e6:.0f}M'


def _ratio(hi: float, lo: float) -> str:
    if hi <= 0 and lo <= 0:
        return '–'
    if lo <= 0:
        return f'{hi:,.0f} : 0'
    if hi <= 0:
        return f'0 : {lo:,.0f}'
    return f'{hi / lo:.1f} : 1' if hi >= lo else f'1 : {lo / hi:.1f}'


def tile_html(p: dict, d: Optional[dict], win: str, main_date=None) -> str:
    head = (f'<div class="mi-t">{ui.e(p["t"])}</div><div class="mi-sub" title="{ui.e(p["sub"])}">{ui.e(p["sub"])}</div>')
    if d is None:
        return (f'<div class="mi-tile">{head}<div class="mi-foot" style="margin-top:10px"><span>no data yet</span></div>'
                f'</div>')
    hs, ls = d['hi'] / d['n'] * 100, d['lo'] / d['n'] * 100
    split = d['lo'] / max(d['hi'] + d['lo'], 1e-9) * 100 if (d['hi'] + d['lo']) > 0 else 50.0
    col = TEAL if d['net'] >= 0 else ORANGE
    if p.get('vol'):
        lo_txt, hi_txt = f'{_vol(d["lo"])} {p["lab"][1]} · {ls:.0f}%', f'{hs:.0f}% · {_vol(d["hi"])} {p["lab"][0]}'
    else:
        lo_txt = f'{d["lo"]:,.0f} {p["lab"][1]} · {ls:.1f}%'
        hi_txt = f'{hs:.1f}% · {d["hi"]:,.0f} {p["lab"][0]}'
    of = '' if p.get('vol') else f' of {d["n"]:,.0f}'
    foot_l = ('net, 10-session average' if p.get('smooth') else 'net') + (f' · {win.lower()}' if d['hist'] else '')
    foot_r = '' if not np.isfinite(d['pct']) else f'pctl {d["pct"]:.0f} in {win.lower()}'
    if d['date'] is not None and main_date is not None and pd.Timestamp(d['date']).normalize() != pd.Timestamp(main_date).normalize():
        foot_r = (foot_r + ' · ' if foot_r else '') + f'as of {pd.Timestamp(d["date"]):%d %b}'
    return f'''<div class="mi-tile">{head}
<div class="mi-net"><span style="color:{col}">{d["net"]:+.1f}<span class="mi-u">pts net{of}</span></span><span class="mi-r">{_ratio(d["hi"], d["lo"])}</span></div>
<div class="mi-bar"><div style="width:{split:.1f}%;background:{ORANGE}"></div><div style="width:{100 - split:.1f}%;background:{TEAL}"></div><div class="mi-mid"></div></div>
<div class="mi-n"><span style="color:{ORANGE}">{lo_txt}</span><span style="color:{TEAL}">{hi_txt}</span></div>
{spark(d["series"])}
<div class="mi-foot"><span>{foot_l}</span><span>{foot_r}</span></div></div>'''


def read_line(H: pd.DataFrame, G: Optional[pd.DataFrame], win: str, spy_live=None) -> str:
    """One computed line, impersonal: the 200-day share and its percentile, 52-week highs vs lows, the lists, SPY.
    8.20.1: SPY's position is taken at the latest live close (dated when it is later than the log)."""
    r = H.iloc[-1]
    n = float(r['n'])
    p200 = [p for p in PAIRS if p['k'] == 'm200'][0]
    d200 = tile_data(H, G, p200, win)
    parts = [f'{pd.Timestamp(H.index[-1]):%d %b %Y} close: <b>{r["a200"] / n * 100:.0f}%</b> of {n:,.0f} names above their '
             f'200-day (net {d200["net"]:+.1f} pts, pctl {d200["pct"]:.0f} in {win.lower()})',
             f'new 52-week closing highs {int(r["nh"])} vs lows {int(r["nl"])}',
             f'momentum list {int(r["ml"])} vs weakness list {int(r["wl"])}']
    rr, when = r, H.index[-1]
    s = live_spy(spy_live)
    if s is not None:
        st = spy_state(s).dropna(subset=['spy_sma200'])
        if len(st):
            rr, when = st.iloc[-1], st.index[-1]
    if np.isfinite(rr.get('spy', np.nan)) and np.isfinite(rr.get('spy_sma200', np.nan)):
        side = 'above' if rr['spy'] > rr['spy_sma200'] else 'below'
        filt = '' if not np.isfinite(rr.get('spy_filter', np.nan)) else f', 200-day filter {"ON" if rr["spy_filter"] >= 1 else "OFF"}'
        dated = f' on {pd.Timestamp(when):%d %b}:' if pd.Timestamp(when) > pd.Timestamp(H.index[-1]) else ''
        parts.append(f'SPY{dated} {side} its own 200-day{filt}')
    return '; '.join(parts) + '.'


def stamp_html(H: pd.DataFrame, scan_through=None) -> str:
    src = H['src'].astype(str) if 'src' in H.columns else pd.Series('panel', index=H.index)
    pan, scn = H.index[src == 'panel'], H.index[src == 'scan']
    bits = [f'Stocks: {len(H):,} sessions, {pd.Timestamp(H.index[0]):%b %Y} to {pd.Timestamp(H.index[-1]):%d %b %Y}']
    if len(pan):
        bits.append(f'survivorship-free panel to {pd.Timestamp(pan[-1]):%d %b %Y}')
    bits.append(f'nightly scan from {pd.Timestamp(scn[0]):%d %b %Y}' if len(scn) else 'nightly scan rows from its next run')
    h = f'<div class="mi-stamp">{ui.e(" · ".join(bits))}</div>'
    if scan_through is not None:
        try:
            st_ = pd.Timestamp(scan_through).normalize()
            if pd.Timestamp(H.index[-1]).normalize() < st_:
                h += (f'<div class="mi-warn">The internals log ends {pd.Timestamp(H.index[-1]):%d %b}; the scan is at '
                      f'{st_:%d %b}. The tiles show the last logged session until the nightly run writes the newer ones.</div>')
        except Exception:
            pass
    return h


def section_html(H: pd.DataFrame, G: Optional[pd.DataFrame], win: str, ind_df=None, scan_through=None, spy_live=None) -> str:
    """Read line, evidence tag, stamp and the twelve tiles in four groups."""
    main_date = H.index[-1]
    out = [css(),
           f'<div class="mi-read">{read_line(H, G, win, spy_live)} &nbsp;'
           + ui.tag('Descriptive · breadth, not a tested signal; ST2 not run') + '</div>',
           stamp_html(H, scan_through), '<div class="mi-groups">']
    for g in GROUPS:
        tiles = ''.join(tile_html(p, tile_data(H, G, p, win, ind_df), win, main_date) for p in PAIRS if p['g'] == g)
        out.append(f'<div>{ui.kicker(g)}<div class="mi-grid">{tiles}</div></div>')
    out.append('</div>')
    return '\n'.join(out)


def notes_html(H: pd.DataFrame, G: Optional[pd.DataFrame]) -> str:
    """The fold: rules of every pair, the universe, the sources and the seam."""
    rows = ''.join(f'<tr><td>{ui.e(p["g"])}</td><td>{ui.e(p["t"])}</td><td>{ui.e(RULES[p["k"]][0])}</td>'
                   f'<td>{ui.e(RULES[p["k"]][1])}</td></tr>' for p in PAIRS)
    n = H['n'].astype(float)
    first = H.index[0]
    yr = H[H.index >= H.index[-1] - pd.Timedelta(days=365)]['n']
    ind_n = int(G['ind_n'].dropna().iloc[-1]) if G is not None and 'ind_n' in G and G['ind_n'].notna().any() else None
    sec_n = int(G['sec_n'].dropna().iloc[-1]) if G is not None and 'sec_n' in G and G['sec_n'].notna().any() else None
    return f'''<div class="mi-notes">
<p>Every tile is a pair: the same rule on the strong side (teal) and on the weak side (orange), over the same universe on
the same session. Names on neither side count in the universe only. Net = strong minus weak, points of the universe (of
the ETF count for industries and sectors). Up vs down on volume counts stocks (8.21.0): closed up / down with more volume than
the session before. The percentile is the share of the window's sessions with a net at or below today's. The sparklines of
the daily pairs (52-week highs and lows, advances and declines, up / down on volume) draw the 10-session average of the net;
the tile number is that session's.</p>
<table><tr><th>Group</th><th>Pair</th><th>Strong side</th><th>Weak side</th></tr>{rows}</table>
<p><b>Universe each session:</b> close ≥ $10, 50-day average dollar volume ≥ $20M, 252 sessions of history (the scan's price
and liquidity rules; the scan's $1B market-cap rule cannot be applied historically). {n.iloc[0]:,.0f} names on
{pd.Timestamp(first):%d %b %Y}, a median of {yr.median():,.0f} over the last year: the $20M floor is nominal, so the early
universe is smaller.</p>
<p><b>Sources:</b> to 12 Nov 2026 the EODHD survivorship-free panel (split-adjusted); after it the nightly scan, which runs the
same function (StockScanner/internals.py) on the two years of prices it downloads and appends only new sessions. The chart
marks where the scan rows begin. Industries ({ind_n if ind_n is not None else 'from the first nightly run'}) and sectors
({sec_n if sec_n is not None else '-'}) ETFs: full history recomputed each night by the industry job. SPY: close, 200-day and
the 200-day filter (close above the 200-day and the 200-day above its level 20 sessions earlier).</p>
<p><b>Evidence:</b> descriptive. ST1 (6 Dec): sector 200-day breadth gave no early warning at SPY's filter switches since 1999.
Whether any of these pairs adds to SPY's own state (ST2) has not been tested; no tile feeds the stance, the budget or the
tickets.</p></div>'''


# ── chart ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _runs(mask: pd.Series):
    runs, start, prev = [], None, None
    for d0, o in mask.items():
        if o and start is None:
            start = d0
        if not o and start is not None:
            runs.append((start, d0))
            start = None
        prev = d0
    if start is not None:
        runs.append((start, prev))
    return runs


def figure(H: pd.DataFrame, win: str, height: int = 560, spy_live=None) -> go.Figure:
    """SPY with the 200-day filter OFF shaded; net 52-week highs minus lows within 20 sessions; % above the 200-day and
    the 50-day. One time axis, the selected window. 8.20.1: SPY runs to the latest live close; the stretch the breadth
    log has not reached yet is shaded grey and labelled."""
    x = window(H, win)
    n = x['n'].astype(float).replace(0, np.nan)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[0.36, 0.32, 0.32])
    sp = spy_frame(x, spy_live)
    if sp is not None and sp['spy'].notna().any():
        fig.add_trace(go.Scatter(x=sp.index, y=sp['spy'], line=dict(color=COPPER, width=1.6), name='SPY'), 1, 1)
        fig.add_trace(go.Scatter(x=sp.index, y=sp['spy_sma200'], line=dict(color=MUTED, width=1, dash='dot'),
                                 name='SPY 200-day'), 1, 1)
        off = sp['spy_filter'].notna() & (sp['spy_filter'] < 1)
        for a, b in _runs(off):
            fig.add_vrect(x0=a, x1=b, fillcolor=ORANGE, opacity=0.08, line_width=0, row=1, col=1)
        lr = sp.dropna(subset=['spy']).iloc[-1]
        if np.isfinite(lr['spy_sma200']):
            fig.add_annotation(x=0.005, xref='x domain', y=0.98, yref='y domain',
                               text=f"SPY {sp.dropna(subset=['spy']).index[-1]:%d %b} {lr['spy']:.2f} · 200-day {lr['spy_sma200']:.2f}",
                               showarrow=False, xanchor='left', yanchor='top', font=dict(color=COPPER, size=11),
                               bgcolor='rgba(22,21,20,0.85)')
    nhl = (x['nh20'] - x['nl20']) / n * 100
    for part, clr, show in ((nhl.clip(lower=0), TEAL, True), (nhl.clip(upper=0), ORANGE, False)):
        fig.add_trace(go.Scatter(x=x.index, y=part, fill='tozeroy', mode='lines', line=dict(color=clr, width=0.8),
                                 fillcolor=clr, opacity=0.85, showlegend=show, customdata=nhl,
                                 hovertemplate='highs − lows %{customdata:+.1f}<extra></extra>' if show else None,
                                 hoverinfo=None if show else 'skip',
                                 name='New 52-week highs − lows within 20 sessions, % of universe'), 2, 1)
    for col, nm, clr, dash in (('a200', '% above the 200-day', TEAL, None), ('a50', '% above the 50-day', COPPER, 'dot')):
        fig.add_trace(go.Scatter(x=x.index, y=x[col] / n * 100, line=dict(color=clr, width=1.5, dash=dash), name=nm), 3, 1)
    fig.add_hline(y=50, line=dict(color=LINE, width=1), row=3, col=1)
    fig.add_hline(y=0, line=dict(color=LINE, width=1), row=2, col=1)
    last = x.index[-1]
    fig.add_annotation(x=last, y=float(nhl.iloc[-1]), text=f'{nhl.iloc[-1]:+.1f}', showarrow=False, xanchor='left',
                       xshift=4, font=dict(color=INK, size=11), row=2, col=1)
    for col, clr in (('a200', TEAL), ('a50', COPPER)):
        fig.add_annotation(x=last, y=float(x[col].iloc[-1] / n.iloc[-1] * 100), text=f'{x[col].iloc[-1] / n.iloc[-1] * 100:.0f}%',
                           showarrow=False, xanchor='left', xshift=4, font=dict(color=clr, size=11), row=3, col=1)
    if 'src' in x.columns:
        scn = x.index[x['src'].astype(str) == 'scan']
        if len(scn) and scn[0] > x.index[0]:
            for r in (1, 2, 3):
                fig.add_vline(x=scn[0], line=dict(color=MUTED, width=1, dash='dot'), row=r, col=1)
            fig.add_annotation(x=scn[0], y=1, yref='paper', text='nightly scan from here', showarrow=False, xanchor='left',
                               xshift=4, yanchor='bottom', font=dict(color=MUTED, size=10.5))
    if sp is not None and len(sp) and sp.index[-1] > last:            # 8.20.1: breadth log behind SPY
        for r in (2, 3):
            fig.add_vrect(x0=last, x1=sp.index[-1], fillcolor=MUTED, opacity=0.12, line_width=0, row=r, col=1)
            fig.add_vline(x=last, line=dict(color=ORANGE, width=1, dash='dot'), row=r, col=1)
        fig.add_annotation(x=last, y=1, yref='y2 domain', text=f'breadth logged to {last:%d %b} · SPY to {sp.index[-1]:%d %b}',
                           showarrow=False, xanchor='right', xshift=-4, yanchor='top', font=dict(color=ORANGE, size=11),
                           bgcolor='rgba(22,21,20,0.85)')
    tpl = 'plotly_dark+atn' if 'atn' in pio.templates else 'plotly_dark'
    fig.update_layout(template=tpl, height=height, margin=dict(l=56, r=48, t=26, b=28), showlegend=True, bargap=0,
                      legend=dict(orientation='h', y=1.06, x=0, font=dict(size=11)), paper_bgcolor=TILE, plot_bgcolor=TILE,
                      hovermode='x unified')
    fig.update_yaxes(title_text='SPY', row=1, col=1, type='log' if WINDOWS.get(win, 0) is None else 'linear')
    fig.update_yaxes(title_text='net, % of universe', row=2, col=1)
    fig.update_yaxes(title_text='% of universe', range=[0, 100], row=3, col=1)
    return fig
