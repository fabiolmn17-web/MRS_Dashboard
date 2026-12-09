"""
internals.py — Market internals (MRS 8.20.0, 9 Dec 2026): like-for-like breadth pairs
======================================================================================
Every measure is a pair: the same rule on the strong side and on the weak side, over the same universe on the same
day (design v1, docs/market_internals/market_internals_design_v1.md, frozen 9 Dec 2026). Descriptive: nothing here
feeds the stance, the budget or the tickets.

One function computes the stock pairs (stock_counts) for both halves of the history:
  - the backfill (docs/market_internals/mi_backfill_v1.py) runs it on the EODHD survivorship-free panel to 12 Nov 2026;
  - the nightly scan (scanner.run_scan -> update_from_scan) runs it on the two years of prices it already downloads,
    and appends only sessions not yet in the file (a written row is never rewritten).
Universe each session: close >= $10, 50-day dollar volume >= $20M, 252 sessions of history (the scan's price and
liquidity rules; the $1B cap rule cannot be applied historically).

Industries (44 ETFs) and sectors (11 ETFs): group_counts / update_groups, called by the nightly industry job; the whole
history is recomputed from Yahoo each night (internals_groups.csv).
"""
import logging
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).parent / 'output'
HISTORY_CSV = OUTPUT_DIR / 'internals_history.csv'
GROUPS_CSV = OUTPUT_DIR / 'internals_groups.csv'

MIN_CLOSE, MIN_DV50 = 10.0, 20e6      # the scan's price and liquidity rules (scanner.MIN_DOLLAR_VOLUME)
HOLD_DAYS = 3                         # rs_labels.HOLD_DAYS
RS_N = (252, 126, 63)                 # rs_labels.PERIODS 1Y / 6M / 3M (RS 1M is not scored)
HI_N, WITHIN = 252, 20                # 52-week closing extreme; "within 20 sessions" for At highs / At lows
AT_M50 = 0.04                         # At highs: close >= 4% above SMA50; At lows: close >= 4% below SMA50 (mirror)
EXT_ATR, ATR_N = 2.0, 14              # stretched: close >= 2 ATR(14) from SMA50 (scan column ext_atr)
THIN = 0.90                           # nightly: a session whose universe is < 90% of the previous one is not written
FIRST_SCAN = 0.75                     # nightly, first scan rows after the panel: universe >= 75% of the panel's last
MAX_NEW = 60                          # nightly: at most this many new sessions per run

COUNT_COLS = ['n', 'nh', 'nl', 'nh20', 'nl20', 'a50', 'b50', 'a200', 'b200', 'gx', 'dx', 'x_up', 'x_dn',
              'ph_hi', 'ph_lo', 'ld', 'lg', 'ml', 'wl', 'adv', 'dec', 'upv', 'dnv', 'totv', 'uvn', 'dvn']
FILL_COLS = ('uvn', 'dvn')            # 8.21.0: columns added after the log started; the nightly fills their gaps
FILL_N_TOL = 0.02                     # ... only where the recomputed universe is within 2% of the logged one
SPY_COLS = ['spy', 'spy_sma200', 'spy_filter']
HIST_COLS = ['date', 'src'] + COUNT_COLS + SPY_COLS
GROUP_COLS = ['date', 'ind_n', 'ind_ld', 'ind_lg', 'sec_n', 'sec_a200', 'sec_b200']
SECTOR_ETFS = ['XLK', 'XLC', 'XLY', 'XLP', 'XLE', 'XLF', 'XLV', 'XLI', 'XLB', 'XLRE', 'XLU']

# score of each held state code (code = (s1Y + 1) * 9 + (s6M + 1) * 3 + (s3M + 1), signs in -1 / 0 / +1)
_SCORE = np.array([0.5 * ((k // 9 - 1) + ((k // 3) % 3 - 1) + (k % 3 - 1)) for k in range(27)])


def held_scores(c: pd.DataFrame, spy: pd.Series, hold: int = HOLD_DAYS) -> pd.DataFrame:
    """Held RS score per date and column, vectorised across columns: the same rule as rs_labels.label_info
    (signs of RS 1Y / 6M / 3M against SPY, a new sign state replaces the held one after `hold` sessions in a row).
    NaN where RS 1Y, 6M or 3M is missing. The hold starts at each column's first full RS date."""
    spy = spy.reindex(c.index).astype(float)
    sg = []
    for n in RS_N:
        r = c.div(c.shift(n - 1)).sub(spy / spy.shift(n - 1), axis=0)
        sg.append(np.sign(r.to_numpy(dtype=float)))
    valid = np.isfinite(sg[0]) & np.isfinite(sg[1]) & np.isfinite(sg[2])
    code = np.where(valid, (np.nan_to_num(sg[0]) + 1) * 9 + (np.nan_to_num(sg[1]) + 1) * 3 + (np.nan_to_num(sg[2]) + 1),
                    -1).astype(np.int16)
    T, N = code.shape
    cur = np.full(N, -1, np.int16)
    cand = np.full(N, -1, np.int16)
    k = np.zeros(N, np.int16)
    held = np.full((T, N), -1, np.int16)
    for t in range(T):
        x = code[t]
        v = x >= 0
        first = v & (cur < 0)
        same = v & (cur >= 0) & (x == cur)
        diff = v & (cur >= 0) & (x != cur)
        cur = np.where(first, x, cur)
        cand = np.where(same, -1, cand)
        k = np.where(same, 0, k)
        k = np.where(diff, np.where(x == cand, k + 1, 1), k)
        cand = np.where(diff, x, cand)
        sw = diff & (k >= hold)
        cur = np.where(sw, x, cur)
        cand = np.where(sw, -1, cand)
        k = np.where(sw, 0, k)
        held[t] = np.where(v, cur, -1)
    score = np.where(held >= 0, _SCORE[np.clip(held, 0, 26)], np.nan)
    return pd.DataFrame(score, index=c.index, columns=c.columns)


def _flag_within(m: pd.DataFrame, n: int) -> pd.DataFrame:
    return m.astype(float).rolling(n, min_periods=1).max() > 0


def stock_counts(c: pd.DataFrame, h: pd.DataFrame, lo: pd.DataFrame, v: pd.DataFrame, spy: pd.Series) -> pd.DataFrame:
    """Daily counts of every stock pair (COUNT_COLS) from aligned close / high / low / volume frames (dates x tickers)
    and SPY's close. Both sides of a pair use the same rule; names on neither side count only in n."""
    c = c.astype(float)
    h = h.reindex(index=c.index, columns=c.columns).astype(float)
    lo = lo.reindex(index=c.index, columns=c.columns).astype(float)
    v = v.reindex(index=c.index, columns=c.columns).astype(float)
    prev = c.shift(1)
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    tr = pd.DataFrame(np.fmax(np.fmax((h - lo).to_numpy(), (h - prev).abs().to_numpy()), (lo - prev).abs().to_numpy()),
                      index=c.index, columns=c.columns)
    atr = tr.ewm(alpha=1 / ATR_N, adjust=False, min_periods=ATR_N).mean()      # Wilder (RMA), as momentum._atr_wilder
    dv50 = (c * v).rolling(50).mean()
    hi, lw = c.rolling(HI_N).max(), c.rolling(HI_N).min()
    nh, nl = (c >= hi) & hi.notna(), (c <= lw) & lw.notna()
    nh20, nl20 = _flag_within(nh, WITHIN), _flag_within(nl, WITHIN)
    held = held_scores(c, spy)
    elig = ((c >= MIN_CLOSE) & (dv50 >= MIN_DV50) & sma200.notna() & atr.notna() & hi.notna() & held.notna())
    ext = (c - sma50) / atr
    up, dn = c > prev, c < prev
    above200, below200 = c > sma200, c < sma200
    golden, death = sma50 > sma200, sma50 < sma200
    lead, lag = held >= 1.0, held <= -1.0

    def E(m):
        return (m & elig).sum(axis=1).astype(int)

    out = pd.DataFrame(index=c.index)
    out['n'] = elig.sum(axis=1).astype(int)
    out['nh'], out['nl'] = E(nh), E(nl)                                      # new 52-week closing high / low that day
    out['nh20'], out['nl20'] = E(nh20), E(nl20)                              # ... within the last 20 sessions
    out['a50'], out['b50'] = E(c > sma50), E(c < sma50)
    out['a200'], out['b200'] = E(above200), E(below200)
    out['gx'], out['dx'] = E(golden), E(death)                               # 50-day above / below the 200-day
    out['x_up'], out['x_dn'] = E(ext >= EXT_ATR), E(ext <= -EXT_ATR)         # >= 2 ATR above / below the 50-day
    out['ph_hi'] = E(nh20 & (c >= sma50 * (1 + AT_M50)) & golden)          # At highs (the scanner chip's rule)
    out['ph_lo'] = E(nl20 & (c <= sma50 * (1 - AT_M50)) & death)           # At lows (its mirror)
    out['ld'], out['lg'] = E(lead), E(lag)                                   # held RS score >= +1 / <= -1
    out['ml'] = E(lead & above200 & golden)                                  # momentum list (scan mom_list)
    out['wl'] = E(lag & below200 & death)                                    # weakness list (scan short_list)
    out['adv'], out['dec'] = E(up), E(dn)
    out['upv'] = v.where(up & elig).sum(axis=1).round().astype('int64')
    out['dnv'] = v.where(dn & elig).sum(axis=1).round().astype('int64')
    out['totv'] = v.where(elig).sum(axis=1).round().astype('int64')
    # 8.21.0: stocks up / down on volume (closed up / down with more volume than the session before; DeepVue-style count)
    vprev = v.shift(1)
    more = (v > vprev) & (vprev > 0)
    out['uvn'], out['dvn'] = E(up & more), E(dn & more)
    return out


def spy_columns(spy: pd.Series, dates: Iterable) -> pd.DataFrame:
    """SPY close, its 200-day and the framework's 200-day filter (1 = ON: close > SMA200 and SMA200 above its level
    20 sessions earlier) on the given dates."""
    s = spy.dropna().astype(float)
    sma = s.rolling(200).mean()
    on = ((s > sma) & (sma > sma.shift(20))).astype(int).where(sma.shift(20).notna())
    out = pd.DataFrame({'spy': s, 'spy_sma200': sma, 'spy_filter': on})
    return out.reindex(pd.DatetimeIndex(dates))


def _norm_index(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(idx))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def frames(price_data: Dict[str, pd.DataFrame], tickers: Iterable[str]) -> Dict[str, pd.DataFrame]:
    """Wide Close / High / Low / Volume frames (dates x tickers) from the scanner's per-ticker downloads."""
    cols = {k: {} for k in ('Close', 'High', 'Low', 'Volume')}
    for t in tickers:
        d = price_data.get(t)
        if d is None or len(d) == 0 or not set(cols).issubset(d.columns):
            continue
        idx = _norm_index(d.index)
        keep = ~idx.duplicated(keep='last')
        for k in cols:
            cols[k][t] = pd.Series(d[k].to_numpy(dtype=float)[keep], index=idx[keep])
    return {k: pd.DataFrame(v).sort_index() for k, v in cols.items()}


def read_history(path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path) if path else HISTORY_CSV
    if not path.exists():
        return pd.DataFrame(columns=HIST_COLS)
    try:
        d = pd.read_csv(path, parse_dates=['date'])
    except Exception as e:                                # unreadable: treat as missing, never overwrite blindly
        raise RuntimeError(f'internals history unreadable ({e})')
    return d


def _write(d: pd.DataFrame, path: Path, cols) -> None:
    d = d.copy()
    d['date'] = pd.to_datetime(d['date']).dt.strftime('%Y-%m-%d')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    d[[c for c in cols if c in d.columns]].to_csv(tmp, index=False)
    tmp.replace(path)


def _last_closed(last_ok=None):
    """8.20.1: the last completed NYSE session (scanner.expected_session); None when it cannot be computed."""
    if last_ok is not None:
        return pd.Timestamp(last_ok).normalize()
    try:
        from .scanner import expected_session
        e = pd.Timestamp(expected_session())
        return (e.tz_localize(None) if e.tz is not None else e).normalize()
    except Exception:
        return None


def scan_rows(price_data: Dict[str, pd.DataFrame], tickers: Iterable[str], spy_df: pd.DataFrame, last_ok=None) -> pd.DataFrame:
    """The pairs for every session of the scanner's download (src = 'scan'), dates as a column. 8.20.1: sessions after the
    last completed one (a session still trading) are dropped, whatever the download returned."""
    tick = [t for t in tickers if t not in ('SPY', 'QQQ')]
    f = frames(price_data, tick)
    c = f['Close']
    if c.empty or spy_df is None or len(spy_df) == 0:
        return pd.DataFrame(columns=HIST_COLS)
    spy = pd.Series(spy_df['Close'].to_numpy(dtype=float), index=_norm_index(spy_df.index))
    spy = spy[~spy.index.duplicated(keep='last')]
    c = c[c.index.isin(spy.index)]
    lc = _last_closed(last_ok)
    if lc is not None:
        c = c[c.index <= lc]
    # a gap in the past carries the last close for up to 3 sessions; never on the last session (a missing last bar
    # means the name is not in that session's universe)
    if len(c) > 1:
        c.iloc[:-1] = c.iloc[:-1].ffill(limit=3)
    cnt = stock_counts(c, f['High'], f['Low'], f['Volume'].fillna(0.0), spy)
    cnt = cnt[cnt['n'] > 0]
    out = cnt.join(spy_columns(spy, cnt.index))
    out.insert(0, 'src', 'scan')
    out.index.name = 'date'
    return out.reset_index()


def append_new(rows: pd.DataFrame, path: Optional[Path] = None, log: Callable = print) -> int:
    """Append the sessions of `rows` that are later than the file's last date (append-only). A session whose universe
    is under THIN x the session before it (a partial download) is not written, nor anything after it: the next run
    writes them. Returns the number of sessions written."""
    path = Path(path) if path else HISTORY_CSV
    if rows is None or not len(rows):
        log('  internals: no rows computed')
        return 0
    rows = rows.sort_values('date').reset_index(drop=True)
    old = read_history(path)
    last = pd.to_datetime(old['date']).max() if len(old) else None
    prev_n = rows['n'].shift(1)
    thin = (rows['n'] < THIN * prev_n) & prev_n.notna()
    new = rows[pd.to_datetime(rows['date']) > last] if last is not None else rows
    if len(new) and thin.loc[new.index].any():
        cut = new.index[thin.loc[new.index].to_numpy()][0]
        log(f'  internals WARNING: {pd.Timestamp(rows.at[cut, "date"]).date()} has {int(rows.at[cut, "n"])} names against '
            f'{int(prev_n.at[cut])} the session before (partial download): not written, the next run writes it')
        new = new.loc[new.index < cut]
    new = new.iloc[-MAX_NEW:]
    if not len(new):
        log(f'  internals: nothing new (file ends {last.date() if last is not None else "-"})')
        return 0
    # a download that is short of names on every session shows no step: compare with the file's last row of the same
    # source (THIN), or, for the first scan rows after the backfill, with the panel's last row (FIRST_SCAN)
    if len(old) and 'n' in old.columns:
        scan_old = old[old['src'].astype(str) == 'scan'] if 'src' in old.columns else old.iloc[0:0]
        ref, bound = (scan_old, THIN) if len(scan_old) else (old, FIRST_SCAN)
        ref_n = float(ref['n'].iloc[-1])
        if ref_n > 0 and float(new['n'].median()) < bound * ref_n:
            log(f'  internals WARNING: {int(new["n"].median())} names a session against {int(ref_n)} in the file '
                f'(under {bound:.0%}): download short of names, nothing written')
            return 0
    out = pd.concat([old, new[HIST_COLS]], ignore_index=True) if len(old) else new[HIST_COLS]
    _write(out, path, HIST_COLS)
    log(f'  internals: {len(new)} session(s) written, {pd.Timestamp(new["date"].iloc[0]).date()} to '
        f'{pd.Timestamp(new["date"].iloc[-1]).date()} (universe {int(new["n"].iloc[-1])} names)')
    return len(new)


def fill_missing(rows: pd.DataFrame, path: Optional[Path] = None, cols=FILL_COLS, log: Callable = print) -> int:
    """8.21.0: fill the empty cells of columns added after a session was logged (FILL_COLS) from freshly computed rows of
    the same sessions. Only empty cells are written (logged values never change), and only where the recomputed
    universe is within FILL_N_TOL of the logged one. Returns the number of sessions filled."""
    path = Path(path) if path else HISTORY_CSV
    if rows is None or not len(rows) or not path.exists():
        return 0
    old = read_history(path)
    for c in cols:
        if c not in old.columns:
            old[c] = np.nan
    need = old[list(cols)].isna().any(axis=1)
    if not need.any():
        return 0
    r = rows.copy()
    r['date'] = pd.to_datetime(r['date'])
    r = r.drop_duplicates('date', keep='last').set_index('date')
    done = 0
    for i in old.index[need]:
        d = pd.Timestamp(old.at[i, 'date'])
        if d not in r.index:
            continue
        n_old, n_new = float(old.at[i, 'n']), float(r.at[d, 'n'])
        if n_old <= 0 or abs(n_new - n_old) > FILL_N_TOL * n_old:
            continue
        for c in cols:
            if pd.isna(old.at[i, c]) and c in r.columns and pd.notna(r.at[d, c]):
                old.at[i, c] = r.at[d, c]
        done += 1
    if done:
        _write(old, path, HIST_COLS)
        log(f'  internals: {done} logged session(s) filled for {", ".join(cols)}')
    return done


def update_from_scan(price_data: Dict[str, pd.DataFrame], tickers: Iterable[str], spy_df: pd.DataFrame,
                     path: Optional[Path] = None, log: Callable = print) -> int:
    """Nightly hook (scanner.run_scan): compute the pairs over the downloaded universe and append the new sessions;
    8.21.0: then fill the empty cells of columns added later (FILL_COLS) for sessions already in the log."""
    rows = scan_rows(price_data, tickers, spy_df)
    n = append_new(rows, path, log)
    try:
        fill_missing(rows, path, log=log)
    except Exception as e:                                       # never fail the scan over the fill
        log(f'  internals fill WARNING: {e}')
    return n


# ── industries and sectors ─────────────────────────────────────────────────────────────────────────────────────
def group_counts(closes: pd.DataFrame, industry_etfs: Iterable[str], sector_etfs: Iterable[str] = SECTOR_ETFS) -> pd.DataFrame:
    """Industries: held RS score >= +1 vs <= -1 (the industry table's labels); sectors: close above vs below the
    200-day. `closes` holds the ETFs and SPY (dates x tickers). Columns GROUP_COLS."""
    closes = closes.sort_index()
    spy = closes['SPY']
    ind = closes[[e for e in industry_etfs if e in closes.columns]]
    held = held_scores(ind, spy) if ind.shape[1] else pd.DataFrame(index=closes.index)
    sec = closes[[e for e in sector_etfs if e in closes.columns]]
    s200 = sec.rolling(200).mean()
    ok = s200.notna() & sec.notna()
    out = pd.DataFrame(index=closes.index)
    out['ind_n'] = held.notna().sum(axis=1).astype(int)
    out['ind_ld'] = (held >= 1.0).sum(axis=1).astype(int)
    out['ind_lg'] = (held <= -1.0).sum(axis=1).astype(int)
    out['sec_n'] = ok.sum(axis=1).astype(int)
    out['sec_a200'] = ((sec > s200) & ok).sum(axis=1).astype(int)
    out['sec_b200'] = ((sec < s200) & ok).sum(axis=1).astype(int)
    out = out[(out['ind_n'] > 0) | (out['sec_n'] > 0)]
    out.index.name = 'date'
    return out.reset_index()


def _yahoo_closes(tickers):
    import yfinance as yf
    raw = yf.download(list(tickers), period='max', auto_adjust=True, progress=False, threads=True)
    cl = raw['Close'] if isinstance(raw.columns, pd.MultiIndex) else raw[['Close']].rename(columns={'Close': tickers[0]})
    return cl


def update_groups(industry_etfs: Iterable[str], sector_etfs: Iterable[str] = SECTOR_ETFS, path: Optional[Path] = None,
                  log: Callable = print, download: Optional[Callable] = None, last_ok=None) -> int:
    """Nightly hook (industry job): full history of the ETFs and SPY, recomputed and rewritten. Keeps the old file when
    SPY or more than a fifth of the ETFs did not download. Returns the number of sessions written."""
    path = Path(path) if path else GROUPS_CSV
    ind, sec = list(industry_etfs), list(sector_etfs)
    tick = sorted(set(ind) | set(sec) | {'SPY'})
    cl = (download or _yahoo_closes)(tick)
    cl.index = _norm_index(cl.index)
    cl = cl[~cl.index.duplicated(keep='last')].sort_index()
    lc = _last_closed(last_ok)                              # 8.20.1: no bar of a session still trading
    if lc is not None:
        cl = cl[cl.index <= lc]
    got = [t for t in tick if t in cl.columns and cl[t].notna().sum() > 260]
    if 'SPY' not in got or len(got) < 0.8 * len(tick):
        log(f'  internals groups WARNING: {len(got)} of {len(tick)} ETFs downloaded'
            f'{"" if "SPY" in got else " (no SPY)"}: the last saved file is kept')
        return 0
    if len(cl) > 1:
        cl.iloc[:-1] = cl.iloc[:-1].ffill(limit=3)
    g = group_counts(cl[got], ind, sec)
    _write(g, path, GROUP_COLS)
    last = g.iloc[-1]
    log(f'  internals groups: {len(g)} sessions to {pd.Timestamp(last["date"]).date()}; industries {int(last["ind_ld"])} '
        f'leaders / {int(last["ind_lg"])} laggards of {int(last["ind_n"])}; sectors {int(last["sec_a200"])} above / '
        f'{int(last["sec_b200"])} below the 200-day of {int(last["sec_n"])}')
    return len(g)
