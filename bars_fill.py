"""
bars_fill.py — MRS 8.26.0 (16 Dec 2026): the last session on every price card when Yahoo has not published it
==============================================================================================================
Why: on 16 Dec 2026 Yahoo's daily history still ended on 14 Dec in the morning. 8.25.0 filled the nightly files
(mrs_history, scanner, industries) from EODHD, but the page loads SPY, QQQ, VIX3M, the sector and industry ETFs and the
stock charts from Yahoo when it opens, so four chips and the card's phase / clock / levels stayed on 14 Dec.

How:
  nightly  update_data.py (step 2b) asks Yahoo for SPY's last bar; when it ends before the last closed session, it
           writes that session's EODHD bars to bars_fill.csv: SPY, QQQ, the sector and industry ETFs, every scanned
           stock and industry holding (one bulk call for the US market) and ^VIX3M (VIX3M.INDX). Stocks with a split
           that day are left out. The file keeps the last KEEP_SESSIONS sessions and is committed with mrs_history.csv.
  page     after each Yahoo loader (outside its cache), apply() appends the file's bar for a ticker when the Yahoo
           frame ends on the session before it. A frame that already has the date is never changed, so Yahoo's own
           bars win as soon as they exist; a bar more than 50% from the last close is not used.
Nothing here raises: on any problem the frame is returned as it came.
8.26.1 (16 Dec 2026): a Yahoo row with open / high / low / volume but no close counts as missing (in yahoo_last and
in apply / apply_closes, where the fill bar replaces it). That shape kept 8.26.0 from filling 15 Dec.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FILE = ROOT / 'bars_fill.csv'
COLS = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'src']
KEEP_SESSIONS = 5
MAX_MOVE = 0.50
BASE = ('SPY', 'QQQ', 'RSP')
SECTORS = ('XLK', 'XLC', 'XLY', 'XLP', 'XLE', 'XLF', 'XLV', 'XLI', 'XLB', 'XLRE', 'XLU')    # = app.SECTOR_MAP keys
INDEX = {'^VIX3M': 'VIX3M.INDX'}
OUT = ROOT / 'StockScanner' / 'output'


# ── reading (page and nightly) ──────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=4)
def _read(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={'ticker': str})
    df['date'] = pd.to_datetime(df['date']).dt.normalize()
    return df


def read(path=FILE) -> pd.DataFrame:
    p = Path(path)
    try:
        return _read(str(p), p.stat().st_mtime) if p.exists() else pd.DataFrame(columns=COLS)
    except Exception:
        return pd.DataFrame(columns=COLS)


def _prev_session(d: pd.Timestamp) -> pd.Timestamp:
    import data_check
    d = pd.Timestamp(d).normalize() - pd.Timedelta(days=1)
    while not data_check._trading(d):
        d -= pd.Timedelta(days=1)
    return d


def _rows(ticker: str, fill: pd.DataFrame):
    if fill is None or not len(fill):
        return fill.iloc[0:0] if fill is not None else pd.DataFrame(columns=COLS)
    return fill[fill['ticker'] == ticker].sort_values('date')


def _last(idx) -> pd.Timestamp:
    idx = pd.DatetimeIndex(idx)
    return pd.Timestamp((idx.tz_localize(None) if idx.tz is not None else idx).max()).normalize()


def _stamp(idx, d):
    idx = pd.DatetimeIndex(idx)
    return pd.Timestamp(d).tz_localize(idx.tz) if idx.tz is not None else pd.Timestamp(d)


def _close_col(df):
    return next((c for c in df.columns if str(c).lower() in ('close', 'adj close')), None)


def _valid_end(obj):
    """8.26.1: (obj without its trailing rows that have no close, the last date with a close). Yahoo can return a
    session with open / high / low / volume but an empty close: on 16 Dec 2026 its chart data had SPY 15 Dec with
    close null (open 701.15, high 701.88, low 688.45, volume 74.8M) while the quote showed 688.57."""
    if isinstance(obj, pd.Series):
        valid = pd.to_numeric(obj, errors='coerce').notna()
    else:
        cc = _close_col(obj)
        if cc is None:
            return obj, _last(obj.index)
        valid = pd.to_numeric(obj[cc], errors='coerce').notna()
    if not valid.any():
        return obj, None
    pos = int(np.flatnonzero(valid.values)[-1])
    base = obj.iloc[:pos + 1]
    return base, _last(base.index)


def _ok_move(last_close, new_close) -> bool:
    try:
        return float(last_close) > 0 and float(new_close) > 0 and abs(float(new_close) / float(last_close) - 1) <= MAX_MOVE
    except Exception:
        return False


def apply(obj, ticker: str, fill=None):
    """Return `obj` (DataFrame with Open / High / Low / Close [/ Volume] in any case, or a Series of closes) with the
    fill bars of `ticker` appended where `obj` ends on the session before them. Unchanged otherwise."""
    try:
        if obj is None or not len(obj):
            return obj
        fill = read() if fill is None else fill
        rows = _rows(ticker, fill)
        if not len(rows):
            return obj
        out, last0 = _valid_end(obj)                      # 8.26.1: a trailing row without a close is replaced
        if last0 is None:
            return obj
        added = False
        for _, r in rows.iterrows():
            last = _last(out.index)
            d = pd.Timestamp(r['date'])
            if d <= last or _prev_session(d) != last:
                continue
            if isinstance(out, pd.Series):
                if not _ok_move(out.dropna().iloc[-1], r['close']):
                    continue
                out = pd.concat([out, pd.Series([float(r['close'])], index=pd.DatetimeIndex([_stamp(out.index, d)]),
                                                name=out.name)])
                added = True
                continue
            cmap = {c: str(c).lower().replace('adj close', 'close') for c in out.columns}
            close_col = next((c for c, l in cmap.items() if l == 'close'), None)
            if close_col is None or not _ok_move(pd.to_numeric(out[close_col], errors='coerce').dropna().iloc[-1], r['close']):
                continue
            vals = {}
            for c, l in cmap.items():
                v = r.get(l, np.nan) if l in ('open', 'high', 'low', 'close', 'volume') else (0.0 if l in ('dividends', 'stock splits') else np.nan)
                vals[c] = float(v) if pd.notna(v) else (float(r['close']) if l in ('open', 'high', 'low') else np.nan)
            new = pd.DataFrame([vals], index=pd.DatetimeIndex([_stamp(out.index, d)], name=out.index.name))
            out = pd.concat([out, new.astype({c: out[c].dtype for c in out.columns if out[c].dtype.kind == 'f'})])
            added = True
        return out if added else obj
    except Exception as ex:
        print(f'[bars_fill] {ticker}: not applied ({type(ex).__name__})')
        return obj


def apply_dict(d: dict, fill=None) -> dict:
    if not d:
        return d
    fill = read() if fill is None else fill
    return {t: apply(f, t, fill) for t, f in d.items()}


def apply_closes(df: pd.DataFrame, fill=None, min_share: float = 0.8):
    """Wide close table (columns = tickers): add the fill session as a new row when it covers at least `min_share` of
    the columns and the table ends on the session before it; missing tickers stay blank on that row."""
    try:
        if df is None or not len(df):
            return df
        fill = read() if fill is None else fill
        if not len(fill):
            return df
        ok = df.notna().mean(axis=1) >= min_share                  # 8.26.1: a trailing row Yahoo left (mostly) empty
        if not ok.any():
            return df
        out, added = df.iloc[:int(np.flatnonzero(ok.values)[-1]) + 1], False
        for d in sorted(fill['date'].unique()):
            d = pd.Timestamp(d)
            last = _last(out.index)
            if d <= last or _prev_session(d) != last:
                continue
            f = fill[(fill['date'] == d) & fill['ticker'].isin(out.columns)].drop_duplicates('ticker').set_index('ticker')
            if len(f) < min_share * len(out.columns):
                continue
            row = {}
            for t in out.columns:
                prev = pd.to_numeric(out[t], errors='coerce').dropna()
                if t in f.index and len(prev) and _ok_move(prev.iloc[-1], f.at[t, 'close']):
                    row[t] = float(f.at[t, 'close'])
                else:
                    row[t] = np.nan
            out = pd.concat([out, pd.DataFrame([row], index=pd.DatetimeIndex([_stamp(out.index, d)], name=out.index.name))])
            added = True
        return out if added else df
    except Exception as ex:
        print(f'[bars_fill] closes not applied ({type(ex).__name__})')
        return df


def apply_risk(spy, v3, closes, fill=None):
    """Risk today inputs (risk_panel.fetch_inputs): SPY OHLC (lower case), ^VIX3M closes, industry-ETF closes."""
    fill = read() if fill is None else fill
    return apply(spy, 'SPY', fill), apply(v3, '^VIX3M', fill), apply_closes(closes, fill)


def note(tickers, day, fill=None) -> str:
    """Tooltip line when the chip's date came from the fill file."""
    try:
        fill = read() if fill is None else fill
        d = pd.Timestamp(day).normalize()
        if len(fill) and ((fill['date'] == d) & fill['ticker'].isin(list(tickers))).any():
            return ' Last session from EODHD: Yahoo had not published it yet (replaced by Yahoo\'s bar once it has).'
    except Exception:
        pass
    return ''


# ── writing (nightly, update_data.py step 2b) ────────────────────────────────────────────────────────────────────────
def tickers(out_dir=OUT) -> list:
    """Every ticker the page loads from Yahoo: SPY / QQQ / RSP, sector and industry ETFs, scanned stocks, holdings."""
    t = list(BASE) + list(SECTORS)
    for name, col in (('industry_rs.csv', 'ETF'), ('scan_results.csv', 'ticker'), ('industry_holdings.csv', 'ticker')):
        try:
            t += pd.read_csv(Path(out_dir) / name, usecols=[col])[col].dropna().astype(str).tolist()
        except Exception:
            pass
    return list(dict.fromkeys(x.strip().upper() for x in t if x and x.strip()))


def yahoo_last(ticker='SPY'):
    """Last daily bar date Yahoo has for `ticker` (None when the call fails)."""
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period='5d')
        if h is None or not len(h) or 'Close' not in h.columns:
            return None
        h = h[pd.to_numeric(h['Close'], errors='coerce').notna()]          # 8.26.1: a row without a close is missing
        return _last(h.index) if len(h) else None
    except Exception:
        return None


def build(day, names, log=print, path=FILE) -> int:
    """Write the EODHD bars of `day` for `names` (Yahoo symbols) into the fill file; keep the last KEEP_SESSIONS
    sessions. Returns the number of tickers written for `day`."""
    import eodhd_fallback
    day = pd.Timestamp(day).normalize()
    bars = eodhd_fallback.us_bars(day, log)
    rows = []
    if len(bars):
        splits = eodhd_fallback.split_codes(day, log)
        for t in names:
            if t.startswith('^') or t in splits or t not in bars.index:
                continue
            b = bars.loc[t]
            rows.append({'date': day, 'ticker': t, 'open': b.get('Open'), 'high': b.get('High'), 'low': b.get('Low'),
                         'close': b.get('Close'), 'volume': b.get('Volume'), 'src': 'eodhd'})
    for t, code in INDEX.items():
        v = eodhd_fallback.index_close(code, day, log)
        if np.isfinite(v):
            rows.append({'date': day, 'ticker': t, 'open': v, 'high': v, 'low': v, 'close': v, 'volume': np.nan,
                         'src': 'eodhd'})
    if not rows:
        log(f'  Page fill: EODHD has no bars for {day.date()} yet; nothing written')
        return 0
    old = read(path)
    keep = old[~((old['date'] == day) & old['ticker'].isin([r['ticker'] for r in rows]))] if len(old) else old
    new = pd.DataFrame(rows, columns=COLS)
    write(pd.concat([keep, new], ignore_index=True) if len(keep) else new, path)
    log(f'  Page fill: {len(rows)} EODHD bars for {day.date()} written to {Path(path).name} '
        f'(SPY {"in" if any(r["ticker"] == "SPY" for r in rows) else "MISSING"})')
    return len(rows)


def write(df: pd.DataFrame, path=FILE) -> None:
    df = df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.normalize()
    dates = sorted(df['date'].unique())[-KEEP_SESSIONS:]
    df = df[df['date'].isin(dates)].sort_values(['date', 'ticker'])
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    df.reindex(columns=COLS).to_csv(path, index=False)


def prune(today_session, path=FILE) -> bool:
    """Drop sessions older than the last KEEP_SESSIONS before `today_session`; True if the file changed."""
    p = Path(path)
    if not p.exists():
        return False
    old = read(path)
    if not len(old):
        return False
    d, n, cut = pd.Timestamp(today_session).normalize(), 0, None
    while n < KEEP_SESSIONS:
        cut = d
        d = _prev_session(d)
        n += 1
    new = old[old['date'] >= cut]
    if len(new) == len(old):
        return False
    write(new, path)
    return True


def refresh(exp, log=print, path=FILE, names=None, yahoo=None) -> int:
    """Nightly: when Yahoo's SPY ends before the last closed session `exp`, write that session's EODHD bars."""
    exp = pd.Timestamp(exp).normalize()
    prune(exp, path)
    y = yahoo_last('SPY') if yahoo is None else yahoo
    if y is not None and y >= exp:
        return 0
    have = read(path)
    if len(have) and ((have['date'] == exp) & (have['ticker'] == 'SPY')).any():
        log(f'  Page fill: {exp.date()} already in {Path(path).name}')
        return 0
    log(f'  Page fill: Yahoo SPY ends {y.date() if y is not None else "unknown"}, last closed session {exp.date()}')
    return build(exp, names if names is not None else tickers(), log, path)
