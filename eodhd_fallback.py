"""
eodhd_fallback.py — MRS 8.25.0 (16 Dec 2026): the last closed session from EODHD when Yahoo has not published it
==================================================================================================================
Why: every nightly job reads daily bars from Yahoo. Yahoo sometimes publishes a session's daily bars hours late; on
16 Dec 2026 its SPY history still ended on 14 Dec at 04:37 ET, although its quote showed the 15 Dec close (688.57). The
daily update, the scanner and the industry job then kept data through 14 Dec. These helpers fetch only the missing
session from EODHD (Fabio's EOD All World plan, which includes the bulk download). Yahoo stays the first source: the
callers ask here only for a session Yahoo lacks, and a later run replaces these bars with Yahoo's.

Calls (read-only, JSON):
    us_bars(day)          one bulk call: the daily bar of every US stock / ETF for `day` (eod-bulk-last-day/US)
    split_codes(day)      one bulk call: US tickers with a split on `day` (their bar is not used)
    session_closes(day)   SPY (bulk call with symbols=SPY), S&P 500, VIX and SKEW (eod/<code>.INDX) for `day`

Key: the environment variable EODHD_API_KEY (GitHub secret of the same name, set by Fabio in the repo settings and
passed by the workflows). Without it every call returns nothing and logs one line. Errors are logged by type and HTTP
status only, never with the request URL (it holds the key). Nothing here raises.
"""
import os

import numpy as np
import pandas as pd

BASE = 'https://eodhd.com/api'
TIMEOUT_S = 120
MAX_MOVE = 0.50            # a bar more than 50% away from the previous close is not used (split or bad print)
INDEX_CODES = {'spx': 'GSPC.INDX', 'vix': 'VIX.INDX', 'skew': 'SKEW.INDX'}
BAR_COLS = {'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}


def _key() -> str:
    return os.environ.get('EODHD_API_KEY', '').strip()


def available() -> bool:
    return bool(_key())


def _why(ex) -> str:
    code = getattr(getattr(ex, 'response', None), 'status_code', None)
    return f'{type(ex).__name__}{f" HTTP {code}" if code else ""}'


def _get(path: str, **params):
    import requests
    r = requests.get(f'{BASE}/{path}', params={**params, 'api_token': _key(), 'fmt': 'json'}, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def _day(day) -> str:
    return pd.Timestamp(day).strftime('%Y-%m-%d')


def us_bars(day, log=print, symbols=None) -> pd.DataFrame:
    """Daily bars of `day` (Open, High, Low, Close, Volume), indexed by ticker as Yahoo writes it (BRK-B, SPY).
    Empty when there is no key, the call fails or EODHD has no bars for `day` yet."""
    empty = pd.DataFrame(columns=list(BAR_COLS.values()))
    if not available():
        log('  EODHD fallback: no EODHD_API_KEY in this run, skipped')
        return empty
    params = {'date': _day(day)}
    if symbols:
        params['symbols'] = ','.join(symbols)
    try:
        rows = _get('eod-bulk-last-day/US', **params)
    except Exception as ex:
        log(f'  EODHD fallback: bulk call failed ({_why(ex)})')
        return empty
    df = pd.DataFrame(rows if isinstance(rows, list) else [])
    if df.empty or 'code' not in df.columns or 'date' not in df.columns:
        log(f'  EODHD fallback: no bars for {_day(day)}')
        return empty
    df = df[df['date'].astype(str).str[:10] == _day(day)]
    df = df.drop_duplicates('code').set_index(df['code'].astype(str).str.replace('.US', '', regex=False))
    out = pd.DataFrame({new: pd.to_numeric(df[old], errors='coerce') for old, new in BAR_COLS.items() if old in df.columns})
    out = out[out['Close'] > 0] if 'Close' in out.columns else empty
    if out.empty:
        log(f'  EODHD fallback: no bars for {_day(day)} yet')
    return out


def split_codes(day, log=print) -> set:
    """US tickers with a split on `day` (empty set on any failure)."""
    if not available():
        return set()
    try:
        rows = _get('eod-bulk-last-day/US', type='splits', date=_day(day))
        return {str(r.get('code', '')).replace('.US', '') for r in (rows or []) if isinstance(r, dict)}
    except Exception as ex:
        log(f'  EODHD fallback: split list not read ({_why(ex)}); bars more than 50% from the last close are skipped')
        return set()


def index_close(code: str, day, log=print) -> float:
    """Close of an EODHD index code (GSPC.INDX, VIX.INDX) on `day`; NaN if missing."""
    if not available():
        return np.nan
    try:
        rows = _get(f'eod/{code}', **{'from': _day(day), 'to': _day(day)})
        for r in rows or []:
            if str(r.get('date', ''))[:10] == _day(day) and r.get('close') is not None:
                return float(r['close'])
    except Exception as ex:
        log(f'  EODHD fallback: {code} not read ({_why(ex)})')
    return np.nan


def session_closes(day, log=print) -> dict:
    """{'spy', 'volume', 'spx', 'vix', 'skew'} for `day` from EODHD; keys without a value are left out."""
    out = {}
    b = us_bars(day, log, symbols=['SPY'])
    if 'SPY' in b.index:
        out['spy'] = float(b.at['SPY', 'Close'])
        if 'Volume' in b.columns and pd.notna(b.at['SPY', 'Volume']):
            out['volume'] = float(b.at['SPY', 'Volume'])
    if 'spy' in out:
        for field, code in INDEX_CODES.items():
            v = index_close(code, day, log)
            if np.isfinite(v):
                out[field] = v
    return out


def append_bars(price_data: dict, tickers, day, prev_day, log=print, bars=None, splits=None) -> int:
    """Append `day`'s EODHD bar to each frame of `tickers` in price_data that ends on `prev_day` (the session before).
    Frames: Yahoo-shaped (DatetimeIndex, tz-naive; Open / High / Low / Close / Volume). Skipped: no EODHD bar, a split
    on `day`, a close more than MAX_MOVE away from the last one. Returns the number of frames filled."""
    day, prev_day = pd.Timestamp(day).normalize(), pd.Timestamp(prev_day).normalize()
    need = [t for t in tickers if price_data.get(t) is not None and len(price_data[t])
            and pd.Timestamp(price_data[t].index.max()).normalize() == prev_day]
    if not need:
        return 0
    bars = us_bars(day, log) if bars is None else bars
    if bars is None or bars.empty:
        return 0
    splits = split_codes(day, log) if splits is None else splits
    n = n_split = n_move = n_none = 0
    for t in need:
        if t in splits:
            n_split += 1
            continue
        if t not in bars.index:
            n_none += 1
            continue
        df, b = price_data[t], bars.loc[t]
        last = float(pd.to_numeric(df['Close'], errors='coerce').dropna().iloc[-1])
        close = float(b['Close'])
        if not (last > 0 and close > 0) or abs(close / last - 1) > MAX_MOVE:
            n_move += 1
            continue
        row = pd.DataFrame([{c: (float(b[c]) if c in b.index and pd.notna(b[c]) else np.nan) for c in df.columns}],
                           index=pd.DatetimeIndex([day], name=df.index.name))
        price_data[t] = pd.concat([df, row])
        n += 1
    log(f'  EODHD fallback: {day.date()} bar added for {n} of {len(need)} tickers Yahoo lacked '
        f'(no EODHD bar {n_none}, split {n_split}, move > {MAX_MOVE:.0%} {n_move})')
    return n
