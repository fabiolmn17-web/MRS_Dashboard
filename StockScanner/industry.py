"""
industry.py — Industry relative strength inside each S&P 500 sector
=====================================================================
Each sector of the dashboard's sector table is broken into industries, each
represented by an industry ETF. For every industry ETF the job computes the
SAME metrics and score as the sector table in app.py (returns, RS vs SPY over
1Y / 6M / 3M, sign-based composite, 6M->3M trend), and for its top 10 holdings
the same RS metrics the CAN SLIM scanner shows (plus distance from the
52-week high, ATR compression and squeeze).

Industry labels use the 3-day hold, days in label and RS 1M tag from rs_labels.py
(app root), same as the sector table. Price history: PRICE_DAYS x 1.5 calendar days
(~430 sessions), so ~180 sessions of label history for the hold.

Outputs (written by run_industry.py, read by app.py):
    StockScanner/output/industry_rs.csv        one row per industry ETF
    StockScanner/output/industry_holdings.csv  top 10 holdings per industry ETF

Data: yfinance price history (batch download with the scanner's staleness
fallback) and yfinance funds_data.top_holdings for the ETF holdings.
"""

import logging
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .calculations import RelativeStrengthCalculator, PatternDetector
from . import momentum

# rs_labels.py lives in the app root (shared with app.py's sector table)
import sys as _sys
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
import rs_labels  # noqa: E402

logger = logging.getLogger(__name__)

OUTPUT_DIR    = Path(__file__).parent / 'output'
INDUSTRY_CSV  = OUTPUT_DIR / 'industry_rs.csv'
HOLDINGS_CSV  = OUTPUT_DIR / 'industry_holdings.csv'
PRICE_DAYS    = 420      # ~14 months calendar, same as the scanner
BATCH_SIZE    = 100
N_HOLDINGS    = 10
HOLDINGS_DELAY = 0.5     # seconds between funds_data calls

# ── Industry ETFs per sector (display names match SECTOR_MAP in app.py) ──────
# One liquid US-listed ETF per industry. Some sectors have few dedicated
# industry ETFs (Staples, Real Estate, Utilities); a few ETFs hold non-US names
# (CARZ, COPX, LIT, URA, ESPO), so their holdings can include foreign listings.
INDUSTRY_MAP: Dict[str, List[tuple]] = {
    'Technology': [
        ('SMH',  'Semiconductors'),
        ('IGV',  'Software'),
        ('CIBR', 'Cybersecurity'),
        ('SKYY', 'Cloud Computing'),
    ],
    'Comm Services': [
        ('FDN',  'Internet'),
        ('XTL',  'Telecom'),
        ('ESPO', 'Video Games & Esports'),
    ],
    'Consumer Disc': [
        ('XRT',  'Retail'),
        ('IBUY', 'Online Retail'),
        ('ITB',  'Homebuilders'),
        ('PEJ',  'Leisure & Entertainment'),
        ('CARZ', 'Autos'),
    ],
    'Consumer Staples': [
        ('PBJ',  'Food & Beverage'),
    ],
    'Energy': [
        ('XOP',  'Oil & Gas E&P'),
        ('OIH',  'Oil Services'),
        ('CRAK', 'Refiners'),
        ('AMLP', 'Midstream (MLPs)'),
        ('FCG',  'Natural Gas'),
        ('URA',  'Uranium'),
    ],
    'Financials': [
        ('KBE',  'Banks'),
        ('KRE',  'Regional Banks'),
        ('IAI',  'Brokers & Exchanges'),
        ('KIE',  'Insurance'),
        ('IPAY', 'Payments'),
    ],
    'Health Care': [
        ('XBI',  'Biotech'),
        ('XPH',  'Pharma'),
        ('IHI',  'Medical Devices'),
        ('IHF',  'Healthcare Providers'),
    ],
    'Industrials': [
        ('ITA',  'Aerospace & Defense'),
        ('IYT',  'Transportation'),
        ('JETS', 'Airlines'),
        ('PAVE', 'Infrastructure'),
    ],
    'Materials': [
        ('XME',  'Metals & Mining'),
        ('GDX',  'Gold Miners'),
        ('COPX', 'Copper Miners'),
        ('SLX',  'Steel'),
        ('LIT',  'Lithium & Batteries'),
    ],
    'Real Estate': [
        ('REZ',  'Residential REITs'),
        ('INDS', 'Industrial REITs'),
        ('SRVR', 'Data Center & Infrastructure REITs'),
    ],
    'Utilities': [
        ('ICLN', 'Clean Energy'),
        ('NLR',  'Nuclear'),
        ('PHO',  'Water'),
        ('GRID', 'Smart Grid'),
    ],
}

SECTOR_ETF = {
    'Technology': 'XLK', 'Comm Services': 'XLC', 'Consumer Disc': 'XLY',
    'Consumer Staples': 'XLP', 'Energy': 'XLE', 'Financials': 'XLF',
    'Health Care': 'XLV', 'Industrials': 'XLI', 'Materials': 'XLB',
    'Real Estate': 'XLRE', 'Utilities': 'XLU',
}


def composite_label(score: float) -> str:
    """Same labels as _sector_composite_label() in app.py."""
    return rs_labels.composite_label(score)


def rs_row(s: pd.Series, spy: pd.Series) -> Optional[dict]:
    """Returns, RS vs SPY, held composite label and trend for one close series.

    Same formula as build_sector_table() in app.py (both use rs_labels.label_info):
      RS(n)     = s_now / s_n_ago - spy_now / spy_n_ago   (n = 252, 126, 63, 21 bars)
      Score     = sum of sign(RS) * 0.5 over 1Y / 6M / 3M (-1.5 .. +1.5); RS 1M not scored
      Hold      = the sign state changes only after 3 consecutive sessions at the new value
      Trend     = direction of the held label: up / down within 21 sessions = IMPROVING / FADING, else STABLE (v5.5)
      Shape     = sign shift between RS 6M and RS 3M of the held state (the tested leaders / laggards lists use it)
      Extra     = RawScore, DaysInLabel, PendingLabel/PendingDays, Tag1M (1M early warning)
      YTD base  = last close of the previous calendar year
    """
    s = s.dropna()
    spy = spy.dropna()
    if len(s) < 63 or spy.empty:
        return None
    p = float(s.iloc[-1])
    p_prev = float(s.iloc[-2]) if len(s) >= 2 else p
    prev_year = s[s.index.year < s.index[-1].year]
    ytd_base = float(prev_year.iloc[-1]) if len(prev_year) else float(s.iloc[0])

    def ret(n):
        return (p / float(s.iloc[-n]) - 1) if len(s) > n else np.nan

    li = rs_labels.label_info(s, spy)
    if li is None:
        return None
    return {
        'Close': p, 'DailyChg': (p / p_prev - 1) if p_prev else 0.0,
        'YTD': p / ytd_base - 1, '1Y': ret(252), '6M': ret(126), '3M': ret(63), '1M': ret(21),
        **li,
    }


def fetch_top_holdings(etf: str, n: int = N_HOLDINGS) -> pd.DataFrame:
    """Top n holdings of an ETF from yfinance funds_data. Empty frame on failure."""
    import yfinance as yf
    try:
        th = yf.Ticker(etf).funds_data.top_holdings
        if th is None or th.empty:
            return pd.DataFrame()
        th = th.reset_index()
        sym_col = 'Symbol' if 'Symbol' in th.columns else th.columns[0]
        name_col = 'Name' if 'Name' in th.columns else None
        w_col = 'Holding Percent' if 'Holding Percent' in th.columns else None
        out = pd.DataFrame({
            # Yahoo symbols as given (US class shares already use '-', e.g. BRK-B;
            # foreign listings keep their suffix, e.g. 2330.TW)
            'ticker': th[sym_col].astype(str).str.strip(),
            'name': th[name_col].astype(str) if name_col else '',
            'weight': pd.to_numeric(th[w_col], errors='coerce') if w_col else np.nan,
        })
        out = out[out['ticker'].str.len() > 0].head(n).reset_index(drop=True)
        out['rank'] = np.arange(1, len(out) + 1)
        return out
    except Exception as e:
        logger.warning(f'{etf}: holdings fetch error: {e}')
        return pd.DataFrame()


def previous_holdings(path: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """8.19.1: the top-10 lists in the last saved holdings file, per ETF (ticker, name, weight, rank, holdings_asof).
    Empty dict when the file is missing, unreadable or has no rows (the 9 Dec 2026 file held a header only)."""
    path = path or HOLDINGS_CSV
    try:
        h = pd.read_csv(path)
    except Exception:
        return {}
    if h.empty or not {'ETF', 'ticker'} <= set(h.columns):
        return {}
    if 'holdings_asof' not in h.columns:
        h['holdings_asof'] = h['as_of'] if 'as_of' in h.columns else ''
    for c in ('name', 'weight', 'rank'):
        if c not in h.columns:
            h[c] = np.nan if c != 'name' else ''
    out = {}
    for e, g in h.groupby('ETF'):
        g = g.sort_values('rank') if g['rank'].notna().all() else g
        out[str(e)] = g[['ticker', 'name', 'weight', 'rank', 'holdings_asof']].reset_index(drop=True)
    return out


def fill_missing_holdings(holdings: Dict[str, pd.DataFrame], prev: Dict[str, pd.DataFrame], today: str):
    """8.19.1 (9 Dec 2026): that night Yahoo returned no holdings for any of the 44 ETFs and the run saved an empty file,
    so every industry row lost its Momentum list / earnings / weakest-holdings columns. An ETF whose fetch comes back
    empty now keeps its last saved top-10 list (holdings change slowly), with the date that list was fetched; fresh lists
    carry today's date. Returns (holdings, fresh, carried, none): the filled dict and three lists of ETFs."""
    out, fresh, carried, none = {}, [], [], []
    for etf, h in holdings.items():
        if h is not None and not h.empty:
            h = h.copy()
            h['holdings_asof'] = today
            out[etf] = h
            fresh.append(etf)
        elif etf in prev and prev[etf] is not None and not prev[etf].empty:
            p = prev[etf].copy()
            p['holdings_asof'] = p['holdings_asof'].fillna('').astype(str).replace({'': 'earlier run', 'nan': 'earlier run'})
            out[etf] = p
            carried.append(etf)
        else:
            out[etf] = pd.DataFrame()
            none.append(etf)
    return out, fresh, carried, none


def build_industry_tables(price_data: Dict[str, pd.DataFrame],
                          holdings: Dict[str, pd.DataFrame],
                          as_of: Optional[str] = None):
    """Pure computation (no network): industry rows + holdings rows.

    price_data: ticker -> OHLCV frame (must include 'SPY')
    holdings:   industry ETF -> frame with ticker, name, weight, rank
    """
    as_of = as_of or date.today().isoformat()
    spy_df = price_data.get('SPY')
    if spy_df is None or spy_df.empty:
        raise ValueError('SPY price data missing')
    spy = spy_df['Close']

    ind_rows = []
    for sector, items in INDUSTRY_MAP.items():
        for etf, industry in items:
            df = price_data.get(etf)
            r = rs_row(df['Close'], spy) if df is not None and not df.empty else None
            row = {'Sector': sector, 'SectorETF': SECTOR_ETF[sector], 'Industry': industry, 'ETF': etf}
            if r is None:
                row.update({k: np.nan for k in ['Close', 'DailyChg', 'YTD', '1Y', '6M', '3M', '1M',
                                                 'RS 1Y', 'RS 6M', 'RS 3M', 'RS 1M', 'Score',
                                                 'RawScore', 'DaysInLabel', 'PendingDays', 'LabelHistory']})
                row.update({'Label': 'NO DATA', 'Trend': 'NEUTRAL', 'Shape': 'NEUTRAL', 'RawLabel': '', 'PendingLabel': '',
                            'Tag1M': '', 'DaysCapped': False})
            else:
                row.update(r)
            row['as_of'] = as_of
            row['last_bar'] = df.index.max().date().isoformat() if df is not None and not df.empty else ''
            ind_rows.append(row)
    industries = pd.DataFrame(ind_rows)

    rs_calc, pat_calc = RelativeStrengthCalculator(), PatternDetector()
    h_rows = []
    for etf, h in holdings.items():
        if h is None or h.empty:
            continue
        for _, hr in h.iterrows():
            t = hr['ticker']
            df = price_data.get(t)
            row = {'ETF': etf, 'rank': int(hr['rank']), 'ticker': t,
                   'name': hr.get('name', ''), 'weight': hr.get('weight', np.nan),
                   'holdings_asof': hr.get('holdings_asof', '')}            # 8.19.1
            if df is not None and len(df) >= 2:
                c = df['Close'].dropna()
                rs = rs_calc.compute(df, spy_df)
                try:
                    pat = pat_calc.compute(df)
                except Exception:
                    pat = {}
                row.update({
                    'close': float(c.iloc[-1]),
                    'daily_chg': float(c.iloc[-1] / c.iloc[-2] - 1) if c.iloc[-2] else np.nan,
                    # distance from the highest close of the last 252 sessions
                    # (computed here: the scanner's TechnicalCalculator skips it
                    # for stocks that fail its trend filters)
                    'pct_from_52w_high': float(c.iloc[-1] / c.iloc[-252:].max() - 1),
                    'rs_1y': rs['rs_1y'], 'rs_6m': rs['rs_6m'], 'rs_3m': rs['rs_3m'], 'rs_1m': rs.get('rs_1m'),
                    'rs_composite': rs['rs_composite'], 'rs_label': rs['rs_label'],
                    'atr_compressed': bool(pat.get('atr_compressed', False)),
                    'bb_kc_squeeze': bool(pat.get('bb_kc_squeeze', False)),
                    'sqz_level': pat.get('sqz_level', ''), 'sqz_bars': pat.get('sqz_bars', 0),
                    'sqz_fired': bool(pat.get('sqz_fired', False)), 'sqz_mom_color': pat.get('sqz_mom_color', ''),
                })
                mf = momentum.momentum_fields(df, spy_df)
                row.update({'ext_atr': mf['ext_atr'], 'ext_zone': mf['ext_zone'], 'mom_zone': mf['mom_zone']})
            else:
                row.update({'close': np.nan, 'daily_chg': np.nan, 'pct_from_52w_high': np.nan,
                            'rs_1y': np.nan, 'rs_6m': np.nan, 'rs_3m': np.nan, 'rs_1m': np.nan,
                            'rs_composite': np.nan, 'rs_label': 'NO DATA',
                            'atr_compressed': False, 'bb_kc_squeeze': False,
                            'sqz_level': '', 'sqz_bars': 0, 'sqz_fired': False, 'sqz_mom_color': '',
                            'ext_atr': np.nan, 'ext_zone': '', 'mom_zone': ''})
            row['as_of'] = as_of
            h_rows.append(row)
    holdings_df = pd.DataFrame(h_rows)
    if holdings_df.empty:                     # 8.19.1: keep the columns, so the file never becomes a header-only stub
        holdings_df = pd.DataFrame(columns=['ETF', 'rank', 'ticker', 'name', 'weight', 'holdings_asof', 'as_of'])
    return industries, holdings_df


def run_industry(verbose: bool = True):
    """Network run: fetch holdings and prices, compute, save both CSVs."""
    from .scanner import _batch_download
    log = print if verbose else logger.info
    t0 = time.time()

    etfs = [etf for items in INDUSTRY_MAP.values() for etf, _ in items]
    log(f'[1/3] Top {N_HOLDINGS} holdings for {len(etfs)} industry ETFs...')
    prev = previous_holdings()                 # 8.19.1: read before this run overwrites the file
    holdings = {}
    for etf in etfs:
        holdings[etf] = fetch_top_holdings(etf)
        log(f'  {etf}: {len(holdings[etf])} holdings')
        time.sleep(HOLDINGS_DELAY)
    holdings, fresh, carried, none = fill_missing_holdings(holdings, prev, date.today().isoformat())
    log(f'  holdings: {len(fresh)} ETFs fetched, {len(carried)} carried from the last saved file, {len(none)} without any')
    if carried:
        log(f'  WARNING: no holdings from the data source for {", ".join(carried)}: last saved lists kept')

    stock_tickers = sorted({t for h in holdings.values() if not h.empty for t in h['ticker']})
    all_tickers = sorted(set(etfs) | set(stock_tickers) | {'SPY'})
    log(f'[2/3] Price history for {len(all_tickers)} tickers...')
    price_data = _batch_download(all_tickers, PRICE_DAYS, BATCH_SIZE, log)
    # 6 Nov 2026: the nightly run kept missing the session that had just closed (IGV / SMH showed 4 Nov on 6 Nov).
    # Same check as the scanner: if SPY or > 10% of tickers end early, fetch those one at a time (no end date).
    try:
        from .scanner import expected_session, _history_each
        exp_day = expected_session()
        lag = [t for t, d in price_data.items() if d is not None and len(d) and d.index.max() < exp_day]
        if lag and ('SPY' in lag or len(lag) > 0.10 * max(len(price_data), 1)):
            probe = _history_each(['SPY'], PRICE_DAYS, log).get('SPY')
            if probe is not None and len(probe) and probe.index.max() >= exp_day:
                log(f'  {len(lag)} tickers end before {exp_day.date()}: fetching them one by one')
                for t, d in _history_each(lag, PRICE_DAYS, log).items():
                    if d.index.max() > price_data[t].index.max():
                        price_data[t] = d
            else:
                log(f'  Yahoo has no {exp_day.date()} bar yet: the industry table stays one session behind')
    except Exception as ex:
        log(f'  freshness check skipped ({ex})')
    try:                                   # 8.25.0: what Yahoo still lacks comes from EODHD (scanner.fill_from_eodhd)
        from .scanner import expected_session, fill_from_eodhd
        exp_day = expected_session()
        lag = [t for t, d in price_data.items() if d is not None and len(d) and d.index.max() < exp_day]
        if lag and ('SPY' in lag or len(lag) > 0.10 * max(len(price_data), 1)):
            fill_from_eodhd(price_data, lag, exp_day, log)
    except Exception as ex:
        log(f'  EODHD fallback skipped ({type(ex).__name__})')
    missing = [t for t in all_tickers if t not in price_data]
    if missing:
        log(f'  No price data for {len(missing)}: {", ".join(missing[:30])}')

    log('[3/3] Computing industry RS and holdings metrics...')
    industries, holdings_df = build_industry_tables(price_data, holdings)
    # next earnings date for the holdings of the industries on the buy-leaders list (short list: network calls)
    holdings_df['next_earnings'] = ''
    try:
        short = rs_labels.leaders_shortlist(industries)
        if len(short) and len(holdings_df):
            mask = holdings_df['ETF'].isin(short['ETF'])
            for i in holdings_df.index[mask]:
                holdings_df.at[i, 'next_earnings'] = momentum.next_earnings(holdings_df.at[i, 'ticker'])
                time.sleep(HOLDINGS_DELAY)
            log(f'  earnings dates for {int(mask.sum())} holdings of {len(short)} leader industries')
    except Exception as e:
        log(f'  earnings dates skipped: {e}')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    industries.to_csv(INDUSTRY_CSV, index=False)
    holdings_df.to_csv(HOLDINGS_CSV, index=False)
    log(f'  {industries["Score"].notna().sum()}/{len(industries)} industries with data, '
        f'{len(holdings_df)} holding rows, {time.time() - t0:.0f}s')
    # 8.20.0 (9 Dec 2026): Market internals, industries and sectors (internals_groups.csv: full history of the ETFs and
    # SPY, recomputed each night). Never stops the job.
    try:
        from . import internals
        internals.update_groups(etfs, list(SECTOR_ETF.values()), log=log)
    except Exception as e:
        log(f'  Market internals groups skipped: {e}')
    return industries, holdings_df


def load_industry_results():
    """(industries, holdings) DataFrames, or (None, None) if not produced yet."""
    try:
        if not INDUSTRY_CSV.exists():
            return None, None
        ind = pd.read_csv(INDUSTRY_CSV)
        hol = pd.read_csv(HOLDINGS_CSV) if HOLDINGS_CSV.exists() else pd.DataFrame()
        return (ind if not ind.empty else None), hol
    except Exception as e:
        logger.warning(f'industry load error: {e}')
        return None, None
