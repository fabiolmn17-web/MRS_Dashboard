"""Scanner theme filter (8.12.0, 25 Nov 2026).

Narrows any scan to a market theme: one or more sectors, one or more industry
groups, leading sectors only, and the industry role of the stock.
Brings back the sector / industry filters removed on 7 Nov 2026 (commit 1bbada3),
now with several sectors and industry groups at once.
Pure functions on the scan DataFrame, so they can be tested without Streamlit.
8.17.0 (1 Dec 2026): ETF basket = the top-10 holdings of one or more industry ETFs (opened from the sector table's
momentum column).
"""
import pandas as pd

ROLE_OPTS = ['Any', 'Industry leader', 'Leader in a leading industry', 'In a leading industry (any stock)']


def sector_col(df, yf_map=None):
    """Display sector name per row (yfinance name mapped to the dashboard name)."""
    yf_map = yf_map or {}
    if 'sector' not in df.columns:
        return pd.Series('', index=df.index, dtype=object)

    def _m(s):
        if s is None or (isinstance(s, float) and pd.isna(s)):
            return ''
        s = str(s).strip()
        return '' if s.lower() in ('', 'nan', 'none') else yf_map.get(s, s)
    return df['sector'].map(_m)


def group_col(df):
    """Industry group per row: ind_group (NASDAQ industry, small groups merged), else industry."""
    for c in ('ind_group', 'industry'):
        if c in df.columns and df[c].notna().any():
            g = df[c].fillna('').astype(str).str.strip()
            return g.where(~g.str.lower().isin(['nan', 'none']), '')
    return pd.Series('', index=df.index, dtype=object)


def sector_options(df, yf_map=None):
    return sorted({s for s in sector_col(df, yf_map) if s})


def industry_options(df, yf_map=None, sectors=(), keep=()):
    """Industry groups, narrowed to the chosen sectors; values already chosen are always kept."""
    g = group_col(df)
    if sectors:
        g = g[sector_col(df, yf_map).isin(list(sectors))]
    return sorted({x for x in g if x} | {k for k in keep if k})


def _score(v):
    try:
        v = float(v)
        return v if v == v else -9.0
    except (TypeError, ValueError):
        return -9.0


def basket_tickers(hold_df, etfs=()):
    """8.17.0: the top-10 holdings (tickers) of the chosen industry ETFs, from the nightly holdings file."""
    if not etfs or hold_df is None or len(hold_df) == 0 or not {'ETF', 'ticker'} <= set(hold_df.columns):
        return set()
    return set(hold_df.loc[hold_df['ETF'].isin(list(etfs)), 'ticker'].astype(str).str.strip())


def apply(df, sectors=(), industries=(), lead_sec=False, role='Any', sec_score=None, yf_map=None,
          leader_hold=None, tickers=None):
    """Rows of df that match every active part of the theme (AND across parts, OR within a list).
    tickers (8.17.0): an ETF basket as a set of tickers; None = no basket filter."""
    if df is None or df.empty:
        return df
    m = pd.Series(True, index=df.index)
    if tickers is not None:
        m &= df['ticker'].astype(str).str.strip().isin(list(tickers)) if 'ticker' in df.columns else False
    sec = sector_col(df, yf_map)
    if sectors:
        m &= sec.isin(list(sectors))
    if industries:
        m &= group_col(df).isin(list(industries))
    if lead_sec:
        ss = sec_score or {}
        m &= sec.map(lambda s: _score(ss.get(s)) >= 1.0)
    if role and role != 'Any':
        if 'ind_role' in df.columns and df['ind_role'].notna().any():
            r = df['ind_role'].fillna('').astype(str)
            if role == ROLE_OPTS[1]:
                m &= r.str.startswith('Leader')
            elif role == ROLE_OPTS[2]:
                m &= r.eq('Leader · leading industry')
            elif 'ind_leading' in df.columns:
                m &= df['ind_leading'].astype(str).str.strip().str.lower().eq('true')
            else:
                m &= False
        else:                                   # scans without industry groups: leader-ETF holdings
            m &= df['ticker'].astype(str).isin(list((leader_hold or {}).keys())) if 'ticker' in df.columns else False
    return df[m]


def is_active(sectors=(), industries=(), lead_sec=False, role='Any', etfs=(), inds44=()):
    """8.22.0: inds44 = industries of the Leading / Laggards lists (industry_universe.py)."""
    return (bool(sectors) or bool(industries) or bool(lead_sec) or (role not in (None, '', 'Any')) or bool(etfs)
            or bool(inds44))


def summary(sectors=(), industries=(), lead_sec=False, role='Any', max_items=3, etfs=(), inds44=()):
    """Short text of the active theme, e.g. 'Technology · Semiconductors, EDP Services · industry leaders'."""
    def _lst(x):
        x = list(x)
        return ', '.join(x[:max_items]) + (f' +{len(x) - max_items}' if len(x) > max_items else '')
    parts = []
    if sectors:
        parts.append(_lst(sectors))
    if inds44:                                   # 8.22.0: display names, e.g. 'Water (PHO)'
        parts.append(_lst(inds44))
    if industries:
        parts.append(_lst(industries))
    if lead_sec:
        parts.append('leading sectors')
    if role and role != 'Any':
        parts.append({ROLE_OPTS[1]: 'industry leaders', ROLE_OPTS[2]: 'leaders in leading industries',
                      ROLE_OPTS[3]: 'leading industries'}.get(role, role))
    if etfs:
        parts.append(_lst(etfs) + ' top 10')
    return ' · '.join(parts)
