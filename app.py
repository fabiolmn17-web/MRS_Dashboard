"""
app.py — MRS Live Dashboard (Streamlit)
========================================
Password-protected. Reads mrs_history.csv and displays:
  • Current regime score (MRS v4.0 scoring, v8 dispersion re-test) + percentile + signal quality
  • Risk Dial: forward dispersion profile of today's band (risk_dial.py)
  • 9-component breakdown table with weights and weighted contributions
  • VIX lifecycle state layer
  • Zero Gamma position
  • 90-day MRS history chart + SPX close panel + VIX state panel
  • S&P 500 Sector Performance & Relative Strength, with industry drill-down
    (industry ETFs + top 10 holdings, sector_view.py / StockScanner/industry.py)
  • Growth stock scanner
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import yfinance as yf
from pathlib import Path
from datetime import date
from itertools import groupby
import os
import pipeline
import risk_dial
import sector_view
import rotation_view
import rs_labels
import market_state
import risk_panel
import allocation
import context_card
import today_card
import exposure_guide          # v8.0.0 (15 Nov 2026): MRS v8 card (visual; words in a closed fold)
import put_log                 # v8.0.0: daily SPY put log (pl_* columns), price on the hedge tile
import state_view              # v8.1.0: scanner / leaders / laggards read through the v8 state
import bars_fill               # 8.26.0: the last session from EODHD when Yahoo has not published it
import data_check              # v8.3.0: morning data check strip (every automatic source vs the expected session)
import ui                      # 8.4.0 (16 Nov 2026): one ATN component set (tags, bars, tiles, kickers) for every card
import vol_view                # 8.4.0: Vol surface panel (Gamma Live close snapshot, Yahoo backup)
import joint_view              # 8.10.0: Joint view card (200-day filter, fear vs price; today on top)
import scan_view
import heat_score
import chart_view
import watchlist
import etf_names               # 8.16.2 (28 Nov 2026): ETF ticker next to every sector / industry name
import theme_filter            # 8.12.0 (25 Nov 2026): scanner theme filter (sectors, industry groups)
import industry_universe       # 8.22.0 (13 Dec 2026): the 44 list industries on the whole universe
import scan_help               # 8.22.1 (13 Dec 2026): the "?" popups of the scanner's buttons and filters
import where_to_look           # 8.23.0 (13 Dec 2026): Where to look today (top of the scanner) and its nightly log
import tv_export               # 8.13.0 (26 Nov 2026): TradingView watchlist export (scanner list, watchlist)
import internals_view          # 8.20.0 (9 Dec 2026): Market internals section (like-for-like breadth pairs)

# ── Reload local modules that changed on disk (a push updates the files, but the server keeps the old
#    modules in memory until a reboot; app.py itself is re-read on every run) ───────────────────────
import importlib as _importlib
try:
    _PROC_START = os.stat('/proc/self').st_ctime
except Exception:
    _PROC_START = None
for _m in (pipeline, rs_labels, risk_dial, sector_view, rotation_view, market_state, risk_panel, allocation, scan_view,
           chart_view, watchlist, heat_score, exposure_guide, put_log, state_view, data_check, joint_view, theme_filter, tv_export,
           internals_view):
    try:
        _mt = os.path.getmtime(_m.__file__)
        _seen = getattr(_m, '_mrs_mtime', None)
        if (_seen is None and _PROC_START is not None and _mt > _PROC_START) or (_seen is not None and _mt != _seen):
            _importlib.reload(_m)
            print(f'[reload] {_m.__name__}')
        _m._mrs_mtime = _mt
    except Exception as _re:
        print(f'[reload] {getattr(_m, "__name__", _m)}: {_re}')

# ── Sector RS — constants & helpers ───────────────────────────────────────────
# yfinance sector strings → our SECTOR_MAP display names
YF_TO_SECTOR = {
    'Technology':             'Technology',
    'Communication Services': 'Comm Services',
    'Consumer Cyclical':      'Consumer Disc',
    'Consumer Defensive':     'Consumer Staples',
    'Energy':                 'Energy',
    'Financial Services':     'Financials',
    'Healthcare':             'Health Care',
    'Industrials':            'Industrials',
    'Basic Materials':        'Materials',
    'Real Estate':            'Real Estate',
    'Utilities':              'Utilities',
}

SECTOR_MAP = {
    'XLK':  'Technology',
    'XLC':  'Comm Services',
    'XLY':  'Consumer Disc',
    'XLP':  'Consumer Staples',
    'XLE':  'Energy',
    'XLF':  'Financials',
    'XLV':  'Health Care',
    'XLI':  'Industrials',
    'XLB':  'Materials',
    'XLRE': 'Real Estate',
    'XLU':  'Utilities',
}

@st.cache_data(ttl=3600)
def load_scanner_results(stamp=None):
    """Load latest scanner results from StockScanner/output/scan_results.csv.
    7 Nov 2026: `stamp` = the file's size and modification time, so a new nightly scan is read at once
    (before, the old scan stayed cached for up to an hour after the bot committed a new one)."""
    try:
        csv_path = Path(__file__).parent / 'StockScanner' / 'output' / 'scan_results.csv'
        if not csv_path.exists():
            return None, None
        df = pd.read_csv(csv_path)
        if df.empty:
            return None, None
        scan_date = df['scan_date'].iloc[0] if 'scan_date' in df.columns else 'unknown'
        # 5 Nov 2026: label the scan by its price date, not the run date (the nightly run can miss the last session)
        if 'data_through' in df.columns and pd.notna(df['data_through'].iloc[0]):
            scan_date = f"{pd.Timestamp(df['data_through'].iloc[0]):%b %d} close"
        else:
            scan_date = f'run {scan_date}, price date not recorded'
        return df, scan_date
    except Exception as e:
        print(f'[scanner] load error: {e}')
        return None, None


@st.cache_data(ttl=3600)
def load_internals(stamp=None):
    """8.20.0: Market internals history (stocks) and groups (industries, sectors). `stamp` = both files' size and
    modification time, so a new nightly row is read at once."""
    base = Path(__file__).parent / 'StockScanner' / 'output'
    return internals_view.load(base / 'internals_history.csv', base / 'internals_groups.csv')


@st.cache_data(ttl=3600)
def load_industry_data():
    """Industry RS + top-10 holdings from the nightly job (StockScanner/run_industry.py)."""
    try:
        base = Path(__file__).parent / 'StockScanner' / 'output'
        ind_p, hol_p = base / 'industry_rs.csv', base / 'industry_holdings.csv'
        if not ind_p.exists():
            return None, None
        ind = pd.read_csv(ind_p)
        hol = pd.read_csv(hol_p) if hol_p.exists() else pd.DataFrame()
        return (ind if len(ind) else None), hol
    except Exception as e:
        print(f'[industry] load error: {e}')
        return None, None


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_risk_inputs(etfs: tuple):
    """Risk today panel inputs: SPY OHLC (max), ^VIX3M (max), ~6 months of industry-ETF closes. Cached 3 hours."""
    try:
        return risk_panel.fetch_inputs(list(etfs))
    except Exception as e:
        print(f'[risk panel] fetch error: {e}')
        return None, None, None


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_alloc_inputs():
    """Allocation rule card (10 Nov 2026): SPY and QQQ daily OHLC, not dividend-adjusted, full history. Cached 3 hours."""
    try:
        return allocation.fetch()
    except Exception as e:
        print(f'[allocation] fetch error: {e}')
        return {}


def _alloc_inputs():
    """8.26.0: load_alloc_inputs() plus the fill file's last session (bars_fill.apply, outside the 3-hour cache)."""
    return bars_fill.apply_dict(load_alloc_inputs())


@st.cache_data(ttl=3600)
def load_sector_data():
    """Fetch ~2 years of daily closes for 11 SPDR ETFs + SPY. Cached 1 hour.

    Uses individual yf.Ticker().history() calls per ticker rather than bulk
    yf.download() — the bulk endpoint silently returns stale/incomplete data
    for a subset of tickers on cloud infra (same root cause as the Jun 2026
    mrs_history gap; see pipeline.py / backfill.py for the same fix).
    """
    tickers = list(SECTOR_MAP.keys()) + ['SPY']
    series_map = {}
    for t in tickers:
        try:
            h = yf.Ticker(t).history(period='2y', auto_adjust=True)   # 2y: ~250 sessions of label history for the 3-day hold
            if h is None or h.empty or 'Close' not in h.columns:
                print(f'[sector] {t}: empty history')
                continue
            s = h['Close'].copy()
            s.index = pd.to_datetime(s.index).normalize().tz_localize(None)
            series_map[t] = s
        except Exception as e:
            print(f'[sector] {t}: fetch error: {e}')

    if not series_map:
        return None

    closes = pd.DataFrame(series_map)
    return closes.dropna(how='all')

def _sector_composite_label(score):
    if score >=  1.5: return 'STRUCTURAL LEADER'
    if score >=  1.0: return 'STRONG OUTPERFORMER'
    if score >=  0.5: return 'OUTPERFORMING'
    if score <= -1.5: return 'STRUCTURAL LAGGARD'
    if score <= -1.0: return 'STRONG UNDERPERFORMER'
    if score <= -0.5: return 'UNDERPERFORMING'
    return 'NEUTRAL'

def build_sector_table(closes):
    """Compute absolute returns + RS vs SPY, matching Pine Script formula exactly."""
    if closes is None or 'SPY' not in closes.columns:
        return None
    spy = closes['SPY'].dropna()
    spy_now = spy.iloc[-1]
    current_year = closes.index[-1].year
    prev_year = closes[closes.index.year < current_year]

    rows = []
    for etf, sector in SECTOR_MAP.items():
        if etf not in closes.columns:
            continue
        s = closes[etf].dropna()
        if len(s) < 63:
            continue
        p = s.iloc[-1]
        p_prev = s.iloc[-2] if len(s) >= 2 else p
        daily_chg = (p / p_prev - 1) if p_prev != 0 else 0.0

        ytd_base = prev_year[etf].dropna().iloc[-1] if len(prev_year) > 0 and etf in prev_year else s.iloc[0]

        def ret(n):
            return (p / s.iloc[-n] - 1) if len(s) > n else np.nan

        r_ytd = p / ytd_base - 1
        r_1y, r_6m, r_3m, r_1m = ret(252), ret(126), ret(63), ret(21)

        # RS, score, 3-day held label, 6M->3M trend, days in label, RS 1M tag (rs_labels.py)
        li = rs_labels.label_info(s, spy)
        if li is None:
            continue

        rows.append({
            'Sector': sector, 'ETF': etf, 'Close': p, 'DailyChg': daily_chg,
            'YTD': r_ytd, '1Y': r_1y, '6M': r_6m, '3M': r_3m, '1M': r_1m,
            **li,
        })

    df = pd.DataFrame(rows).sort_values('Score', ascending=False).reset_index(drop=True)
    return df

# ── trigger GitHub Actions backfill workflow ───────────────────────────────────
def _trigger_backfill(gh_token: str, b20: float, adl: float,
                      zg: float, pc: float) -> bool:
    url = ('https://api.github.com/repos/fabiolmn17-web/'
           'MRS_Dashboard/actions/workflows/backfill.yml/dispatches')
    headers = {
        'Authorization': f'token {gh_token}',
        'Accept': 'application/vnd.github.v3+json',
    }
    payload = {
        'ref': 'main',
        'inputs': {
            'b20_pct':    '' if b20 is None else str(b20),   # '' = keep the daily run's S&P 500 B20%
            'adl_tv':     str(adl),
            'zero_gamma': str(zg),
            'pc_ratio':   str(pc) if pc > 0 else '',
        },
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=10)
        return r.status_code == 204
    except Exception as e:
        print(f'Workflow trigger error: {e}')
        return False

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='MRS Dashboard',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='collapsed',
)

# ── Password gate ──────────────────────────────────────────────────────────────
def check_password() -> bool:
    if st.session_state.get('authenticated'):
        return True
    st.markdown('## MRS Dashboard')
    pwd = st.text_input('Password', type='password', key='pwd_input')
    if st.button('Enter'):
        expected = st.secrets.get('APP_PASSWORD', '')
        if pwd == expected and expected:
            st.session_state['authenticated'] = True
            st.rerun()
        else:
            st.error('Incorrect password.')
    return False

if not check_password():
    st.stop()

# ── Load health (v6.3.2, 13 Nov 2026): every section that fails to load is listed in one line under the decision
#    strip, so a missing card is never silent. _health(section, why) is called at the call sites (the loaders are
#    cached, so their own prints only show on a cache miss).
_HEALTH = []


def _health(section: str, why) -> None:
    _HEALTH.append((section, str(why)[:180]))
    print(f'[health] {section}: {why}')

# ── Load data (before sidebar so we can show last date + live defaults) ────────
HIST_PATH = Path(__file__).parent / 'mrs_history.csv'
GITHUB_RAW_URL = 'https://raw.githubusercontent.com/fabiolmn17-web/MRS_Dashboard/main/mrs_history.csv'

@st.cache_data(ttl=60)
def load_data() -> pd.DataFrame:
    """Load history from GitHub raw URL (always fresh), fallback to local file.
    Set MRS_LOCAL_DATA=1 to read the local mrs_history.csv (testing a branch)."""
    if os.environ.get('MRS_LOCAL_DATA') == '1':
        return pipeline.load_history(HIST_PATH)
    try:
        df = pd.read_csv(GITHUB_RAW_URL, parse_dates=['date'])
        for col in pipeline.HIST_COLS:
            if col not in df.columns:
                df[col] = np.nan
        return df.sort_values('date').reset_index(drop=True)
    except Exception as e:
        print(f'[load_data] GitHub fetch failed ({e}), falling back to local file')
        _df = pipeline.load_history(HIST_PATH)
        _df.attrs['mrs_fallback'] = f'GitHub fetch failed ({str(e)[:80]}); showing the copy bundled with the app'
        return _df

hist = load_data()
if hist.attrs.get('mrs_fallback'):
    _health('MRS history', hist.attrs['mrs_fallback'])
# 8.7.1: the VIX median (CALM / WIDE / STRESSED line) is the expanding median since 1990, recomputed every run
try:
    risk_panel.VIX_MEDIAN = exposure_guide.set_vix_median(hist)
except Exception as _vm_err:
    print(f'[vix median] {_vm_err}')

# ── Zero gamma shadow: Gamma Live SPY 40-day flip, sent after each close by the Gamma Live PC ──────────────────
GAMMA_SHADOW_PATH = Path(__file__).parent / 'gamma_shadow.csv'
GAMMA_SHADOW_URL = 'https://raw.githubusercontent.com/fabiolmn17-web/MRS_Dashboard/main/gamma_shadow.csv'

@st.cache_data(ttl=60)
def load_gamma_shadow() -> pd.DataFrame:
    """date, spy_close, zg40_next (40-day flip without the expiring contracts = the next session's map), zg40_close
    (as Gamma Live showed it at the close), zg3_next, net40_next_bn. Shadow only: not used in the MRS score."""
    for src in ([] if os.environ.get('MRS_LOCAL_DATA') == '1' else [GAMMA_SHADOW_URL]) + [GAMMA_SHADOW_PATH]:
        try:
            g = pd.read_csv(src, parse_dates=['date'])
            if len(g):
                return g.sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)
        except Exception:
            continue
    return pd.DataFrame()

def gamma_shadow_table(h: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Per session: InsiderFinance SPX zero gamma (the one scored) vs Gamma Live 40d in SPX points (× SPX/SPY
    of that session), with the gamma state each would give."""
    if g is None or g.empty:
        return pd.DataFrame()
    m = g.merge(h[['date', 'spx', 'spy', 'zero_gamma']], on='date', how='left')
    ratio = (m['spx'] / m['spy']).where(m['spy'] > 0)
    m['gl_spx'] = m['zg40_next'] * ratio
    _st = lambda a, b: (str(pipeline.score_gamma(a, b)[1]).replace(' Gamma', '')
                        if pd.notna(a) and pd.notna(b) else '—')
    m['if_state'] = [_st(a, b) for a, b in zip(m['spx'], m['zero_gamma'])]
    m['gl_state'] = [_st(a, b) for a, b in zip(m['spx'], m['gl_spx'])]
    # 6 Nov 2026: no Gamma Live flip within +-10% -> the state follows the sign of the net 40d gamma
    if 'net40_next_bn' in m:
        nf = m['gl_spx'].isna() & m['net40_next_bn'].notna()
        m.loc[nf, 'gl_state'] = np.where(m.loc[nf, 'net40_next_bn'] < 0, 'Below (no flip ±10%)', 'Above (no flip ±10%)')
    return m

gshadow = load_gamma_shadow()

def _last_val(col, default=np.nan):
    """Return most recent non-NaN value from hist for a column."""
    if col not in hist.columns:
        return default
    s = hist[col].dropna()
    return float(s.iloc[-1]) if len(s) > 0 else default

# ── Sidebar (8.5.4, 17 Nov 2026: the daily-input form is removed; B20% / ADL / zero gamma / PC fed only the retired
#    composite score. The automated run keeps filling what it can; the diagnostics tabs show the last values.) ──────────
with st.sidebar:
    # Data freshness against the last completed NYSE session (8.5.4: was calendar days, so a pre-open morning read
    # "1 session behind" with current data). Same rule as the data check strip.
    _csv_last = pd.Timestamp(hist['date'].max()).normalize()
    _exp = data_check.expected_session()
    _days_old = 0 if _csv_last >= _exp else len(pd.bdate_range(start=_csv_last, end=_exp)) - 1
    if _days_old <= 0:
        st.sidebar.success(f'Data current: {_csv_last.strftime("%b %d %Y")} (last completed session)')
    elif _days_old == 1:
        st.sidebar.warning(f'Data through {_csv_last.strftime("%b %d %Y")} — 1 session behind')
    else:
        st.sidebar.error(f'Data through {_csv_last.strftime("%b %d %Y")} — {_days_old} sessions behind')

    st.sidebar.divider()
    if st.sidebar.button('Refresh Data', use_container_width=True):
        for _k in ['pending_b20','pending_adl','pending_zg','pending_pc','pending_date']:
            st.session_state.pop(_k, None)
        for _qk in ['b20','adl','zg','pc']:
            st.query_params.pop(_qk, None)
        st.cache_data.clear()
        st.rerun()
    st.sidebar.caption('Clears cache and reloads CSV from disk.')
    # v6.4 (14 Nov 2026): one switch opens every fold (Market detail, More filters, More columns, Sectors, Why)
    st.sidebar.toggle('Show everything', value=False, key='show_all',
                      help='Opens every folded section and shows all scanner columns, as before v6.4.')

    # ── Zero gamma: InsiderFinance (scored) vs Gamma Live 40d (shadow) ────────────────────────────────────────
    _gst = gamma_shadow_table(hist, gshadow)
    if len(_gst):
        with st.sidebar.expander('Zero gamma: InsiderFinance vs Gamma Live (shadow)'):
            _v = _gst.dropna(subset=['gl_spx']).tail(12)
            _agree = (_v['if_state'] == _v['gl_state']).sum()
            st.caption(f'Gamma Live = SPY 40-day flip without the expiring contracts, × SPX/SPY of the session. '
                       f'Not used in the score. Same gamma state on {_agree} of {len(_v)} sessions shown.')
            st.dataframe(pd.DataFrame({
                'Date': _v['date'].dt.strftime('%d %b'),
                'IF': _v['zero_gamma'].map(lambda x: f'{x:,.0f}' if pd.notna(x) else '—'),
                'GL': _v['gl_spx'].map(lambda x: f'{x:,.0f}'),
                'IF state': _v['if_state'], 'GL state': _v['gl_state'],
            }).iloc[::-1], hide_index=True, use_container_width=True)
complete = hist.dropna(subset=['vix', 'mrs_score'])
last     = complete.iloc[-1].to_dict() if len(complete) else hist.iloc[-1].to_dict()
last_dt  = pd.Timestamp(last['date'])
last_dt_str = last_dt.strftime('%Y-%m-%d')  # For plotly vlines

# Fill price-derived fields from most recent row with valid SPX close + valid ext_phi
if pd.isna(last.get('spx', np.nan)) or pd.isna(last.get('ext_phi', np.nan)):
    price_hist = hist.dropna(subset=['spx', 'ext_phi'])
    if len(price_hist) > 0:
        price_last = price_hist.iloc[-1]
        for col in ['spx', 'spy', 'ext_raw', 'ext_phi', 'ext_score', 'ext_state',
                    'mom_raw', 'mom_phi', 'mom_score', 'mom_state', 'mrs_score']:
            if col in price_last.index:
                last[col] = price_last[col]

# Fill manual inputs from most recent non-NaN row for each
for col in ['b20_pct', 'b20_phi', 'b20_score', 'b20_state',
            'adl_level', 'adl_phi', 'adl_score', 'adl_state',
            'zero_gamma', 'gamma_score', 'gamma_state']:
    if pd.isna(last.get(col, np.nan)) and col in hist.columns:
        valid = hist[hist[col].notna()]
        if len(valid) > 0:
            last[col] = valid.iloc[-1][col]

# SKEW lags one day from yfinance — carry forward when today's is missing
if pd.isna(last.get('skew', np.nan)) and 'skew' in hist.columns:
    valid_skew = hist[hist['skew'].notna()]
    if len(valid_skew) > 0:
        for col in ['skew', 'skew_phi', 'skew_score', 'skew_state']:
            if col in valid_skew.columns:
                last[col] = valid_skew.iloc[-1][col]

# ── Live preview: overlay today's submitted inputs ────────────────────────────
_preview_active = False
if st.session_state.get('pending_date') == date.today().strftime('%Y-%m-%d'):
    if st.session_state.get('pending_b20') is not None:
        last['b20_pct'] = st.session_state['pending_b20']
    last['adl_level']  = st.session_state['pending_adl']
    last['zero_gamma'] = st.session_state['pending_zg']
    _pc_sub = st.session_state['pending_pc']
    if _pc_sub > 0:
        last['pc_ratio'] = _pc_sub
    # Recompute scores for components directly sensitive to manual inputs
    try:
        _gs, _gst = pipeline.score_gamma(float(last.get('spx', np.nan)), float(last['zero_gamma']))
        last['gamma_score'] = _gs
        last['gamma_state'] = _gst
        _ps, _pst = pipeline.score_pc(float(last.get('pc_ratio', np.nan)), float(last.get('pc_sma10', np.nan)))
        last['pc_score'] = _ps
        last['pc_state'] = _pst
        # Recompute weighted mrs_score estimate
        _wts = pipeline.COMPONENT_WEIGHTS
        _sc_map = {
            'vix': 'vix_score', 'ext': 'ext_score', 'mom': 'mom_score',
            'adl': 'adl_score', 'b20': 'b20_score', 'pc': 'pc_score',
            'skew': 'skew_score', 'gamma': 'gamma_score', 'vol': 'vol_score',
        }
        _wsum = sum(
            float(last.get(sc, 0) or 0) * _wts[k]
            for k, sc in _sc_map.items()
            if not np.isnan(float(last.get(sc, 0) or 0))
        )
        last['mrs_score'] = round(_wsum, 2)
    except Exception:
        pass
    _preview_active = True

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #121212;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 8px;
  }
  .regime-label {
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: 0.04em;
  }
  .score-number {
    font-size: 3.6rem;
    font-weight: 900;
    line-height: 1;
  }
  .quality-chip {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.05em;
  }
  .section-header {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #a89f95;
    margin-bottom: 8px;
    margin-top: 20px;
  }
  .hazard-row {
    background: #2a1c13;
    border-left: 4px solid #f4a062;
    border-radius: 6px;
    padding: 10px 16px;
    margin-bottom: 6px;
    font-size: 0.90rem;
    color: #b9805a;
  }
  .safe-row {
    background: #132322;
    border-left: 4px solid #85cac5;
    border-radius: 6px;
    padding: 10px 16px;
    margin-bottom: 6px;
    font-size: 0.90rem;
    color: #649995;
  }
  .neutral-row {
    background: #1a1918;
    border-left: 4px solid #6e675f;
    border-radius: 6px;
    padding: 10px 16px;
    margin-bottom: 6px;
    font-size: 0.90rem;
    color: #a89f95;
  }
  div[data-testid="stDataFrame"] { font-size: 0.88rem; }
</style>
""", unsafe_allow_html=True)
import atn_brand
atn_brand.inject(st, 'Market Regime Score')
st.markdown(ui.CSS(), unsafe_allow_html=True)      # 8.4.0: shared components + harmonised older cards
st.markdown("""<style>
.metric-card {background:#121212 !important; border:1px solid #2a2724; border-radius:4px !important;}
.score-number {font-family:'IBM Plex Mono', monospace !important; font-weight:500 !important; letter-spacing:-0.02em;}
.regime-label {font-family:Barlow, sans-serif !important; font-weight:600 !important; letter-spacing:0.02em !important;}
.quality-chip {border-radius:2px !important; font-family:Barlow, sans-serif; font-weight:500 !important; letter-spacing:0.08em !important;}
.section-header {color:#e3b48e !important; letter-spacing:0.2em !important; font-weight:500 !important;}
.hazard-row, .safe-row, .neutral-row {border-left:1px solid #2a2724 !important; border:1px solid #2a2724; border-radius:4px !important;}
.hazard-row {color:#f4a062 !important;} .safe-row {color:#85cac5 !important;} .neutral-row {color:#a89f95 !important;}
</style>""", unsafe_allow_html=True)

# ── Helper functions ───────────────────────────────────────────────────────────
def _f(key, fmt='{:.2f}'):
    v = last.get(key, np.nan)
    try:
        fv = float(v)
        return '—' if np.isnan(fv) else fmt.format(fv)
    except:
        return str(v) if v else '—'

QUALITY_COLORS = {
    'CONFIRMED':              '#85cac5',
    'NEUTRAL — BULLISH LEAN': '#85cac5',
    'NEUTRAL — BEARISH LEAN': '#b9805a',
    'NEUTRAL — NO EDGE':      '#a89f95',
    'UNCONFIRMED':            '#b9805a',
    'DIVERGENT':              '#f4a062',
    'FRAGILE':                '#e3b48e',
}

def quality_color(label: str) -> str:
    for k, v in QUALITY_COLORS.items():
        if k in label:
            return v
    return '#a89f95'

@st.cache_data(ttl=600)
def _band_profile(h: pd.DataFrame) -> pd.DataFrame:
    return risk_dial.band_profile(h)

@st.cache_data(ttl=600)
def _score_context(h: pd.DataFrame, score: float) -> dict:
    return risk_dial.score_context(h, score)

def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

# Risk-dial colors (validated for CVD separation and 3:1 contrast on the #0a0a0a surface)
ADV_COLOR = '#f4a062'   # large adverse move
FAV_COLOR = '#85cac5'   # large favorable move

# ══════════════════════════════════════════════════════════════════════════════
# HEADER ROW
# ══════════════════════════════════════════════════════════════════════════════
mrs    = float(last.get('mrs_score', 0) or 0)
reg    = pipeline.regime_label(mrs)
rcol   = pipeline.regime_color(mrs)
dur    = pipeline.compute_regime_duration(hist, last_dt)
sq_lbl, sq_desc, sq_hex = pipeline.compute_signal_quality(last, hist, last_dt)
sq_col = '#' + sq_hex
ctx    = _score_context(hist, mrs)
_deep  = ctx['deep_state']
_deep_html = ''
if _deep in ('DEEP RISK-OFF', 'DEEP RISK-ON'):
    _dc = '#f4a062' if _deep == 'DEEP RISK-OFF' else '#85cac5'
    _deep_html = (f'<span class="quality-chip" style="margin-top:8px;background:{_dc}20;color:{_dc};'
                  f'border:1px solid {_dc};">{_deep}</span>')


# ── Data for the decision strip, the leaders list and the scanner (loaded once, cached) ─────────
_sec_closes = bars_fill.apply_closes(load_sector_data())     # 8.26.0: + the fill file's last session
_sec_df     = build_sector_table(_sec_closes)
_ind_df, _hold_df = load_industry_data()
_scan_p = Path(__file__).parent / 'StockScanner' / 'output' / 'scan_results.csv'
_scan_df, _scan_date = load_scanner_results(
    (_scan_p.stat().st_size, _scan_p.stat().st_mtime) if _scan_p.exists() else None)
if _sec_closes is None or not len(_sec_closes):
    _health('Sector table', 'sector ETF prices not available (Yahoo)')
elif _sec_df is None or not len(_sec_df):
    _health('Sector table', 'sector table could not be built')
if _ind_df is None:
    _health('Industries / leaders', 'industry_rs.csv missing or unreadable (nightly industry job)')
if _scan_df is None:
    _health('Scanner', 'scan_results.csv missing, empty or unreadable (nightly scanner job)')
_scan_part = Path(__file__).parent / 'StockScanner' / 'output' / 'scan_coverage_low.txt'
if _scan_part.exists():
    try:
        _health('Scanner', 'last run had low coverage, the previous full scan is shown: '
                + _scan_part.read_text(encoding='utf-8').strip()[:140])
    except Exception:
        pass
# ── v8.1.0 (15 Nov 2026): the v8 market state, computed once here so the card, the momentum light, the scanner and
#    the leader / laggard lists all read the same state (SPY phase code, clock, VIX band). ────────────────────────────
@st.cache_data(ttl=3 * 3600, show_spinner=False)
def _eg_spy():
    """SPY daily OHLCV, 10 years (chart_view.fetch): phase series, clock and the follow-through-day footnote."""
    return chart_view.fetch('SPY')


_v8, _eg_h, _eg_ph, _eg_src = {}, None, None, None   # 8.16.1: _eg_src also feeds the Risk today levels
try:
    _eg_h = bars_fill.apply(_eg_spy(), 'SPY')                  # 8.26.0: + the fill file's last session
    _eg_src = _eg_h if _eg_h is not None and len(_eg_h) else (_alloc_inputs() or {}).get('SPY')
    _eg_ph = chart_view.spy_phase(_eg_src)
    if _eg_ph is not None and len(_eg_ph):
        _v8_b, _v8_n = exposure_guide.clock(_eg_ph)
        _v8_vix = float(last.get('vix', np.nan))
        _v8 = dict(code=int(_eg_ph.iloc[-1]), bucket=_v8_b, n=_v8_n,
                   vb=exposure_guide.vol_band(_v8_vix if _v8_vix == _v8_vix else None),
                   f200=exposure_guide.filter200(_eg_src), f200_prev=exposure_guide.filter200(_eg_src, upto=-1))   # 8.5.0
except Exception as _v8_err:
    print(f'[v8 state] {_v8_err}')
scan_view.RS_MODE = state_view.rs_mode(_v8)
_crash = state_view.crash_window(_v8) if _v8 else None

_bp = _band_profile(hist)
_mom_light = rs_labels.momentum_light(hist.sort_values('date').set_index('date')['spy'].astype(float), reg, crash=_crash)
_leaders = rs_labels.leaders_shortlist(_ind_df)
_added, _dropped = rs_labels.shortlist_changes(_ind_df)

# ── What changed since the last session ──────────────────────────────────────────
import html as _html_mod
_esc = lambda x: _html_mod.escape(str(x))
_changes = []
# v8.2.0 (15 Nov 2026): the composite MRS score is retired from the page; the line shows the v8 stance and clock.
try:
    if _eg_ph is not None and len(_eg_ph) >= 2:
        _st_now = exposure_guide.stance(int(_eg_ph.iloc[-1]), _v8.get('f200'))
        _st_prev = exposure_guide.stance(int(_eg_ph.iloc[-2]), _v8.get('f200_prev'))
        _st_col = {'PRESS': '#85cac5', 'NORMAL': '#f3ece2', 'EASE': '#e3b48e'}
        _ck = f"{_v8.get('bucket', '')}{(' ' + str(_v8['n'])) if _v8.get('n') else ''}"
        _changes.append(('MRS v8 ' + (f'{_st_prev} → ' if _st_prev != _st_now else '')
                         + f'<b style="color:{_st_col.get(_st_now, "#a89f95")};">{_st_now}</b>'
                         + (' (unchanged)' if _st_prev == _st_now else '') + f' · clock {_esc(_ck)}'))
except Exception:
    pass
_ld_moves = [f'<b style="color:#85cac5;">+ {etf_names.html(x)}</b>' for x in _added['Industry']] if len(_added) else []
_ld_moves += [f'<b style="color:#f4a062;">− {etf_names.html(x)}</b>' for x in _dropped['Industry']] if len(_dropped) else []
if _ld_moves:
    _changes.append('Leaders list: ' + ', '.join(_ld_moves))
if _sec_df is not None and len(_sec_df) and 'PrevScore' in _sec_df.columns:
    for _, _r in _sec_df.iterrows():
        if pd.notna(_r['PrevScore']) and float(_r['PrevScore']) != float(_r['Score']):
            _up = float(_r['Score']) > float(_r['PrevScore'])
            _changes.append(f'Sector {etf_names.html(_r["Sector"])}: {rs_labels.composite_label(float(_r["PrevScore"])).title()} → '
                            f'<b style="color:{"#85cac5" if _up else "#f4a062"};">{_esc(str(_r["Label"]).title())}</b>')
# labels about to change: a label switches only after 3 sessions in a row at the new value
_pend = []
for _d in (_sec_df, _ind_df):
    if _d is not None and 'PendingLabel' in _d.columns:
        _nm = 'Sector' if _d is _sec_df else 'Industry'
        for _, _r in _d[_d['PendingLabel'].fillna('').astype(str).str.len().gt(0)].iterrows():
            _pend.append((int(float(_r.get('PendingDays') or 0)), str(_r[_nm]), str(_r['PendingLabel']).title()))
if _pend:
    _pend.sort(key=lambda x: -x[0])
    _all = '; '.join(f'{etf_names.plain(n)} → {l} ({k}/3)' for k, n, l in _pend)
    _shown = ', '.join(f'{etf_names.html(n)} → {_esc(l)} <span style="color:#a89f95;">{k}/3</span>' for k, n, l in _pend[:3])
    _more = len(_pend) - 3
    _changes.append(f'<span title="{_esc(_all)}">Labels confirming (3 sessions needed): {_shown}'
                    + (f' <span style="color:#a89f95;">+{_more} more ⓘ</span>' if _more > 0 else '') + '</span>')

# bases v3 (8 Nov 2026): market state from the nightly scan (follow-through day on SPY and QQQ), one short item
try:
    if _scan_df is not None and len(_scan_df) and 'mkt_state' in _scan_df.columns:
        _mst = str(_scan_df['mkt_state'].iloc[0])
        _qst = str(_scan_df['qqq_state'].iloc[0]) if 'qqq_state' in _scan_df.columns else ''
        if _mst and _mst not in ('nan', 'None'):
            # v5 labels (11 Nov 2026): teal = follow-through / uptrend / above the range; orange = correction;
            # copper = range, below the range low, pullback
            _mcol = ('#85cac5' if _mst.startswith(('Confirmed', 'Uptrend', 'Follow-through', 'Above'))
                     else '#f4a062' if _mst.startswith('Correction') else '#e3b48e')
            _qtxt = '' if _qst in ('', 'nan', 'None') else f' · QQQ {_esc(_qst)}'
            _changes.append(f'<span title="Market state from the nightly scan. Correction = close 8%+ below the '
                            f'52-week high; rally attempt day 1 = first up close after the low; follow-through day = '
                            f'day 4+ of the attempt, up 1.25%+ on higher volume (common convention, assumed), shown for '
                            f'about 3 months. After that: Range = longest stretch of 40+ sessions within a 10% band '
                            f'(measured to a week ago); Above / Below = close outside it; Uptrend / Pullback when there '
                            f'is no range. Each label ends with the level that changes the state. Follow-through day low (13 Nov 2026, FTD study, SPY + QQQ 1994-2026, 164 events, exploratory): if it is undercut within 4 sessions, the rally failed within 20 sessions 42% of the time, against 16% when it held; RVOL is shown for information (no reliable difference). Descriptive, untested.">'
                            f'Market: <b style="color:{_mcol};">SPY {_esc(_mst)}</b>{_qtxt}</span>')
except Exception:
    pass

# band change confirming (display only, 5 Nov 2026)
try:
    _bh = market_state.band_hold([pipeline.regime_label(float(v)) for v in
                                  hist.sort_values('date')['mrs_score'].dropna().tolist()])
    _bhl = market_state.band_hold_line(_bh)
    if _bhl:
        _changes.append(_bhl)
except Exception:
    pass

# ── Freshness of each data block ─────────────────────────────────────────────────
_fresh = [f'MRS {last_dt:%b %d}']
if _sec_closes is not None and len(_sec_closes):
    _fresh.append(f'sectors {_sec_closes.index.max():%b %d}')
if _ind_df is not None and 'as_of' in _ind_df.columns:
    _fresh.append(f'industries {_ind_df["as_of"].iloc[0]} (nightly)')
if _scan_df is not None and _scan_date:
    _sth = (pd.to_datetime(_scan_df['data_through'].iloc[0], errors='coerce')
            if 'data_through' in _scan_df.columns else pd.NaT)
    if pd.notna(_sth) and _sth < pd.Timestamp(last_dt):
        _health('Scanner', f'prices through {_sth:%b %d}, behind the MRS ({last_dt:%b %d})')
        _fresh.append(f'<span style="color:#f4a062;" title="The scan has prices through {_sth:%b %d}; the MRS is for '
                      f'{last_dt:%b %d}. Re-run the scanner workflow (Actions, Run workflow).">scanner {_sth:%b %d} close: '
                      f'behind the MRS</span>')
    else:
        _fresh.append(f'scanner {_scan_date}')
# industries: the latest price bar in the nightly file
if _ind_df is not None and 'last_bar' in _ind_df.columns:
    _ilb = pd.to_datetime(_ind_df['last_bar'], errors='coerce').max()
    if pd.notna(_ilb):
        if _ilb < pd.Timestamp(last_dt):
            _health('Industries', f'prices through {_ilb:%b %d}, behind the MRS ({last_dt:%b %d})')
        _fresh = [f for f in _fresh if not f.startswith('industries ')]
        _fresh.insert(2 if len(_fresh) > 1 else 1,
                      (f'<span style="color:#f4a062;">industries {_ilb:%b %d} close: behind the MRS</span>'
                       if _ilb < pd.Timestamp(last_dt) else f'industries {_ilb:%b %d} close'))

_deep_line = ''
if _deep == 'DEEP RISK-OFF':
    # audit v2, 8 Nov 2026 (studies/_framework/audit/mrs_risk_control): rebuilt on v4.0 with a past-only percentile;
    # "29% vs 11%" did not reproduce and "upside came later" is Null for trading. Provisional rule for cutting risk.
    _deep_line = (f'DEEP RISK-OFF (score ≤ P10 = {ctx["p10"]:+.2f}). Wider both ways, not a bottom call: a 10-session '
                  'drop of 3% or more came on 31% of these days (all days 19%), yet the average 20-session return was '
                  'higher. Cut risk, don\'t sell on it. v4.0 scoring.')
elif _deep == 'DEEP RISK-ON':
    _deep_line = (f'DEEP RISK-ON (score ≥ P90 = {ctx["p90"]:+.2f}). Historically a calm path with shallow drawdowns, '
                  'but no reliable edge in returns (inconclusive in the v2 audit).')

def _gl_header() -> dict:
    """Shadow zero gamma (Gamma Live 40d, SPX points) for the header, only when it is for the session shown."""
    try:
        _t = gamma_shadow_table(hist, gshadow)
        _r = _t[_t['date'] == last_dt]
        if len(_r) and pd.notna(_r['gl_spx'].iloc[0]):
            return {'Zero γ GL': f"{_r['gl_spx'].iloc[0]:,.0f} (shadow)"}
    except Exception:
        pass
    return {}

# v6.4 (14 Nov 2026): the Today card replaces the decision strip; it is filled below, once the SPY phase
# and the pedal snapshot are known. The decision strip code (market_state.decision_strip_html) is kept.
_show_all = bool(st.session_state.get('show_all', False))
_check_slot = st.empty()          # v8.3.0: morning data check strip, filled at the end of the run
_guide_slot = st.empty()          # v8.0.0: MRS v8 card (clock x phase x VIX) on top
_today_slot = st.empty()
_health_slot = st.empty()          # filled at the end of the run with the load-health line

# ══════════════════════════════════════════════════════════════════════════════
# WHERE TO LOOK: leaders to buy (industries first), rotation, scanner
# ══════════════════════════════════════════════════════════════════════════════
# ── Market context card (v6.3, 13 Nov 2026): regime → SPY phase → setups (context_card.py) ───────────
#    The SPY / QQQ allocation state is computed here (it used to be computed under the risk panel) so the card can sit
#    on top; the allocation card further down only renders it. Evidence: studies S1 / S2 (12 Nov 2026), exploratory.
_al_states = {}
try:
    with st.spinner('Loading the allocation rule…'):
        _al_data = _alloc_inputs()
    _al_states = allocation.build(_al_data) if _al_data else {}
    _al_g = allocation.entry_guide(_al_states)
    st.session_state['_alloc_spy_in'] = (_al_g[0] if _al_g else None)
except Exception as _al_err:
    print(f'[allocation] {_al_err}')
    st.session_state['_alloc_spy_in'] = None
    _health('Allocation card', _al_err)
if not _al_states and not any(h[0] == 'Allocation card' for h in _HEALTH):
    _health('Allocation card / SPY phase', 'SPY / QQQ history not available (Yahoo)')
# Risk today snapshot (pedal), built here so the card and the pedal show the same SPY-vs-50-day number (v6.3.1).
_rp_snap = None
try:
    _rp_etfs = tuple(sorted(_ind_df['ETF'].dropna().unique())) if _ind_df is not None and 'ETF' in _ind_df.columns else tuple()
    with st.spinner('Loading the risk panel…'):
        _rp_spy, _rp_v3, _rp_cl = load_risk_inputs(_rp_etfs)
    _rp_spy, _rp_v3, _rp_cl = bars_fill.apply_risk(_rp_spy, _rp_v3, _rp_cl)     # 8.26.0
    if _rp_spy is not None and len(_rp_spy):
        _rp_snap = risk_panel.build_snapshot(hist, _rp_spy, _rp_v3, _rp_cl, pipeline.regime_label, phase=_eg_ph,
                                               levels=_eg_src)   # 8.16.1
        st.session_state['_spy_ext_atr'] = _rp_snap.get('ext_atr')     # 9 Nov 2026: depth context on Deep dip
except Exception as _rp_err:
    print(f'[risk panel] {_rp_err}')
    _rp_snap = None
    _health('Risk today panel', _rp_err)
if _rp_snap is None and not any(h[0] == 'Risk today panel' for h in _HEALTH):
    _health('Risk today panel', 'SPY / VIX3M history not available (Yahoo)')
_ctx_ext = _rp_snap.get('ext_atr') if _rp_snap else None
st.session_state['_ctx'] = (reg, _deep, _al_states.get('SPY'), _ctx_ext)
st.session_state['_ctx_chase'] = bool(_al_states.get('SPY')) and context_card.chasing(_al_states.get('SPY'), _ctx_ext)
# ── v8.0.0 (15 Nov 2026): MRS v8 card: clock x SPY phase x VIX -> stance, budget, tickets, exit, where to look, hedge.
#    Visual on top; the words are in a fold under it, closed by default (exposure_guide.explainer_md()).
try:
    _eg_vix = float(last.get('vix', np.nan))
    with _guide_slot.container():
        st.markdown(exposure_guide.card_v9_html(_al_states.get('SPY'), _eg_ph, _eg_vix if _eg_vix == _eg_vix else None,
                                             put=put_log.latest(hist), spy_ohlcv=_eg_h,
                                             date_txt=f'{last_dt:%a %d %b %Y}'), unsafe_allow_html=True)
        with st.expander('What each part of the card means', expanded=False):
            st.markdown(exposure_guide.explainer_md())
except Exception as _eg_err:
    print(f'[mrs v8 card] {_eg_err}')
    _health('MRS v8 card', _eg_err)
# 8.4.0 (16 Nov 2026): Vol surface under Risk today, open. Gamma Live close snapshot (vol_gl.json, pushed from the
#    trading PC after 16:15 ET), Yahoo chain as the backup (vol_yahoo.json, nightly update). Descriptive.
@st.cache_data(ttl=600, show_spinner=False)
def _vol_snaps(_key):
    return vol_view.merged()


# 8.10.0 (21 Nov 2026): Joint view history (joint_long.csv, offline build_joint_long.py).
@st.cache_data(ttl=3600, show_spinner=False)
def _jv_load(_key):
    return joint_view.load()


_JV_CFG = {'displayModeBar': 'hover', 'displaylogo': False,
           'modeBarButtonsToRemove': ['zoom2d', 'pan2d', 'select2d', 'lasso2d', 'zoomIn2d', 'zoomOut2d', 'autoScale2d',
                                      'resetScale2d'],
           'toImageButtonOptions': {'format': 'png', 'filename': 'joint_view', 'scale': 2}}
_vol_all = {}
try:
    _vol_all = _vol_snaps(tuple(p.stat().st_mtime if p.exists() else 0 for p in vol_view.vol_core.FILES.values()))
except Exception as _vs_err:
    print(f'[vol surface] {_vs_err}')
    _health('Vol surface', _vs_err)
# v8.2.0 (15 Nov 2026): Risk today (rebuilt on the v8 state) sits open under the card, out of the Market detail fold.
#    One container for both (the slot is an st.empty: a second .container() call would replace the first).
with _today_slot.container():
    if _rp_snap is not None:
        try:
            st.markdown(risk_panel.panel_v9_html(_rp_snap), unsafe_allow_html=True)   # 8.4.0: distribution + odds bars
        except Exception as _rp_err:
            print(f'[risk panel] {_rp_err}')
            _health('Risk today panel', _rp_err)
            st.caption('Risk today panel could not be built this time.')
    else:
        st.caption('Risk today panel: SPY history not available right now.')
    try:
        _vs_now, _vs_prev = vol_view.latest(_vol_all)
        if _vs_now is not None:
            _vs_vix = float(last.get('vix', np.nan))
            with st.container(border=True):
                st.markdown(vol_view.kicker_html(_vs_now, _vs_prev), unsafe_allow_html=True)
                _vs_c1, _vs_c2 = st.columns([1, 2.6])
                with _vs_c1:
                    st.markdown(vol_view.read_html(_vs_now, _vs_prev, _vs_vix if _vs_vix == _vs_vix else None),
                                unsafe_allow_html=True)
                with _vs_c2:
                    st.plotly_chart(vol_view.figure(_vs_now, _vs_prev, _vs_vix if _vs_vix == _vs_vix else None),
                                    use_container_width=True,     # 8.9.0: annotated; camera button = PNG for the note
                                    config={'displayModeBar': 'hover', 'displaylogo': False,
                                            'modeBarButtonsToRemove': ['zoom2d', 'pan2d', 'select2d', 'lasso2d', 'zoomIn2d',
                                                                       'zoomOut2d', 'autoScale2d', 'resetScale2d'],
                                            'toImageButtonOptions': {'format': 'png', 'filename': 'vol_surface', 'scale': 2}})
        else:
            st.caption('Vol surface: no snapshot yet (Gamma Live pushes one after the close; Yahoo backup nightly).')
    except Exception as _vs_err:
        print(f'[vol surface] {_vs_err}')
        _health('Vol surface', _vs_err)
    # 8.10.0 (21 Nov 2026): Joint view: two variables at once, in two states, today's point on top (joint_view.py).
    #    The 200-day filter (dip depth vs further fall) and fear vs price (SPY return vs VIX change). Descriptive.
    try:
        _jv_L = _jv_load(joint_view.PATH.stat().st_mtime if joint_view.PATH.exists() else 0)
        if _jv_L is not None and len(_jv_L):
            _jv_t = joint_view.today_inputs(_eg_h, hist, (_v8 or {}).get('f200'), exposure_guide.vol_band)
            with st.container(border=True):
                st.markdown(joint_view.kicker_html(_jv_t), unsafe_allow_html=True)
                _jv_tab1, _jv_tab2 = st.tabs(['200-day filter · dip depth vs further fall', 'Fear vs price · SPY vs VIX'])
                with _jv_tab1:
                    _jv_fs = joint_view.filter_stats(_jv_L, _jv_t.get('E'), _jv_t.get('f'))
                    _jv_c1, _jv_c2 = st.columns([1, 2.6])
                    with _jv_c1:
                        st.markdown(joint_view.lines_html('What the chart says', joint_view.filter_lines(_jv_t, _jv_fs),
                                                          ui.tag('Tested · 1963–2026') + ' '
                                                          + ui.tag('Descriptive')), unsafe_allow_html=True)
                    with _jv_c2:
                        st.plotly_chart(joint_view.figure_filter(_jv_L, _jv_t, _jv_fs), use_container_width=True,
                                        config=_JV_CFG)
                with _jv_tab2:
                    _jv_vs = joint_view.vix_stats(_jv_L, _jv_t.get('ret'), _jv_t.get('dvix'), _jv_t.get('vb'))
                    _jv_c1, _jv_c2 = st.columns([1, 2.6])
                    with _jv_c1:
                        st.markdown(joint_view.lines_html('What the chart says', joint_view.vix_lines(_jv_t, _jv_vs),
                                                          ui.tag('Descriptive · S&P 500 and VIX 1990–2026')),
                                    unsafe_allow_html=True)
                    with _jv_c2:
                        st.plotly_chart(joint_view.figure_vix(_jv_L, _jv_t, _jv_vs), use_container_width=True,
                                        config=_JV_CFG)
                with st.expander('How to read a joint plot', expanded=False):
                    st.markdown(joint_view.HOW_TO_MD)
    except Exception as _jv_err:
        print(f'[joint view] {_jv_err}')
        _health('Joint view', _jv_err)
# v8.2.0: the MRS v6 score card is retired and no longer drawn (today_card.card_html kept for reference).
if False:
    _since = ' · '.join(x for x in [(_changes[0] if _changes and str(_changes[0]).startswith('MRS') else ''),
                                    (_bhl if '_bhl' in globals() and _bhl else '')] if x)
    _today_slot.container().expander('MRS v6 score card (retiring: shown for comparison until mid-December)',
                                     expanded=_show_all).markdown(today_card.card_html(
        mrs, reg, rcol, f"{_ordinal(int(round(ctx['percentile'])))} percentile since {ctx['start'].year}", _deep,
        (ctx['p10'] if _deep == 'DEEP RISK-OFF' else ctx['p90']), _al_states.get('SPY'), _ctx_ext, _rp_snap,
        since=_since, levels={'VIX': _f('vix', '{:.2f}'), 'SPX': _f('spx', '{:,.0f}')},
        fresh='Data as of: ' + ' · '.join(_fresh), date_txt=f'{last_dt:%a %d %b %Y}'), unsafe_allow_html=True)
# (end of the retired v6 score card block)


# ── 8.17.0 (1 Dec 2026, Fabio): momentum list by sector / industry ETF for the sector table, and the jump to the scanner
try:
    _mom_map = sector_view.momentum_map(_scan_df, _hold_df, YF_TO_SECTOR)
except Exception as _mm_err:
    print(f'[momentum map] {_mm_err}')
    _mom_map = {}
# 8.18.0 (2 Dec 2026, Fabio): Deep dip setups among each industry ETF's top 10, for the laggards list
try:
    _dip_map = sector_view.deep_dip_map(_scan_df, _hold_df)
except Exception as _dm_err:
    print(f'[deep dip map] {_dm_err}')
    _dip_map = {}


# 8.17.1: the sector table as a two-way component (sector_table/index.html, same protocol as scan_table): opening a
#    momentum list in the table sends {k: 'S|<sector>' or 'E|<ETF>', on, n} back to the app.
_sector_tbl = components.declare_component('sector_table', path=str(Path(__file__).parent / 'sector_table'))


def _sv_apply(ev):
    """A list opened in the sector table -> the scanner shows the Momentum list for that sector or ETF basket (other
    theme parts cleared). Closing the list that set the scanner clears that filter again. Runs before the scanner's
    widgets, so their keys can be set here."""
    k, on = str(ev.get('k') or ''), bool(ev.get('on'))
    if '|' not in k:
        return
    kind, val = k.split('|', 1)
    if on and kind == 'W':
        # 8.23.0: 'W|<list>' (Where to look today) -> All stocks + that list; theme parts and the Phase filter cleared
        st.session_state['ms_scan'], st.session_state['ms_sel'] = 'L_uni', ['L_uni']
        for _kk in ('ms_th_sec', 'ms_th_ind', 'ms_th_etf', 'ms_th_i44'):
            st.session_state[_kk] = []
        st.session_state['ms_th_lead'] = False
        st.session_state['ms_th_role'] = theme_filter.ROLE_OPTS[0]
        st.session_state['ms_phase'] = scan_view.PHASE_OPTS[0]
        st.session_state['ms_wtl'] = val
        st.session_state['_sv_active'] = k
        return
    if on:
        st.session_state['ms_wtl'] = where_to_look.NONE          # 8.23.0: a sector / industry list replaces the list
        # 8.18.0: 'D|<ETF>' (laggards list) -> the Deep dip scan for that basket: triggers, or the watch list without one
        # 8.22.0: 'I|<ETF>' (an industry name in the Leading / Laggards lists) -> All stocks + that industry
        _k0 = 'L_dip' if kind == 'D' else ('L_uni' if kind == 'I' else 'L_all')
        st.session_state['ms_scan'], st.session_state['ms_sel'] = _k0, [_k0]
        st.session_state['ms_th_sec'] = [val] if kind == 'S' else []
        st.session_state['ms_th_ind'] = []
        st.session_state['ms_th_etf'] = [val] if kind in ('E', 'D') else []
        st.session_state['ms_th_i44'] = [val] if kind == 'I' else []
        st.session_state['ms_th_lead'] = False
        st.session_state['ms_th_role'] = theme_filter.ROLE_OPTS[0]
        if kind == 'D':
            _dm = (_dip_map or {}).get(val) or {}
            st.session_state['ms_dipshow'] = sector_view.DIP_SHOW[0] if _dm.get('trig') else sector_view.DIP_SHOW[1]
        st.session_state['_sv_active'] = k
    elif st.session_state.get('_sv_active') == k:
        if kind == 'S' and st.session_state.get('ms_th_sec') == [val]:
            st.session_state['ms_th_sec'] = []
        if kind in ('E', 'D') and st.session_state.get('ms_th_etf') == [val]:
            st.session_state['ms_th_etf'] = []
        if kind == 'I' and st.session_state.get('ms_th_i44') == [val]:
            st.session_state['ms_th_i44'] = []
        if kind == 'W' and st.session_state.get('ms_wtl') == val:
            st.session_state['ms_wtl'] = where_to_look.NONE
        st.session_state['_sv_active'] = None


def _list_tbl(html_str, key, rows):
    """8.18.0: an industry list (leaders / laggards) in the same two-way component as the sector table, so a click on a
    count opens the names under the row and sets the scanner (runs before the scanner's widgets). Static copy if the
    component cannot load."""
    try:
        _ev = _sector_tbl(html=html_str, height=190 + 44 * max(int(rows), 1), key=key, default=None)
    except Exception as _lt_err:
        print(f'[{key} component] {_lt_err}')
        st.markdown(html_str, unsafe_allow_html=True)
        return
    if isinstance(_ev, dict) and _ev.get('n') != st.session_state.get('_n_' + key):
        st.session_state['_n_' + key] = _ev.get('n')      # each click once (the value stays on later reruns)
        _sv_apply(_ev)

# ── v6.4 (14 Nov 2026): Market detail fold (inventory: fold) ───────────────────────────────────────────
with st.expander('Market detail: levels and changes, SPY / QQQ tickets, leaders, laggards, rotation',
                 expanded=True):   # v8.3.2: open by default (Fabio, 15 Nov 2026)
    try:
        st.markdown(today_card.detail_html(
            [f'VIX {_f("vix", "{:.2f}")} · SPX {_f("spx", "{:,.0f}")} · Zero γ {_f("zero_gamma", "{:,.0f}")}'
             + ''.join(f' · {k} {v}' for k, v in _gl_header().items())] + _changes,
            '', ''), unsafe_allow_html=True)   # v8.2.0: rotation / deep-state lines were keyed to the retired MRS band
    except Exception as _dt_err:
        print(f'[market detail] {_dt_err}')
    # v8.2.0: Risk today moved out of this fold (it is open under the MRS v8 card).

    # ── Allocation rule card (10 Nov 2026): SPY / QQQ rebound + breakout tickets ────────────────────────
    #    The SPY state also feeds the stock-entry guide line on the scanner (computed even when the card is hidden).
    #    (v6.3, 13 Nov 2026: the SPY state is now computed above, with the Market context card.)
    if True:   # v6.4: inside the Market detail fold
        if _al_states:
            st.markdown(allocation.card_html(_al_states), unsafe_allow_html=True)
        else:
            st.caption('Allocation rule card: SPY / QQQ history not available right now.')

    try:
        _ld_asof = str(_ind_df['as_of'].iloc[0]) if _ind_df is not None and 'as_of' in _ind_df.columns else None
        _list_tbl(market_state.leaders_html(_leaders, _mom_light, _hold_df, _ld_asof, _dropped,
                                            mom=_mom_map if _mom_map else None),
                  'leaders_tbl', 0 if _leaders is None else len(_leaders))     # 8.18.0: Momentum list column
    except Exception as _ld_err:
        print(f'[leaders] {_ld_err}')
        _health('Leaders list', _ld_err)

    try:
        _lag_df = rs_labels.laggards_shortlist(_ind_df)
        _list_tbl(market_state.avoid_html(_lag_df, _hold_df, crash=bool(_crash), dip=_dip_map if _dip_map else None),
                  'laggards_tbl', 0 if _lag_df is None else len(_lag_df))     # 8.18.0: Deep dip setups column
    except Exception as _av_err:
        print(f'[avoid] {_av_err}')
        _health('Avoid list', _av_err)


    # ── Sector rotation at a glance (rotation_view.py) ─────────────────────────────
    try:
        _rot_pts = rotation_view.rotation_points(bars_fill.apply_closes(load_sector_data()), SECTOR_MAP)
        if len(_rot_pts):
            _rot_ind, _ = load_industry_data()
            _rot_asof = str(_rot_ind['as_of'].iloc[0]) if _rot_ind is not None and 'as_of' in _rot_ind.columns else None
            st.markdown('<div class="section-header" style="margin-top:6px;">Sector rotation — relative strength vs SPY</div>',
                        unsafe_allow_html=True)
            _rot_h_lbl = st.radio('Map horizon', ['6M vs 3M (standard)', '3M vs 1M (short-term)'], index=0,
                                  horizontal=True, key='rot_horizon', label_visibility='collapsed')
            _rot_h = 'short' if _rot_h_lbl.startswith('3M') else 'standard'
            _rot_l, _rot_r = st.columns([1.35, 1], gap='large')
            with _rot_l:
                st.plotly_chart(rotation_view.rotation_figure(_rot_pts, horizon=_rot_h), use_container_width=True,
                                config={'displayModeBar': False})
            with _rot_r:
                st.markdown(rotation_view.rotation_summary_html(_rot_pts, _rot_ind, _rot_asof, horizon=_rot_h),
                            unsafe_allow_html=True)
    except Exception as _rot_err:
        print(f'[rotation] {_rot_err}')
        _health('Sector rotation', _rot_err)

    # ── Sectors and industries (8.17.0, Fabio: right under the rotation map, always open; was a closed fold lower
    #    on the page) ────────────────────────────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header" style="margin-top:14px;">Sectors and industries — relative strength vs SPY</div>',
                unsafe_allow_html=True)


    # Debug: show the actual as-of date of the fetched data, and flag any ticker
    # whose last date lags behind the most recent one (partial-fetch staleness).
    if _sec_closes is not None and len(_sec_closes) > 0:
        _last_dates = {c: _sec_closes[c].dropna().index.max() for c in _sec_closes.columns}
        _max_date   = max(_last_dates.values())
        _stale      = {c: d for c, d in _last_dates.items() if d < _max_date}
        _staleness_msg = f'Sector data as of **{_max_date.strftime("%b %d, %Y")}**'
        if _stale:
            _lag_list = ', '.join(f'{c} ({d.strftime("%b %d")})' for c, d in _stale.items())
            _staleness_msg += f'  \n:warning: Lagging tickers: {_lag_list}'
        st.caption(_staleness_msg)
    else:
        st.caption(':warning: Sector data fetch returned nothing.')

    if _sec_df is not None and len(_sec_df) > 0:
        def _pct(v, decimals=1):
            if v is None or (isinstance(v, float) and np.isnan(v)): return '—'
            sign = '+' if v > 0 else ''
            return f'{sign}{v * 100:.{decimals}f}%'

        def _cell_color(v):
            if v is None or (isinstance(v, float) and np.isnan(v)): return '#9b958f'
            return '#85cac5' if v > 0 else '#f4a062' if v < 0 else '#9b958f'

        def _score_color(v):
            if v >= 1.0:  return '#85cac5'
            if v >= 0.5:  return '#649995'
            if v <= -1.0: return '#f4a062'
            if v <= -0.5: return '#b9805a'
            return '#9b958f'

        TREND_CFG = {
            'IMPROVING': ('↑ IMPROVING',  '#85cac5', 'rgba(133,202,197,0.18)'),
            'FADING':    ('↓ FADING',     '#f4a062', 'rgba(244,160,98,0.18)'),
            'STABLE+':  ('→ STABLE',      '#649995', 'rgba(0,0,0,0)'),
            'STABLE-':  ('→ STABLE',      '#b9805a', 'rgba(0,0,0,0)'),
            'NEUTRAL':  ('— NEUTRAL',     '#9b958f', 'rgba(0,0,0,0)'),
        }

        # ── Sort controls ──────────────────────────────────────────────────────────
        SORT_OPTIONS = {
            'Composite Score': 'Score',
            'Days in label': 'DaysInLabel',
            'RS 1M':  'RS 1M',
            'RS 3M':  'RS 3M',
            'RS 6M':  'RS 6M',
            'RS 1Y':  'RS 1Y',
            '1M Return': '1M',
            '3M Return': '3M',
            '6M Return': '6M',
            '1Y Return': '1Y',
            'YTD Return': 'YTD',
        }
        sc1, sc2 = st.columns([2, 1])
        with sc1:
            sort_label = st.selectbox('Sort by', list(SORT_OPTIONS.keys()), index=0, key='sector_sort', label_visibility='collapsed')
        with sc2:
            sort_asc = st.checkbox('Ascending', value=False, key='sector_asc')
        sort_col = SORT_OPTIONS[sort_label]
        _sec_view = _sec_df.sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)   # 8.17.0: local copy

        # ── Sector -> industry -> top-10-holdings drill-down (sector_view.py) ──────
        _ind_df, _hold_df = load_industry_data()
        _ind_as_of = None
        if _ind_df is not None and 'as_of' in _ind_df.columns and len(_ind_df):
            _ind_as_of = str(_ind_df['as_of'].iloc[0])
        _drill_html = sector_view.build_drilldown_html(
            _sec_view, _ind_df, _hold_df, sort_col, sort_asc, ind_as_of=_ind_as_of,
            mom=_mom_map, mom_as_of=_scan_date)
        # 8.17.1: two-way component (its frame grows with the rows and lists opened); plain markdown if it fails
        try:
            _sv_ev = _sector_tbl(html=_drill_html, height=110 + 48 * len(_sec_view), key='sector_tbl', default=None)
        except Exception as _stb_err:
            print(f'[sector table component] {_stb_err}')
            _health('Sector table', f'interactive table unavailable, static copy shown ({_stb_err})')
            st.markdown(_drill_html, unsafe_allow_html=True)
            _sv_ev = None
        if isinstance(_sv_ev, dict) and _sv_ev.get('n') != st.session_state.get('_sv_last_n'):
            st.session_state['_sv_last_n'] = _sv_ev.get('n')      # each click once (the value stays on later reruns)
            _sv_apply(_sv_ev)
    else:
        st.info('Sector data temporarily unavailable.')

    # ── 8.20.0 (9 Dec 2026, Fabio): Market internals, like-for-like breadth pairs (internals_view.py; data from
    #    StockScanner/internals.py: survivorship-free panel backfill + nightly scan). Descriptive: feeds nothing. ───────
    try:
        _mi_dir = Path(__file__).parent / 'StockScanner' / 'output'
        _mi_files = (_mi_dir / 'internals_history.csv', _mi_dir / 'internals_groups.csv')
        _mi_H, _mi_G = load_internals(tuple((p.stat().st_size, p.stat().st_mtime) if p.exists() else None
                                            for p in _mi_files))
        st.markdown('<div class="section-header" style="margin-top:14px;">Market internals — breadth and participation, '
                    'like for like</div>', unsafe_allow_html=True)
        if _mi_H is None or not len(_mi_H):
            st.info('Market internals: the history file is not there yet (StockScanner/output/internals_history.csv).')
            _health('Market internals', 'internals_history.csv missing or unreadable')
        else:
            _mi_win = st.radio('Market internals window', list(internals_view.WINDOWS),
                               index=list(internals_view.WINDOWS).index(internals_view.DEFAULT_WINDOW), horizontal=True,
                               key='mi_window', label_visibility='collapsed')
            _mi_through = None
            if _scan_df is not None and len(_scan_df) and 'data_through' in _scan_df.columns:
                _mi_through = _scan_df['data_through'].iloc[0]
            st.markdown(internals_view.section_html(_mi_H, _mi_G, _mi_win, ind_df=_ind_df, scan_through=_mi_through, spy_live=_eg_src),
                        unsafe_allow_html=True)
            st.plotly_chart(internals_view.figure(_mi_H, _mi_win, spy_live=_eg_src), use_container_width=True,   # 8.20.1
                            config={'displayModeBar': False})
            with st.expander('How the internals are built', expanded=False):
                st.markdown(internals_view.notes_html(_mi_H, _mi_G), unsafe_allow_html=True)
    except Exception as _mi_err:
        print(f'[internals] {_mi_err}')
        _health('Market internals', _mi_err)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# MOMENTUM & TREND SCANNER (scan_view.py; nightly StockScanner job)
# ══════════════════════════════════════════════════════════════════════════════
# Table (click a row) + daily chart panel on the right. The table is a small two-way component
# (scan_table/index.html) that returns the clicked ticker; the chart is fetched per ticker and cached.
_scan_table = components.declare_component('scan_table', path=str(Path(__file__).parent / 'scan_table'))
# v5.5 (5 Nov 2026): the watchlist table, same click / arrow-key selection as the scanner, Trigger / Stop / Note edited in place
_wl_table = components.declare_component('wl_table', path=str(Path(__file__).parent / 'wl_table'))


@st.cache_data(ttl=1800, show_spinner=False)
def _chart_history_raw(ticker):
    return chart_view.fetch(ticker)


def _chart_history(ticker):
    """8.26.0: the stock / ETF chart history plus the fill file's last session (outside the cache)."""
    return bars_fill.apply(_chart_history_raw(ticker), ticker)


# ── Watchlist (watchlist.py: CSV on the repo's "watchlist" branch, written with GITHUB_TOKEN) ─────────
def _wl_token():
    try:
        return st.secrets.get('GITHUB_TOKEN', '')
    except Exception:
        return ''


def _wl_df():
    if 'wl_df' not in st.session_state:
        _d, _sha, _err = watchlist.load(_wl_token())
        st.session_state.update(wl_df=_d, wl_sha=_sha, wl_err=_err)
    return st.session_state['wl_df']


def _wl_commit(df, msg):
    tok = _wl_token()
    if tok:
        sha, err = watchlist.save(tok, df, st.session_state.get('wl_sha'), msg)
        if err:
            st.session_state['wl_err'] = err
            return False
        st.session_state['wl_sha'] = sha
        st.session_state['wl_err'] = None
    st.session_state['wl_df'] = watchlist._clean(df)
    return True


def _wl_draft():
    """Working copy of the watchlist that the editor changes; reset whenever the saved list changes."""
    if st.session_state.get('wl_draft_sha', '∅') != st.session_state.get('wl_sha') or 'wl_draft' not in st.session_state:
        d = _wl_df().copy()
        d['remove'] = False
        st.session_state['wl_draft'] = d
        st.session_state['wl_draft_sha'] = st.session_state.get('wl_sha')
    return st.session_state['wl_draft']


def _wl_star(t, key):
    """One-click add / remove for ticker t (chart panel and ticker lookup). Unsaved edits of other rows are kept."""
    on = t in set(_wl_df()['ticker'])
    if st.button('★ On watchlist · remove' if on else '☆ Add to watchlist', key=f'{key}_{t}',
                 type='secondary' if on else 'primary'):
        keep = _wl_draft().copy()
        d = watchlist.remove(_wl_df(), t) if on else watchlist.add(_wl_df(), t, date.today().isoformat())
        if _wl_commit(d, f'watchlist: {"remove" if on else "add"} {t}'):
            st.session_state['wl_pick'] = None if on else t
            keep = keep[keep['ticker'] != t] if on else pd.concat(
                [keep, watchlist.add(watchlist.empty(), t, date.today().isoformat()).assign(remove=False)], ignore_index=True)
            st.session_state['wl_draft'] = keep.reset_index(drop=True)
            st.session_state['wl_draft_sha'] = st.session_state.get('wl_sha')
            st.session_state['wl_ver'] = st.session_state.get('wl_ver', 0) + 1
        st.rerun()


_WL_MAP = {'Trigger': 'trigger', 'Stop': 'stop', 'Note': 'note', 'Remove': 'remove'}


def _wl_apply_edits(key):
    """Editor on_change: copy the cell edits into the draft, then start a fresh editor so the computed columns update."""
    ch = st.session_state.get(key) or {}
    d = st.session_state['wl_draft'].copy()
    for idx, cols in (ch.get('edited_rows') or {}).items():
        i = int(idx)
        if i >= len(d):
            continue
        for col, val in cols.items():
            if col == 'Chart':                       # v5.4: tick a row to show its chart (replaces the radio row)
                if val:
                    st.session_state['wl_pick'] = d.at[i, 'ticker']
                continue
            c = _WL_MAP.get(col)
            if c in ('trigger', 'stop'):
                d.at[i, c] = pd.to_numeric(val, errors='coerce')
            elif c == 'note':
                d.at[i, c] = '' if val is None else str(val)
            elif c == 'remove':
                d.at[i, c] = bool(val)
    st.session_state['wl_draft'] = d
    st.session_state['wl_ver'] = st.session_state.get('wl_ver', 0) + 1


def _wl_section_body():
    """v5.4: the watchlist sits in a collapsible section (open by default; the open/closed state is kept while the
    page is open)."""
    st.markdown('<div class="section-header">Watchlist</div>', unsafe_allow_html=True)
    with st.expander('Watchlist table and chart (click to open / close)', expanded=_show_all):   # v8.3.2: folded by default
        _wl_inner()


def _ctx_maps():
    """Sector label / score by display sector and the leaders-list ETF holdings (for panels outside the scanner)."""
    sl = dict(zip(_sec_df['Sector'], _sec_df['Label'])) if _sec_df is not None else {}
    ss = dict(zip(_sec_df['Sector'], _sec_df['Score'])) if _sec_df is not None else {}
    lh = {}
    if _hold_df is not None and len(_hold_df) and len(_leaders):
        for _etf in _leaders['ETF']:
            for _t in _hold_df.loc[_hold_df['ETF'] == _etf, 'ticker']:
                lh.setdefault(str(_t), _etf)
    return sl, ss, lh


def _wl_side_panel(t):
    """4 Nov 2026: what the ticker lookup shows, next to the watchlist chart: heat score, the scan row as a list,
    momentum list / Growth / industry lines and Ext·Mom."""
    sl, ss, lh = _ctx_maps()
    r, in_scan = None, False
    if _scan_df is not None and len(_scan_df):
        hit = _scan_df[_scan_df['ticker'].astype(str).str.upper() == t]
        if len(hit):
            r, in_scan = hit.iloc[0].to_dict(), True
    if r is None:
        r = _lookup_live(t)
    if r is None:
        st.caption(f'No scan data or price history for {t}.')
        return
    if r.get('ext_zone') in ('Stretched', 'Extreme'):
        r['ext_zone'] = {'Stretched': 'Above', 'Extreme': 'Far above'}[r['ext_zone']]
    res = heat_score.compute(r, ss, YF_TO_SECTOR, lh.get(t))
    r['heat_score'] = res['score']
    src = f'nightly scan ({_scan_date})' if in_scan else 'computed live from prices (not in the nightly universe)'
    st.markdown(f'<div style="font-size:0.74rem;color:#a89f95;margin:4px 0 6px 0;"><b style="color:#f3ece2;'
                f'font-size:0.9rem;">{_html_mod.escape(t)}</b> · {_html_mod.escape(str(r.get("name") or ""))} · {src}</div>'
                + heat_score.breakdown_html(res, _mom_light.get('on')), unsafe_allow_html=True)
    st.markdown(scan_view.vertical_html(r, sl, ss, lh, YF_TO_SECTOR), unsafe_allow_html=True)
    lines = _info_lines(r, t, in_scan, None, lh)
    st.markdown('<div style="font-size:0.74rem;color:#c9c1b7;line-height:1.75;margin:8px 0 0 0;">'
                + '<br>'.join(lines) + _extmom_lines(t) + '</div>', unsafe_allow_html=True)


def _wl_inner():
    saved = _wl_df()
    d = _wl_draft()
    err = st.session_state.get('wl_err')
    if err:
        st.caption(f'⚠ {err}')
    if d.empty:
        st.markdown('<div style="font-size:0.80rem;color:#a89f95;margin:-4px 0 8px 0;">Empty. Click '
                    '<b style="color:#e3b48e;">☆ Add to watchlist</b> above a chart in the scanner or the ticker '
                    'lookup below.</div>', unsafe_allow_html=True)
        return
    tick = list(d['ticker'])
    cur = st.session_state.get('wl_pick')
    pick = cur if cur in tick else tick[0]
    st.session_state['wl_pick'] = pick
    _f = lambda v: (float(v) if v is not None and pd.notna(v) and np.isfinite(float(v)) else None)
    rows = []
    for _, r in d.iterrows():
        h = _chart_history(r['ticker'])
        close = float(h['Close'].iloc[-1]) if h is not None and len(h) else np.nan
        atr = watchlist.atr14(h)
        rows.append({'t': str(r['ticker']), 'last': _f(close), 'atr': _f(atr), 'trigger': _f(pd.to_numeric(r['trigger'], errors='coerce')),
                     'stop': _f(pd.to_numeric(r['stop'], errors='coerce')),
                     'note': '' if r['note'] is None or (isinstance(r['note'], float) and np.isnan(r['note'])) else str(r['note']),
                     'remove': bool(r.get('remove', False)), 'added': '' if pd.isna(r['added']) else str(r['added'])})
    # v5.5: click a row or move with the up / down arrows to chart it (the 📈 column is gone); edits come back with it
    tkey = f'wl_tbl_{st.session_state.get("wl_ver", 0)}'
    got = _wl_table(rows=rows, selected=pick, height=min(44 + 31 * len(rows), 420), key=tkey, default=None)
    if isinstance(got, dict) and f"{tkey}:{got.get('seq')}" != st.session_state.get('wl_seq'):
        st.session_state['wl_seq'] = f"{tkey}:{got.get('seq')}"
        d = st.session_state['wl_draft'].copy()
        pos = {str(t): i for i, t in enumerate(d['ticker'])}
        for e in got.get('rows') or []:
            i = pos.get(str(e.get('t')))
            if i is None:
                continue
            d.at[d.index[i], 'trigger'] = pd.to_numeric(e.get('trigger'), errors='coerce')
            d.at[d.index[i], 'stop'] = pd.to_numeric(e.get('stop'), errors='coerce')
            d.at[d.index[i], 'note'] = str(e.get('note') or '')
            d.at[d.index[i], 'remove'] = bool(e.get('remove'))
        st.session_state['wl_draft'] = d
        if got.get('pick') in tick and got.get('pick') != pick:
            pick = got['pick']
            st.session_state['wl_pick'] = pick
    new = d[~d['remove'].fillna(False).astype(bool)].drop(columns=['remove'])
    changed = not watchlist._clean(new).equals(watchlist._clean(saved))
    b1, b2, b4, b3 = st.columns([1, 1, 1.3, 3.7])      # 8.13.0: b4 = TradingView export
    with b1:
        if st.button('Save changes', type='primary', disabled=not changed, key='wl_save', use_container_width=True):
            if _wl_commit(new, 'watchlist: edit'):
                st.session_state.pop('wl_draft', None)
                st.session_state['wl_ver'] = st.session_state.get('wl_ver', 0) + 1
                st.rerun()
    with b2:
        if st.button('Discard', disabled=not changed, key='wl_discard', use_container_width=True):
            st.session_state.pop('wl_draft', None)
            st.session_state['wl_ver'] = st.session_state.get('wl_ver', 0) + 1
            st.rerun()
    with b4:
        _wl_txt = tv_export.tv_text(new['ticker'], f'MRS watchlist {date.today():%d %b}')
        st.download_button('Export to TradingView', _wl_txt or ' ', disabled=not _wl_txt, use_container_width=True,
                           file_name=tv_export.file_name('watchlist', date.today().isoformat()), mime='text/plain',
                           key='wl_tv', help='TradingView: watchlist menu → Import list. The names as shown (ticked '
                                             'Remove left out), in this order.')
    with b3:
        st.markdown('<div style="font-size:0.70rem;color:#9b958f;padding-top:8px;">Click a row, or use the ↑ / ↓ keys, to chart a name. Click into Trigger, Stop or Note to edit (the '
                    'other columns update as you type; Enter or Tab to confirm), tick Remove to drop a name, then Save. ATR = 14-day average '
                    'true range; "ATR" columns show the move as a % of one average day. Saved to GitHub (branch '
                    '"watchlist"), the same on every device.'
                    + (' <b style="color:#e3b48e;">Unsaved changes.</b>' if changed else '') + '</div>',
                    unsafe_allow_html=True)
    h = _chart_history(pick)
    if h is None or len(h) < 30:
        st.info(f'No price history for {pick}.')
        return
    fig = chart_view.figure(h, pick, height=640, spy=_chart_history('SPY'), name=_chart_name(pick))       # 4 Nov 2026: as tall as the side panel next to it
    r = d[d['ticker'] == pick].iloc[0]
    for val, col, lbl in ((r['trigger'], '#85cac5', 'trigger'), (r['stop'], '#f4a062', 'stop')):
        if pd.notna(val):
            fig.add_hline(y=float(val), line=dict(color=col, width=1.4, dash='dash'),
                          annotation_text=f'{lbl} {float(val):,.2f}', annotation_position='top left',
                          annotation_font=dict(color=col, size=11))
    c_ch, _sp = st.columns([1.4, 1], gap='medium')
    with c_ch:
        chart_view.show(st, components, fig, 'wl_chart', _CHART_CFG)
    with _sp:
        try:
            _wl_side_panel(pick)
        except Exception as _e:
            print(f'[watchlist panel] {_e}')
            _health('Watchlist side panel', _e)


_wl_section = st.fragment(_wl_section_body) if hasattr(st, 'fragment') else _wl_section_body


# zoom like Gamma Live: box-drag and mouse wheel zoom, double-click = full view; the time window carries over when you
# switch tickers (chart_view.show)
_CHART_CFG = {'displayModeBar': True, 'displaylogo': False, 'scrollZoom': True,
              'modeBarButtonsToRemove': ['lasso2d', 'select2d', 'autoScale2d', 'toImage']}


def _chart_name(t):
    """8.22.0: company / fund name for the chart watermark: the nightly scan, else the industry holdings file."""
    for _df in (_scan_df, _hold_df):
        try:
            if _df is not None and {'ticker', 'name'} <= set(_df.columns):
                _n = _df.loc[_df['ticker'].astype(str) == str(t), 'name']
                if len(_n) and isinstance(_n.iloc[0], str) and _n.iloc[0].strip():
                    return _n.iloc[0].strip()
        except Exception:
            pass
    return ''


def _scan_chart_panel(tickers):
    t = st.session_state.get('scan_pick')
    if not t or t not in tickers:
        t = tickers[0]
    components.html(scan_view.NAV_HTML, height=30)      # 8.22.0 (Fabio): previous / next through the list
    h = _chart_history(t)
    if h is None or len(h) < 30:
        st.info(f'No price history for {t}.')
        return
    lv = chart_view.levels(h)
    dc = lv['chg']
    dcol = '#85cac5' if dc >= 0 else '#f4a062'
    def _d(v):   # distance from the close, in %
        return '—' if np.isnan(v) else f'{(lv["close"] / v - 1) * 100:+.1f}%'
    st.markdown(
        f'<div style="display:flex;align-items:baseline;gap:10px;margin:2px 0 4px 0;">'
        f'<span style="font-size:1.25rem;font-weight:700;color:#f3ece2;">{_html_mod.escape(t)}</span>'
        f'<span style="font-family:IBM Plex Mono,monospace;color:#f3ece2;">${lv["close"]:,.2f}</span>'
        f'<span style="font-family:IBM Plex Mono,monospace;color:{dcol};">{dc * 100:+.2f}%</span></div>'
        f'<div style="font-size:0.72rem;color:#a89f95;line-height:1.6;">'
        f'vs SMA 50 <b style="color:#e8dccb;">{_d(lv["sma50"])}</b> · vs SMA 200 <b style="color:#b9805a;">{_d(lv["sma200"])}</b>'
        f' · vs 52W high <b style="color:#e3b48e;">{_d(lv["hi52"])}</b> · vs 21D high <b style="color:#9b958f;">{_d(lv["hi21"])}</b></div>',
        unsafe_allow_html=True)
    _wl_star(t, 'wl_star_scan')
    chart_view.show(st, components, chart_view.figure(h, t, height=520, spy=_chart_history('SPY'), name=_chart_name(t)),
                    'scan_chart', _CHART_CFG)
    st.markdown('<div style="font-size:0.66rem;color:#9b958f;">Daily, last 12 months, drawn like the TradingView chart '
                '(8.22.0): the MA band (EMA 10 · 21 · SMA 50 · EMA 126 · SMA 200 · 250; teal where the faster average is '
                'above the slower, orange where below, the fastest layer the most opaque); click "MA lines" in the legend '
                'for the six averages. Right of the last candle: SMA 50 ± ATR(14) levels (+5 / +3 / +2 / −1 / −2 / −3 / −5) '
                'and the 21-day high (the breakout level), each with its price. Hollow = up day, filled = down day. '
                '▲ Deep dip trigger (grey: the 2 ATR stop is wider than 10%), ● breakout while SPY is in Dip zone / '
                'Recovery (stocks; lagged a random entry), ✕ 50-day reclaim after RSI &lt; 35 (R1, avoid). Prices = '
                'confirmed 10/10 swing highs and lows. Base (if any): shaded box, cup line and handle, dashed pivot line '
                '(found on these unadjusted prices; the table\'s pivot comes from the scan\'s dividend-adjusted prices and '
                'can differ by the dividends since). ◀ / ▶ above (or ← / →, ↑ / ↓ after a click in the table) step '
                'through the list in the table\'s order; drag a box or use the mouse wheel to zoom, double-click for the '
                'full 12 months. The zoom is kept when you switch tickers.</div>', unsafe_allow_html=True)


@st.cache_data(ttl=1800, show_spinner=False)
def _extmom_html(ticker):
    """The TradingView Ext·Mom table for one ticker: its own 10-year history plus the pooled stock panel."""
    from StockScanner import extmom_table as _xm
    h = _chart_history(ticker)
    try:
        r = _xm.compute(h, _xm.load_pooled())
    except Exception:
        r = None
    return _xm.render_html(r, ticker) if r else ''


@st.cache_data(ttl=1800, show_spinner=False)
def _extmom_lines(ticker):
    """Ext·Mom as compact lines for the ticker lookup (same content as the table)."""
    from StockScanner import extmom_table as _xm
    h = _chart_history(ticker)
    try:
        r = _xm.compute(h, _xm.load_pooled())
    except Exception:
        r = None
    return _xm.render_lines_html(r, ticker) if r else ''


def _scan_extmom(ticker):
    if not ticker:
        return
    html = _extmom_html(ticker)
    if html:
        st.markdown(f'<div style="font-size:0.8rem;color:#f3ece2;font-weight:600;margin:6px 0 2px 0;">Ext·Mom · '
                    f'{_html_mod.escape(ticker)}</div>' + html, unsafe_allow_html=True)


def _scan_table_and_chart_body(table_html, tickers, height):
    show = st.toggle('Chart panel (click a row)', value=True, key='ms_chart', help=scan_help.CHART_PANEL)
    if not show:
        _scan_table(html=table_html, height=height, selected=st.session_state.get('scan_pick'),
                    key='scan_table_click', default=None)
        return
    c_tab, c_chart = st.columns([2.6, 1], gap='medium')
    with c_tab:
        picked = _scan_table(html=table_html, height=height, selected=st.session_state.get('scan_pick'),
                             key='scan_table_click', default=None)
        if picked and picked != st.session_state.get('scan_pick'):
            st.session_state['scan_pick'] = picked
    with c_chart:
        _scan_chart_panel(tickers)
    _t = st.session_state.get('scan_pick')
    _scan_extmom(_t if _t in tickers else (tickers[0] if tickers else None))


# st.fragment (Streamlit 1.37+): a click reruns only the table and the chart, not the whole page
_scan_table_and_chart = st.fragment(_scan_table_and_chart_body) if hasattr(st, 'fragment') else _scan_table_and_chart_body

# ── Ticker lookup: how a name looks through the scan (any US ticker) ─────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def _lookup_live(ticker):
    """Price-only scan fields for a ticker outside the nightly universe (same functions as the scanner).
    Growth fundamentals are not fetched here."""
    from StockScanner import momentum as _mom
    from StockScanner.calculations import RelativeStrengthCalculator, PatternDetector
    h = _chart_history(ticker)
    spy = _chart_history('SPY')
    if h is None or spy is None or len(h) < 60:
        return None
    row = {'ticker': ticker, 'close': float(h['Close'].iloc[-1])}
    row.update(_mom.momentum_fields(h, spy))
    rs = RelativeStrengthCalculator().compute(h, spy)
    row.update({k: rs.get(k) for k in ('rs_1y', 'rs_6m', 'rs_3m', 'rs_1m')})
    row.update(PatternDetector().compute(h))
    try:                                         # 21-day / 52-week breakouts and the current base (no RS rating here)
        from StockScanner import bases as _bases
        row.update(_bases.detect(h, None, spy))              # v3: SPY context (follow-through computed from SPY)
    except Exception:
        pass
    c = h['Close']
    row['sma200'] = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else np.nan
    row['sma50'] = float(c.rolling(50).mean().iloc[-1])
    try:
        info = yf.Ticker(ticker).info or {}
        row.update({'name': info.get('longName') or info.get('shortName', ticker),
                    'sector': info.get('sector', ''), 'industry': info.get('industry', '')})
    except Exception:
        row.update({'name': ticker, 'sector': '', 'industry': ''})
    row['next_earnings'] = _mom.next_earnings(ticker)
    row['pass_mode'] = None
    return row


def _industry_groups_panel(sd):
    """4 Nov 2026: industry groups built from the scanned stocks (StockScanner/industry_groups.py) and their leaders,
    plus a TradingView watchlist of the leaders."""
    if sd is None or 'ind_group' not in sd.columns or not sd['ind_group'].notna().any():
        return
    from StockScanner import industry_groups as _ig
    gt = _ig.group_table(sd)
    if gt.empty:
        return
    n_lead = int(gt['Leading'].sum())
    with st.expander(f'Industry groups from the scanned stocks: {len(gt)} groups, {n_lead} leading · leaders inside each',
                     expanded=False):
        h = ('<div style="max-height:420px;overflow:auto;"><table style="width:100%;border-collapse:collapse;'
             'font-size:0.74rem;"><thead><tr>')
        for c in ['Group', 'Sector', 'N', 'Held RS', 'Trend', 'Days', 'RS 3M', 'RS 1M', 'Median RS rtg', 'Leaders']:
            h += (f'<th style="background:#2a2724;color:#a89f95;padding:5px 6px;text-align:left;position:sticky;top:0;'
                  f'white-space:nowrap;">{c}</th>')
        h += '</tr></thead><tbody>'
        for _, g in gt.iterrows():
            sc = pd.to_numeric(pd.Series([g['Score']]), errors='coerce').iloc[0]
            col = ('#85cac5' if sc >= 1.0 else '#e8dccb' if sc >= 0.5 else '#9b958f' if sc > -0.5 else '#f4a062') \
                if pd.notna(sc) else '#6e675f'
            lead = ('<span style="color:#85cac5;font-weight:700;">★ </span>' if g['Leading'] else '')
            pc = lambda v: '—' if v is None or pd.isna(v) else f'{float(v) * 100:+.1f}%'
            td = 'style="padding:4px 6px;border-bottom:1px solid #1a1918;white-space:nowrap;"'
            h += (f'<tr><td {td}>{lead}{_html_mod.escape(str(g["Group"]))}</td>'
                  f'<td {td}>{_html_mod.escape(str(YF_TO_SECTOR.get(g["Sector"], g["Sector"])))}</td><td {td}>{g["N"]}</td>'
                  f'<td {td}><b style="color:{col};">{"" if pd.isna(sc) else f"{sc:+.1f} "}'
                  f'{_html_mod.escape(str(g["Label"] or "").title())}</b></td>'
                  f'<td {td}>{_html_mod.escape(str(g["Trend"] or "").title())}</td>'
                  f'<td {td}>{"" if pd.isna(g["Days"]) else int(g["Days"])}</td>'
                  f'<td {td}>{pc(g["RS 3M"])}</td><td {td}>{pc(g["RS 1M"])}</td>'
                  f'<td {td}>{"" if pd.isna(g["Median RS rating"]) else int(g["Median RS rating"])}</td>'
                  f'<td {td}><b style="color:#e3b48e;">{_html_mod.escape(str(g["Leaders"]))}</b></td></tr>')
        h += '</tbody></table></div>'
        st.markdown(h, unsafe_allow_html=True)
        st.caption('Equal-weight index of each group\'s scanned members vs SPY, MRS rules (held 3 sessions). ★ = leading '
                   '(held +1.5 with RS 1M not negative, or +0.5 with 3M stronger than 6M). Leaders: top 20% of the group by RS rating '
                   '(at least the top 3), held RS ≥ +1.0, above the 200-day, within 25% of the 52-week high. Groups = '
                   'NASDAQ industries; under 5 names merged. Descriptive, untested.')
        wl = _ig.tv_watchlist(sd)
        if wl:
            st.download_button('TradingView watchlist of the leaders (.txt)', wl,
                               file_name=f'MRS_industry_leaders_{date.today().isoformat()}.txt', mime='text/plain',
                               key='ig_wl', help='TradingView: watchlist menu → Import list. Two sections: leaders in '
                                                 'leading industries, other industry leaders.')


def _scan_counts_html(sd):
    """4 Nov 2026: how many names are on each list / in each base state (whole universe), and how many of those are
    also on the momentum list (small grey number). Same definitions as the filters below."""
    tb = lambda c: sd[c].astype(str).str.lower().eq('true') if c in sd.columns else pd.Series(False, index=sd.index)
    mom = sd['_mom'] if '_mom' in sd.columns else pd.Series(False, index=sd.index)
    pm = sd['pass_mode'] if 'pass_mode' in sd.columns else pd.Series(None, index=sd.index)
    bt = sd['base_type'].fillna('').astype(str) if 'base_type' in sd.columns else pd.Series('', index=sd.index)
    bs = sd['base_state'].fillna('').astype(str) if 'base_state' in sd.columns else pd.Series('', index=sd.index)
    groups = [
        ('Lists', [('Momentum', mom, '#85cac5'), ('Growth strict', pm == 'STRICT', '#85cac5'),
                   ('Growth relaxed', pm.isin(['STRICT', 'RELAXED']), '#e3b48e'),
                   ('Momentum + Growth', mom & pm.notna(), '#85cac5')]),
        ('Bases', [('Cup w/ handle', bt == 'Cup w/ handle', '#85cac5'), ('Double bottom', bt == 'Double bottom', '#85cac5'),
                   ('VCP', bt == 'VCP', '#85cac5'), ('Base-on-base', bt == 'Base-on-base', '#85cac5'),
                   ('Flat base', bt == 'Flat base', '#e8dccb'), ('Tight area', bt == 'Tight area', '#e8dccb'),
                   ('Ascending', bt == 'Ascending base', '#e8dccb'), ('IPO base', bt == 'IPO base', '#e8dccb'),
                   ('High tight flag', bt == 'High tight flag', '#e3b48e'), ('Trend template ✓', tb('tt_pass'), '#9b958f')]),
        # bases v3 (8 Nov 2026): base quality (descriptive, untested)
        ('Base quality', [('Q 5+ of 7', pd.to_numeric(sd['base_q'], errors='coerce') >= 5
                                 if 'base_q' in sd.columns else pd.Series(False, index=sd.index), '#85cac5'),
                                ('No faults', (bt != '') & sd['base_faults'].fillna('').astype(str).isin(['', 'None', 'nan'])
                                 if 'base_faults' in sd.columns else pd.Series(False, index=sd.index), '#85cac5'),
                                ('Formed in a correction', tb('base_in_corr'), '#e3b48e'),
                                ('Breakout ≤ 20d after FTD (commentary)', tb('base_bo_ftd'), '#8a847c')]),
        ('Pivot', [('Near pivot', bs == 'Near pivot', '#e3b48e'), ('Broke out today', bs == 'Broke out today', '#85cac5'),
                   ('Broke out ≤ 5 sessions', bs.str.startswith('Broke out'), '#85cac5')]),
        ('Heat score (describes, no edge)', [('Hot 80+', pd.to_numeric(sd['heat_score'], errors='coerce') >= 80
                         if 'heat_score' in sd.columns else pd.Series(False, index=sd.index), '#8a847c'),
                        ('Warm 65–79', pd.to_numeric(sd['heat_score'], errors='coerce').between(65, 79.99)
                         if 'heat_score' in sd.columns else pd.Series(False, index=sd.index), '#6e675f')]),
        ('Industry leaders', [('Leader', sd['ind_role'].fillna('').astype(str).str.startswith('Leader')
                               if 'ind_role' in sd.columns else pd.Series(False, index=sd.index), '#e3b48e'),
                              ('In a leading industry', sd['ind_role'].fillna('').astype(str).eq('Leader · leading industry')
                               if 'ind_role' in sd.columns else pd.Series(False, index=sd.index), '#85cac5')]),
        ('Breakouts today', [('Pivot high 10/10', tb('piv_bo'), '#85cac5'), ('21-day high', tb('bo21'), '#85cac5'),
                             ('52-week high', tb('bo52'), '#e3b48e')]),
    ]
    h = '<div style="display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 10px 0;">'
    for g, items in groups:
        h += ('<div style="background:#161514;border:1px solid #2a2724;border-radius:6px;padding:6px 10px;">'
              f'<div style="font-size:0.62rem;letter-spacing:0.08em;color:#9b958f;text-transform:uppercase;'
              f'margin-bottom:2px;">{g}</div><div style="display:flex;gap:14px;">')
        for lab, mask, col in items:
            n, nm = int(mask.sum()), int((mask & mom).sum())
            sub = '' if lab.startswith('Momentum') else f'<span style="color:#6e675f;font-size:0.64rem;"> · {nm} mom</span>'
            h += (f'<div style="white-space:nowrap;"><span style="font-family:IBM Plex Mono,monospace;font-size:1.0rem;'
                  f'font-weight:600;color:{col if n else "#6e675f"};">{n}</span> '
                  f'<span style="font-size:0.70rem;color:#c9c1b7;">{lab}</span>{sub}</div>')
        h += '</div></div>'
    return h + '</div>'


def _info_lines(r, t, in_scan, sd, leader_hold):
    """Momentum list, Growth and industry lines for one stock (ticker lookup and watchlist side panel)."""
    def ok(v):
        return str(v).lower() == 'true'
    hs = pd.to_numeric(pd.Series([r.get('held_score')]), errors='coerce').iloc[0]
    checks = [(not pd.isna(hs) and hs >= 1.0, f'held RS score {hs:+.1f} (needs +1 or higher)' if not pd.isna(hs) else 'held RS score n/a'),
              (ok(r.get('above_sma200')), 'close above the 200-day SMA'),
              (ok(r.get('sma50_above_sma200')), '50-day SMA above the 200-day')]
    mark = lambda b: ('<span style="color:#85cac5;font-weight:700;">✓</span>' if b
                      else '<span style="color:#f4a062;font-weight:700;">✗</span>')
    on_list = all(b for b, _ in checks)
    lines = [f'<b style="color:#f3ece2;">Momentum list:</b> '
             + ('<span style="color:#85cac5;">on the list</span>' if on_list else '<span style="color:#f4a062;">not on the list</span>')
             + ' — ' + ' · '.join(f'{mark(b)} {txt}' for b, txt in checks)]
    if on_list and in_scan and sd is not None and '_mom' in sd.columns:
        ml = sd[sd['_mom']].sort_values('rs_3m', ascending=False)['ticker'].astype(str).str.upper().tolist()
        if t in ml:
            lines.append(f'<b style="color:#f3ece2;">Rank:</b> #{ml.index(t) + 1} of {len(ml)} on the momentum list by RS 3M')
    if in_scan:
        pm = r.get('pass_mode')
        if isinstance(pm, str) and pm:
            lines.append(f'<b style="color:#f3ece2;">Growth:</b> {pm}')
        else:
            why = r.get('tech_fail_reason')
            why = '' if why is None or (isinstance(why, float) and np.isnan(why)) else str(why)
            why = why.replace('_', ' ').replace('sma', 'SMA ').replace('  ', ' ').strip()
            lines.append('<b style="color:#f3ece2;">Growth:</b> not passing' + (f' ({_html_mod.escape(why)})' if why else ''))
    else:
        lines.append('<b style="color:#f3ece2;">Growth:</b> not checked (outside the nightly universe)')
    etf = leader_hold.get(t)
    _g = r.get('ind_group')
    if isinstance(_g, str) and _g:
        _rk, _n, _role = r.get('ind_rank'), r.get('ind_n'), r.get('ind_role')
        _role = _role if isinstance(_role, str) and _role else 'not a leader'
        _isc = r.get('ind_score')
        _isc = '' if _isc is None or pd.isna(_isc) else f'{float(_isc):+.1f} '
        lines.append('<b style="color:#f3ece2;">Industry:</b> ' + _html_mod.escape(_g)
                     + ('' if _rk is None or pd.isna(_rk) else f' · RS-rating rank {int(_rk)} of {int(_n)}')
                     + f' · <b>{_html_mod.escape(_role)}</b> · industry without this stock: {_isc}'
                     + _html_mod.escape(str(r.get('ind_label') or '').title()) + ' ('
                     + _html_mod.escape(str(r.get('ind_trend') or '').title()) + ')')
    else:
        lines.append('<b style="color:#f3ece2;">Leader industry:</b> '
                     + (f'top-10 holding of {etf}' if etf else 'not a top-10 holding of a leader industry ETF'))
    return lines


def _scan_lookup(sd, sec_label, sec_score, leader_hold):
    c_in, c_note = st.columns([1, 3])
    with c_in:
        q = st.text_input('Look up a ticker', value='', key='ms_lookup', placeholder='e.g. CRM, PNTG, XNCR',
                          help='Shows the stock as the scan sees it. Names in the nightly universe (US stocks, market cap ≥ $1B, '
                               'price ≥ $10, 50-day dollar volume ≥ $20M) come from the scan; any other US ticker is '
                               'computed live from prices (no Growth fundamentals).')
    t = (q or '').strip().upper().lstrip('$')
    if not t:
        return
    hit = sd[sd['ticker'].astype(str).str.upper() == t]
    in_scan = len(hit) > 0
    if in_scan:
        r = hit.iloc[0].to_dict()
        src = f'nightly scan ({_scan_date})'
    else:
        with st.spinner(f'Computing {t} from prices...'):
            r = _lookup_live(t)
        if r is None:
            st.warning(f'No price history found for {t}.')
            return
        src = 'computed live from prices (not in the nightly universe; Growth not checked)'
    with c_note:
        st.markdown(f'<div style="font-size:0.74rem;color:#a89f95;padding-top:30px;">'
                    f'<b style="color:#f3ece2;">{_html_mod.escape(str(r.get("name") or t))}</b> · {src}</div>',
                    unsafe_allow_html=True)
    if 'heat_score' not in r or pd.isna(r.get('heat_score')):
        r['heat_score'] = heat_score.compute(r, sec_score, YF_TO_SECTOR, leader_hold.get(t))['score']
    components.html(scan_view.build_html(pd.DataFrame([r]), sec_label, sec_score, leader_hold, YF_TO_SECTOR),
                    height=96, scrolling=True)

    lines = _info_lines(r, t, in_scan, sd, leader_hold)
    c_txt, c_ch = st.columns([1.15, 1], gap='medium')
    with c_txt:
        st.markdown('<div style="font-size:0.78rem;color:#c9c1b7;line-height:1.9;margin:2px 0 6px 0;">'
                    + '<br>'.join(lines) + _extmom_lines(t) + '</div>', unsafe_allow_html=True)
        _hr = heat_score.compute(r, sec_score, YF_TO_SECTOR, leader_hold.get(t))
        st.markdown('<div style="margin:2px 0 8px 0;">' + heat_score.breakdown_html(_hr, _mom_light.get('on'))
                    + '</div>', unsafe_allow_html=True)
    h = _chart_history(t)
    if h is not None and len(h) >= 30:
        with c_ch:
            _wl_star(t, 'wl_star_lookup')
            chart_view.show(st, components, chart_view.figure(h, t, height=360, spy=_chart_history('SPY'), name=_chart_name(t)),
                            'lookup_chart', _CHART_CFG)
    st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)



try:
    _wl_section()
except Exception as _wl_e:
    print(f'[watchlist] {_wl_e}')
    _health('Watchlist', _wl_e)
    st.caption('Watchlist could not be loaded this time.')

st.markdown('<div class="section-header">Momentum &amp; trend scanner</div>', unsafe_allow_html=True)

if _scan_df is not None and len(_scan_df) > 0:
    _sd = _scan_df.copy()
    if 'ext_zone' in _sd.columns:   # labels before 28 Oct 2026
        _sd['ext_zone'] = _sd['ext_zone'].replace({'Stretched': 'Above', 'Extreme': 'Far above'})
    _has_mom = 'mom_list' in _sd.columns
    _bool = lambda c: _sd[c].astype(str).str.lower().eq('true') if c in _sd.columns else pd.Series(False, index=_sd.index)
    _sd['_mom'] = _bool('mom_list')
    _sd['_atr'] = _bool('atr_compressed')
    _sd['_sq'] = _bool('bb_kc_squeeze')
    _has_sqz = 'sqz_level' in _sd.columns
    _sd['_sqz_lvl'] = _sd['sqz_level'].fillna('').astype(str) if _has_sqz else ''
    _sd['_sqz_fired'] = _bool('sqz_fired')
    _sd['_sqz_start'] = _bool('sqz_started')
    for _c in ('held_score', 'rs_3m', 'ext_atr', 'rs_composite'):
        if _c in _sd.columns:
            _sd[_c] = pd.to_numeric(_sd[_c], errors='coerce')
    if not _has_mom:   # CSV from before the momentum scan: fall back to the Growth rows
        _sd['held_score'] = _sd.get('rs_composite')
        _sd['held_label'] = _sd.get('rs_label')

    _sec_label = dict(zip(_sec_df['Sector'], _sec_df['Label'])) if _sec_df is not None else {}
    _sec_score = dict(zip(_sec_df['Sector'], _sec_df['Score'])) if _sec_df is not None else {}
    _leader_hold = {}
    if _hold_df is not None and len(_hold_df) and len(_leaders):
        for _etf in _leaders['ETF']:
            for _t in _hold_df.loc[_hold_df['ETF'] == _etf, 'ticker']:
                _leader_hold.setdefault(str(_t), _etf)
    _sd = heat_score.add_column(_sd, _sec_score, YF_TO_SECTOR, _leader_hold)     # heat score 1-100 (4 Nov 2026)

    _scan_mrs = _sd['mrs_score'].iloc[0] if 'mrs_score' in _sd.columns else None
    _n_mom = int(_sd['_mom'].sum())
    _uni_src = str(_sd['universe'].dropna().iloc[0]) if 'universe' in _sd.columns and _sd['universe'].notna().any() else ''
    _n_strict = int((_sd['pass_mode'] == 'STRICT').sum())
    _n_relax = int(_sd['pass_mode'].isin(['STRICT', 'RELAXED']).sum())
    st.markdown(
        f'<div style="font-size:0.78rem;color:#a89f95;margin-bottom:6px;">'
        f'Prices <b style="color:#f3ece2;">{_scan_date}</b> · universe {len(_sd)} stocks'
        + (f' <span style="color:#6e675f;">({_html_mod.escape(_uni_src)})</span>' if _uni_src else '') + ' · '
        f'{_n_mom} on the momentum list'
        + (f' · MRS at scan {float(_scan_mrs):+.2f}' if _scan_mrs is not None and pd.notna(_scan_mrs) else '')
        + ' · updated nightly 10 PM UTC</div>', unsafe_allow_html=True)
    # 8.19.0 (8 Dec 2026, Fabio): Phase chip counts (StockScanner/momentum.phase_fields; scan_view.phase_cell)
    _has_phase = 'phase' in _sd.columns
    if _has_phase:
        _ph_all = _sd['phase'].fillna('').astype(str).replace(scan_view.PHASE_LEGACY)   # 8.20.0: old files say Breaking down
        _ph_mom = _ph_all[_sd['_mom']]
        st.markdown(scan_view.phase_counts_html(len(_sd), int((_ph_all == 'At highs').sum()),
                                                int((_ph_all == scan_view.PHASE_LO).sum()), int(_sd['_mom'].sum()),
                                                int((_ph_mom == 'At highs').sum()), int((_ph_mom == scan_view.PHASE_LO).sum())),
                    unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.74rem;color:#e3b48e;margin:-2px 0 8px 0;">Phase chips (At highs / 60-day '
                    'lows) arrive with the next nightly scan.</div>', unsafe_allow_html=True)
    if not _has_mom:
        st.info('The momentum columns arrive with the next nightly scan. Until then the table shows the Growth candidates.')
    if len(_sd) < 900:          # 3 Nov 2026: the broad US universe is ~1,500+ names; fewer = it fell back
        _health('Scanner', f'the scan covered only {len(_sd)} stocks (universe download fell back)')
        st.warning(f'The scan covered only {len(_sd)} stocks' + (f' ({_uni_src})' if _uni_src else '') + ': the US '
                   'universe download did not work in the nightly run, so the lists are shorter than usual. Check the '
                   'nightly scanner workflow on GitHub (Actions tab).')

    # 8.23.0 (13 Dec 2026, Fabio): Where to look today. Top-down: SPY state, sectors, industries, then names (the state's
    #    list first) and single-name outliers; each list opens below (All stocks + that list). Same code as the nightly
    #    log (StockScanner/run_shortlist.py -> shortlist_log.csv), so the page shows what is logged.
    _wtl_ls = {}
    try:
        _wtl_ls = where_to_look.lists(_scan_df, _ind_df, _hold_df)
        _wtl_st = {}
        if _v8:
            _wtl_rl = exposure_guide.risk_label(_v8.get('code'), _v8.get('f200'))
            _wtl_c, _wtl_e = where_to_look.spy_close_e(_eg_src) if _eg_src is not None else (None, None)
            _wtl_st = dict(code=_v8.get('code'), f200=_v8.get('f200'), vb=_v8.get('vb'),
                           stance=exposure_guide.stance(_v8.get('code'), _v8.get('f200')),
                           risk=_wtl_rl['label'] if _wtl_rl else None, risk_col=_wtl_rl['col'] if _wtl_rl else None,
                           close=_wtl_c, e=_wtl_e)
        _list_tbl(where_to_look.section_html(_wtl_ls, _ind_df, _wtl_st, _scan_date), key='wtl_tbl', rows=13)
    except Exception as _wtl_err:
        print(f'[where to look] {_wtl_err}')
        _health('Where to look', _wtl_err)
        st.caption('Where to look today could not be built this time; the scanner below works as usual.')

    _scan_lookup(_sd, _sec_label, _sec_score, _leader_hold)

    # ── 7 Nov 2026: SCANNER v3. Six fixed scans inside the momentum framework, mirrored for shorts:
    #    long  = momentum list (held RS >= +1, above the 200-day, 50 > 200): actionable bases, pullbacks, Hot 50
    #    short = short list (held RS <= -1, below the 200-day, 50 < 200): bear bases, rallies, Cold 50
    #    plus two filters: squeeze and earnings within 7 days. Same definitions in StockScanner (momentum.py, bases.py).
    _num = lambda c: pd.to_numeric(_sd[c], errors='coerce') if c in _sd.columns else pd.Series(np.nan, index=_sd.index)
    _txt = lambda c: _sd[c].fillna('').astype(str) if c in _sd.columns else pd.Series('', index=_sd.index)
    _m_long = _sd['_mom']
    if 'short_list' in _sd.columns:
        _m_short = _bool('short_list')
    else:                                               # scans before 7 Nov 2026: the same rule from the columns
        _m_short = (_num('held_score') <= -1.0) & ~_bool('above_sma200') & ~_bool('sma50_above_sma200')
    # 7 Nov 2026: every scan keeps only liquid, volatile names: 50-day average volume >= 500K and ADR% >= 3
    #    (StockScanner/momentum.py). Scans before 7 Nov 2026: volume from avg_volume_50d where known (only the
    #    fundamentals subset; unknown passes), ADR% approximated by ATR(14) % of price.
    if 'adr_pct' in _sd.columns:
        _adr, _av = _num('adr_pct'), _num('avg_vol50')
        _liq_note = ''
    else:
        _adr, _av = _num('atr_pct') * 100, _num('avg_volume_50d')
        _liq_note = ' Until the next nightly scan ADR% is approximated by ATR% and volume is known for part of the list only.'
    _liq = sector_view.liquid(_sd)          # 8.17.0: one definition, shared with the sector table's momentum counts
    _n_mom_all, _n_short_all = int(_m_long.sum()), int(_m_short.sum())
    _m_long, _m_short = _m_long & _liq, _m_short & _liq
    # 7 Nov 2026 (b): the optional filters (squeeze, earnings) act on every scan AND on the counts on the buttons.
    # They are read from the session (the widgets below), so a change shows at once in the counts.
    # 7 Nov 2026 (c): the 200-day slope is no longer a global filter: it belongs to the Deep dip / Deep rip scans.
    # 8 Nov 2026: Deep dip / Deep rip = TRIGGERS from the nightly scan (momentum.deep_dip_fields), not proximity
    _has_dip = 'dd_trig' in _sd.columns
    _DIP_SLOPE = {'Any slope': None, 'Rising (> 0)': 0.0, '≥ 2% a month': 2.0, '≥ 4% a month': 4.0, '≥ 6% a month': 6.0}
    _DIP_SHOW = ['Triggers (today or yesterday)', 'Watch: within 1 ATR of the line']   # 8 Nov 2026: was last 3 (audit v2)

    def _fmask(side):
        m = pd.Series(True, index=_sd.index)
        sq = st.session_state.get('ms_sqz', 'Any')
        if sq == 'In a squeeze (any level)':
            m &= _sd['_sq']
        elif sq == 'Mid or High compression':
            m &= _sd['_sqz_lvl'].isin(['Mid', 'High'])
        elif sq == 'High compression only':
            m &= _sd['_sqz_lvl'] == 'High'
        elif sq == 'Squeeze started today':
            m &= _sd['_sqz_start']
        elif sq == 'Squeeze fired today':
            m &= _sd['_sqz_fired']
        if st.session_state.get('ms_earn') and 'next_earnings' in _sd.columns:
            dd = (pd.to_datetime(_sd['next_earnings'], errors='coerce') - pd.Timestamp.today().normalize()).dt.days
            m &= ~dd.between(0, 7)
        return m

    _fl, _fs = _fmask('long'), _fmask('short')
    _m_long, _m_short = _m_long & _fl, _m_short & _fs
    _BASES = ['Cup w/ handle', 'Cup', 'Flat base', 'VCP', 'Tight area', 'Double bottom', 'Base-on-base', 'Ascending base',
              'High tight flag', 'IPO base']               # v3 (8 Nov 2026): patterns added; v4 (9 Nov): Cup, HTF
    _BO_TYPES = _BASES + ['52-week high', '52-week low']  # v4: a first close above a 52-week high that stood >= 4 weeks
    # v4 (9 Nov 2026, Fabio's review of 13 names): bases only in stocks that have trended over the year (RS rating >= 70
    # long, <= 30 short): the choppy names (SKY, TDC, HPQ, EMBJ: RS 51-67) carried patterns but no setup
    _RS_BASE = 70
    _rsr = _num('rs_rating')
    _rs_l = (_rsr >= _RS_BASE) if 'rs_rating' in _sd.columns else pd.Series(True, index=_sd.index)
    _rs_s = (_rsr <= 100 - _RS_BASE) if 'rs_rating' in _sd.columns else pd.Series(True, index=_sd.index)
    _bt, _bst = _txt('base_type'), _txt('base_state')
    # bases v3 (8 Nov 2026): pattern / fault / correction filters of the Bases scans (widgets below; read here so the
    # counts on the scan buttons follow them, like the squeeze and earnings filters)
    _bpat = st.session_state.get('ms_bpat', 'All patterns')
    _bpat_m = pd.Series(True, index=_sd.index) if _bpat == 'All patterns' else _bt.eq(_bpat)
    _bo_st = _bst.str.startswith('Broke out')
    _bnf = (~(_txt('base_faults').str.len() > 0) | _txt('base_faults').isin(['None', 'nan'])) \
        if st.session_state.get('ms_bnofault') and 'base_faults' in _sd.columns else pd.Series(True, index=_sd.index)
    _bcorr = _bool('base_in_corr') if st.session_state.get('ms_bcorr') and 'base_in_corr' in _sd.columns \
        else pd.Series(True, index=_sd.index)
    # v4 (9 Nov 2026): Bases = live bases only (in the base or near the pivot); a base cleared in the last 5 sessions
    # moves to Breakouts (it is used up as a base)
    _q_lb = _m_long & _rs_l & _bt.isin(_BASES) & _bst.isin(['In base', 'Near pivot']) & _bpat_m & _bnf & _bcorr
    _q_lbo = _m_long & _rs_l & _bt.isin(_BO_TYPES) & _bo_st & _bpat_m & _bnf & _bcorr
    _r5, _e50, _sl50 = _num('ret_5d'), _num('ext_atr'), _num('sma50_slope5')
    if 'pb_setup' in _sd.columns:
        _pbs, _rls = _txt('pb_setup'), _txt('rally_setup')
    else:                                               # older scans: 50-day only (no 20-day SMA stored yet)
        _pbs = pd.Series(np.where((_r5 <= -2) & _e50.between(-1, 0.5) & (_sl50 > 0), 'Pullback to 50-day', ''),
                         index=_sd.index)
        _rls = pd.Series(np.where((_r5 >= 2) & _e50.between(-0.5, 1) & (_sl50 < 0), 'Rally to 50-day', ''),
                         index=_sd.index)
        _sd['pb_setup'], _sd['rally_setup'] = _pbs, _rls
    _q_lp = _m_long & (_pbs != '')
    _sbt, _sbs = _txt('sb_type'), _txt('sb_state')
    _sbpat = pd.Series(True, index=_sd.index) if _bpat == 'All patterns' else _sbt.eq(_bpat)
    _q_sb = _m_short & _rs_s & _sbt.isin(_BASES) & _sbs.isin(['In base', 'Near breakdown']) & _sbpat
    _q_sbd = _m_short & _rs_s & _sbt.isin(_BO_TYPES) & _sbs.str.startswith('Broke down') & _sbpat
    _q_sr = _m_short & (_rls != '')
    # 8 Nov 2026: Deep dip = a live trigger on the 200 or 250 SMA (Deep_Dip study rules): the 20 closes before all above
    # the SMA, then an undercut (low below, close back above) or a reclaim after 1-5 closes below, in the last 3
    # sessions, with no close back below and the stop (trigger close - 2 ATR(14), 12 Nov 2026; was ATR(10)) not hit. 'Watch' = 20 closes above
    # and now within 1 ATR above the SMA (no trigger yet). Deep rip = the mirror. Plus the 21-session slope of the
    # trigger SMA (select) and >= 25% above the 52-week low (long) / below the 52-week high (short).
    _dsl = None   # 9 Nov 2026: slope filter removed (audit v2: no measurable difference, within +-0.04R)
    _dwatch = st.session_state.get('ms_dipshow', _DIP_SHOW[0]) == _DIP_SHOW[1]
    _dsl_l, _dsl_s = _num('dd_slope21'), _num('dr_slope21')
    _sl_ok_l = pd.Series(True, index=_sd.index) if _dsl is None else ((_dsl_l >= _dsl) if _dsl > 0 else (_dsl_l > 0))
    _sl_ok_s = pd.Series(True, index=_sd.index) if _dsl is None else ((_dsl_s <= -_dsl) if _dsl > 0 else (_dsl_s < 0))
    # 8 Nov 2026 (audit v2, deep_dip): the edge decays with the entry delay (+0.09 / +0.06 / +0.00 / -0.03R at 0-3
    # sessions), so triggers are listed only today or yesterday; also applied here so older scans (max_days 3) follow.
    _fresh_l = pd.Series(True, index=_sd.index) if _dwatch else (_num('dd_days') <= 1)
    _fresh_s = pd.Series(True, index=_sd.index) if _dwatch else (_num('dr_days') <= 1)
    # 9 Nov 2026 (ETF rebound-window study): depth of the sell-off = close vs the 50-day in ATR(14), shown on every row;
    # optional filter. In the 13 Deep dip ETFs, below -3 ATR the next 20 sessions had a wider upside than the VIX implies
    # (Provisional); shallower stretches added nothing beyond the VIX. Not tested on single stocks.
    _DIP_DEPTH = ['Any depth', '2+ ATR below the 50-day', '3+ ATR below the 50-day']
    _ddep = st.session_state.get('ms_dipdepth', _DIP_DEPTH[0])
    _dep_ok = (pd.Series(True, index=_sd.index) if _ddep == _DIP_DEPTH[0]
               else _num('ext_atr') <= (-3 if _ddep == _DIP_DEPTH[2] else -2))
    _q_ld = _liq & _fl & _sl_ok_l & (_num('off_lo252') >= 25) & (_txt('dd_watch' if _dwatch else 'dd_trig') != '') & _fresh_l & _dep_ok
    _q_sd = _liq & _fs & _sl_ok_s & (_num('pct_52w') <= -0.25) & (_txt('dr_watch' if _dwatch else 'dr_trig') != '') & _fresh_s
    _heat = _num('heat_score').where(_liq)
    _hot_idx = _heat.where(_fl).dropna().sort_values(ascending=False).index[:50]
    _cold_idx = _heat.where(_fs).dropna().sort_values(ascending=True).index[:50]
    # 8.22.0 (13 Dec 2026, Fabio): All stocks = every scanned stock with 50-day average volume >= 500K (unknown passes),
    #    with or without a setup, plus the squeeze / earnings filters. No ADR% floor: calm leaders (REITs, water,
    #    insurers) fail ADR% >= 3 (Residential REITs 0 of 18, Water 2 of 12 on 11 Dec). Highest RS rating first.
    _q_uni = (_av.isna() | (_av >= 500_000)) & _fl

    _SCANS = {
        'L_all': ('Momentum list', int(_m_long.sum()), 'long',
                  'Every stock on the momentum list (held RS +1 or higher, above the 200-day, 50 > 200). Highest RS rating '
                  'first (v6.4: replaces All and Hot 50; the heat score had no return edge).'),
        'S_all': ('All', int(_m_short.sum()), 'short',
                  'Every stock on the short list (held RS −1 or lower, below the 200-day, 50 < 200). Coldest first.'),
        'L_bases': ('Bases', int(_q_lb.sum()), 'long',
                    'Momentum list stocks with RS rating 70+ in a live base (cup with handle, cup still forming, double '
                    'bottom, VCP, base-on-base, flat base, tight area, ascending base, high tight flag, IPO base): in the '
                    'base, or near the pivot = within 1.5 ATR below it. Not here: bases already cleared (see Breakouts), '
                    'falling channels, flags and pullbacks after a breakout. Sorted by state, then quality Q, then '
                    'distance to the pivot in ATR. Q = base quality checks, orange = faults (descriptive).'),
        'L_bo': ('Breakouts', int(_q_lbo.sum()), 'long',
                 'Momentum list stocks with RS rating 70+ that closed above a base pivot (or above a 52-week high that '
                 'stood 4+ weeks) in the last 5 sessions and are still above it. The base is used up: this is where the '
                 'move is now. Shows days since, breakout volume, where the breakout day closed in its range, the '
                 'distance above the pivot in ATR (more than 1.5 ATR = extended) and the next overhead pivot high. '
                 'Newest first. Descriptive: a mechanical breakout alone had no edge (Study B).'),
        'L_pb': ('Pullbacks', int(_q_lp.sum()), 'long',
                 'Momentum list stocks down 2% or more over 5 sessions, closing within −1 to +0.5 ATR of a rising '
                 '20- or 50-day SMA (Setup column: PB 20d / PB 50d). Hottest first.'),
        'L_dip': ('Deep dip', int(_q_ld.sum()), 'long',
                  ('Watch: any scanned stock whose last 20 closes were above the 200 or 250 SMA and that now closes within '
                   '1 ATR above it: no trigger yet. Closest first.') if _dwatch else
                  ('Triggers today or yesterday (Deep Dip study rules): the 20 closes before all above the 200 or 250 '
                   'SMA, then an UNDERCUT (low below, close back above) or a RECLAIM after 1-5 closes below (the study used 1-3; 5 gives a wider list). Still live: '
                   'no close back below since and the stop (trigger close − 2 ATR(14)) not hit. Any scanned stock, '
                   '≥ 25% above the 52-week low. Setup column: trigger, days ago, stop and 1R %, trigger-day RVOL, ↑21 = '
                   'back above the 21 EMA. Newest first. Evidence (stocks 2001-26, Tested, both eras): the setup frames entry, '
                   'stop and target; its return has come from the market state, not the pattern (no setup beat a random entry '
                   'in the same state). The MRS v8 card sets the size. '
                   'No short mirror: the Deep rip short lost money in the study (Tested: −0.40R per trade in SPY bear markets). '
                   'Depth chip = close vs the 50-day in ATR, the depth of the sell-off: teal at −3 ATR or deeper, where '
                   'the Deep dip ETFs had a wider upside over the next 20 sessions than the VIX implies (34% vs 24% for '
                   'a 5%+ gain; Provisional, ETFs only).')),
        'L_hot': ('Hot 50', len(_hot_idx), 'long',
                  'The 50 highest heat scores across all scanned stocks that pass the liquidity filter (any list): where '
                  'to look for setups. The list itself had no return edge (2009–26). Descriptive.'),
        'L_uni': ('All stocks', int(_q_uni.sum()), 'long',
                  'Every scanned stock with 50-day average volume of 500K or more, with or without a setup: to browse a '
                  'sector or an industry. No ADR% floor here, so calm names (REITs, utilities, insurers) are in. The Setups '
                  'column shows the setups a name is in. Highest RS rating first. Not a buy list.'),
        'S_bases': ('Bases', int(_q_sb.sum()), 'short',
                    'Short list stocks (held RS −1 or lower, below the 200-day, 50 < 200; RS rating 30 or lower) in a '
                    'live bear base: the same base rules upside down, under a pivot low. In the base, or within 1.5 ATR '
                    'above the breakdown level. Closest to the level first.'),
        'S_bd': ('Breakdowns', int(_q_sbd.sum()), 'short',
                 'Short list stocks (RS rating 30 or lower) that closed below a bear-base level (or a 52-week low that '
                 'stood 4+ weeks) in the last 5 sessions and are still below it. Newest first.'),
        'S_rally': ('Rallies', int(_q_sr.sum()), 'short',
                    'Short list stocks up 2% or more over 5 sessions, closing within −0.5 to +1 ATR of a falling '
                    '20- or 50-day SMA (Setup column: Rally 20d / 50d). Coldest first.'),
        'S_dip': ('Deep rip', int(_q_sd.sum()), 'short',
                  ('Watch: last 20 closes below the 200 or 250 SMA, now within 1 ATR below it.') if _dwatch else
                  ('Mirror of Deep dip: 20 closes below the 200 or 250 SMA, then a poke above and close back below, or a '
                   'close back below after 1-5 closes above, in the last 3 sessions; stop = trigger close + 2 ATR. '
                   '≥ 25% below the 52-week high. Caution: in the study the short mirror LOST money on stocks in every '
                   'MRS band, worst in a bear market (Tested: −0.40R per trade with a 2R target, CI −0.55 to −0.21).')),
        'S_cold': ('Cold 50', len(_cold_idx), 'short',
                   'The 50 lowest heat scores across all scanned stocks that pass the liquidity filter (any list). Low '
                   'heat alone is not a short signal: the coldest names did not lag the universe. Descriptive.'),
    }
    # 8 Nov 2026: Deep rip (short mirror lost money, Tested) and Cold 50 (coldest names did not lag) removed
    # v6.4 (14 Nov 2026): long scans in order of the evidence; Hot 50 merged into the momentum list; shorts folded
    _LONG_K, _SHORT_K = ['L_dip', 'L_pb', 'L_bases', 'L_bo', 'L_all', 'L_uni'], ['S_all', 'S_bases', 'S_bd', 'S_rally']
    for _k_rm in ('S_dip', 'S_cold', 'L_hot'):
        _SCANS.pop(_k_rm, None)
    # 8.22.0 (13 Dec 2026, Fabio): several scans at once, one side at a time. ms_sel = the chosen scans, in pill order; a
    #    stock is listed when it is in ANY of them (Setups column). All stocks stands alone: choosing it clears the
    #    setups, choosing a setup clears it. ms_scan (the first chosen) is kept for the single-scan code paths.
    _sel = [k for k in (st.session_state.get('ms_sel') or [st.session_state.get('ms_scan') or 'L_dip']) if k in _SCANS]
    if not _sel:
        _sel = ['L_dip']
    _sel = [k for k in _sel if _SCANS[k][2] == _SCANS[_sel[0]][2]]   # never long and short together
    st.session_state['ms_sel'], st.session_state['ms_scan'] = _sel, _sel[0]
    _fmt_scan = lambda k: f'{_SCANS[k][0]}  {_SCANS[k][1]}'

    def _pick(side):
        keys = _LONG_K if side == 'long' else _SHORT_K
        prev = [k for k in (st.session_state.get('ms_sel') or []) if k in keys]
        v = [k for k in keys if k in (st.session_state.get('ms_pick_' + side) or [])]     # pill order
        if 'L_uni' in v and len(v) > 1:
            v = ['L_uni'] if 'L_uni' not in prev else [k for k in v if k != 'L_uni']
        if not v:                                       # the last chosen one clicked again: keep it
            v = prev or [keys[0]]
        st.session_state['ms_sel'], st.session_state['ms_scan'] = v, v[0]
        st.session_state['ms_pick_' + side] = v
        st.session_state['ms_pick_' + ('short' if side == 'long' else 'long')] = []

    st.session_state['ms_pick_long'] = [k for k in _sel if k in _LONG_K]
    st.session_state['ms_pick_short'] = [k for k in _sel if k in _SHORT_K]
    _cur = _sel[0]
    _c1, _c2, _c5 = st.columns([2.4, 1.4, 0.9])
    _c3 = st.expander('More filters: squeeze, base faults, correction, depth, ETF basket', expanded=_show_all)   # v6.4
    if hasattr(st, 'pills'):
        with _c1:
            st.markdown(state_view.scan_strip_html(_v8), unsafe_allow_html=True)   # v8.1.0: how each scan did here
            st.pills('Long  ·  one or more (a stock shows if it is in any)', _LONG_K, format_func=_fmt_scan,
                     selection_mode='multi', key='ms_pick_long', help=scan_help.LONG_SCANS, on_change=_pick, args=('long',))
        with _c2:
            with st.expander('Short scans · tested (SB1): avoid in the dip window', expanded=(_cur in _SHORT_K) or _show_all):   # v8.1.0 label; not locked
                st.pills('Short  ·  one or more', _SHORT_K, format_func=_fmt_scan, selection_mode='multi',
                         key='ms_pick_short', help=scan_help.SHORT_SCANS, on_change=_pick, args=('short',))
    else:                                               # older Streamlit: one scan at a time
        with _c1:
            _one = st.radio('Scan', _LONG_K + _SHORT_K, format_func=lambda k: (
                'Long · ' if k in _LONG_K else 'Short · ') + _fmt_scan(k), horizontal=True,
                index=(_LONG_K + _SHORT_K).index(_cur))
            _sel = [_one]
            st.session_state['ms_sel'], st.session_state['ms_scan'] = _sel, _one
    _scan = _sel[0]
    _side = _SCANS[_scan][2]
    _SQ_OPTS = ['Any', 'In a squeeze (any level)', 'Mid or High compression', 'High compression only',
                'Squeeze started today', 'Squeeze fired today'] if _has_sqz else ['Any', 'In a squeeze (any level)']
    with _c3:
        _sq_f = st.selectbox('Squeeze', _SQ_OPTS, index=0, key='ms_sqz',
                             help=scan_help.SQUEEZE)
    with _c5:
        st.markdown('<div style="height:1.75rem;"></div>', unsafe_allow_html=True)
        _no_earn = st.checkbox('Hide earnings ≤ 7 days', value=False, key='ms_earn', help=scan_help.EARNINGS)
    # 8.12.0 (25 Nov 2026, Fabio): theme filter, any scan. Sectors and industry groups (several at once), leading
    #    sectors, industry role. Brings back the filters removed on 7 Nov (1bbada3). The counts are this scan's stocks.
    _mask = {'L_all': _m_long, 'S_all': _m_short, 'L_bases': _q_lb, 'L_pb': _q_lp, 'S_bases': _q_sb, 'S_rally': _q_sr,
             'L_bo': _q_lbo, 'S_bd': _q_sbd,
             'L_dip': _q_ld, 'S_dip': _q_sd, 'L_uni': _q_uni}
    _none = pd.Series(False, index=_sd.index)
    _m_sel = _none.copy()
    for _k_s in _sel:                                  # 8.22.0: any of the chosen scans
        _m_sel |= _mask.get(_k_s, _none)
    # 8.22.0: Setups column = every scan of this side the stock is in (same masks, before the theme filter)
    _SETUP_CODE = {'L_dip': 'DD', 'L_pb': 'PB', 'L_bases': 'BASE', 'L_bo': 'BO', 'L_all': 'MOM',
                   'S_all': 'SHORT', 'S_bases': 'BASE↓', 'S_bd': 'BD', 'S_rally': 'RALLY'}
    _sd['_setups'] = scan_view.setups_codes({_SETUP_CODE[k]: _mask[k] for k in (_LONG_K if _side == 'long' else _SHORT_K)
                                              if k in _SETUP_CODE and k in _mask}, _sd.index)
    _v_pre = _sd[_m_sel]
    _th_sec_n = theme_filter.sector_col(_v_pre, YF_TO_SECTOR).value_counts().to_dict()
    _th_ind_n = theme_filter.group_col(_v_pre).value_counts().to_dict()
    # 8.17.0: ETF basket = top-10 holdings of industry ETFs (opened from the sector table's momentum column)
    _th_etf_opts = (sorted(_hold_df['ETF'].dropna().astype(str).unique())
                    if _hold_df is not None and len(_hold_df) and 'ETF' in _hold_df.columns else [])
    _th_etf_nm = (dict(zip(_ind_df['ETF'], _ind_df['Industry']))
                  if _ind_df is not None and {'ETF', 'Industry'} <= set(_ind_df.columns) else {})
    _v_pre_tk = set(_v_pre['ticker'].astype(str).str.strip()) if 'ticker' in _v_pre.columns else set()
    _th_etf_n = {e: len(theme_filter.basket_tickers(_hold_df, [e]) & _v_pre_tk) for e in _th_etf_opts}
    if st.session_state.get('ms_th_etf'):
        st.session_state['ms_th_etf'] = [e for e in st.session_state['ms_th_etf'] if e in _th_etf_opts]
    _ph_n = ({o: int(scan_view.phase_mask(_v_pre, o).sum()) for o in scan_view.PHASE_OPTS[1:]} if _has_phase else {})
    _t0, _t1, _t4, _t2, _t3, _t5 = st.columns([1.5, 2.2, 1.6, 0.9, 1.4, 1.2])   # 8.19.0: + Phase
    with _t0:
        _th_sec = st.multiselect('Sector', theme_filter.sector_options(_sd, YF_TO_SECTOR), key='ms_th_sec',
                                 format_func=lambda s: f'{etf_names.plain(s)}  ·  {_th_sec_n.get(s, 0)}', placeholder='All sectors',
                                 help=scan_help.SECTOR)
    with _t1:
        _th_ind = st.multiselect('Industry group',
                                 theme_filter.industry_options(_sd, YF_TO_SECTOR, _th_sec,
                                                               st.session_state.get('ms_th_ind') or []),
                                 key='ms_th_ind', format_func=lambda g: f'{g}  ·  {_th_ind_n.get(g, 0)}',
                                 placeholder='All industry groups (type to search)',
                                 help=scan_help.INDUSTRY_GROUP)
    # 8.22.0 (Fabio): the 44 industries of the Leading / Laggards lists on the whole universe (industry_universe.py): the
    #    ETF's top-10 holdings plus scanned stocks whose own industry maps to it. Number = stocks of this scan in each.
    _i44_df = _ind_df if _ind_df is not None and {'ETF', 'Industry'} <= set(_ind_df.columns) else None
    if _i44_df is not None and 'Score' in _i44_df.columns:
        _i44_df = _i44_df.assign(_sc=pd.to_numeric(_i44_df['Score'], errors='coerce')).sort_values('_sc', ascending=False)
    _i44_opts = list(_i44_df['ETF'].astype(str)) if _i44_df is not None else []
    _i44_sc = (dict(zip(_i44_df['ETF'].astype(str), _i44_df['_sc'])) if _i44_df is not None and '_sc' in _i44_df.columns
               else {})
    _i44_mem = {e: industry_universe.members(_sd, _hold_df, [e]) for e in _i44_opts}
    _i44_n = {e: len(_i44_mem[e] & _v_pre_tk) for e in _i44_opts}
    _i44_nm = lambda e: f'{_th_etf_nm.get(e, e)} ({e})'
    if st.session_state.get('ms_th_i44'):
        st.session_state['ms_th_i44'] = [e for e in st.session_state['ms_th_i44'] if e in _i44_opts]
    with _t4:
        _th_i44 = st.multiselect('Industry (Leading / Laggards lists)', _i44_opts, key='ms_th_i44',
                                 format_func=lambda e: _i44_nm(e) + (f'  ·  {_i44_sc[e]:+.1f}' if pd.notna(_i44_sc.get(e))
                                                                     else '') + f'  ·  {_i44_n.get(e, 0)}',
                                 placeholder='All industries',
                                 help=scan_help.INDUSTRY_LISTS)
    _wtl_opts = where_to_look.options(_wtl_ls)
    if st.session_state.get('ms_wtl') not in _wtl_opts:
        st.session_state['ms_wtl'] = where_to_look.NONE
    with _c3:                                           # 8.23.0: a Where-to-look list on any scan
        _wtl_f = st.selectbox('Where-to-look list', _wtl_opts, index=0, key='ms_wtl',
                              format_func=lambda k: where_to_look.option_label(_wtl_ls, k), help=scan_help.WTL_LIST)
    with _c3:                                           # 8.22.0: moved here from the filter row
        _th_etf = st.multiselect('ETF basket (top 10)', _th_etf_opts, key='ms_th_etf',
                                 format_func=lambda e: f'{_th_etf_nm.get(e, e)} ({e})  ·  {_th_etf_n.get(e, 0)}',
                                 placeholder='All', help=scan_help.ETF_BASKET)
    with _t2:
        st.markdown('<div style="height:1.75rem;"></div>', unsafe_allow_html=True)
        _th_lead = st.checkbox('Leading sectors', value=False, key='ms_th_lead',
                               help=scan_help.LEADING_SECTORS)
    with _t3:
        _th_role = st.selectbox('Industry role', theme_filter.ROLE_OPTS, index=0, key='ms_th_role',
                                help=scan_help.ROLE)
    with _t5:                                           # 8.19.0: Phase filter, any scan
        _ph_f = st.selectbox('Phase', scan_view.PHASE_OPTS, index=0, key='ms_phase', disabled=not _has_phase,
                             format_func=lambda o: o if o == 'Any' else f'{o}  ·  {_ph_n.get(o, 0)}',
                             help=scan_help.PHASE + ('' if _has_phase else ' Arrives with the next nightly scan.'))
    if set(_sel) & {'L_bases', 'S_bases', 'L_bo', 'S_bd'}:   # bases v3 (8 Nov 2026): base quality filters; 8.22.0: any chosen
        _b0, _b1, _b2, _b3 = st.columns([1.2, 1.0, 1.3, 1.5])
        with _b0:
            st.selectbox('Pattern', ['All patterns'] + (_BO_TYPES if set(_sel) & {'L_bo', 'S_bd'} else _BASES), index=0,
                         key='ms_bpat',
                         help=scan_help.PATTERN)
        if set(_sel) & {'L_bases', 'L_bo'}:
            with _c3:
                st.markdown('<div style="height:1.75rem;"></div>', unsafe_allow_html=True)
                st.checkbox('Hide faulty bases', value=False, key='ms_bnofault',
                            help=scan_help.FAULTS)
            with _c3:
                st.checkbox('Base formed in a market correction', value=False, key='ms_bcorr',
                            help=scan_help.CORRECTION)
    if set(_sel) & {'L_dip', 'S_dip'}:                # 7 Nov 2026 (c): settings of the Deep dip / rip scans; 8.22.0: any chosen
        _d0, _d1, _d3 = st.columns([1.2, 1.0, 2.2])
        if 'L_dip' in _sel:
            with _c3:
                st.selectbox('Depth of the sell-off', _DIP_DEPTH, index=0, key='ms_dipdepth',
                             help=scan_help.DEPTH)
        with _d0:
            st.selectbox('Show', _DIP_SHOW, index=0, key='ms_dipshow',
                         help=scan_help.DIP_SHOW)
        if not _has_dip:
            with _d3:
                st.markdown('<div style="height:1.9rem;"></div><span style="font-size:0.75rem;color:#e3b48e;">'
                            'The triggers arrive with the next nightly scan: until then this list is empty.</span>',
                            unsafe_allow_html=True)
    # 8.22.0: one line for the chosen scans; with several, the counts and the overlap, each scan's rule in a fold
    _nm_sel = ' + '.join(_SCANS[k][0] for k in _sel)
    if len(_sel) == 1:
        _what = _html_mod.escape(_SCANS[_scan][3])
    else:
        _n_each = [int(_mask.get(k, _none).sum()) for k in _sel]
        _n_any = int(_m_sel.sum())
        _what = (f'<b style="color:#f3ece2;">{_n_any}</b> stocks in any of them ({" + ".join(str(n) for n in _n_each)}'
                 + (f'; {sum(_n_each) - _n_any} matches are a second scan on the same stock' if sum(_n_each) > _n_any else '')
                 + '). Listed scan by scan in the order of the buttons, each in its own order; the Setups column shows '
                 'every scan a stock is in.')
    st.markdown(f'<div style="font-size:0.72rem;color:#a89f95;margin:-4px 0 8px 0;">'
                f'<b style="color:{"#85cac5" if _side == "long" else "#f4a062"};">'
                f'{"LONG" if _side == "long" else "SHORT"} · {_html_mod.escape(_nm_sel)}</b> — {_what}'
                f' <span style="color:#6e675f;">Liquidity: 50-day volume ≥ 500K and ADR% ≥ 3 on every setup scan, volume only '
                f'on All stocks (momentum list {int(_m_long.sum())} of {_n_mom_all}, short list {int(_m_short.sum())} of '
                f'{_n_short_all}).{_liq_note}</span>'
                + ('' if 'short_list' in _sd.columns or _side == 'long' else
                   ' <span style="color:#e3b48e;">Bear bases and 20-day rallies arrive with the next nightly scan.</span>')
                + ('' if 'pb_setup' in _scan_df.columns or 'L_pb' not in _sel else
                   ' <span style="color:#e3b48e;">20-day pullbacks arrive with the next nightly scan (50-day only for now).</span>')
                + '</div>', unsafe_allow_html=True)
    if len(_sel) > 1:
        with st.expander('What each chosen scan selects'):
            st.markdown('<div style="font-size:0.72rem;color:#a89f95;line-height:1.55;">'
                        + '<br>'.join(f'<b style="color:#f3ece2;">{_html_mod.escape(_SCANS[k][0])}</b> — '
                                      f'{_html_mod.escape(_SCANS[k][3])}' for k in _sel) + '</div>', unsafe_allow_html=True)
    # v6.3 (13 Nov 2026): one context line from the Market context card (regime → SPY phase → setups), long scans only.
    #    Replaces the 10 Nov SPY-rule guide (base / breakout IN vs OUT), superseded by the S2 study.
    _cx = st.session_state.get('_ctx')
    if _cx and _cx[2] and _side == 'long':
        _rl = exposure_guide.risk_label(_v8.get('code'), _v8.get('f200')) if _v8 else None   # 8.8.0
        _cxh = context_card.scanner_hint(*_cx, label=_rl['label'] if _rl else None, col=_rl['col'] if _rl else None)
        if _cxh:
            st.markdown(f'<div style="font-size:0.76rem;color:#f3ece2;border-left:3px solid {_cxh[0]};padding:2px 8px;'
                        f'margin:-2px 0 8px 0;background:#0d0d0d;">{_html_mod.escape(_cxh[1])} '
                        f'Setups mark where the trade is wrong, not an edge: the state decides the outcome.'
                        f'</div>', unsafe_allow_html=True)

    # 8.22.0: the rows of every chosen scan; each stock sits in the block of the first chosen scan it is in
    _blk = pd.Series(np.nan, index=_sd.index)
    for _i_s, _k_s in enumerate(_sel):
        _blk = _blk.where(_blk.notna() | ~_mask.get(_k_s, _none), float(_i_s))
    _v = _sd[_m_sel].assign(_side=_side, _blk=_blk[_m_sel])   # squeeze / earnings / 200-day slope: in the masks
    # 8.22.0: ETF basket (top 10) and the list industries narrow by ticker; both chosen = names in both
    _tk_b = theme_filter.basket_tickers(_hold_df, _th_etf) if _th_etf else None
    _tk_i = set().union(*[_i44_mem.get(e, set()) for e in _th_i44]) if _th_i44 else None
    _tk_th = _tk_b if _tk_i is None else (_tk_i if _tk_b is None else _tk_b & _tk_i)
    _i44_lbl = [_i44_nm(e) for e in (_th_i44 or [])]
    if theme_filter.is_active(_th_sec, _th_ind, _th_lead, _th_role, _th_etf, _th_i44):      # 8.12.0: theme filter
        _n_pre = len(_v)
        _v = theme_filter.apply(_v, _th_sec, _th_ind, _th_lead, _th_role, _sec_score, YF_TO_SECTOR, _leader_hold,
                                tickers=_tk_th)
        st.markdown(f'<div style="font-size:0.72rem;color:#a89f95;margin:-4px 0 8px 0;">'
                    f'<b style="color:#e3b48e;">THEME</b> · '
                    f'{_html_mod.escape(theme_filter.summary(_th_sec, _th_ind, _th_lead, _th_role, etfs=_th_etf, inds44=_i44_lbl))}: '
                    f'<b style="color:#f3ece2;">{len(_v)}</b> of {_n_pre} stocks in this scan. '
                    f'<span style="color:#6e675f;">A theme narrows where to look; it is not a tested edge. '
                    f'Descriptive.</span></div>', unsafe_allow_html=True)
    _wtl_rank = where_to_look.rank_map(_wtl_ls, _wtl_f) if _wtl_f != where_to_look.NONE else {}
    if _wtl_f != where_to_look.NONE:                   # 8.23.0: Where-to-look list (after the theme filter)
        _n_pre_w = len(_v)
        _v = _v[_v['ticker'].astype(str).str.strip().isin(_wtl_rank)]
        _wtl_hid = len(_wtl_rank) - len(_v)
        st.markdown(f'<div style="font-size:0.72rem;color:#a89f95;margin:-4px 0 8px 0;">'
                    f'<b style="color:#e3b48e;">WHERE TO LOOK</b> · {_html_mod.escape(where_to_look.TITLES.get(_wtl_f, _wtl_f))}: '
                    f'<b style="color:#f3ece2;">{len(_v)}</b> of {_n_pre_w} stocks in this scan, in the list\'s order'
                    + (f' ({_wtl_hid} of the list\'s {len(_wtl_rank)} not in this scan or hidden by a filter)' if _wtl_hid > 0 else '')
                    + '. <span style="color:#6e675f;">Where to look, not a signal. Descriptive (the pocket line in the DIP '
                    'ZONE: Tested).</span></div>', unsafe_allow_html=True)
    if _has_phase and _ph_f != 'Any':                  # 8.19.0: Phase filter (after the theme filter)
        _n_pre_ph = len(_v)
        _v = _v[scan_view.phase_mask(_v, _ph_f)]
        st.markdown(f'<div style="font-size:0.72rem;color:#a89f95;margin:-4px 0 8px 0;">'
                    f'<b style="color:#e3b48e;">PHASE</b> · {_html_mod.escape(_ph_f)}: '
                    f'<b style="color:#f3ece2;">{len(_v)}</b> of {_n_pre_ph} stocks in this scan. '
                    f'<span style="color:#6e675f;">Sorts charts; not a tested edge. Descriptive.</span></div>',
                    unsafe_allow_html=True)
    def _sort_scan(_v, _scan):
        """8.22.0: one scan's order (unchanged rules), so several chosen scans keep theirs block by block."""
        _hv = pd.to_numeric(_v['heat_score'], errors='coerce') if 'heat_score' in _v.columns else pd.Series(0, index=_v.index)
        if _scan in ('L_dip', 'S_dip'):
            _lg = _scan == 'L_dip'
            _vn = lambda c: (pd.to_numeric(_v[c], errors='coerce') if c in _v.columns    # scans before the new columns
                             else pd.Series(np.nan, index=_v.index))
            _p = 'dd' if _lg else 'dr'
            _v = _v.assign(_spy_ext=st.session_state.get('_spy_ext_atr'))   # 9 Nov 2026: market context for the depth chip
            if _dwatch:
                _v = _v.assign(_dd_mode='watch', _k=_vn(f'{_p}_watch_atr')).sort_values('_k', na_position='last')
            else:
                _v = _v.assign(_dd_mode='trig', _k=_vn(f'{_p}_days') * 1000 - _vn(f'{_p}_rvol').fillna(0)) \
                       .sort_values('_k', na_position='last')
        elif _scan == 'L_bases':
            _rk = pd.to_numeric(_v['base_state'].map({'Near pivot': 2, 'In base': 1}), errors='coerce').fillna(0)   # 8 Nov: numeric even when the filters leave 0 rows (empty str dtype)
            _bq = pd.to_numeric(_v['base_q'], errors='coerce').fillna(0) if 'base_q' in _v.columns else 0   # 8 Nov: quality next
            _bda = (pd.to_numeric(_v['base_dist_atr'], errors='coerce') if 'base_dist_atr' in _v.columns
                    else pd.to_numeric(_v['base_dist_pct'], errors='coerce') * 30).fillna(-99)    # v4: distance in ATR
            _v = _v.assign(_k=_rk * 1000 + _bq * 20 + _bda.clip(-19, 0)).sort_values('_k', ascending=False)
        elif _scan in ('L_bo', 'S_bd'):                     # v4: newest breakout first, then the least extended
            _dsc = pd.to_numeric(_v['base_days_since_bo' if _scan == 'L_bo' else 'sb_days_since'], errors='coerce').fillna(9)
            _ext = pd.to_numeric(_v['base_dist_atr' if _scan == 'L_bo' else 'sb_dist_atr'], errors='coerce') \
                if ('base_dist_atr' if _scan == 'L_bo' else 'sb_dist_atr') in _v.columns else pd.Series(0, index=_v.index)
            _v = _v.assign(_k=_dsc * 100 + _ext.abs().fillna(9).clip(0, 99)).sort_values('_k', ascending=True)
        elif _scan == 'S_bases':
            _rk = pd.to_numeric(_v['sb_state'].map({'Near breakdown': 2, 'In base': 1}), errors='coerce').fillna(0)
            _v = _v.assign(_k=_rk * 1000 - pd.to_numeric(_v['sb_dist_pct'], errors='coerce').fillna(9) * 100) \
                   .sort_values('_k', ascending=False)
        elif _scan in ('L_all', 'L_uni'):                   # v6.4: highest RS rating first (8.22.0: All stocks too)
            _v = _v.assign(_k=pd.to_numeric(_v['rs_rating'], errors='coerce') if 'rs_rating' in _v.columns else _hv) \
                   .sort_values('_k', ascending=False, na_position='last')
        elif _scan in ('S_rally', 'S_cold', 'S_all'):
            _v = _v.assign(_k=_hv).sort_values('_k', ascending=True, na_position='last')
        else:
            _v = _v.assign(_k=_hv).sort_values('_k', ascending=False, na_position='last')
        return _v

    if len(_sel) == 1:
        _v = _sort_scan(_v, _scan)
    elif len(_v):
        _v = pd.concat([_sort_scan(_v[_v['_blk'] == float(_i_s)], _k_s) for _i_s, _k_s in enumerate(_sel)])
    if _wtl_rank and len(_v):                           # 8.23.0: a Where-to-look list keeps its own order
        _v = _v.assign(_wr=_v['ticker'].astype(str).str.strip().map(_wtl_rank)).sort_values('_wr', kind='stable')

    if _v.empty:
        st.info('No stocks match the selected filters.')
    else:
        _shown = _v.head(600).assign(_chase=st.session_state.get('_ctx_chase', False))   # v6.3: breakout 'chasing' tag
        _cols = None   # 8.7.2 (19 Nov 2026, Fabio): all columns by default (22 from 8.19.0); the More columns switch is gone
        _scan_table_and_chart(scan_view.build_html(_shown, _sec_label, _sec_score, _leader_hold, YF_TO_SECTOR,
                                                   clickable=True, cols=_cols),
                              list(_shown['ticker'].astype(str)), min(760, 64 + 32 * len(_shown)))
        # 8.13.0 (26 Nov 2026, Fabio): the list as shown (scan + theme filter, table order) as a TradingView watchlist
        _tv_lbl = _nm_sel + (' · ' + theme_filter.summary(_th_sec, _th_ind, _th_lead, _th_role, etfs=_th_etf, inds44=_i44_lbl)
                             if theme_filter.is_active(_th_sec, _th_ind, _th_lead, _th_role, _th_etf, _th_i44) else '')
        if _wtl_f != where_to_look.NONE:               # 8.23.0
            _tv_lbl += ' · ' + where_to_look.TITLES.get(_wtl_f, _wtl_f)
        _tv_txt = tv_export.tv_text(_shown['ticker'], f'{_tv_lbl} {date.today():%d %b}')
        if _tv_txt:
            st.download_button(f'Export to TradingView · {_nm_sel} ({len(_shown)} names, .txt)', _tv_txt,
                               file_name=tv_export.file_name(_tv_lbl, date.today().isoformat()), mime='text/plain',
                               key='scan_tv', help='TradingView: watchlist menu → Import list. The list as shown above, in '
                                                   'the table\'s order, with the theme filter applied; one section named '
                                                   'after the scan and the date.')
        with st.expander('How to read the columns'):   # v6.4: folded
            st.markdown(
                '<div style="font-size:0.70rem;color:#9b958f;line-height:1.55;">'
                f'{len(_v)} stocks{" (first 600 shown)" if len(_v) > 600 else ""}. Click a header to sort. '
                'Momentum list = held RS score +1 or higher (beats SPY on 1Y / 6M / 3M, label held 3 sessions) AND close above the '
                '200-day SMA AND 50-day above 200-day. Growth = STRICT ≥ 25% EPS and revenue growth, RELAXED ≥ 20% / 15% '
                '(fundamentals are fetched only for stocks above their 50-day SMA, within 20% of the 52-week high). '
                'Ext vs SMA50 = (close − SMA50) / ATR(14): Deep below ≤ −3, Below ≤ −1, Just below ≤ 0, Near ≤ +0.5, '
                'Above ≤ +5, Far above beyond (Above is a trend state, not a reversal warning: the next month\'s left tail was '
                'no larger than near the SMA in stocks and ETFs; what changes is the upside, narrower by about 4–5 pp, and the '
                'stop under the SMA50, which is far away: size down; audit v2, 8 Nov 2026). '
                'Setups (8.22.0) = the scans of this side the stock is in, with their rules (liquidity: 50-day volume ≥ 500K '
                'and ADR% ≥ 3; pullbacks, bases and breakouts also need the momentum list): a calm stock can show a pattern '
                'in the Setup column (e.g. PB 20d) without being in the Pullbacks scan. '
                'Phase (8.19.0) = At highs: a new 52-week closing high within the last 20 sessions, close ≥ 4% above the '
                '50-day SMA, 50-day above the 200-day; 60-day lows: a new 60-session closing low within the last 20 '
                'sessions, close ≥ 5% below the 50-day. These two conditions matched chart reads on blind charts (9 of 9 '
                'and 7 of 10, small samples); they sort charts, not a tested edge. A name can show At highs while well '
                'off a high made a few sessions ago: read it with % 52W Hi. '
                'Momentum = 50-day SMA slope over 5 sessions: Weak ≤ −0.5%, Falling ≤ 0, '
                'Building ≤ +0.5 (Fading if it came down from above +0.5 in the last 11 sessions), Persistent above. '
                '5-day: dip ≤ −2%, pullback ≤ −3%, sharp ≤ −4%. Setup: PB 20d / 50d = pullback to a rising SMA (long), '
                'Rally 20d / 50d = rally to a falling SMA (short). Base / pivot: pattern, weeks, distance to the pivot in '
                'ATR(14) (near = within 1.5 ATR), pivot, quality Q and faults; on Breakouts: days since, breakout volume, '
                'close location of the breakout day, ATR above the pivot (orange beyond 1.5 = extended) and the next '
                'overhead pivot high. On the short scans = bear base (↓) and the breakdown level. Earnings in orange = within 7 days. '
                'Squeeze = Bollinger inside Keltner on daily bars: Bollinger (20, 2.0) inside Keltner (SMA 20 ± k × average true range 20), '
                'High k = 1.0, Mid 1.5, Low 2.0; days = consecutive sessions in a squeeze; Fired ↑/↓ = out of the squeeze today, '
                'by momentum sign; the square is the momentum colour (aqua &gt; 0 rising, blue &gt; 0 falling, red &lt; 0 falling, yellow &lt; 0 rising). '
                + market_state.ev('Descriptive') + ' The momentum rules come from the industry study and the literature; the '
                'Ext·Mom table under the chart shows the selected stock\'s own history (up to 10 years) and a pooled stock panel, '
                'like the TradingView indicator. Where to start the chart work, not a buy signal.'
                '</div>', unsafe_allow_html=True)
    pass   # 8 Nov 2026: industry-groups expander removed (duplicate of the sector/industry table); _industry_groups_panel kept
else:
    st.info('No scanner results yet. The scanner runs nightly at 10 PM UTC (Mon–Fri) via GitHub Actions.')

st.divider()




# Risk dial expander removed 8 Nov 2026: it repeated the band odds of the decision strip and the Risk today panel.

# ══════════════════════════════════════════════════════════════════════════════
# WHY THE MODEL SAYS THIS (diagnostics, in tabs)
# ══════════════════════════════════════════════════════════════════════════════
if st.toggle('Retired MRS v6 score: components, history, put/call (reference only)', value=False):   # v8.2.0: retired, off
    st.markdown('<div class="section-header" style="margin-top:10px;">Why the model says this</div>', unsafe_allow_html=True)
    _t_comp, _t_hist, _t_ch, _t_pc = st.tabs(['Score components & states', 'MRS, SPX and VIX history', 'Component history', 'Put/call context'])
    with _t_comp:
        # ══════════════════════════════════════════════════════════════════════════════
        # TWO-COLUMN LAYOUT
        # ══════════════════════════════════════════════════════════════════════════════
        left, right = st.columns([1.4, 1], gap='large')

        with left:
            if _preview_active:
                st.markdown(
                    '<div style="background:rgba(161,98,7,0.15);border:1px solid #e3b48e;border-radius:6px;'
                    'padding:7px 12px;margin-bottom:8px;font-size:0.78rem;color:#e3b48e;">'
                    '📥 Showing today\'s submitted inputs — CSV update pending (~90 sec, then Refresh Data)'
                    '</div>',
                    unsafe_allow_html=True
                )
            st.markdown('<div class="section-header">Component Breakdown</div>', unsafe_allow_html=True)
            COMP_DEF = [
                ('VIX',        'vix_phi',  'vix_score',  'vix_state',   'vix',        'vix'),
                ('Extension',  'ext_phi',  'ext_score',  'ext_state',   'ext_raw',    'ext'),
                ('Momentum',   'mom_phi',  'mom_score',  'mom_state',   'mom_raw',    'mom'),
                ('ADL Trend',  'adl_phi',  'adl_score',  'adl_state',   'adl_level',  'adl'),
                ('B20%',       'b20_phi',  'b20_score',  'b20_state',   'b20_pct',    'b20'),
                ('PC Ratio',   None,       'pc_score',   'pc_state',    'pc_sma10',   'pc'),
                ('SKEW',       'skew_phi', 'skew_score', 'skew_state',  'skew',       'skew'),
                ('Zero Gamma', None,       'gamma_score','gamma_state', 'zero_gamma', 'gamma'),
                ('Volume',     None,       'vol_score',  'vol_state',   'volume',     'vol'),
            ]

            # Compute volume vs 20d average for display
            vol_vs_20d = '—'
            if 'volume' in hist.columns:
                vol_series = hist['volume'].astype(float)
                vol_20d_avg = vol_series.rolling(20, min_periods=1).mean()
                if len(vol_series) > 0 and len(vol_20d_avg) > 0:
                    last_vol = vol_series.iloc[-1]
                    last_avg = vol_20d_avg.iloc[-1]
                    if not np.isnan(last_vol) and not np.isnan(last_avg) and last_avg > 0:
                        pct_diff = (last_vol / last_avg - 1) * 100
                        vol_vs_20d = f'vs 20d: {pct_diff:+.0f}%'

            rows = []
            _contrib_total = 0.0
            for name, phi_key, sc_key, st_key, raw_key, w_key in COMP_DEF:
                phi_v = last.get(phi_key, np.nan) if phi_key else np.nan
                sc_v  = last.get(sc_key, np.nan)
                st_v  = last.get(st_key, '—') or '—'
                raw_v = last.get(raw_key, np.nan)
                try: phi_f = f'{float(phi_v):.3f}' if not np.isnan(float(phi_v)) else '—'
                except: phi_f = '—'
                _w = pipeline.COMPONENT_WEIGHTS[w_key]
                try:
                    sc_float = float(sc_v)
                    sc_f = f'{sc_float:+.2f}' if not np.isnan(sc_float) else '—'
                    ct_f = f'{sc_float * _w:+.2f}' if not np.isnan(sc_float) else '—'
                    if not np.isnan(sc_float):
                        _contrib_total += sc_float * _w
                except:
                    sc_f = '—'
                    ct_f = '—'
                try:
                    raw_float = float(raw_v)
                    if np.isnan(raw_float):
                        raw_f = '—'
                    elif name == 'Volume':
                        raw_f = f'{raw_float/1e6:.1f}M'  # Format volume in millions
                    elif name in ('Extension', 'Momentum'):
                        raw_f = f'{raw_float*100:+.2f}%'  # % above SMA50 / 5-day % change of SMA50
                    else:
                        raw_f = f'{raw_float:,.2f}'
                except:
                    raw_f = '—'
                # Fix state display for NaN
                if st_v == 'nan' or (isinstance(st_v, float) and np.isnan(st_v)):
                    st_v = '—'
                # Special handling for Volume state - show vs 20d avg
                if name == 'Volume':
                    st_v = f'{st_v} · {vol_vs_20d} · info only'
                rows.append({'Component': name, 'Raw Value': raw_f,
                             'Phi': phi_f, 'State': str(st_v), 'Score': sc_f,
                             'Weight': f'×{_w:.2f}', 'Contribution': ct_f})
            rows.append({'Component': 'MRS composite', 'Raw Value': '', 'Phi': '', 'State': reg,
                         'Score': '', 'Weight': '', 'Contribution': f'{_contrib_total:+.2f}'})
            df_comp = pd.DataFrame(rows)
            def color_score(val):
                try:
                    v = float(val)
                    if v > 0: return 'color: #85cac5; font-weight: 700'
                    if v < 0: return 'color: #f4a062; font-weight: 700'
                    return 'color: #9b958f'
                except:
                    return ''
            styled = df_comp.style.map(color_score, subset=['Score', 'Contribution'])
            st.dataframe(styled, use_container_width=True, hide_index=True)
            st.markdown("""
            <div style="font-size:0.72rem;color:#9b958f;margin-top:4px;">
            Phi = percentile rank over rolling 756-session window (3 years).
            Score = component state score (positive = calmer, negative = wider swings) ·
            Weight = MRS v4.0 weight: VIX is the anchor (scored continuously from its Phi and
            carrying the scale offset), Extension / Momentum / PC / SKEW / Breadth are an equal-weighted
            context block, ADL and B20 share the Breadth weight, Volume is information only ·
            Contribution = Score × Weight; contributions sum to the MRS composite (v8 study).
            </div>
            """, unsafe_allow_html=True)

        with right:
            st.markdown('<div class="section-header">VIX Lifecycle State</div>', unsafe_allow_html=True)
            vix_phi   = last.get('vix_phi', np.nan)
            trig_days = float(last.get('trigger_days', 0) or 0)
            try: vix_phi_f = float(vix_phi)
            except: vix_phi_f = np.nan

            if not np.isnan(vix_phi_f) and vix_phi_f < 0.30:
                vix_row_cls = 'safe-row'
                vix_txt = (f'<span style="color:#85cac5">●</span> LOW VIX — VIX Phi = {vix_phi_f:.3f}. Calmest swings historically: large-move '
                           f'rate about half the all-sessions rate (0.49x at 10 sessions, 2008–2026). '
                           f'Calm bases can break — watch the context components.')
            elif not np.isnan(vix_phi_f) and vix_phi_f > 0.70:
                vix_row_cls = 'hazard-row'
                vix_txt = (f'<span style="color:#f4a062">●</span> HIGH VIX — VIX Phi = {vix_phi_f:.3f}. Widest two-sided swings: large-move '
                           f'rate 1.3–2x the all-sessions rate (High / Stress, 2008–2026). Both tails are wide.')
            elif not np.isnan(vix_phi_f):
                vix_row_cls = 'neutral-row'
                vix_txt = f'<span style="color:#e3b48e">●</span> MID RANGE — VIX Phi = {vix_phi_f:.3f}. Swings near to slightly below average.'
            else:
                vix_row_cls = 'neutral-row'
                vix_txt = '<span style="color:#a89f95">●</span> VIX Phi: no data'

            st.markdown(f'<div class="{vix_row_cls}">{vix_txt}</div>', unsafe_allow_html=True)

            if trig_days > 0:
                days_left = int(7 - trig_days)
                st.markdown(f'<div class="neutral-row"><span style="color:#a89f95">●</span> Compression exit — day {int(trig_days)} of 7 '
                            f'({days_left}d left). Reference only: the earlier suppression effect did not '
                            f'replicate in the v8 re-test (0.86x large-move rate, not significant).</div>',
                            unsafe_allow_html=True)

            st.markdown('<div class="section-header" style="margin-top:16px;">Zero Gamma Position</div>',
                        unsafe_allow_html=True)
            try:
                spx_v = float(last.get('spx', np.nan))
                zg_v  = float(last.get('zero_gamma', np.nan))
                if not np.isnan(spx_v) and not np.isnan(zg_v) and zg_v > 0:
                    dist_pct = (spx_v - zg_v) / spx_v * 100
                    if dist_pct > 0.25:
                        gcls = 'safe-row'
                        gtxt = f'<span style="color:#85cac5">●</span> SPX {spx_v:,.0f} is {dist_pct:.1f}% ABOVE zero-gamma ({zg_v:,.0f}). Dealers long gamma — dampening environment.'
                    elif dist_pct > -0.25:
                        gcls = 'neutral-row'
                        gtxt = f'<span style="color:#e3b48e">●</span> SPX {spx_v:,.0f} is NEAR zero-gamma ({zg_v:,.0f}, {dist_pct:+.1f}%). Transition zone — regime could flip.'
                    else:
                        gcls = 'hazard-row'
                        gtxt = f'<span style="color:#f4a062">●</span> SPX {spx_v:,.0f} is {abs(dist_pct):.1f}% BELOW zero-gamma ({zg_v:,.0f}). Dealers short gamma — amplifying moves.'
                    st.markdown(f'<div class="{gcls}">{gtxt}</div>', unsafe_allow_html=True)
                else:
                    zg_only = float(last.get('zero_gamma', np.nan))
                    if not np.isnan(zg_only) and zg_only > 0:
                        st.markdown(f'<div class="neutral-row"><span style="color:#a89f95">●</span> Zero Gamma level: <b>{zg_only:,.0f}</b> — SPX close pending</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="neutral-row"><span style="color:#a89f95">●</span> Zero Gamma: no data today</div>', unsafe_allow_html=True)
            except:
                try:
                    zg_only = float(last.get('zero_gamma', np.nan))
                    if not np.isnan(zg_only) and zg_only > 0:
                        st.markdown(f'<div class="neutral-row"><span style="color:#a89f95">●</span> Zero Gamma level: <b>{zg_only:,.0f}</b> — SPX close pending</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="neutral-row"><span style="color:#a89f95">●</span> Zero Gamma: no data today</div>', unsafe_allow_html=True)
                except:
                    st.markdown('<div class="neutral-row"><span style="color:#a89f95">●</span> Zero Gamma: no data today</div>', unsafe_allow_html=True)

            # ── Signal quality (8 Nov 2026: moved here from the decision strip; Recovery Signal removed, untested and
            #    overlapping REBOUND WINDOW in the Risk today panel. See studies/_framework/MRS_Evidence_Audit_v2.md) ──
            st.markdown('<div class="section-header" style="margin-top:16px;">Signal quality (breadth confirmation)</div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="neutral-row"><span style="font-weight:700;color:{sq_col};">● {sq_lbl}</span><br>'
                        f'<span style="font-size:0.82rem;color:#a89f95;">{_html_mod.escape(str(sq_desc))}</span><br>'
                        '<span style="font-size:0.72rem;color:#6e675f;">Not tested: whether breadth confirmation changes the '
                        'band\'s forward odds is an open study. Context only.</span></div>', unsafe_allow_html=True)

    with _t_hist:
        # ══════════════════════════════════════════════════════════════════════════════
        # CHARTS
        # ══════════════════════════════════════════════════════════════════════════════
        hist90  = hist.dropna(subset=['mrs_score']).tail(90).copy()
        hist90['date'] = pd.to_datetime(hist90['date'])
        x_min   = hist.tail(90)['date'].min()
        x_max   = hist.tail(90)['date'].max()
        x_range = [x_min, x_max]

        VLINE_STYLE = dict(line_dash='dot', line_color='rgba(227,180,142,0.6)', line_width=1.5)
        LAYOUT_BASE = dict(
            template='plotly_dark+atn',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            xaxis=dict(showgrid=False, tickformat='%b %d', tickfont_size=11, range=x_range),
        )

        # ── 1. 90-Day MRS History ─────────────────────────────────────────────────────
        st.markdown('<div class="section-header">90-Day MRS History</div>', unsafe_allow_html=True)

        fig = go.Figure()
        band_defs = [
            (1.5,  5.0,  'rgba(26,127,55,0.12)',  'RISK-ON'),
            (0.5,  1.5,  'rgba(87,166,107,0.10)', 'MILD RISK-ON'),
            (-0.5, 0.5,  'rgba(155,149,143,0.08)','NEUTRAL'),
            (-1.5, -0.5, 'rgba(217,119,6,0.10)',  'MILD RISK-OFF'),
            (-5.0, -1.5, 'rgba(185,28,28,0.12)',  'RISK-OFF'),
        ]
        _ylo = min(-4.5, float(hist90['mrs_score'].min()) - 0.5) if len(hist90) else -4.5
        _yhi = max(4.5, float(hist90['mrs_score'].max()) + 0.5) if len(hist90) else 4.5
        band_defs[0] = (1.5, 12.0, band_defs[0][2], band_defs[0][3])
        band_defs[-1] = (-12.0, -1.5, band_defs[-1][2], band_defs[-1][3])
        for y0, y1, fill, label in band_defs:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=fill, line_width=0)
            fig.add_annotation(
                x=1.01, xref='paper',
                y=(max(y0, _ylo) + min(y1, _yhi)) / 2, yref='y',
                text=label, showarrow=False,
                font=dict(size=9, color='#9b958f'),
                xanchor='left',
            )

        fig.add_trace(go.Scatter(
            x=hist90['date'], y=hist90['mrs_score'],
            mode='lines+markers', name='MRS',
            line=dict(color='#e8dccb', width=2.5),
            marker=dict(size=4, color='#e8dccb'),
            hovertemplate='<b>%{x|%b %d}</b><br>MRS: %{y:+.2f}<extra></extra>',
        ))
        fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.25)', line_width=1)
        fig.add_shape(type='line', x0=last_dt_str, x1=last_dt_str, y0=_ylo, y1=_yhi,
                      line=dict(dash='dot', color='rgba(227,180,142,0.6)', width=1.5))
        fig.add_annotation(x=last_dt_str, y=_yhi - 0.3, text='Today', showarrow=False,
                           font=dict(size=10, color='#e3b48e'), xanchor='left')
        fig.update_layout(**LAYOUT_BASE,
            margin=dict(l=10, r=130, t=10, b=30), height=300,
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.06)',
                       tickformat='+.1f', range=[_ylo, _yhi], tickfont_size=11),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── 2. SPX Close + Zero Gamma line ────────────────────────────────────────────
        st.markdown('<div class="section-header" style="margin-top:0; margin-bottom:4px;">SPX Close</div>',
                    unsafe_allow_html=True)

        hist90_spx       = hist.tail(90).copy()
        hist90_spx_valid = hist90_spx.dropna(subset=['spx'])

        if len(hist90_spx_valid) > 0:
            spx_min = hist90_spx_valid['spx'].min()
            spx_max = hist90_spx_valid['spx'].max()
            spx_pad = (spx_max - spx_min) * 0.10
            zg_val = np.nan
            try:
                zg_val = float(last.get('zero_gamma', np.nan))
            except:
                pass
            if not np.isnan(zg_val):
                spx_min = min(spx_min, zg_val)
                spx_max = max(spx_max, zg_val)

            fig_spx = go.Figure()
            fig_spx.add_trace(go.Scatter(
                x=hist90_spx['date'],
                y=hist90_spx['spx'],
                mode='lines', name='SPX',
                line=dict(color='#9b958f', width=2),
                hovertemplate='<b>%{x|%b %d}</b><br>SPX: %{y:,.0f}<extra></extra>',
            ))
            if not np.isnan(zg_val):
                fig_spx.add_hline(
                    y=zg_val,
                    line_dash='dash',
                    line_color='rgba(227,180,142,0.55)',
                    line_width=1.2,
                    annotation_text=f'Zero γ {zg_val:,.0f}',
                    annotation_position='right',
                    annotation_font_color='#e3b48e',
                    annotation_font_size=10,
                )
            fig_spx.add_shape(type='line', x0=last_dt_str, x1=last_dt_str, y0=0, y1=1, yref='paper',
                          line=dict(dash='dot', color='rgba(227,180,142,0.6)', width=1.5))
            fig_spx.update_layout(**LAYOUT_BASE,
                margin=dict(l=10, r=130, t=4, b=30), height=180,
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.06)',
                           tickformat=',.0f', tickfont_size=11,
                           range=[spx_min - spx_pad, spx_max + spx_pad]),
            )
            st.plotly_chart(fig_spx, use_container_width=True)

        # ── 3. VIX State panel ────────────────────────────────────────────────────────
        st.markdown('<div class="section-header" style="margin-top:0; margin-bottom:4px;">VIX State</div>',
                    unsafe_allow_html=True)

        hist90_vix       = hist.tail(90).copy()
        hist90_vix_valid = hist90_vix.dropna(subset=['vix'])

        if len(hist90_vix_valid) > 0:
            vix_min = hist90_vix_valid['vix'].min()
            vix_max = hist90_vix_valid['vix'].max()
            vix_pad = (vix_max - vix_min) * 0.12

            fig_vix = go.Figure()
            if 'vix_phi' in hist90_vix_valid.columns:
                def _vix_state(phi):
                    try:
                        p = float(phi)
                        if p < 0.30: return 'compression'
                        if p > 0.70: return 'spike'
                        return 'mid'
                    except:
                        return 'mid'
                hist90_vix_valid = hist90_vix_valid.copy()
                hist90_vix_valid['vstate'] = hist90_vix_valid['vix_phi'].apply(_vix_state)
                STATE_COLORS = {
                    'compression': 'rgba(244,160,98,0.18)',
                    'spike':       'rgba(227,180,142,0.14)',
                    'mid':         'rgba(133,202,197,0.07)',
                }
                for state, grp in groupby(hist90_vix_valid.itertuples(index=False), key=lambda r: r.vstate):
                    rows = list(grp)
                    d0 = pd.Timestamp(rows[0].date)
                    d1 = pd.Timestamp(rows[-1].date)
                    fig_vix.add_vrect(x0=d0, x1=d1, fillcolor=STATE_COLORS[state], line_width=0)

            fig_vix.add_trace(go.Scatter(
                x=hist90_vix['date'],
                y=hist90_vix['vix'],
                mode='lines', name='VIX',
                line=dict(color='#9b958f', width=2),
                hovertemplate='<b>%{x|%b %d}</b><br>VIX: %{y:.2f}<extra></extra>',
            ))
            fig_vix.add_hline(y=20, line_dash='dot',
                              line_color='rgba(255,255,255,0.20)', line_width=1,
                              annotation_text='20', annotation_position='right',
                              annotation_font_color='#9b958f', annotation_font_size=10)
            fig_vix.add_shape(type='line', x0=last_dt_str, x1=last_dt_str, y0=0, y1=1, yref='paper',
                          line=dict(dash='dot', color='rgba(227,180,142,0.6)', width=1.5))
            fig_vix.update_layout(**LAYOUT_BASE,
                margin=dict(l=10, r=130, t=4, b=30), height=160,
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.06)',
                           tickformat='.0f', tickfont_size=11,
                           range=[max(0, vix_min - vix_pad), vix_max + vix_pad]),
            )
            st.plotly_chart(fig_vix, use_container_width=True)

    with _t_ch:
        # ══════════════════════════════════════════════════════════════════════════════
        # COMPONENT HISTORY CHARTS
        # ══════════════════════════════════════════════════════════════════════════════
        st.markdown('<div class="section-header">Component History</div>', unsafe_allow_html=True)

        _PHI_CFG = [
            # (label, phi_col, line_color)
            ('VIX',       'vix_phi',  '#e8dccb'),
            ('Extension', 'ext_phi',  '#b9805a'),
            ('Momentum',  'mom_phi',  '#649995'),
            ('ADL',       'adl_phi',  '#9b958f'),
            ('B20%',      'b20_phi',  '#e3b48e'),
            ('SKEW',      'skew_phi', '#e8dccb'),
        ]

        # Prepare data — rows with at least one valid phi
        _hist_phi = hist90.copy()
        _phi_cols = [c for _, c, _ in _PHI_CFG if c in _hist_phi.columns]
        _hist_phi = _hist_phi[(_hist_phi[_phi_cols].fillna(0) != 0).any(axis=1)].copy()
        _hist_phi['date'] = pd.to_datetime(_hist_phi['date'])

        # Normalize SPX to [0, 1] for underlay overlay
        _spy_norm = None
        if 'spx' in _hist_phi.columns:
            _spy_raw = _hist_phi['spx'].astype(float)
            _spy_min, _spy_max = _spy_raw.min(), _spy_raw.max()
            if _spy_max > _spy_min:
                _spy_norm = (_spy_raw - _spy_min) / (_spy_max - _spy_min)

        # ── Chart A: Small multiples (2 × 3 grid) ────────────────────────────────────
        _fig_sm = make_subplots(
            rows=2, cols=3,
            subplot_titles=[lbl for lbl, _, _ in _PHI_CFG],
            shared_xaxes=True,
            shared_yaxes=True,
            vertical_spacing=0.14,
            horizontal_spacing=0.04,
        )

        _DANGER_FILL  = 'rgba(244,160,98,0.18)'
        _POSITIVE_FILL = 'rgba(133,202,197,0.18)'
        _DANGER_LINE   = 'rgba(244,160,98,0.45)'
        _POSITIVE_LINE = 'rgba(133,202,197,0.45)'

        for _i, (label, col, color) in enumerate(_PHI_CFG):
            _r, _c = _i // 3 + 1, _i % 3 + 1
            if col not in _hist_phi.columns:
                continue

            _y = _hist_phi[col].replace(0, np.nan)
            _x = _hist_phi['date']

            # SPX underlay (normalized to [0,1])
            if _spy_norm is not None:
                _fig_sm.add_trace(go.Scatter(
                    x=_x, y=_spy_norm.values,
                    mode='lines',
                    line=dict(color='rgba(255,255,255,0.18)', width=1.2),
                    showlegend=False,
                    hoverinfo='skip',
                ), row=_r, col=_c)

            # Threshold bands — red = zone of wider swings, green = zone of calmer swings.
            # For VIX a HIGH Phi is the wide-swing zone, so its bands are flipped.
            _hi_wide = (label == 'VIX')
            _lo_fill, _hi_fill = ((_POSITIVE_FILL, _DANGER_FILL) if _hi_wide else (_DANGER_FILL, _POSITIVE_FILL))
            _lo_line, _hi_line = ((_POSITIVE_LINE, _DANGER_LINE) if _hi_wide else (_DANGER_LINE, _POSITIVE_LINE))
            _fig_sm.add_hrect(y0=0, y1=0.30, fillcolor=_lo_fill,
                              line_width=0, row=_r, col=_c)
            _fig_sm.add_hrect(y0=0.70, y1=1.0, fillcolor=_hi_fill,
                              line_width=0, row=_r, col=_c)
            _fig_sm.add_hline(y=0.30, line_dash='dot', line_color=_lo_line,
                              line_width=1, row=_r, col=_c)
            _fig_sm.add_hline(y=0.70, line_dash='dot', line_color=_hi_line,
                              line_width=1, row=_r, col=_c)

            # Phi line
            _fig_sm.add_trace(go.Scatter(
                x=_x, y=_y,
                mode='lines',
                line=dict(color=color, width=1.8),
                showlegend=False,
                hovertemplate=f'<b>{label}</b> %{{x|%b %d}}: Φ=%{{y:.3f}}<extra></extra>',
            ), row=_r, col=_c)

            # Current value dot (last non-NaN point)
            _valid_mask = _y.notna()
            if _valid_mask.any():
                _last_idx  = _valid_mask[_valid_mask].index[-1]
                _last_phi  = float(_y.loc[_last_idx])
                _last_date = _x.loc[_last_idx]
                _lo_c, _hi_c = (('#85cac5', '#f4a062') if _hi_wide else ('#f4a062', '#85cac5'))
                _dot_color = (_lo_c if _last_phi < 0.30
                              else _hi_c if _last_phi > 0.70
                              else color)
                _fig_sm.add_trace(go.Scatter(
                    x=[_last_date], y=[_last_phi],
                    mode='markers',
                    marker=dict(color=_dot_color, size=7, line=dict(color='white', width=1)),
                    showlegend=False, hoverinfo='skip',
                ), row=_r, col=_c)

        _fig_sm.update_layout(
            template='plotly_dark+atn',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=360,
            showlegend=False,
            margin=dict(l=0, r=0, t=36, b=0),
        )
        # Style all axes uniformly
        _fig_sm.update_yaxes(range=[0, 1], tickformat='.1f', tickfont_size=10, showgrid=False)
        _fig_sm.update_xaxes(tickformat='%b %d', tickfont_size=10, showgrid=False)
        # Style subplot titles
        for ann in _fig_sm.layout.annotations:
            ann.update(font=dict(size=11, color='#a89f95'))

        st.plotly_chart(_fig_sm, use_container_width=True)

        # ── Chart B: State heatmap ────────────────────────────────────────────────────
        st.markdown(
            '<p style="color:#9b958f;font-size:0.72rem;margin:2px 0 6px 0;">'
            'State heatmap (v4.0 scores) — red: component pushing toward wider swings · grey: normal state · '
            'green: pushing toward calmer swings. B20% and ADL score a high reading the same as a normal one (v4.0 re-test), '
            'so their rows are only ever red or grey.</p>',
            unsafe_allow_html=True,
        )

        # Build z matrix: rows=components, cols=dates
        _hm_labels = [lbl for lbl, _, _ in _PHI_CFG]
        _hm_dates  = _hist_phi['date'].tolist()
        _hm_z      = []
        _hm_text   = []

        _HM_SCORE = {'VIX': ('vix_score', None), 'Extension': ('ext_score', 'ext'), 'Momentum': ('mom_score', 'mom'),
                     'ADL': ('adl_score', 'adl'), 'B20%': ('b20_score', 'b20'), 'SKEW': ('skew_score', 'skew')}
        for label, col, _ in _PHI_CFG:
            _row_z    = []
            _row_text = []
            _sc_col, _nk = _HM_SCORE[label]
            _phis = (_hist_phi[col].replace(0, np.nan) if col in _hist_phi.columns
                     else pd.Series([np.nan] * len(_hist_phi), index=_hist_phi.index))
            _scs = (_hist_phi[_sc_col] if _sc_col in _hist_phi.columns
                    else pd.Series([np.nan] * len(_hist_phi), index=_hist_phi.index))
            for phi_val, sc_val in zip(_phis, _scs):
                if pd.isna(phi_val) or pd.isna(sc_val):
                    _row_z.append(np.nan)
                    _row_text.append('—')
                    continue
                # VIX is continuous: use its state bands (Low calm, Mid normal, High/Stress wide)
                if _nk is None:
                    _d = 1.0 if phi_val < 0.30 else (-1.0 if phi_val >= 0.60 else 0.0)
                else:
                    _d = float(sc_val) - pipeline.NEUTRAL_SCORE[_nk]
                _tol = 1e-9
                if _d < -_tol:
                    _row_z.append(0.15); _st = 'toward wider swings'
                elif _d > _tol:
                    _row_z.append(0.85); _st = 'toward calmer swings'
                else:
                    _row_z.append(0.5); _st = 'normal'
                _row_text.append(f'Φ={phi_val:.3f}, score {float(sc_val):+.2f} ({_st})')
            _hm_z.append(_row_z)
            _hm_text.append(_row_text)

        # Custom colorscale: red → dark grey (neutral) → green, with sharp breaks at thresholds
        _hm_colorscale = [
            [0.00, '#74492e'],
            [0.20, '#f4a062'],
            [0.29, '#b9805a'],
            [0.30, '#1a1918'],   # sharp neutral start
            [0.70, '#1a1918'],   # sharp neutral end
            [0.71, '#649995'],
            [0.90, '#85cac5'],
            [1.00, '#3d5d5a'],
        ]

        _fig_hm = go.Figure(go.Heatmap(
            z=_hm_z,
            x=_hm_dates,
            y=_hm_labels,
            text=_hm_text,
            hovertemplate='<b>%{y}</b> %{x|%b %d}: %{text}<extra></extra>',
            colorscale=_hm_colorscale,
            zmin=0, zmax=1,
            showscale=False,
            xgap=1, ygap=2,
        ))

        _fig_hm.update_layout(
            template='plotly_dark+atn',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=180,
            margin=dict(l=0, r=0, t=4, b=0),
            xaxis=dict(tickformat='%b %d', tickfont_size=10, showgrid=False),
            yaxis=dict(tickfont_size=11, showgrid=False, autorange='reversed'),
        )
        st.plotly_chart(_fig_hm, use_container_width=True)

    with _t_pc:
        # ══════════════════════════════════════════════════════════════════════════════
        # PC RATIO CONTEXT (collapsible)
        # ══════════════════════════════════════════════════════════════════════════════
        _pc_stale = risk_dial.pc_stale_sessions(hist)
        if _pc_stale >= 3:
            st.markdown(
                f'<div class="neutral-row"><span style="color:#e3b48e">●</span> PC ratio has carried the same value ({float(last.get("pc_ratio", np.nan)):.3f}) '
                f'for {_pc_stale} sessions. Check the input — enter the USI:PC close in the sidebar. '
                'Stale PC values caused most of the Apr–Sep 2026 drift (Report v7.0 §2.4).</div>',
                unsafe_allow_html=True)

        with st.expander('PC Ratio — Five-Zone Context (v4.0 scores)', expanded=_pc_stale >= 3):
            pc_sma10 = last.get('pc_sma10', np.nan)
            pc_daily = last.get('pc_ratio', np.nan)
            try:
                pc10 = float(pc_sma10)
                if pc10 < 0.686:
                    zone, note = 'Extreme LOW', ('Complacency zone. Swings a little narrower than average '
                                                 '(large-move rate 0.84x / 0.74x at 10 / 21 sessions). Score +0.25.')
                    zcol = '#85cac5'
                elif pc10 < 0.732:
                    zone, note = 'Moderate LOW', 'Slightly narrower swings than average (0.77x / 0.88x). Score +0.25.'
                    zcol = '#649995'
                elif pc10 < 0.944:
                    zone, note = 'Mid', 'Normal zone, slightly narrower swings than average (0.88x / 0.86x). Score +0.25.'
                    zcol = '#9b958f'
                elif pc10 < 1.003:
                    zone, note = 'Moderate HIGH', ('Fear building: wider swings (1.42x / 1.49x). Score −0.25.')
                    zcol = '#e3b48e'
                else:
                    zone, note = 'Extreme HIGH', ('Heavy put buying: the widest swings of any zone in BOTH directions '
                                                  '(1.79x at 10 and 21 sessions). Its strong upside tail is part of that wide '
                                                  'distribution, not a calm signal. Score −0.5 (was +1.0 in v3.0).')
                    zcol = '#f4a062'
                col1, col2, col3 = st.columns(3)
                col1.metric('PC SMA-10', f'{pc10:.3f}')
                col2.metric('Daily PC', f'{float(pc_daily):.3f}' if not np.isnan(float(pc_daily)) else '—')
                col3.metric('Zone', zone)
                st.markdown(f"""
                <div style="background:#121212;border:1px solid #2a2724;border-radius:6px;
                            padding:10px 16px;font-size:0.86rem;margin-top:8px;">
                <b style="color:{zcol};">{zone}</b><br>{note}
                </div>
                """, unsafe_allow_html=True)
                st.markdown("""
                | Zone | SMA-10 | v4.0 score | Large-move rate 10D | 21D | v3.0 score |
                |------|--------|-----------|---------|---------|------|
                | Extreme LOW | < 0.686 | **+0.25** | 0.84x | 0.74x | +1.0 |
                | Moderate LOW | 0.686–0.732 | **+0.25** | 0.77x | 0.88x | +0.5 |
                | Mid | 0.732–0.944 | +0.25 | 0.88x | 0.86x | 0.0 |
                | Moderate HIGH | 0.944–1.003 | **−0.25** | 1.42x | 1.49x | −1.0 |
                | Extreme HIGH | ≥ 1.003 | **−0.5** | 1.79x | 1.79x | +1.0 |

                Large-move rate = share of sessions followed by a move of ±3% (10D) or ±5% (21D) in either
                direction, relative to all sessions, 2008–2026 (v8 study). Scores are for the dashboard's
                dispersion job: positive = calmer, negative = wider swings. Cutoffs sit at the ~10th / 18th /
                80th / 90th percentile of the 10-day average.
                """)
            except:
                st.write('PC SMA-10 data not available.')


# ── v8.3.0 (15 Nov 2026): morning data check on top of the page (replaces the v6.3.2 health line). Every automatic
#    source against the last completed NYSE session; hover a chip for what feeds it. The load-health issues follow it.
try:
    def _dmax(x):
        try:
            return pd.Timestamp(x).normalize() if x is not None and pd.notna(x) else None
        except Exception:
            return None
    _hd = hist.copy(); _hd['date'] = pd.to_datetime(_hd['date'])
    _pl_pending = 'pl_p5_60_mid' not in _hd.columns or _hd['pl_p5_60_mid'].dropna().empty
    _items = [
        ('Daily update', _dmax(_hd['date'].max()), 'mrs_history.csv, the nightly GitHub Action (update_data.py).', False),
        ('VIX', _dmax(_hd.dropna(subset=['vix'])['date'].max()) if 'vix' in _hd else None,
         'VIX close in the daily update: the card\'s width line.', False),
        ('Put log', None if _pl_pending else _dmax(_hd.dropna(subset=['pl_p5_60_mid'])['date'].max()),
         'SPY put quotes logged by the daily update (put_log.py): data for later studies (no hedge tile since 8.11.0).', _pl_pending),
        ('SPY prices', _dmax(_eg_h.index.max()) if _eg_h is not None and len(_eg_h) else None,
         'SPY daily bars from Yahoo, live: phase, clock, follow-through day.', False),
        ('SPY tickets', _dmax(_al_states['SPY'].get('date')) if _al_states.get('SPY') else None,
         'Allocation replay (tickets A / B, stops) from Yahoo, live.', False),
        ('Risk today', _dmax(_rp_snap.get('date')) if _rp_snap else None,
         'SPY, VIX3M and industry closes from Yahoo, live: Risk today panel.', False),
        ('Sectors', _dmax(_sec_closes.index.max()) if _sec_closes is not None and len(_sec_closes) else None,
         'Sector ETF closes from Yahoo, live.', False),
        ('Industries', _dmax(pd.to_datetime(_ind_df['last_bar'], errors='coerce').max())
         if _ind_df is not None and 'last_bar' in _ind_df.columns else None,
         'industry_rs.csv from the nightly industry job.', False),
        ('Scanner', _dmax(pd.to_datetime(_scan_df['data_through'].iloc[0], errors='coerce'))
         if _scan_df is not None and len(_scan_df) and 'data_through' in _scan_df.columns else None,
         'scan_results.csv from the nightly scanner job.', False),
        ('Vol surface', vol_view.last_date(_vol_all) if _vol_all else None,
         'SPY smile / term structure: Gamma Live close push (vol_gl.json), Yahoo backup (vol_yahoo.json).', not _vol_all),
    ]
    # 8.26.0: a chip whose date came from the fill file says so in its tooltip
    _fill_t = {'SPY prices': ['SPY'], 'SPY tickets': ['SPY', 'QQQ'], 'Risk today': ['SPY'], 'Sectors': list(bars_fill.SECTORS)}
    _items = [(n, d, tip + (bars_fill.note(_fill_t[n], d) if n in _fill_t and d is not None else ''), p)
              for n, d, tip, p in _items]
    _check_slot.markdown(data_check.strip_html(_items, _HEALTH, data_check.expected_session()), unsafe_allow_html=True)
except Exception as _hl_err:
    print(f'[data check] {_hl_err}')

# ── Footer ─────────────────────────────────────────────────────────────────────
last_upd = hist['date'].max()
try:
    _APP_VERSION = (Path(__file__).parent / 'VERSION').read_text().strip()
except Exception:
    _APP_VERSION = '?'
st.markdown(
    '<div style="text-align:center;font-size:0.72rem;color:#6e675f;margin-top:24px;">'
    'Epistruct &nbsp;|&nbsp;'
    'MRS app v' + _APP_VERSION + ' &nbsp;|&nbsp;'
    'Data through ' + last_upd.strftime('%B %d, %Y') + ' &nbsp;|&nbsp;'
    + pipeline.SCORING_VERSION + ' &nbsp;|&nbsp;'
    'Updates daily at 4:30 PM ET'
    '</div>',
    unsafe_allow_html=True,
)
