"""MRS 8.22.0 (13 Dec 2026): scanner with several setups at once (Setups column), All stocks, the 44 list industries on
the whole universe (industry_universe.py), industry names that open the scanner, previous / next through the charts;
the scan chart drawn like the TradingView chart (MA band, ATR level tags, 21D level, watermark).
Run: python -m pytest test_scanner_8220.py"""
import os
import re

import numpy as np
import pandas as pd

import chart_view as cv
import industry_universe as iu
import market_state
import scan_view
import sector_view
import theme_filter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'StockScanner', 'output')


def _atn():
    import plotly.io as pio
    import plotly.graph_objects as go
    if 'atn' not in pio.templates:
        pio.templates['atn'] = go.layout.Template()


def _hist(n=520, seed=4):
    idx = pd.bdate_range('2024-06-03', periods=n)
    rng = np.random.default_rng(seed)
    cl = 100 + np.cumsum(rng.normal(0.05, 1, n))
    op = cl + rng.normal(0, 0.6, n)
    return pd.DataFrame({'Open': op, 'High': np.maximum(op, cl) + 0.6, 'Low': np.minimum(op, cl) - 0.6, 'Close': cl,
                         'Volume': 2e6}, index=idx)


# ── industry_universe ───────────────────────────────────────────────────────────────────────────────────────────────
def test_map_covers_the_44_list_industries():
    from StockScanner.industry import INDUSTRY_MAP
    etfs = {e for rows in INDUSTRY_MAP.values() for e, _ in rows}
    assert len(etfs) == 44 and set(iu.STOCK_INDUSTRIES) == etfs
    names = [n for v in iu.STOCK_INDUSTRIES.values() for n in v]
    assert all(n == n.strip() and n for n in names)
    assert 'Water Sewer Pipeline Comm & Power Line Construction' not in iu.STOCK_INDUSTRIES['PHO']   # contractors
    assert 'Water Sewer Pipeline Comm & Power Line Construction' in iu.STOCK_INDUSTRIES['PAVE']


def test_members_are_holdings_plus_mapped_industries():
    scan = pd.DataFrame({'ticker': ['AWK', 'FERG', 'MTZ', 'XYZ'],
                         'industry': ['Water Utilities', 'Trading Companies & Distributors',
                                      'Water Sewer Pipeline Comm & Power Line Construction', ' Utilities - Regulated Water ']})
    hold = pd.DataFrame({'ETF': ['PHO', 'PHO', 'PAVE'], 'ticker': ['FERG', 'NOTINUNI', 'MTZ']})
    assert iu.members(scan, hold, ['PHO']) == {'AWK', 'FERG', 'XYZ'}          # NOTINUNI is outside the universe
    assert iu.members(scan, hold, ['PAVE']) == {'MTZ'}
    assert iu.members(scan, hold, ['PHO', 'PAVE']) == {'AWK', 'FERG', 'XYZ', 'MTZ'}
    assert iu.members(scan, hold, []) == set() and iu.members(None, hold, ['PHO']) == set()
    assert list(iu.member_mask(scan, hold, ['PHO'])) == [True, True, False, True]
    assert iu.via('AWK', 'Water Utilities', hold, 'PHO') == 'industry'
    assert iu.via('FERG', 'x', hold, 'PHO') == 'holding' and iu.via('ZZZ', 'x', hold, 'PHO') == ''


def test_members_on_the_nightly_files():
    scan = pd.read_csv(os.path.join(OUT, 'scan_results.csv'), low_memory=False)
    hold = pd.read_csv(os.path.join(OUT, 'industry_holdings.csv'))
    uni = set(scan['ticker'].astype(str))
    for e in ('CIBR', 'SKYY', 'URA', 'NLR'):                                     # thematic: top 10 only
        assert iu.members(scan, hold, [e]) == set(hold.loc[hold['ETF'] == e, 'ticker'].astype(str)) & uni
    top_xbi = set(hold.loc[hold['ETF'] == 'XBI', 'ticker'].astype(str)) & uni
    assert top_xbi < iu.members(scan, hold, ['XBI'])                             # more than the top 10


# ── Setups column, previous / next ──────────────────────────────────────────────────────────────────────────────────
def test_setups_codes_and_cell():
    codes = scan_view.setups_codes({'DD': [True, False, False, True], 'PB': [False, True, False, True],
                                    'MOM': [False, True, False, False]}, pd.RangeIndex(4))
    assert list(codes) == ['DD', 'PB|MOM', '', 'DD|PB']
    h, k = scan_view.setups_cell(pd.Series({'_setups': 'PB|BASE|MOM'}))
    assert '>PB<' in h and '>BASE<' in h and '>MOM<' in h and k == 2.1
    h, k = scan_view.setups_cell(pd.Series({'ticker': 'X'}))
    assert '—' in h and k == 0
    h, k = scan_view.setups_cell(pd.Series({'_setups': 'SHORT|RALLY'}))
    assert '>RALLY<' in h and k == 1.1


def test_setups_column_in_the_table():
    assert scan_view.HEAD[0] == ('Ticker', 'l') and scan_view.HEAD[1] == ('Setups', 'l') and len(scan_view.HEAD) == 23
    labels = [scan_view.HEAD[i][0] for i in scan_view.DEFAULT_COLS]
    assert labels == ['Ticker', 'Setup', 'Base / pivot', 'Breakout', 'RS rtg', 'Ext vs SMA50', 'RVOL', 'Earnings',
                      '% 52W Hi', 'Phase', 'Squeeze', 'Industry (rank · state)', 'Heat'], labels   # unchanged list
    r = pd.read_csv(os.path.join(OUT, 'scan_results.csv'), nrows=1).iloc[0].copy()
    r['_setups'] = 'DD|MOM'
    tds = re.findall(r'<td\b.*?</td>', scan_view._row(r, pd.Timestamp('2026-12-11'), {}, {}, {}, {}), flags=re.S)
    assert len(tds) == len(scan_view.HEAD) and '>DD<' in tds[1] and 'data-s="1.1"' in tds[1]
    one = scan_view.build_html(pd.DataFrame([r]), {}, {}, {}, {})
    assert one.count('<th ') == 23 and '>Setups<' in one


def test_previous_next_bar():
    assert '__mrsScanStep' in scan_view.NAV_HTML and '__mrsScanPos' in scan_view.NAV_HTML
    js = open(os.path.join(HERE, 'scan_table', 'index.html'), encoding='utf-8').read()
    assert 'window.parent.__mrsScanStep = step' in js and 'ArrowLeft' in js and 'ArrowRight' in js
    assert 'function move(rows, j)' in js and js.count('pick(rows[j].dataset.t, false)') == 1


# ── theme filter, industry names in the lists ───────────────────────────────────────────────────────────────────────
def test_theme_filter_knows_the_list_industries():
    assert theme_filter.is_active(inds44=['PHO']) and not theme_filter.is_active()
    assert theme_filter.summary(inds44=['Water (PHO)']) == 'Water (PHO)'
    assert theme_filter.summary(['Utilities'], inds44=['Water (PHO)'], etfs=['PHO']) == \
        'Utilities · Water (PHO) · PHO top 10'


def test_industry_name_opens_the_scanner():
    c = sector_view.name_cell('ldi-PHO', 'I|PHO', 'Water')
    assert 'class="mck ick"' in c and 'data-k="I|PHO"' in c and '<b>Water</b>' in c
    css = market_state.LIST_CSS
    assert 'tbody.lw:has(.mck:not(.ick):checked)>tr.mrow' in css and 'tbody.lw:has(.mck:checked)' not in css


# ── chart ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ribbon_helpers():
    x = list('abcdef')
    a, b = [1, 2, 3, 1, 1, 2], [2, 1, 1, 2, 2, 1]
    px, py = cv.ribbon_polys(x, a, b, True)                      # a >= b on b, c and f
    assert px.count(None) == 2 and px[:px.index(None)] == ['b', 'c', 'd', 'd', 'c', 'b']   # carried one bar on
    assert py[:3] == [2.0, 3.0, 1.0] and py[3:6] == [2.0, 1.0, 1.0]
    px2, _ = cv.ribbon_polys(x, a, b, False)
    assert px2.count(None) == 2 and px2[0] == 'a'
    assert cv.ribbon_polys(x, [np.nan] * 6, b, True) == ([], [])
    ys = cv.spread_tags([10.0, 10.2, 30.0], 1.0)
    assert ys[1] - ys[0] >= 1.0 - 1e-9 and abs(ys[2] - 30.0) < 1e-9 and abs((ys[0] + ys[1]) / 2 - 10.1) < 1e-9
    m = cv.ribbon_mas(pd.Series(np.arange(300.0)))
    assert len(m) == 6 and np.isnan(m[5].iloc[248]) and m[5].iloc[249] == np.arange(250.0).mean()
    assert [k for k, _ in cv.RIBBON] == ['EMA', 'EMA', 'SMA', 'EMA', 'SMA', 'SMA']
    assert [n for _, n in cv.RIBBON] == [10, 21, 50, 126, 200, 250]


def test_figure_band_tags_watermark():
    _atn()
    h = _hist()
    fig = cv.figure(h, 'TEST', height=520, name='Test Corp')
    fills = [t for t in fig.data if getattr(t, 'fill', None) == 'toself']
    assert 5 <= len(fills) <= 10 and not any(t.showlegend for t in fills)
    ma = [t for t in fig.data if t.name == 'MA lines']
    assert len(ma) == 1 and ma[0].visible == 'legendonly' and list(ma[0].x).count(None) == 6
    assert not any(t.name in ('EMA 21', 'SMA 50', 'SMA 200', 'SMA 250') for t in fig.data)
    tags = [t for t in fig.data if getattr(t, 'mode', None) == 'text' and t.text is not None and any('ATR' in str(s) for s in t.text)]
    txt = list(tags[0].text)
    assert len(tags) == 1 and sum('ATR' in s for s in txt) == 7 and any(s.startswith('21D ') for s in txt)
    lv = cv.levels(h)
    assert f'21D {lv["hi21"]:,.2f}' in txt
    ann = [a.text for a in fig.layout.annotations]
    assert 'TEST, 1D' in ann and 'TEST CORP' in ann
    ann2 = [a.text for a in cv.figure(h, 'TEST', height=520).layout.annotations]
    assert 'TEST, 1D' in ann2 and 'TEST CORP' not in ann2
    assert not any(getattr(t, 'legendgroup', None) for t in fig.data)            # 8.14.1: legend on one row
    assert len(fig.layout.xaxis.categoryarray) == cv.BARS + cv.FUTURE
