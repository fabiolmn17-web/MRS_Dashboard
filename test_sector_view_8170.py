"""8.17.0 (1 Dec 2026): momentum-list column in the sector table (sector_view.momentum_map / build_drilldown_html)."""
import pandas as pd
import sector_view as sv

YF = {'Technology': 'Technology', 'Healthcare': 'Health Care'}


def _scan():
    return pd.DataFrame({
        'ticker': ['NVDA', 'AMD', 'MSFT', 'NTRA', 'VRTX', 'ZZZ'],
        'name': ['Nvidia', 'AMD', 'Microsoft', 'Natera', 'Vertex', 'Z'],
        'sector': ['Technology', 'Technology', 'Technology', 'Healthcare', 'Healthcare', None],
        'ind_group': ['Semis', 'Semis', 'Software', 'Biotech', 'Biotech', None],
        'mom_list': [True, 'True', False, True, False, True],
        'rs_3m': [0.10, 0.30, 0.05, 0.20, -0.1, 0.5],
        'rs_rating': [90, 95, 70, 88, 40, 99],
        'ext_atr': [1.0, 2.0, 0.0, 0.5, -1, 3],
        'pb_setup': ['', 'Pullback to 50-day', '', None, '', ''],
        'adr_pct': [4.0, 5.0, 3.5, 4.2, 3.1, 6.0],
        'avg_vol50': [9e6, 8e6, 7e6, 1e6, 2e6, None],
    })


def _hold():
    return pd.DataFrame({'ETF': ['SMH', 'SMH', 'SMH', 'IGV', 'XBI'], 'ticker': ['NVDA', 'AMD', 'TSM', 'MSFT', 'VRTX'],
                         'rank': [1, 2, 3, 1, 1]})


def _sec():
    row = dict(Close=100.0, DailyChg=0.01, YTD=0.1, **{'1Y': 0.1, '6M': 0.05, '3M': 0.02, '1M': 0.01, 'RS 1Y': 0.02,
               'RS 6M': 0.01, 'RS 3M': 0.0, 'RS 1M': 0.0}, Trend='NEUTRAL', Score=0.5, Label='OUTPERFORMING')
    return pd.DataFrame([dict(Sector='Technology', ETF='XLK', **row), dict(Sector='Health Care', ETF='XLV', **row)])


def _ind():
    row = dict(Close=50.0, DailyChg=0.0, YTD=0.0, **{'1Y': 0.0, '6M': 0.0, '3M': 0.0, '1M': 0.0, 'RS 1Y': 0.0,
               'RS 6M': 0.0, 'RS 3M': 0.0, 'RS 1M': 0.0}, Trend='NEUTRAL', Score=0.0, Label='NEUTRAL')
    return pd.DataFrame([dict(Sector='Technology', Industry='Semiconductors', ETF='SMH', **row),
                         dict(Sector='Technology', Industry='Software', ETF='IGV', **row)])


def test_momentum_map_counts():
    m = sv.momentum_map(_scan(), _hold(), YF)
    assert m['on'] == {'NVDA', 'AMD', 'NTRA', 'ZZZ'}
    assert (m['sec']['Technology']['n'], m['sec']['Technology']['tot']) == (2, 3)
    assert (m['sec']['Health Care']['n'], m['sec']['Health Care']['tot']) == (1, 2)
    assert '' not in m['sec']                                     # no sector -> not counted
    assert [r['ticker'] for r in m['sec']['Technology']['names']] == ['AMD', 'NVDA']    # strongest RS 3M first
    assert (m['etf']['SMH']['n'], m['etf']['SMH']['tot']) == (2, 3)
    assert (m['etf']['IGV']['n'], m['etf']['XBI']['n']) == (0, 0)
    assert m['sec']['Technology']['names'][0]['pb'] == 'Pullback to 50-day'


def test_momentum_map_without_scan():
    assert sv.momentum_map(None, _hold(), YF) == {}
    assert sv.momentum_map(_scan().drop(columns=['mom_list']), _hold(), YF) == {}


def test_html_with_and_without_column():
    plain = sv.build_drilldown_html(_sec(), _ind(), _hold(), 'Score', False)
    assert 'Momentum list' not in plain and 'mck' not in plain.split('</style>')[1]
    m = sv.momentum_map(_scan(), _hold(), YF)
    h = sv.build_drilldown_html(_sec(), _ind(), _hold(), 'Score', False, mom=m, mom_as_of='Nov 30 close')
    body = h.split('</style>')[1]
    assert 'class="sv wm"' in body and '>Momentum list<' in body
    assert 'id="svm-XLK"' in body and 'for="svm-XLK"' in body              # checkbox + label per sector
    assert 'id="svm-i-SMH"' in body and 'for="svm-i-SMH"' in body          # and per industry
    assert 'data-k="S|Technology"' in body and 'data-k="E|SMH"' in body    # 8.17.1: row key sent to the app
    assert 'Go to the scanner' in body
    assert 'for="svm-i-IGV"' not in body and '0 /1' in body                # zero: dim count, nothing to open
    assert '2<span class="of">/3</span>' in body                            # Technology 2 of 3
    assert body.index('<b>AMD</b>') < body.index('<b>NVDA</b>')
    assert 'Nov 30 close' in body and '\n' not in h


def test_holdings_mark():
    m = sv.momentum_map(_scan(), _hold(), YF)
    t = sv._holdings_table(_hold()[_hold().ETF == 'SMH'].assign(name='x'), m['on'])
    assert t.count('●') == 2 and 'Momentum list' in t
    assert 'Momentum list' not in sv._holdings_table(_hold()[_hold().ETF == 'SMH'].assign(name='x'))


def test_liquidity_rule_matches_scanner():
    d = _scan()
    assert list(sv.liquid(d)) == [True] * 6                          # unknown volume passes
    d.loc[0, 'adr_pct'] = 2.9                                          # NVDA: ADR% under 3 -> not listed
    d.loc[3, 'avg_vol50'] = 400_000                                    # NTRA: volume under 500K -> not listed
    m = sv.momentum_map(d, _hold(), YF)
    assert m['on'] == {'AMD', 'ZZZ'}
    assert (m['sec']['Technology']['n'], m['sec']['Technology']['tot']) == (1, 2)
    assert 'Health Care' not in m['sec'] and m['etf']['SMH']['n'] == 1
    old = pd.DataFrame({'atr_pct': [0.04, 0.02], 'avg_volume_50d': [None, 1e6]})   # scans before 7 Nov 2026
    assert list(sv.liquid(old)) == [True, False]
