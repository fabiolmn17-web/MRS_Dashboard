"""MRS 8.23.0 (13 Dec 2026): Where to look today (where_to_look.py), its scanner wiring in app.py and the nightly log
(StockScanner/run_shortlist.py). Run: python -m pytest test_where_to_look_8230.py"""
import ast
import os
import sys

import numpy as np
import pandas as pd

import where_to_look as w

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, 'app.py'), encoding='utf-8').read()


def _scan():
    """Ten stocks, one rule each."""
    base = dict(adr_pct=4.0, avg_vol50=1e6, mom_list='False', rs_rating=50, base_type='', base_state='', pb_setup='',
                dd_trig='', dd_watch='', dd_days=np.nan, off_lo252=40, rs_6m=0.0, rs_1m=0.0, phase='', hi252_age=99,
                lo60_age=99, rvol_d=1.0, base_days_since_bo=np.nan, ind_leader='False', ind_leading='False',
                industry='Other', close=10.0, atr_pct=0.03, name='x', ret_5d=0.0, dd_rvol=1.0)
    rows = {
        'ILLQ': dict(avg_vol50=100_000, rvol_d=9),                        # volume floor fails: in no list
        'CALM': dict(adr_pct=1.5, rvol_d=9),                              # ADR% floor fails: in no list
        'DDT': dict(dd_trig='UC 200', dd_days=0, rs_6m=-0.5),             # Deep dip trigger today, beaten down
        'DDW': dict(dd_watch='near 200', rs_6m=-0.4),                     # watch, beaten down
        'LEAD': dict(mom_list='True', ind_leader='True', ind_leading='True', pb_setup='PB 20d', rs_rating=95, rs_6m=0.8),
        'LEAD2': dict(mom_list='True', ind_leader='True', ind_leading='True', rs_rating=99, rs_6m=0.9,
                      base_type='Flat base', base_state='In base'),
        'HIGH': dict(phase='At highs', hi252_age=2, hi_dummy=1, rs_1m=0.3, rs_6m=0.5),
        'VOL': dict(rvol_d=4.0, rs_6m=0.2),
        'FAST': dict(rs_1m=0.9, rs_6m=0.6),
        'LOW': dict(phase='60-day lows', lo60_age=0, rs_6m=-0.3),
    }
    df = pd.DataFrame([dict(base, ticker=t, **v) for t, v in rows.items()])
    return df.drop(columns=['hi_dummy'])


def test_lists_follow_their_rules():
    ls = w.lists(_scan())
    tk = lambda k: list(ls[k]['ticker'])
    for k in w.SHOW:                                                   # the liquidity rule applies to every list
        assert not {'ILLQ', 'CALM'} & set(tk(k)), k
    assert tk('leaders') == ['LEAD2', 'LEAD']                         # confluence tie (3), then RS rating
    assert set(tk('pocket')) == {'DDT', 'DDW', 'LOW'}                 # bottom 40% by 6-month RS (of all 10), liquid
    assert tk('pocket')[:2] == ['DDT', 'DDW']                         # Deep dip trigger / watch first
    assert tk('holding') == ['HIGH'] and tk('volume') == ['VOL'] and tk('fastest') == ['FAST']
    assert tk('dd0') == ['DDT'] and tk('lo0') == ['LOW']
    assert tk('breaking') == []                                       # 60-day low but no leading list industry
    assert list(ls['leaders']['rank']) == [1, 2]


def test_confluence_counts_five_checks():
    m = w.masks(_scan())
    cf = w.confluence(m)
    lead = _scan()['ticker'].eq('LEAD').values
    assert int(cf[lead].iloc[0]) == 4                                  # group lead + leader + momentum + setup
    assert int(cf.max()) <= 5 and int(cf.min()) >= 0


def test_industries_and_sectors_rows():
    ind = pd.DataFrame(dict(ETF=['A', 'B', 'C', 'D'], Industry=['Ia', 'Ib', 'Ic', 'Id'],
                            Sector=['Tech', 'Tech', 'Energy', 'Energy'],
                            Label=['STRUCTURAL LEADER', 'NEUTRAL', 'OUTPERFORMING', 'OUTPERFORMING'],
                            **{'RS 3M': [0.1, 0.3, 0.2, 0.05]}, DaysInLabel=[5, 1, 9, 9],
                            PendingLabel=[None, None, 'NEUTRAL', None], PendingDays=[0, 0, 2, 0]))
    lead, new, pend = w.industry_rows(ind)
    assert [r['ETF'] for r in lead] == ['C', 'A', 'D']                # leading or outperforming, by RS 3M
    assert [r['ETF'] for r in new] == ['B'] and [r['ETF'] for r in pend] == ['C']
    assert w.sector_counts(ind) == [('Energy', 2, 2), ('Tech', 1, 2)]


def test_section_html_states_and_links():
    ls = w.lists(_scan())
    h0 = w.section_html(ls, None, dict(code=0, stance='EASE', f200={'state': 'F-MIX'}, vb='WIDE', close=700.0, e=-3.4),
                        'Dec 11 close')
    assert 'Look at beaten-down names' in h0 and 'TESTED' in h0 and 'while SPY is in the DIP ZONE' in h0
    assert 'Dec 11 close ·' in h0 and 'close close' not in h0
    for k in ('pocket', 'leaders', 'holding', 'volume', 'fastest', 'dd0', 'lo0'):
        assert f'data-k="W|{k}"' in h0, k                            # each list opens in the scanner
    h2 = w.section_html(ls, None, dict(code=2, stance='PRESS', f200='F-UP'), 'Dec 11 close')
    assert 'No RS edge either way' in h2 and 'while SPY is in the DIP ZONE' not in h2
    assert h2.index('Leaders in leading industries') < h2.index('Beaten-down pocket')   # leaders first outside the dip
    hn = w.section_html(ls, None, None, 'Dec 11 close')
    assert 'not available right now' in hn


def test_log_rows_and_rerun(tmp_path):
    ls = w.lists(_scan())
    st_ = dict(code=0, stance='EASE', f200='F-MIX', e=-3.4)
    r1 = w.log_rows(ls, '2026-12-11', st_, '8.23.0')
    assert list(r1.columns) == w.LOG_COLS and len(r1)
    assert set(r1['list']) <= set(w.SHOW) and (r1['phase'] == 'DIP ZONE').all()
    f = tmp_path / 'shortlist_log.csv'
    a = w.append_log(f, r1)
    b = w.append_log(f, r1)                                            # same session again: replaced, not doubled
    assert len(a) == len(b) == len(r1)
    c = w.append_log(f, r1.assign(date='2026-12-14'))
    assert len(c) == 2 * len(r1) and c['date'].astype(str).nunique() == 2


def test_run_shortlist_writes_the_log(tmp_path):
    sys.path.insert(0, os.path.join(HERE, 'StockScanner'))
    import run_shortlist
    _scan().assign(data_through='2026-12-11', scan_date='2026-12-13').to_csv(tmp_path / 'scan_results.csv', index=False)
    rows = run_shortlist.main(out_dir=tmp_path, fetch=lambda t: None, version='test')
    log = pd.read_csv(tmp_path / 'shortlist_log.csv', dtype={'date': str})
    assert len(log) == len(rows) > 0 and set(log['date']) == {'2026-12-11'}   # the price date, not the run date


def test_app_wiring():
    assert 'import where_to_look' in SRC
    assert "if on and kind == 'W':" in SRC and "st.session_state['ms_wtl'] = val" in SRC
    assert SRC.index("key='wtl_tbl'") < SRC.index('_scan_lookup(_sd,') < SRC.index("key='ms_pick_long'")
    tree = ast.parse(SRC)
    found = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and any(k.arg == 'key' and getattr(k.value, 'value', None) == 'ms_wtl' for k in n.keywords):
            found = any(k.arg == 'help' for k in n.keywords)
    assert found, 'ms_wtl selectbox with a help popup'
    import scan_help
    for k in ('pocket', 'Leaders in leading', 'Holding up', 'Volume', 'Fastest', 'Breaking in leaders'):
        assert k.lower() in scan_help.WTL_LIST.lower(), k
