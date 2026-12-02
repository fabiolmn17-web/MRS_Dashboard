"""8.18.0 (2 Dec 2026): count columns in the industry lists: momentum-list names among the top 10 (leaders) and Deep dip
setups among the top 10 (laggards), clickable like the sector table (sector_view.deep_dip_map / count_cell / dip_list,
market_state.leaders_html(mom=) / avoid_html(dip=))."""
import pandas as pd
import market_state as ms
import sector_view as sv

OFF = dict(on=False, spy_12m=0.10, risk_off=True, why='SPY in the dip window (DIP ZONE or ≤ 20 sessions after)')


def _scan():
    return pd.DataFrame({
        'ticker': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'GGG'],
        'name': ['A', 'B', 'C', 'D', 'E', 'F', 'G'],
        'rs_rating': [60, 70, 80, 50, 40, 30, 20],
        'adr_pct': [4, 4, 4, 4, 2, 4, 4],                       # EEE illiquid (ADR < 3)
        'avg_vol50': [1e6] * 7,
        'off_lo252': [40, 40, 40, 40, 40, 10, 40],              # FFF too close to its 52-week low
        'dd_trig': ['Undercut', 'Reclaim', None, None, 'Undercut', 'Reclaim', 'Reclaim'],
        'dd_sma': [200, 250, None, None, 200, 200, 200],
        'dd_days': [0, 1, None, None, 0, 0, 2],                 # GGG: trigger too old (2 sessions)
        'dd_risk_pct': [4.1, 5.5, None, None, 3, 3, 3],
        'dd_watch': [None, None, 'Near 200', 'Near 250', None, None, None],
        'dd_watch_atr': [None, None, 0.9, 0.3, None, None, None],
        'mom_list': [False] * 7,
    })


def _hold():
    return pd.DataFrame({'ETF': ['LAG'] * 7 + ['NONE'], 'ticker': ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'GGG', 'ZZZ']})


def test_deep_dip_map_counts_and_order():
    m = sv.deep_dip_map(_scan(), _hold())
    lag = m['LAG']
    assert (lag['n'], lag['tot'], lag['trig'], lag['watch']) == (4, 7, 2, 2)
    assert [r['ticker'] for r in lag['names']] == ['AAA', 'BBB', 'DDD', 'CCC']   # triggers, then watch closest first
    assert lag['names'][0]['what'] == 'Undercut 200 · today' and lag['names'][1]['what'] == 'Reclaim 250 · yesterday'
    assert m['NONE']['n'] == 0 and m['NONE']['tot'] == 1
    assert sv.deep_dip_map(pd.DataFrame(), _hold()) == {} and sv.deep_dip_map(_scan(), None) == {}


def test_count_cell_and_lists():
    assert 'm0' in sv.count_cell('x', 'D|LAG', dict(n=0, tot=10), 'w') and '0 /10' in sv.count_cell('x', 'D|LAG', dict(n=0, tot=10), 'w')
    assert '—' in sv.count_cell('x', 'D|LAG', None, 'w')
    c = sv.count_cell('lgd-LAG', 'D|LAG', dict(n=2, tot=10), 'w')
    assert 'class="mck"' in c and 'data-k="D|LAG"' in c and 'for="lgd-LAG"' in c and '/10' in c
    d = sv.dip_list(sv.deep_dip_map(_scan(), _hold())['LAG'])
    assert '2 triggers today or yesterday' in d and '2 on watch' in d and 'Deep dip triggers for this basket' in d
    assert d.count('class="mc"') == 4 and 'Go to the scanner' in d


def _lead():
    return pd.DataFrame([dict(Industry='Semis', ETF='SMH', Sector='Technology', Label='STRUCTURAL LEADER', Score=1.5,
                              DaysInLabel=9, DaysCapped=False, PendingLabel=None, PendingDays=0, Tag1M='', Why='w',
                              New=False, **{'RS 1M': 0.01, 'RS 3M': 0.1, 'RS 6M': 0.1, 'RS 1Y': 0.2}),
                         dict(Industry='Soft', ETF='IGV', Sector='Technology', Label='STRUCTURAL LEADER', Score=1.5,
                              DaysInLabel=2, DaysCapped=False, PendingLabel=None, PendingDays=0, Tag1M='', Why='w',
                              New=False, **{'RS 1M': 0.01, 'RS 3M': 0.05, 'RS 6M': 0.1, 'RS 1Y': 0.2})])


def test_leaders_momentum_column():
    mom = dict(etf={'SMH': dict(n=2, tot=10, names=[dict(ticker='NVDA', name='Nvidia', group='Semis', rating=95,
                                                          rs3m=0.1, ext=1.0, pb='')] * 2),
                    'IGV': dict(n=0, tot=10, names=[])})
    h = ms.leaders_html(_lead(), OFF, None, None, None, mom=mom)
    assert 'Momentum list' in h and 'Strong holdings' not in h
    assert 'data-k="E|SMH"' in h and 'data-k="E|IGV"' not in h and '0 /10' in h
    assert h.count('<tbody class="lw">') == 2 and h.count('class="mrow"') == 1 and 'NVDA' in h
    assert h.count('<div') == h.count('</div>') and h.count('<tbody') == h.count('</tbody>')
    old = ms.leaders_html(_lead(), OFF, None, None, None)
    assert 'Strong holdings' in old and 'class="mck"' not in old


def test_laggards_deep_dip_column():
    lag = pd.DataFrame([dict(Industry='Lag', ETF='LAG', Sector='S', Label='Structural Laggard', Score=-1.5,
                             **{'RS 1M': -0.01, 'RS 3M': -0.1}, Why='w')])
    dip = sv.deep_dip_map(_scan(), _hold())
    for crash in (True, False):
        h = ms.avoid_html(lag, None, crash=crash, dip=dip)
        assert 'Deep dip setups' in h and 'data-k="D|LAG"' in h and 'class="mrow"' in h
        assert h.count('<div') == h.count('</div>') and h.count('<tbody') == h.count('</tbody>')
        assert ('class="dimw"' in h) == crash and 'style="opacity:0.55;"' not in h
    old = ms.avoid_html(lag, None, crash=True)
    assert 'Deep dip setups' not in old and 'Weakest holdings' in old


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
