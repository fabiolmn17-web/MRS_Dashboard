"""8.19.0 (8 Dec 2026): Phase chip (8.20.0: Breaking down renamed 60-day lows). StockScanner/momentum.phase_fields (At highs / Breaking down), the scan table
column (scan_view.HEAD, phase_cell, phase_mask, phase_counts_html). Run: python test_phase_8190.py"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'StockScanner'))
import momentum  # noqa: E402
import scan_view  # noqa: E402


def _fields(c):
    c = pd.Series(c, dtype=float)
    s50 = float(c.rolling(50).mean().iloc[-1])
    s200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else np.nan
    return momentum.phase_fields(c, s50, s200)


def _mockup(c):
    """SA1 22_phase_mockup_data.py (md5 5bc0babf), lines 41-54, as run for the 7 Dec mock-up."""
    cs = pd.Series(c, dtype=float)
    sma50, sma200 = cs.rolling(50).mean().iloc[-1], cs.rolling(200).mean().iloc[-1]
    newhi = cs >= cs.rolling(252, min_periods=126).max()
    newlo = cs <= cs.rolling(60).min()
    n = len(cs) - 1
    ih, il = np.flatnonzero(newhi.to_numpy()), np.flatnonzero(newlo.to_numpy())
    since_hi = n - int(ih[-1]) if len(ih) else 999
    since_lo = n - int(il[-1]) if len(il) else 999
    c_m50 = cs.iloc[-1] / sma50 - 1
    if since_hi < 20 and c_m50 >= 0.04 and sma50 > sma200:
        return 'At highs'
    if since_lo < 20 and c_m50 <= -0.05:
        return 'Breaking down'
    return ''


def test_phase_cases():
    up = 100 * 1.004 ** np.arange(320)                           # steady advance: new high today, ~10% above SMA50
    f = _fields(up)
    assert f['phase'] == 'At highs' and f['hi252_age'] == 0, f
    spike = np.r_[100 * 1.01 ** np.arange(300), 0]                # MRNA-like: spike, then -14% in 3 sessions
    spike = np.r_[spike[:-1], spike[-2] * np.array([0.95, 0.91, 0.86])]
    f = _fields(spike)
    assert f['phase'] == 'At highs' and f['hi252_age'] == 3, f   # no 'within 10% of the high' limit (8 Dec, Fabio)
    assert spike[-1] / spike.max() - 1 < -0.10
    down = 100 * 0.995 ** np.arange(320)                          # steady decline: new 60-session low today
    f = _fields(down)
    assert f['phase'] == momentum.PHASE_LO_LABEL == '60-day lows' and f['lo60_age'] == 0, f
    stall = np.r_[100 * 1.004 ** np.arange(300), np.full(30, 100 * 1.004 ** 299 * 0.99)]   # last high 30 sessions ago
    f = _fields(stall)
    assert f['phase'] == '' and f['hi252_age'] == 30, f
    assert _fields(up[:50])['phase'] == '' and np.isnan(_fields(up[:50])['hi252_age'])        # too short
    weak = np.r_[100 * 1.004 ** np.arange(300), 100 * 1.004 ** 299 * 1.0005 ** np.arange(1, 51)]
    f = _fields(weak)                                             # new high today but only ~2% above the 50-day
    assert f['hi252_age'] == 0 and f['phase'] == '', f


def test_matches_sa1_mockup():
    rng = np.random.default_rng(20261208)
    n_hi = n_bd = 0
    for k in range(400):
        r = rng.standard_t(4, 420) * 0.018 + rng.choice([-0.0015, 0.0, 0.0015])
        c = 50 * np.exp(np.cumsum(r))
        ph = _fields(c)['phase']
        assert ph == scan_view.norm_phase(_mockup(c)), (k, ph, _mockup(c))
        n_hi += ph == 'At highs'
        n_bd += ph == '60-day lows'
    assert n_hi > 10 and n_bd > 10, (n_hi, n_bd)                 # both branches exercised


def test_momentum_fields_carry_phase():
    idx = pd.bdate_range('2025-01-01', periods=320)
    c = pd.Series(100 * 1.004 ** np.arange(320), index=idx)
    df = pd.DataFrame({'Open': c, 'High': c * 1.01, 'Low': c * 0.99, 'Close': c, 'Volume': 1e6})
    spy = pd.DataFrame({'Close': pd.Series(400 * 1.001 ** np.arange(320), index=idx)})
    out = momentum.momentum_fields(df, spy)
    assert {'hi252_age', 'lo60_age', 'phase'} <= set(momentum.FIELDS)
    assert out['phase'] == 'At highs' and out['hi252_age'] == 0
    assert momentum.momentum_fields(None, spy)['phase'] == ''


def test_scan_table_column():
    assert scan_view.HEAD[6] == ('Phase', 'c') and scan_view.HEAD[5][0] == '% 52W Hi'   # 8.22.0: + Setups at 1
    labels = [scan_view.HEAD[k][0] for k in scan_view.DEFAULT_COLS]
    assert labels == ['Ticker', 'Setup', 'Base / pivot', 'Breakout', 'RS rtg', 'Ext vs SMA50', 'RVOL', 'Earnings',
                      '% 52W Hi', 'Phase', 'Squeeze', 'Industry (rank · state)', 'Heat'], labels
    df = pd.read_csv(os.path.join(HERE, 'StockScanner', 'output', 'scan_results.csv'), nrows=3)
    r = df.iloc[0].copy()
    r['phase'], r['hi252_age'], r['lo60_age'] = 'At highs', 3, np.nan
    import re
    row = scan_view._row(r, pd.Timestamp('2026-12-08'), {}, {}, {}, {})
    tds = re.findall(r'<td\b.*?</td>', row, flags=re.S)
    assert len(tds) == len(scan_view.HEAD) and 'At highs' in tds[6] and '3 sessions ago' in tds[6]   # 8.22.0
    h, k = scan_view.phase_cell(pd.Series({'phase': 'Breaking down', 'lo60_age': 0}))
    assert '60-day lows' in h and 'Breaking down' not in h and k < 0      # a pre-8.20.0 scan row
    h, k = scan_view.phase_cell(pd.Series({'ticker': 'X'}))       # scans before 8.19.0
    assert '—' in h and k == 0
    one = scan_view.build_html(pd.DataFrame([r]), {}, {}, {}, {})
    assert one.count('<th ') == len(scan_view.HEAD) and 'min-width:1490px' in one


def test_mask_and_counts():
    d = pd.DataFrame({'phase': ['At highs', 'Breaking down', '', np.nan]})
    assert list(scan_view.phase_mask(d, 'At highs')) == [True, False, False, False]
    assert list(scan_view.phase_mask(d, '60-day lows')) == [False, True, False, False]   # pre-8.20.0 label read
    assert list(scan_view.phase_mask(d, 'Neither')) == [False, False, True, True]
    assert scan_view.phase_mask(d, 'Any').all()
    assert scan_view.phase_mask(pd.DataFrame({'x': [1]}), 'At highs').sum() == 0      # no column: nothing matches
    h = scan_view.phase_counts_html(1870, 280, 450, 300, 120, 9)
    assert 'At highs 280' in h and '60-day lows 450' in h and '1870' in h.replace(',', '') and 'DESCRIPTIVE' in h.upper()


if __name__ == '__main__':
    for f in (test_phase_cases, test_matches_sa1_mockup, test_momentum_fields_carry_phase, test_scan_table_column,
              test_mask_and_counts):
        f()
        print('ok', f.__name__)
    print('all 8.19.0 phase tests passed')
