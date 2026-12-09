"""8.21.0 (9 Dec 2026, Fabio: "add the 1-month correlation in the MRS as well, same logic as the 3-month"): the 21-session
industry correlation beside the 63-session one on the Effective bets tile, with its own 2008-2026 percentile table, and
logged as ind_corr21. Run: python -m pytest test_corr21_8210.py"""
import inspect

import numpy as np
import pandas as pd

import backfill
import pipeline
import risk_panel as rp
from test_risk_panel_v8 import _d


def test_percentile_tables():
    for q in (rp.CORR_Q, rp.CORR_Q21):
        assert len(q) == 21 and all(b > a for a, b in zip(q, q[1:]))
    assert rp.corr_pctile(rp.CORR_Q[10]) == 0.5 and rp.corr_pctile(rp.CORR_Q21[10], 21) == 0.5
    assert abs(rp.corr_pctile(0.5413, 21) - 0.599) < 0.005        # 8 Dec 2026, 1-month: 60th
    assert abs(rp.corr_pctile(0.3770) - 0.168) < 0.005            # 8 Dec 2026, 3-month: 17th (default unchanged)


def test_window_uses_last_sessions():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range('2026-01-01', periods=100)
    r = pd.DataFrame(rng.normal(0, 0.01, (100, 10)), index=idx, columns=[f'E{i}' for i in range(10)])
    r.iloc[-21:] = np.repeat(rng.normal(0, 0.01, (21, 1)), 10, axis=1)       # last 21 sessions move as one
    closes = 100 * (1 + r).cumprod()
    r21, n21, k = rp.industry_corr(closes, 21)
    r63 = rp.industry_corr(closes)[0]
    assert k == 10 and r21 > 0.99 and abs(n21 - 1.0) < 0.01 and r63 < 0.6


def test_log_row_and_snapshot_hook():
    base = dict(pedal='p', bandg='b', trend='t', ext='e', rho=0.377, neff=2.0, cost=np.nan, cost_pct=np.nan, invested=np.nan)
    assert rp.log_row(dict(base, rho21=0.54131))['ind_corr21'] == 0.5413
    assert np.isnan(rp.log_row(base)['ind_corr21'])
    assert "snap['rho21'] = industry_corr(" in inspect.getsource(rp.build_snapshot)
    assert 'ind_corr21' in pipeline.HIST_COLS and "'ind_corr21')" in inspect.getsource(backfill)


def _snap(**kw):
    d = _d()
    v8 = rp.v8_cell(d, pd.Series(3, index=d.index), pd.Series(19.0, index=d.index), 3, 19.0)
    v8['bucket'], v8['n_since'] = 'MID', 30
    return dict(ext_atr=-1.4, ep_day=5, ep_start=d.index[-5], v8=v8, rho=0.377, neff=2.0, trend='up', inverted=False, **kw)


def test_tiles_show_the_1_month():
    for f in (rp.panel_v9_html, rp.panel_html):
        h = f(_snap(rho21=0.5413))
        assert '0.54' in h and '60th' in h and '17th' in h and 'descriptive' in h, f.__name__
        assert h.count('<div') == h.count('</div>')
        h0 = f(_snap())                                          # older snapshot without the 1-month: no line, no error
        assert '1-month' not in h0 and '17th' in h0
        assert '1-month' not in f(_snap(rho21=np.nan))
