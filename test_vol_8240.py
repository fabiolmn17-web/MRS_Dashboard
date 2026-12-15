"""8.24.0: the Vol surface term read per trading session, from the ATM straddles (vol_core.session_cols / session_event)."""
import math

import numpy as np
import pandas as pd

import vol_core
import vol_view

S = 700.0
K = math.sqrt(2 / math.pi)


def _term(day='2026-12-14', sig=0.20, bump=None, iv_err=None, n=24):
    """Daily expiries for n sessions after `day`: straddles priced at `sig` per session (bump = {expiry: per-session vol
    of that one session}); calendar t and an ATM IV on the calendar clock, optionally off by iv_err = {expiry: +pts}."""
    rows, var = [], 0.0
    d = pd.Timestamp(day)
    for e in pd.bdate_range(d + pd.Timedelta(days=1), periods=n + 4):
        es = e.strftime('%Y%m%d')
        td = vol_core.trading_days(es, day)
        if td < 1 or len(rows) >= n:
            continue
        v_sess = (bump or {}).get(es, sig)
        var += v_sess ** 2 / 252 * (td - (rows[-1]['td'] if rows else 0))
        t = (e - d).days / 365
        iv = math.sqrt(var / t) + (iv_err or {}).get(es, 0)
        rows.append(dict(expiry=es, dte=(e - d).days, td=td, t=t, atm_iv=iv, straddle=S * K * math.sqrt(var), fwd_iv=np.nan))
    return pd.DataFrame(rows)


def test_flat_week_reads_flat_whatever_the_weekday():
    tm = _term()
    t = vol_core.session_cols(tm, S)
    assert np.allclose(t['ps_vol'], 0.20, atol=1e-9) and np.allclose(t['fwd_ps'].dropna(), 0.20, atol=1e-9)
    ev = vol_core.session_event(tm, S)
    assert ev['hump'] is None and abs(ev['slope_ps']) < 1e-6 and len(ev['strip']) == 5
    # the calendar ATM IV of the same chain swings with the weekday (the old card's basis): Monday's expiry (3 calendar
    # days for 1 session from a Friday) reads low, a weekday one high
    assert _term('2026-12-11')['atm_iv'].iloc[0] < 0.15 < 0.23 < tm['atm_iv'].iloc[0]       # 13.9% vs 24.1%


def test_event_session_flagged_and_iv_error_is_not():
    tm = _term(bump={'20261218': 0.32})
    ev = vol_core.session_event(tm, S)
    assert ev['hump'] and ev['hump']['expiry'] == '20261218' and abs(ev['hump']['fwd_iv'] - 0.32) < 1e-6
    assert ev['hump']['basis'] == 'straddle' and abs(ev['ref'] - 0.20) < 1e-6
    # an IV 2 pts low on one expiry (as 18 Dec on 14 Dec 2026) makes the IV forwards saw-tooth; straddles stay flat
    tm2 = _term(iv_err={'20261218': -0.02})
    assert vol_core.session_event(tm2, S)['hump'] is None


def test_iv_fallback_and_empty():
    tm = _term()
    tm.loc[3, 'straddle'] = np.nan
    t = vol_core.session_cols(tm, S)
    assert t.loc[3, 'basis'] == 'iv' and abs(t.loc[3, 'ps_vol'] - 0.20) < 1e-9
    assert vol_core.session_event(pd.DataFrame(), S)['hump'] is None


# 14 Dec 2026 Gamma Live close snapshot (vol_gl.json, after the 14 Dec data commit)
def _snap_1214():
    import json
    from pathlib import Path
    p = Path(__file__).parent / 'vol_gl.json'
    d = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    return d.get('2026-12-14')


def test_real_snapshot_1214():
    s = _snap_1214()
    if s is None:                          # the local repo before the 14 Dec data commit: nothing to check
        return
    ev = vol_view.session_read(s)
    want = [22.9, 22.3, 21.7, 24.2, 21.3]
    got = [round(x['fwd'] * 100, 1) for x in ev['strip']]
    assert all(abs(a - b) <= 0.15 for a, b in zip(got, want)), got
    assert ev['hump'] is None and (s.get('event') or {}).get('hump', {}).get('expiry') == '20261221'   # the old false hump
    assert ev['base_exp'] == '20270115' and abs(ev['slope_ps'] - 1.9) < 0.15


def test_card_reads_per_session():
    tm = _term(bump={'20261218': 0.32})
    snap = dict(date='2026-12-14', src='gl', spot=S, term=tm.to_dict('records'),
                smiles={e: [[S * (1 + k / 100), 0.2 - k / 100] for k in range(-6, 7)] for e in tm['expiry'][[0, 3, 18]]},
                event={})
    lines = vol_view.read_lines(snap, None, 24.6)
    txt = ' '.join(lines)
    assert 'Term structure, per session' in txt and 'front − 30d' in txt and 'Coming sessions' in txt
    assert 'Fri 18 stands out' in txt
    fig = vol_view.figure(snap, None, 24.6)
    names = [tr.name for tr in fig.data]
    assert 'each session' in names and 'to each expiry, today' in names
    assert fig.layout.xaxis2.title.text == 'trading sessions to expiry'
    assert 'How the per-session vol is computed' in vol_view.read_html(snap, None, 24.6)


if __name__ == '__main__':
    for f in (test_flat_week_reads_flat_whatever_the_weekday, test_event_session_flagged_and_iv_error_is_not,
              test_iv_fallback_and_empty, test_real_snapshot_1214, test_card_reads_per_session):
        f()
        print('ok', f.__name__)
