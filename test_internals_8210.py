"""8.21.0 (9 Dec 2026): the Market internals volume tile counts stocks (Fabio 21:06: "Up vs down volume as stocks, not
total volume, like in DeepVue"; rule chosen 21:10: volume higher than the previous session). StockScanner/internals.py
(uvn / dvn, fill_missing, the nightly hook) and internals_view.py (the tile). Run: python -m pytest test_internals_8210.py"""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_view as iv  # noqa: E402
from StockScanner import internals as mi  # noqa: E402
from test_internals_8200 import _panel  # noqa: E402

OUT = HERE / 'StockScanner' / 'output'


def test_up_and_down_on_volume_rule():
    c, h, lo, v, spy = _panel()                          # UP rises and DN falls every session; volume flat
    r = mi.stock_counts(c, h, lo, v, spy).iloc[-1]
    assert (r['uvn'], r['dvn']) == (0, 0)               # flat volume: neither side
    v2 = v.copy()
    v2.iloc[-1, v2.columns.get_loc('UP')] = 2.5e6       # up on more volume
    v2.iloc[-1, v2.columns.get_loc('DN')] = 3.5e6       # down on more volume
    v2.iloc[-1, v2.columns.get_loc('CHEAP')] = 2e7      # outside the universe: never counted
    r = mi.stock_counts(c, h, lo, v2, spy).iloc[-1]
    assert (r['uvn'], r['dvn'], r['n']) == (1, 1, 2)
    v3 = v.copy()
    v3.iloc[-1, v3.columns.get_loc('UP')] = 1.5e6       # up on less volume: not counted
    v3.iloc[-2, v3.columns.get_loc('DN')] = 0.0         # no volume the session before: not counted
    v3.iloc[-1, v3.columns.get_loc('DN')] = 3.5e6
    r = mi.stock_counts(c, h, lo, v3, spy).iloc[-1]
    assert (r['uvn'], r['dvn']) == (0, 0)


def test_counts_stay_inside_their_side():
    c, h, lo, v, spy = _panel()
    rng = np.random.default_rng(3)
    v = v * pd.DataFrame(rng.uniform(0.5, 1.5, v.shape), index=v.index, columns=v.columns)
    cnt = mi.stock_counts(c, h, lo, v, spy)
    assert (cnt['uvn'] <= cnt['adv']).all() and (cnt['dvn'] <= cnt['dec']).all()
    assert (cnt['uvn'] + cnt['dvn'] <= cnt['n']).all()
    assert 'uvn' in mi.HIST_COLS and 'dvn' in mi.HIST_COLS


def _hist(tmp_path, uvn=(np.nan, 7.0), n=(100, 100)):
    d = pd.DataFrame({'date': pd.to_datetime(['2026-12-07', '2026-12-08']), 'src': 'scan', 'n': list(n),
                      'uvn': list(uvn), 'dvn': [np.nan, 9.0]})
    for col in mi.HIST_COLS:
        if col not in d.columns:
            d[col] = 1
    p = tmp_path / 'h.csv'
    mi._write(d, p, mi.HIST_COLS)
    return p


def test_fill_missing_writes_only_empty_cells(tmp_path):
    p = _hist(tmp_path)
    rows = pd.DataFrame({'date': pd.to_datetime(['2026-12-07', '2026-12-08']), 'n': [101, 100], 'uvn': [11, 99], 'dvn': [12, 99]})
    assert mi.fill_missing(rows, p, log=lambda *_: None) == 1
    h = mi.read_history(p).set_index('date')
    assert (h.loc['2026-12-07', 'uvn'], h.loc['2026-12-07', 'dvn']) == (11, 12)      # filled (universe within 2%)
    assert (h.loc['2026-12-08', 'uvn'], h.loc['2026-12-08', 'dvn']) == (7, 9)        # logged values unchanged
    assert mi.fill_missing(rows, p, log=lambda *_: None) == 0                        # nothing left to fill


def test_fill_missing_skips_a_different_universe(tmp_path):
    p = _hist(tmp_path)
    rows = pd.DataFrame({'date': pd.to_datetime(['2026-12-07']), 'n': [90], 'uvn': [11], 'dvn': [12]})
    assert mi.fill_missing(rows, p, log=lambda *_: None) == 0
    assert pd.isna(mi.read_history(p).set_index('date').loc['2026-12-07', 'uvn'])


def test_nightly_hook_fills_after_appending():
    src = inspect.getsource(mi.update_from_scan)
    assert src.index('append_new(') < src.index('fill_missing(')


def test_tile_counts_stocks():
    p = [x for x in iv.PAIRS if x['k'] == 'vol'][0]
    assert (p['s'], p['w'], p.get('den', 'n'), p.get('vol')) == ('uvn', 'dvn', 'n', None)
    H = pd.DataFrame({'n': [100, 100, 100], 'uvn': [30, 40, np.nan], 'dvn': [50, 20, np.nan]},
                     index=pd.to_datetime(['2026-12-04', '2026-12-07', '2026-12-08']))
    d = iv.tile_data(H, None, p, '1 year')
    assert d['date'] == pd.Timestamp('2026-12-07') and d['net'] == 20.0 and (d['hi'], d['lo'], d['n']) == (40, 20, 100)
    html = iv.tile_html(p, d, '1 year')
    assert 'of 100' in html and 'B ' not in html


def test_log_panel_rows_filled():
    h = mi.read_history(OUT / 'internals_history.csv')
    pan = h[h['src'].astype(str) == 'panel']
    assert len(pan) >= 6505 and pan[['uvn', 'dvn']].notna().all().all()
    assert ((pan['uvn'] + pan['dvn']) <= pan['n']).all() and ((pan['uvn'] <= pan['adv']) & (pan['dvn'] <= pan['dec'])).all()
