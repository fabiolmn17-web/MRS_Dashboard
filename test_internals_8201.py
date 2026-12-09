"""8.20.1 (9 Dec 2026): Market internals, SPY current when the breadth log is behind (Fabio: "in this chart SPY is above
the 200sma" while SPY had closed below it on 4 Dec). The chart and the read line take SPY from the app's daily SPY frame
up to the latest close and mark the stretch the log has not reached; no session still trading is written.
Run: python -m pytest test_internals_8201.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_view as iv  # noqa: E402
from StockScanner import internals as mi  # noqa: E402

OUT = HERE / 'StockScanner' / 'output'


def _frames():
    """The log cut at 12 Nov (as before the first scan rows) and a live SPY frame that falls below its 200-day in Dec."""
    H0, G0 = iv.load(OUT / 'internals_history.csv', OUT / 'internals_groups.csv')
    H = H0.loc[:'2026-11-12']
    spy_log = H['spy'].dropna().loc['2025-01-01':]
    ext = pd.bdate_range('2026-11-13', '2026-12-08')
    live = pd.concat([spy_log, pd.Series(np.linspace(752.0, 724.36, len(ext)), index=ext)])
    live_df = pd.DataFrame({'Close': live.to_numpy(), 'Volume': 1e8},
                           index=live.index.tz_localize('America/New_York'))      # yfinance-style frame
    return H, G0, live_df


def test_live_spy_reads_the_app_frame():
    _, _, live_df = _frames()
    s = iv.live_spy(live_df)
    assert s is not None and s.index.tz is None and s.index[-1] == pd.Timestamp('2026-12-08') and s.iloc[-1] == 724.36
    assert iv.live_spy(live_df.rename(columns={'Close': 'close'})) is not None
    assert iv.live_spy(live_df.iloc[-100:]) is None and iv.live_spy(None) is None
    assert iv.live_spy(pd.DataFrame({'x': [1.0] * 300})) is None


def test_read_line_dates_spy_when_the_log_is_behind():
    H, G, live_df = _frames()
    old = iv.read_line(H, G, '1 year')
    assert 'SPY above its own 200-day, 200-day filter ON' in old          # 12 Nov, as logged
    new = iv.read_line(H, G, '1 year', live_df)
    assert 'SPY on 08 Dec: below its own 200-day, 200-day filter OFF' in new, new
    assert new.startswith('12 Nov 2026 close:')                          # breadth keeps its own date
    html = iv.section_html(H, G, '1 year', scan_through='2026-12-08', spy_live=live_df)
    assert 'SPY on 08 Dec: below' in html and 'The internals log ends 12 Nov' in html


def test_figure_runs_spy_to_the_latest_close_and_marks_the_gap():
    H, _, live_df = _frames()
    fig = iv.figure(H, '6 months', spy_live=live_df)
    spy = [t for t in fig.data if t.name == 'SPY'][0]
    assert pd.Timestamp(spy.x[-1]) == pd.Timestamp('2026-12-08') and abs(spy.y[-1] - 724.36) < 1e-9
    texts = [a.text or '' for a in fig.layout.annotations]
    assert any('breadth logged to 12 Nov · SPY to 08 Dec' in t for t in texts), texts
    assert any(t.startswith('SPY 08 Dec 724.36 · 200-day') for t in texts), texts
    grey = [s for s in fig.layout.shapes if s.type == 'rect' and s.fillcolor == iv.MUTED]
    assert len(grey) == 2                                                # the not-logged stretch, breadth panels
    sma = [t for t in fig.data if t.name == 'SPY 200-day'][0]
    assert sma.y[-1] > spy.y[-1]                                         # SPY below its line at the end
    # all history: the log's SPY before the live frame starts, the live frame after
    fa = iv.figure(H, 'All history', spy_live=live_df)
    assert list(iv.WINDOWS) == ['6 months', '1 year', '3 years', 'All history'] and iv.DEFAULT_WINDOW == '1 year'
    sa = [t for t in fa.data if t.name == 'SPY'][0]
    assert pd.Timestamp(sa.x[0]) == H.index[0] and pd.Timestamp(sa.x[-1]) == pd.Timestamp('2026-12-08')
    # no live frame: as in 8.20.0
    f0 = iv.figure(H, '6 months')
    s0 = [t for t in f0.data if t.name == 'SPY'][0]
    assert len(f0.data) == 6 and pd.Timestamp(s0.x[-1]) == pd.Timestamp('2026-11-12')
    assert not any('breadth logged to' in (a.text or '') for a in f0.layout.annotations)


def test_live_spy_up_to_date_draws_no_gap():
    H, _, live_df = _frames()
    cut = live_df[live_df.index.tz_localize(None) <= pd.Timestamp('2026-11-12')]
    fig = iv.figure(H, '6 months', spy_live=cut)
    assert not any('breadth logged to' in (a.text or '') for a in fig.layout.annotations)


def _price_data(n_t=12, n_d=300):
    rng = np.random.default_rng(5)
    idx = pd.bdate_range('2025-01-01', periods=n_d)
    spy = 400 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_d)))
    pdx = {'SPY': pd.DataFrame({'Close': spy}, index=idx)}
    for j in range(n_t):
        c = 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n_d)))
        pdx[f'T{j}'] = pd.DataFrame({'High': c * 1.01, 'Low': c * 0.99, 'Close': c, 'Volume': 1e6}, index=idx)
    return pdx, idx


def test_no_session_after_the_last_closed_one():
    pdx, idx = _price_data()
    cut = idx[-5]
    rows = mi.scan_rows(pdx, list(pdx), pdx['SPY'], last_ok=cut)
    assert pd.Timestamp(rows['date'].max()) == cut
    full = mi.scan_rows(pdx, list(pdx), pdx['SPY'], last_ok=idx[-1])
    assert pd.Timestamp(full['date'].max()) == idx[-1]


def test_groups_drop_a_session_still_trading(tmp_path):
    idx = pd.bdate_range('2024-01-01', periods=320)
    k = np.arange(320)
    e = pd.DataFrame({'SPY': 400 * 1.0005 ** k, 'IUP': 30 * 1.002 ** k, 'XLK': 100 * 1.001 ** k}, index=idx)
    p = tmp_path / 'g.csv'
    assert mi.update_groups(['IUP'], ['XLK'], p, print, download=lambda t: e, last_ok=idx[-3]) > 0
    g = pd.read_csv(p, parse_dates=['date'])
    assert g['date'].max() == idx[-3]


def test_app_passes_the_live_frame():
    app = (HERE / 'app.py').read_text(encoding='utf-8')
    assert 'scan_through=_mi_through, spy_live=_eg_src)' in app
    assert 'internals_view.figure(_mi_H, _mi_win, spy_live=_eg_src)' in app


if __name__ == '__main__':
    import tempfile
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            if 'tmp_path' in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print('ok', name)
