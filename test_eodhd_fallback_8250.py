"""8.25.0 (16 Dec 2026): the last closed session from EODHD when Yahoo has not published it; catch-up / verify helper.

No network: Yahoo and EODHD are replaced. SPY closes 14 / 15 Dec 2026 are the real ones (697.43; 688.57 from Yahoo's
quote, when its daily history still ended on 14 Dec). The other 15 Dec values (S&P 500, VIX, SKEW, volume) and the stock
bars are test values.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import data_current
import eodhd_fallback
import pipeline
import update_data
from StockScanner import scanner
from test_closed_session_8182 import yahoo, hist_from, ny

NY = ZoneInfo('America/New_York')
D11, D14, D15, D16 = (pd.Timestamp(x) for x in ('2026-12-11', '2026-12-14', '2026-12-15', '2026-12-16'))
BARS = {'2026-12-10': (703.50, 7040.0, 26.23, 142.0, 69.8e6), '2026-12-11': (705.29, 7060.0, 23.25, 140.9, 61.2e6),
        '2026-12-14': (697.43, 6985.0, 24.61, 143.6, 51.8e6)}
EOD_1215 = {'spy': 688.57, 'spx': 6895.0, 'vix': 25.90, 'skew': 144.0, 'volume': 70.1e6}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(pipeline, 'fetch_cboe_pc', lambda: pd.Series(dtype=float))
    monkeypatch.setattr(pipeline, 'score_dataframe', lambda h, verbose=False: h)
    monkeypatch.delenv('EODHD_API_KEY', raising=False)


def _update(monkeypatch, stored, bars, now, eod=None):
    calls = []

    def fake(day, log=print):
        calls.append(pd.Timestamp(day))
        return dict(eod or {})
    monkeypatch.setattr(eodhd_fallback, 'session_closes', fake)
    monkeypatch.setattr(pipeline, 'yf', yahoo(bars))
    h = pipeline.update_history(hist_from(stored), {}, now_ny=now)
    return h.set_index(pd.to_datetime(h['date']).dt.normalize()), calls


def test_last_closed_session():
    f = pipeline.last_closed_session
    assert f(pd.Timestamp('2026-12-15')) == D15
    assert f(pd.Timestamp('2026-12-19')) == pd.Timestamp('2026-12-18')     # Saturday -> Friday
    assert f(pd.Timestamp('2026-12-25')) == pd.Timestamp('2026-12-24')     # Christmas (Friday) -> Thursday
    assert f(pd.Timestamp('2026-11-26')) == pd.Timestamp('2026-11-25')     # Thanksgiving


def test_yahoo_missing_session_comes_from_eodhd(monkeypatch):
    h, calls = _update(monkeypatch, BARS, BARS, ny('2026-12-16', 4, 31), EOD_1215)
    assert calls == [D15]
    assert D15 in h.index
    for k, v in EOD_1215.items():
        assert h.at[D15, k] == pytest.approx(v)
    assert h.at[D14, 'spy'] == pytest.approx(697.43)                      # earlier rows untouched


def test_no_eodhd_bar_no_row(monkeypatch):
    h, calls = _update(monkeypatch, BARS, BARS, ny('2026-12-16', 4, 31), {})
    assert calls == [D15] and D15 not in h.index and h.index.max() == D14
    h, _ = _update(monkeypatch, BARS, BARS, ny('2026-12-16', 4, 31), {'spy': 688.57})     # no VIX: not used
    assert D15 not in h.index


def test_implausible_eodhd_close_not_used(monkeypatch):
    h, _ = _update(monkeypatch, BARS, BARS, ny('2026-12-16', 4, 31), {**EOD_1215, 'spy': 68.86})
    assert D15 not in h.index


def test_eodhd_not_asked_when_yahoo_has_the_session(monkeypatch):
    bars = BARS | {'2026-12-15': (688.57, 6895.0, 25.90, 144.0, 70.1e6)}
    h, calls = _update(monkeypatch, BARS, bars, ny('2026-12-16', 4, 31), EOD_1215)
    assert calls == [] and h.at[D15, 'spy'] == pytest.approx(688.57)


def test_eodhd_not_asked_before_the_close_or_when_stored(monkeypatch):
    _, calls = _update(monkeypatch, BARS, BARS, ny('2026-12-15', 15, 0), EOD_1215)       # 15 Dec still trading
    assert calls == []
    stored = BARS | {'2026-12-15': tuple(EOD_1215[k] for k in ('spy', 'spx', 'vix', 'skew', 'volume'))}
    _, calls = _update(monkeypatch, stored, BARS, ny('2026-12-16', 4, 31), EOD_1215)     # row already stored
    assert calls == []


def test_yahoo_bar_replaces_the_eodhd_row_when_it_differs(monkeypatch):
    stored = BARS | {'2026-12-15': tuple(EOD_1215[k] for k in ('spy', 'spx', 'vix', 'skew', 'volume'))}
    bars = BARS | {'2026-12-15': (688.50, 6893.2, 25.84, 143.5, 70.4e6), '2026-12-16': (694.0, 6950.0, 24.0, 143.0, 50e6)}
    h, calls = _update(monkeypatch, stored, bars, ny('2026-12-16', 17, 0), EOD_1215)
    assert calls == []
    assert h.at[D15, 'spx'] == pytest.approx(6893.2) and h.at[D15, 'vix'] == pytest.approx(25.84)
    assert D16 in h.index


def test_no_key_means_no_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('network call without a key')
    monkeypatch.setattr(eodhd_fallback, '_get', boom)
    logs = []
    assert eodhd_fallback.us_bars(D15, log=logs.append).empty
    assert eodhd_fallback.session_closes(D15, log=logs.append) == {}
    assert eodhd_fallback.split_codes(D15) == set() and np.isnan(eodhd_fallback.index_close('VIX.INDX', D15))
    assert any('no EODHD_API_KEY' in m for m in logs)


def test_us_bars_parses_bulk_rows_and_never_logs_the_key(monkeypatch):
    monkeypatch.setenv('EODHD_API_KEY', 'SECRET123')
    rows = [{'code': 'SPY', 'exchange_short_name': 'US', 'date': '2026-12-15', 'open': 696.1, 'high': 697.2, 'low': 686.9,
             'close': 688.57, 'adjusted_close': 688.57, 'volume': 70100000},
            {'code': 'BRK-B', 'date': '2026-12-15', 'open': 480, 'high': 482, 'low': 476, 'close': 477.5, 'volume': 3e6},
            {'code': 'OLD', 'date': '2026-12-12', 'open': 1, 'high': 1, 'low': 1, 'close': 1, 'volume': 1}]
    monkeypatch.setattr(eodhd_fallback, '_get', lambda path, **p: rows)
    b = eodhd_fallback.us_bars(D15)
    assert list(b.index) == ['SPY', 'BRK-B'] and b.at['SPY', 'Close'] == pytest.approx(688.57)

    class Boom(Exception):
        response = type('R', (), {'status_code': 401})()

    def fail(path, **p):
        raise Boom('https://eodhd.com/api/eod-bulk-last-day/US?api_token=SECRET123')
    monkeypatch.setattr(eodhd_fallback, '_get', fail)
    logs = []
    assert eodhd_fallback.us_bars(D15, log=logs.append).empty
    assert logs and 'HTTP 401' in logs[0] and all('SECRET123' not in m for m in logs)


def _frame(last_day, closes):
    idx = pd.bdate_range(end=last_day, periods=len(closes))
    return pd.DataFrame({'Open': closes, 'High': closes, 'Low': closes, 'Close': closes, 'Volume': [1e6] * len(closes)},
                        index=idx)


def test_append_bars_rules():
    pd_ = {'SPY': _frame(D14, [705.29, 697.43]), 'AAA': _frame(D14, [10.0, 10.5]), 'SPL': _frame(D14, [100.0, 100.0]),
           'JMP': _frame(D14, [50.0, 50.0]), 'OLD': _frame(D11, [20.0, 20.0]), 'NOB': _frame(D14, [5.0, 5.0])}
    bars = pd.DataFrame({'Open': [696.1, 10.4, 10.0, 90.0, 20.0], 'High': [697.2, 10.9, 10.1, 91.0, 20.0],
                         'Low': [686.9, 10.3, 9.9, 89.0, 20.0], 'Close': [688.57, 10.8, 10.0, 90.0, 20.0],
                         'Volume': [70.1e6, 2e6, 1e6, 1e6, 1e6]}, index=['SPY', 'AAA', 'SPL', 'JMP', 'OLD'])
    logs = []
    n = eodhd_fallback.append_bars(pd_, list(pd_), D15, D14, log=logs.append, bars=bars, splits={'SPL'})
    assert n == 2                                                          # SPY, AAA
    assert pd_['SPY'].index.max() == D15 and pd_['SPY']['Close'].iloc[-1] == pytest.approx(688.57)
    assert pd_['AAA'].loc[D15, 'Volume'] == pytest.approx(2e6)
    assert pd_['SPL'].index.max() == D14                                   # split that day
    assert pd_['JMP'].index.max() == D14                                   # +80%: not used
    assert pd_['OLD'].index.max() == D11                                   # two sessions behind: not filled
    assert pd_['NOB'].index.max() == D14                                   # no EODHD bar
    assert 'added for 2 of 5' in logs[-1]


def test_scanner_prev_session_and_fill(monkeypatch):
    assert scanner.prev_session(D15) == D14
    assert scanner.prev_session(pd.Timestamp('2026-12-14')) == pd.Timestamp('2026-12-11')
    assert scanner.prev_session(pd.Timestamp('2026-11-27')) == pd.Timestamp('2026-11-25')     # Thanksgiving
    got = {}
    monkeypatch.setattr(eodhd_fallback, 'append_bars', lambda pdict, t, day, prev, log: got.update(day=day, prev=prev) or 7)
    assert scanner.fill_from_eodhd({}, ['SPY'], D15, print) == 7 and got == {'day': D15, 'prev': D14}
    monkeypatch.setattr(eodhd_fallback, 'append_bars', lambda *a: (_ for _ in ()).throw(RuntimeError('x')))
    assert scanner.fill_from_eodhd({}, ['SPY'], D15, lambda m: None) == 0                      # never raises


def test_log_sessions():
    h = pd.DataFrame({'date': [D11, D14, D15], 'pedal': ['x', 'y', np.nan]})
    assert update_data.log_sessions(h, 'pedal', D14) == [D14]              # Yahoo still at 14 Dec: as before
    assert update_data.log_sessions(h, 'pedal', D15) == [D15]
    h2 = pd.concat([h, pd.DataFrame({'date': [D16], 'pedal': [np.nan]})], ignore_index=True)
    assert update_data.log_sessions(h2, 'pedal', D16) == [D15, D16]        # 15 Dec (from EODHD) gets its line too
    assert update_data.log_sessions(h2, 'missing_col', D16) == [D14, D15, D16]
    w = h2.copy()
    assert update_data.write_row(w, D15, {'pedal': 'z', 'n_eff5': 1.5}) and w.loc[2, 'pedal'] == 'z'
    assert not update_data.write_row(w, pd.Timestamp('2026-12-17'), {'pedal': 'q'})


def test_data_current(tmp_path):
    hp, sp, ip = tmp_path / 'h.csv', tmp_path / 's.csv', tmp_path / 'i.csv'
    pd.DataFrame({'date': ['2026-12-11', '2026-12-14'], 'spy': [1, 2]}).to_csv(hp, index=False)
    pd.DataFrame({'ticker': ['A', 'B'], 'data_through': ['2026-12-15', '2026-12-15']}).to_csv(sp, index=False)
    pd.DataFrame({'ETF': ['X', 'Y'], 'last_bar': ['2026-12-14', '2026-12-15']}).to_csv(ip, index=False)
    files = {'daily': hp, 'scanner': sp, 'industry': ip}
    e = data_current.expected
    assert e(datetime(2026, 12, 16, 4, 31, tzinfo=NY)) == D15
    assert e(datetime(2026, 12, 15, 16, 29, tzinfo=NY)) == D14
    assert e(datetime(2026, 12, 15, 16, 30, tzinfo=NY)) == D15
    assert e(datetime(2026, 12, 19, 10, 0, tzinfo=NY)) == pd.Timestamp('2026-12-18')
    st = data_current.state('daily', datetime(2026, 12, 16, 4, 31, tzinfo=NY), files)
    assert not st['current'] and st['behind'] == ['daily']
    st = data_current.state('scanner', datetime(2026, 12, 16, 4, 31, tzinfo=NY), files)
    assert st['current'] and st['got']['industry'] == D15                  # newest last_bar
    st = data_current.state('scanner', datetime(2026, 12, 16, 17, 0, tzinfo=NY), files)
    assert not st['current'] and set(st['behind']) == {'scanner', 'industry'}
    assert data_current.data_date('daily', {**files, 'daily': tmp_path / 'nope.csv'}) is None
    tl = data_current.too_late
    assert not tl(D15, datetime(2026, 12, 15, 16, 32, tzinfo=NY))         # the 16:31 ET run only warns
    assert not tl(D15, datetime(2026, 12, 15, 23, 59, tzinfo=NY))
    assert tl(D15, datetime(2026, 12, 16, 0, 0, tzinfo=NY))                # 06:00 Berlin
    assert data_current.main(['bogus', 'daily']) == 2
