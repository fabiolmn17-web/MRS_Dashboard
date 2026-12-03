"""8.18.2: the daily update stores closed sessions only; rows stored mid-session are dropped or refreshed.

Prices are the stored mrs_history values of 20 Nov - 2 Dec 2026 and the IBKR closes of 2 Dec (SPY 738.86, VIX 18.38,
volume 22.05M). The S&P 500 close of 2 Dec is a test value (7404.50).
"""
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import pipeline

NY = ZoneInfo('America/New_York')


def ny(d, hh, mm):
    y, m, dd = map(int, d.split('-'))
    return datetime(y, m, dd, hh, mm, tzinfo=NY)


# date: (spy, spx, vix, skew, volume) as the closes Yahoo returns
CLOSES = {
    '2026-11-20': (689.81, 6910.39, 35.89, 138.84, 151.05e6),
    '2026-11-23': (722.29, 7237.17, 26.62, 140.37, 88.15e6),
    '2026-11-24': (718.78, 7201.09, 26.36, 139.16, 64.23e6),
    '2026-11-25': (716.70, 7182.78, 28.29, 142.06, 72.92e6),   # Yahoo VIX 28.29; the file holds the hand fix 26.80
    '2026-11-27': (728.32, 7297.49, 23.81, 145.90, 40.44e6),
    '2026-11-30': (732.92, 7344.73, 21.96, 148.46, 59.84e6),
    '2026-12-01': (739.05, 7404.20, 19.26, 152.58, 42.05e6),
    '2026-12-02': (738.86, 7404.50, 18.38, 151.90, 22.05e6),
}
PARTIAL_1202 = (739.18, 7406.83, 18.83, 152.58, 12.23e6)       # stored at 11:57 ET on 2 Dec


def yahoo(bars, extra=None):
    """Fake yfinance: bars = {date: (spy, spx, vix, skew, volume)}; extra = {ticker: {date: close}} added on top."""
    cols = {'SPY': 0, '^GSPC': 1, '^VIX': 2, '^SKEW': 3}

    class Tk:
        def __init__(self, sym):
            self.sym = sym

        def history(self, start=None, auto_adjust=True, **k):
            ser = {pd.Timestamp(d): v[cols[self.sym]] for d, v in bars.items()}
            ser.update({pd.Timestamp(d): v for d, v in (extra or {}).get(self.sym, {}).items()})
            vol = {pd.Timestamp(d): v[4] for d, v in bars.items()}
            idx = sorted(d for d in ser if d >= pd.Timestamp(start))
            df = pd.DataFrame({'Close': [ser[d] for d in idx]},
                              index=pd.DatetimeIndex(idx).tz_localize(NY) + pd.Timedelta(hours=0))
            if self.sym == 'SPY':
                df['Volume'] = [vol.get(d, np.nan) for d in idx]
            return df
    return SimpleNamespace(Ticker=Tk)


def hist_from(rows):
    out = []
    for d, (spy, spx, vix, skew, vol) in rows.items():
        r = {c: np.nan for c in pipeline.HIST_COLS}
        r.update(date=pd.Timestamp(d), spy=spy, spx=spx, vix=vix, skew=skew, volume=vol)
        out.append(r)
    return pd.DataFrame(out)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(pipeline, 'fetch_cboe_pc', lambda: pd.Series(dtype=float))
    monkeypatch.setattr(pipeline, 'score_dataframe', lambda h, verbose=False: h)


def run(monkeypatch, stored, bars, now, extra=None):
    monkeypatch.setattr(pipeline, 'yf', yahoo(bars, extra))
    h = pipeline.update_history(hist_from(stored), {}, now_ny=now)
    return h.set_index(pd.to_datetime(h['date']).dt.normalize())


def upto(d):
    return {k: v for k, v in CLOSES.items() if k <= d}


def test_cutoff():
    c = pipeline.closed_session_cutoff
    assert c(ny('2026-12-02', 11, 57)) == pd.Timestamp('2026-12-01')
    assert c(ny('2026-12-02', 16, 29)) == pd.Timestamp('2026-12-01')
    assert c(ny('2026-12-02', 16, 30)) == pd.Timestamp('2026-12-02')
    assert c(ny('2026-12-03', 3, 5)) == pd.Timestamp('2026-12-02')
    assert c(ny('2026-12-02', 23, 50)) == pd.Timestamp('2026-12-02')


def test_mid_session_run_does_not_store_today(monkeypatch):
    bars = upto('2026-12-01') | {'2026-12-02': PARTIAL_1202}          # Yahoo shows the live 2 Dec bar
    h = run(monkeypatch, upto('2026-11-30'), bars, ny('2026-12-02', 11, 57))
    assert h.index.max() == pd.Timestamp('2026-12-01')
    assert h.loc['2026-12-01', 'vix'] == pytest.approx(19.26)


def test_partial_row_is_refreshed(monkeypatch):
    stored = upto('2026-12-01') | {'2026-12-02': PARTIAL_1202}
    h = run(monkeypatch, stored, CLOSES, ny('2026-12-03', 3, 5))
    assert (h.index == pd.Timestamp('2026-12-02')).sum() == 1
    r = h.loc['2026-12-02']
    assert (r.spy, r.vix, r.volume, r.spx) == pytest.approx((738.86, 18.38, 22.05e6, 7404.50))


def test_row_of_open_session_is_dropped(monkeypatch):
    stored = upto('2026-12-02') | {'2026-12-03': (np.nan, np.nan, 18.90, np.nan, np.nan)}   # pre-market row
    bars = CLOSES | {'2026-12-03': (np.nan, np.nan, 18.90, np.nan, np.nan)}
    h = run(monkeypatch, stored, bars, ny('2026-12-03', 5, 0))
    assert h.index.max() == pd.Timestamp('2026-12-02')


def test_open_session_stored_after_the_close(monkeypatch):
    bars = CLOSES | {'2026-12-03': (741.00, 7425.00, 17.90, 150.0, 30e6)}
    h = run(monkeypatch, upto('2026-12-02'), bars, ny('2026-12-03', 16, 45))
    assert h.loc['2026-12-03', 'spy'] == pytest.approx(741.00)


def test_holiday_bar_is_not_stored(monkeypatch):
    extra = {'^VIX': {'2026-11-26': 26.80}}                           # VIX bar on Thanksgiving, no SPY bar
    h = run(monkeypatch, upto('2026-11-25'), CLOSES, ny('2026-11-30', 20, 0), extra)
    assert pd.Timestamp('2026-11-26') not in h.index
    assert pd.Timestamp('2026-11-30') in h.index


def test_rows_matching_the_close_are_left_alone(monkeypatch):
    stored = upto('2026-11-27')
    stored['2026-11-25'] = (716.50, 7182.78, 26.80, 142.06, 72.92e6)  # hand-fixed VIX, older SPY adjustment
    h = run(monkeypatch, stored, upto('2026-11-30'), ny('2026-11-30', 20, 0))
    assert h.loc['2026-11-25', 'vix'] == pytest.approx(26.80)         # S&P 500 matches: no refresh
    assert h.loc['2026-11-25', 'spy'] == pytest.approx(716.50)


def test_only_the_last_sessions_are_rechecked(monkeypatch):
    stored = upto('2026-12-02')
    stored['2026-11-23'] = (700.0, 7000.0, 30.0, 140.0, 1e6)          # old row, outside the last 3: untouched
    h = run(monkeypatch, stored, CLOSES, ny('2026-12-03', 3, 5))
    assert h.loc['2026-11-23', 'spy'] == pytest.approx(700.0)


def test_trim_to_closed():
    cut = pd.Timestamp('2026-12-02')
    naive = pd.Series([1, 2, 3], index=pd.to_datetime(['2026-12-01', '2026-12-02', '2026-12-03']))
    aware = naive.copy()
    aware.index = aware.index.tz_localize(NY)
    assert list(pipeline.trim_to_closed(naive, cut)) == [1, 2]
    assert list(pipeline.trim_to_closed(aware, cut)) == [1, 2]
    assert list(pipeline.trim_to_closed(naive.to_frame('c'), cut)['c']) == [1, 2]
    assert pipeline.trim_to_closed(None, cut) is None
    assert len(pipeline.trim_to_closed(naive.iloc[0:0], cut)) == 0
