"""8.26.1 (16 Dec 2026): Yahoo returned SPY 15 Dec with open / high / low / volume but no close (chart data, 06:45 ET:
open 701.15, high 701.88, low 688.45, volume 74,816,897, close null; quote 688.57). Such a row counts as missing.
Fill bar values other than the SPY close are test values."""
import types

import numpy as np
import pandas as pd
import pytest

import bars_fill
from test_bars_fill_8260 import FILL, D14, D15

NAN_ROW = {'open': 701.15, 'high': 701.88, 'low': 688.45, 'close': np.nan}


def yahoo_like(cols_lower=True, tz=None):
    idx = pd.DatetimeIndex([pd.Timestamp('2026-12-11'), D14, D15])
    idx = idx.tz_localize(tz) if tz else idx
    df = pd.DataFrame({'open': [702.84, 707.55, 701.15], 'high': [711.43, 711.64, 701.88], 'low': [701.79, 697.33, 688.45],
                       'close': [705.29, 697.43, np.nan], 'volume': [61188900, 51787600, 74816897]}, index=idx)
    return df if cols_lower else df.rename(columns=str.title)


def test_nan_close_row_is_replaced_by_the_fill():
    for f in (yahoo_like(True), yahoo_like(False), yahoo_like(False, 'America/New_York')):
        out = bars_fill.apply(f, 'SPY', FILL)
        cc = bars_fill._close_col(out)
        assert len(out) == 3 and pd.Timestamp(out.index[-1]).tz_localize(None) == D15
        assert out[cc].iloc[-1] == pytest.approx(688.57) and out[cc].notna().all()


def test_nan_close_row_without_fill_is_left_alone():
    f = yahoo_like()
    assert bars_fill.apply(f, 'SPY', FILL.iloc[0:0]) is f
    assert bars_fill.apply(f, 'NONE', FILL) is f


def test_risk_and_closes_with_empty_rows():
    spy = yahoo_like()[['open', 'high', 'low', 'close']]
    v3 = pd.Series([24.0, 24.7, np.nan], index=spy.index)
    wide = pd.DataFrame({'XLK': [282, 281.0, np.nan], 'XLF': [50.2, 50.1, np.nan]}, index=spy.index)
    rs, rv, rc = bars_fill.apply_risk(spy, v3, wide, FILL)
    assert rs['close'].iloc[-1] == pytest.approx(688.57) and rv.iloc[-1] == pytest.approx(25.1)
    assert rc.loc[D15, 'XLK'] == pytest.approx(277.0) and len(rc) == 3
    partial = wide.copy(); partial.loc[D15, 'XLK'] = 276.5                    # half filled by Yahoo: below 80%
    assert bars_fill.apply_closes(partial, FILL).loc[D15, 'XLK'] == pytest.approx(277.0)


def test_yahoo_last_ignores_a_row_without_close(monkeypatch):
    import yfinance
    frame = yahoo_like(False, 'America/New_York')
    monkeypatch.setattr(yfinance, 'Ticker', lambda t: types.SimpleNamespace(history=lambda **k: frame))
    assert bars_fill.yahoo_last('SPY') == D14
    full = frame.copy(); full.iloc[-1, full.columns.get_loc('Close')] = 688.57
    monkeypatch.setattr(yfinance, 'Ticker', lambda t: types.SimpleNamespace(history=lambda **k: full))
    assert bars_fill.yahoo_last('SPY') == D15
