"""8.26.0 (16 Dec 2026): the page adds the last session from bars_fill.csv when Yahoo has not published it.

No network. SPY 14 / 15 Dec 2026 closes are real (697.43; 688.57 from Yahoo's quote while its history ended on 14 Dec);
other bars are test values.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bars_fill
import eodhd_fallback

D11, D14, D15, D16 = (pd.Timestamp(x) for x in ('2026-12-11', '2026-12-14', '2026-12-15', '2026-12-16'))


def fill_df(rows):
    df = pd.DataFrame(rows, columns=bars_fill.COLS)
    df['date'] = pd.to_datetime(df['date'])
    return df


FILL = fill_df([['2026-12-15', 'SPY', 696.1, 697.2, 686.9, 688.57, 70.1e6, 'eodhd'],
                ['2026-12-15', 'QQQ', 630.0, 631.0, 624.0, 626.42, 50e6, 'eodhd'],
                ['2026-12-15', '^VIX3M', 25.1, 25.1, 25.1, 25.1, np.nan, 'eodhd'],
                ['2026-12-15', 'XLK', 280.0, 281.0, 276.0, 277.0, 9e6, 'eodhd'],
                ['2026-12-15', 'XLF', 50.0, 50.5, 49.6, 49.9, 30e6, 'eodhd'],
                ['2026-12-15', 'JMP', 10, 10, 10, 30.0, 1e6, 'eodhd']])


def ohlc(last, closes, cols=('Open', 'High', 'Low', 'Close', 'Volume'), tz=None):
    idx = pd.bdate_range(end=last, periods=len(closes))
    idx = idx.tz_localize(tz) if tz else idx
    d = {c: closes for c in cols if c.lower() != 'volume'}
    if any(c.lower() == 'volume' for c in cols):
        d[[c for c in cols if c.lower() == 'volume'][0]] = [1_000_000] * len(closes)
    return pd.DataFrame(d, index=idx)


def test_apply_chart_frame():
    h = ohlc(D14, [705.29, 697.43])
    out = bars_fill.apply(h, 'SPY', FILL)
    assert out.index[-1] == D15 and out['Close'].iloc[-1] == pytest.approx(688.57)
    assert out.loc[D15, 'Low'] == pytest.approx(686.9) and out.loc[D15, 'Volume'] == pytest.approx(70.1e6)
    assert len(h) == 2                                                     # input not modified


def test_apply_lower_case_and_tz_and_series():
    a = bars_fill.apply(ohlc(D14, [640.0, 631.66], cols=('open', 'high', 'low', 'close')), 'QQQ', FILL)
    assert a.index[-1] == D15 and a['close'].iloc[-1] == pytest.approx(626.42)
    t = bars_fill.apply(ohlc(D14, [705.29, 697.43], tz='America/New_York'), 'SPY', FILL)
    assert t.index[-1] == pd.Timestamp('2026-12-15', tz='America/New_York')
    v3 = pd.Series([24.0, 24.7], index=pd.bdate_range(end=D14, periods=2))
    assert bars_fill.apply(v3, '^VIX3M', FILL).iloc[-1] == pytest.approx(25.1)


def test_apply_leaves_frames_alone():
    h = ohlc(D15, [697.43, 688.50])                                        # Yahoo already has 15 Dec: Yahoo wins
    assert bars_fill.apply(h, 'SPY', FILL)['Close'].iloc[-1] == pytest.approx(688.50)
    h = ohlc(D11, [700.0, 705.29])                                         # two sessions behind: no gap filled
    assert bars_fill.apply(h, 'SPY', FILL).index[-1] == D11
    h = ohlc(D14, [10.0, 10.0])                                            # +200%: not used
    assert bars_fill.apply(h, 'JMP', FILL).index[-1] == D14
    assert bars_fill.apply(ohlc(D14, [5.0, 5.0]), 'NONE', FILL).index[-1] == D14
    assert bars_fill.apply(None, 'SPY', FILL) is None
    empty = pd.DataFrame(columns=bars_fill.COLS)
    assert bars_fill.apply(ohlc(D14, [1.0, 1.0]), 'SPY', empty).index[-1] == D14


def test_apply_closes_coverage_rule():
    idx = pd.bdate_range(end=D14, periods=3)
    wide = pd.DataFrame({'XLK': [282, 283, 281.0], 'XLF': [50.2, 50.4, 50.1]}, index=idx)
    out = bars_fill.apply_closes(wide, FILL)
    assert out.index[-1] == D15 and out.at[D15, 'XLK'] == pytest.approx(277.0)
    wide3 = wide.assign(XLU=[80.0, 80.5, 81.0])
    out3 = bars_fill.apply_closes(wide3, FILL, min_share=0.6)
    assert out3.index[-1] == D15 and np.isnan(out3.at[D15, 'XLU'])
    assert bars_fill.apply_closes(wide3, FILL).index[-1] == D14           # 2 of 3 < 80%: no row
    rs, rv, rc = bars_fill.apply_risk(ohlc(D14, [705.29, 697.43], cols=('open', 'high', 'low', 'close')),
                                      pd.Series([24.0, 24.7], index=pd.bdate_range(end=D14, periods=2)), wide, FILL)
    assert rs.index[-1] == rv.index[-1] == rc.index[-1] == D15


def test_note():
    assert 'EODHD' in bars_fill.note(['SPY'], D15, FILL)
    assert bars_fill.note(['SPY'], D14, FILL) == '' and bars_fill.note(['XLU'], D15, FILL) == ''


def test_write_prune_and_read(tmp_path):
    p = tmp_path / 'f.csv'
    rows = [[d, 'SPY', 1, 1, 1, 1, 1, 'eodhd'] for d in ('2026-12-04', '2026-12-07', '2026-12-08', '2026-12-09',
                                                          '2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15')]
    bars_fill.write(fill_df(rows), p)
    r = bars_fill.read(p)
    assert list(r['date'].dt.strftime('%m-%d')) == ['12-09', '12-10', '12-11', '12-14', '12-15']     # last 5 kept
    assert bars_fill.prune(pd.Timestamp('2026-12-17'), p) is True
    assert bars_fill.read(p)['date'].min() == D11
    assert bars_fill.prune(pd.Timestamp('2026-12-17'), p) is False


def test_refresh_and_build(tmp_path, monkeypatch):
    p = tmp_path / 'f.csv'
    bars = pd.DataFrame({'Open': [696.1, 630.0, 1.0, 5.0], 'High': [697.2, 631.0, 1.0, 5.0], 'Low': [686.9, 624.0, 1.0, 5.0],
                         'Close': [688.57, 626.42, 1.0, 5.0], 'Volume': [70.1e6, 50e6, 1, 1]}, index=['SPY', 'QQQ', 'SPL', 'ZZZ'])
    calls = []
    monkeypatch.setattr(eodhd_fallback, 'us_bars', lambda day, log=print, symbols=None: calls.append(day) or bars)
    monkeypatch.setattr(eodhd_fallback, 'split_codes', lambda day, log=print: {'SPL'})
    monkeypatch.setattr(eodhd_fallback, 'index_close', lambda code, day, log=print: 25.1 if code == 'VIX3M.INDX' else np.nan)
    logs = []
    assert bars_fill.refresh(D15, logs.append, p, names=['SPY', 'QQQ', 'SPL', 'XLK'], yahoo=D15) == 0 and calls == []
    n = bars_fill.refresh(D15, logs.append, p, names=['SPY', 'QQQ', 'SPL', 'XLK'], yahoo=D14)
    r = bars_fill.read(p)
    assert n == 3 and set(r['ticker']) == {'SPY', 'QQQ', '^VIX3M'}                # split and missing left out
    assert r.loc[r['ticker'] == 'SPY', 'close'].iloc[0] == pytest.approx(688.57)
    assert bars_fill.refresh(D15, logs.append, p, names=['SPY'], yahoo=D14) == 0 and len(calls) == 1    # already there
    monkeypatch.setattr(eodhd_fallback, 'us_bars', lambda day, log=print, symbols=None: pd.DataFrame(columns=['Close']))
    monkeypatch.setattr(eodhd_fallback, 'index_close', lambda code, day, log=print: np.nan)
    assert bars_fill.build(D16, ['SPY'], logs.append, tmp_path / 'g.csv') == 0 and not (tmp_path / 'g.csv').exists()


def test_tickers_and_sector_list(tmp_path):
    pd.DataFrame({'ETF': ['IGV', 'SMH']}).to_csv(tmp_path / 'industry_rs.csv', index=False)
    pd.DataFrame({'ticker': ['AAPL', 'brk-b']}).to_csv(tmp_path / 'scan_results.csv', index=False)
    t = bars_fill.tickers(tmp_path)
    assert t[:3] == ['SPY', 'QQQ', 'RSP'] and {'XLK', 'IGV', 'SMH', 'AAPL', 'BRK-B'} <= set(t)
    src = (Path(bars_fill.__file__).parent / 'app.py').read_text(encoding='utf-8')
    block = src[src.index('SECTOR_MAP = {'):]
    block = block[:block.index('}')]
    assert tuple(re.findall(r"'([A-Z]{2,5})'\s*:", block)) == bars_fill.SECTORS
