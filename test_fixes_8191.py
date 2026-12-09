"""8.19.1 (9 Dec 2026): two nightly outputs came back empty and the runs reported success.
(a) industry_holdings.csv held a header only (no holdings from the data source for any of the 44 ETFs): an ETF whose fetch
    comes back empty now keeps its last saved top-10 list, dated (industry.previous_holdings / fill_missing_holdings), and
    the lists say when holdings are missing or carried (market_state.holdings_note).
(b) the Yahoo vol backup stored days without IVs (started after ~05:30 UTC): such days are not stored, and the Vol
    surface card skips them (vol_core.usable; vol_view.merged / latest / last_date)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_state as ms
import vol_core
import vol_view
from StockScanner import industry as ind

OFF = dict(on=False, spy_12m=0.10, risk_off=True, why='SPY in the dip window (DIP ZONE or ≤ 20 sessions after)')


# ── (a) holdings ────────────────────────────────────────────────────────────────────────────────────────────
def _prev_file(tmp_path, header_only=False):
    p = tmp_path / 'industry_holdings.csv'
    if header_only:
        p.write_text('next_earnings\n', encoding='utf-8')
    else:
        pd.DataFrame({'ETF': ['CIBR', 'CIBR', 'PHO'], 'rank': [2, 1, 1], 'ticker': ['CRWD', 'PANW', 'ECL'],
                      'name': ['CrowdStrike', 'Palo Alto', 'Ecolab'], 'weight': [0.07, 0.08, 0.09],
                      'as_of': ['2026-12-08'] * 3, 'next_earnings': ['', '', '']}).to_csv(p, index=False)
    return p


def test_previous_holdings_reads_last_file(tmp_path):
    prev = ind.previous_holdings(_prev_file(tmp_path))
    assert set(prev) == {'CIBR', 'PHO'}
    assert prev['CIBR']['ticker'].tolist() == ['PANW', 'CRWD']                     # sorted by rank
    assert prev['CIBR']['holdings_asof'].tolist() == ['2026-12-08'] * 2            # old files: the as_of column
    assert ind.previous_holdings(_prev_file(tmp_path, header_only=True)) == {}     # the 9 Dec stub
    assert ind.previous_holdings(tmp_path / 'missing.csv') == {}


def test_fill_missing_holdings_keeps_last_lists(tmp_path):
    prev = ind.previous_holdings(_prev_file(tmp_path))
    fresh = pd.DataFrame({'ticker': ['AAA'], 'name': ['A'], 'weight': [0.1], 'rank': [1]})
    out, f, c, n = ind.fill_missing_holdings({'CIBR': pd.DataFrame(), 'PHO': fresh, 'SKYY': pd.DataFrame()}, prev, '2026-12-09')
    assert f == ['PHO'] and c == ['CIBR'] and n == ['SKYY']
    assert out['CIBR']['ticker'].tolist() == ['PANW', 'CRWD'] and set(out['CIBR']['holdings_asof']) == {'2026-12-08'}
    assert out['PHO']['holdings_asof'].tolist() == ['2026-12-09'] and out['SKYY'].empty
    # a 9 Dec-like night: nothing fetched, nothing saved before -> nothing invented
    out, f, c, n = ind.fill_missing_holdings({'CIBR': pd.DataFrame()}, {}, '2026-12-09')
    assert (f, c, n) == ([], [], ['CIBR'])


def _px(seed, n=300):
    r = np.random.default_rng(seed).normal(0.0005, 0.01, n)
    c = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range('2025-10-01', periods=n)
    return pd.DataFrame({'Open': c, 'High': c * 1.01, 'Low': c * 0.99, 'Close': c, 'Volume': 1e6}, index=idx)


def test_build_tables_carry_holdings_date_and_never_write_a_stub():
    prices = {t: _px(i) for i, t in enumerate(['SPY', 'CIBR', 'PANW', 'CRWD'])}
    hold = {'CIBR': pd.DataFrame({'ticker': ['PANW', 'CRWD'], 'name': ['P', 'C'], 'weight': [0.08, 0.07], 'rank': [1, 2],
                                  'holdings_asof': ['2026-12-08'] * 2})}
    _, h = ind.build_industry_tables(prices, hold, as_of='2026-12-09')
    assert len(h) == 2 and h['holdings_asof'].tolist() == ['2026-12-08'] * 2 and h['as_of'].tolist() == ['2026-12-09'] * 2
    _, h0 = ind.build_industry_tables(prices, {'CIBR': pd.DataFrame()}, as_of='2026-12-09')
    assert len(h0) == 0 and {'ETF', 'ticker', 'holdings_asof'} <= set(h0.columns)


def test_holdings_note_text():
    stub = pd.DataFrame(columns=['next_earnings'])
    assert 'none in the latest nightly file' in ms.holdings_note(stub)
    assert 'none in the latest nightly file' in ms.holdings_note(None)
    full = pd.DataFrame({'ETF': ['A', 'A', 'B'], 'ticker': ['X', 'Y', 'Z'], 'holdings_asof': ['2026-12-09'] * 3})
    assert ms.holdings_note(full) == ''
    mixed = full.assign(holdings_asof=['2026-12-09', '2026-12-09', '2026-12-08'])
    t = ms.holdings_note(mixed)
    assert 'carried from an earlier run (2026-12-08) for 1 of 2 ETFs' in t and 'on 2026-12-09' in t
    assert ms.holdings_note(full.drop(columns='holdings_asof')) == ''             # old files: no claim either way
    allold = full.assign(holdings_asof=['2026-12-08'] * 3, as_of=['2026-12-09'] * 3)   # a whole night carried
    assert 'for 2 of 2 ETFs' in ms.holdings_note(allold)
    assert ms.holdings_note(full.assign(as_of=['2026-12-09'] * 3)) == ''


def test_lists_show_the_note_when_holdings_are_missing():
    short = pd.DataFrame({'Industry': ['Cybersecurity'], 'ETF': ['CIBR'], 'Sector': ['Technology'], 'Score': [1.5],
                          'Label': ['STRUCTURAL LEADER'], 'RS 1M': [0.2], 'RS 3M': [0.24], 'RS 6M': [0.35], 'RS 1Y': [0.43],
                          'Why': ['Structural leader'], 'DaysInLabel': [14]})
    stub = pd.DataFrame(columns=['next_earnings'])
    h = ms.leaders_html(short, OFF, stub, '2026-12-09', mom={'etf': {}})
    assert 'none in the latest nightly file' in h
    lag = short.assign(Industry=['Uranium'], ETF=['URA'], Score=[-1.5], Label=['STRUCTURAL LAGGARD'], Why=['Laggard'])
    assert 'none in the latest nightly file' in ms.avoid_html(lag, stub, crash=True)


# ── (b) vol surface ─────────────────────────────────────────────────────────────────────────────────────────
def _snap(day, iv=0.2, smiles=True, src='yahoo'):
    term = [dict(expiry=f'2026121{i}', dte=i + 1, atm_iv=(iv if iv is not None else None), straddle=5.0) for i in range(4)]
    sm = {'20261211': [[700 + k, 0.2] for k in range(8)]} if smiles else {}
    return dict(date=day, src=src, spot=720.0, term=term, smiles=sm, event={})


def test_usable():
    assert vol_core.usable(_snap('2026-12-04'))
    assert not vol_core.usable(_snap('2026-12-08', iv=None, smiles=False))       # the 8 Dec Yahoo entry
    assert not vol_core.usable(_snap('2026-12-08', smiles=False))
    assert not vol_core.usable(None) and not vol_core.usable({})


def test_card_skips_days_it_cannot_draw():
    gl = {'2026-12-04': _snap('2026-12-04', src='gl'), '2026-12-07': _snap('2026-12-07', src='gl')}
    yh = {'2026-12-07': _snap('2026-12-07', iv=None, smiles=False), '2026-12-08': _snap('2026-12-08', iv=None, smiles=False)}
    m = vol_view.merged(gl, yh)
    today, prev = vol_view.latest(m)
    assert today['date'] == '2026-12-07' and today['src'] == 'gl' and prev['date'] == '2026-12-04'
    assert vol_view.last_date(m) == pd.Timestamp('2026-12-07')
    # a usable Yahoo day still fills a day Gamma Live missed, and an unusable GL snapshot does not hide it
    yh['2026-12-08'] = _snap('2026-12-08')
    gl['2026-12-08'] = _snap('2026-12-08', iv=None, smiles=False, src='gl')
    today, prev = vol_view.latest(vol_view.merged(gl, yh))
    assert today['date'] == '2026-12-08' and today['src'] == 'yahoo'


def test_real_files_empty_days_are_not_drawable():
    p = Path(__file__).parent / 'vol_yahoo.json'
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding='utf-8'))
    for k in ('2026-11-30', '2026-12-02', '2026-12-03', '2026-12-07'):
        if k in d:
            assert not vol_core.usable(d[k]), k
    if '2026-12-04' in d:
        assert vol_core.usable(d['2026-12-04'])
