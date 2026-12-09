"""8.20.0 (9 Dec 2026): Market internals. StockScanner/internals.py (the pairs, the held RS score, the nightly append, the
groups) and internals_view.py (tiles, window, chart, notes), the app / scanner / industry wiring, the workflow copy.
Run: python -m pytest test_internals_8200.py"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_labels  # noqa: E402
import internals_view as iv  # noqa: E402
import scan_view  # noqa: E402
from StockScanner import internals as mi  # noqa: E402

OUT = HERE / 'StockScanner' / 'output'


def _walks(n_t=8, n_d=420, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2024-01-01', periods=n_d)
    spy = pd.Series(400 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_d))), index=idx)
    cols = {}
    for j in range(n_t):
        drift = np.repeat(rng.choice([-0.002, 0.0, 0.002], n_d // 60 + 1), 60)[:n_d]      # regimes: labels change
        cols[f'T{j}'] = 50 * np.exp(np.cumsum(rng.normal(drift, 0.02, n_d)))
    return pd.DataFrame(cols, index=idx), spy


# ── the held RS score ──────────────────────────────────────────────────────────────────────────────────────────
def test_held_scores_match_rs_labels():
    c, spy = _walks()
    H = mi.held_scores(c, spy)
    checked = 0
    for t in (270, 300, 333, 370, 419):
        for tk in c.columns:
            li = rs_labels.label_info(c[tk].iloc[:t + 1], spy.iloc[:t + 1])
            assert li is not None and li['Score'] == H[tk].iloc[t], (tk, t, li['Score'], H[tk].iloc[t])
            checked += 1
    assert checked == 40
    assert H.iloc[:251].isna().all().all() and H.iloc[260:].notna().all().all()       # RS 1Y needs 252 sessions
    assert set(np.unique(H.iloc[260:].to_numpy())) <= {-1.5, -0.5, 0.5, 1.5}


# ── the stock pairs: one rule, both sides ──────────────────────────────────────────────────────────────────────
def _panel():
    idx = pd.bdate_range('2024-01-01', periods=320)
    k = np.arange(320)
    c = pd.DataFrame({'UP': 50 * 1.005 ** k, 'DN': 80 * 0.995 ** k, 'CHEAP': 5 * 1.001 ** k, 'THIN': 40 * 1.004 ** k,
                      'NEW': np.r_[np.full(200, np.nan), 30 * 1.002 ** np.arange(120)]}, index=idx)
    h, lo = c * 1.01, c * 0.99
    v = pd.DataFrame({'UP': 2e6, 'DN': 3e6, 'CHEAP': 9e6, 'THIN': 1e4, 'NEW': 5e6}, index=idx).where(c.notna())
    spy = pd.Series(400.0, index=idx)
    return c, h, lo, v, spy


def test_pairs_on_known_cases():
    c, h, lo, v, spy = _panel()
    r = mi.stock_counts(c, h, lo, v, spy).iloc[-1]
    assert r['n'] == 2                                   # CHEAP < $10, THIN dollar volume, NEW < 252 sessions: out
    for s, w in (('nh', 'nl'), ('nh20', 'nl20'), ('a50', 'b50'), ('a200', 'b200'), ('gx', 'dx'), ('x_up', 'x_dn'),
                 ('ph_hi', 'ph_lo'), ('ld', 'lg'), ('ml', 'wl'), ('adv', 'dec')):
        assert (r[s], r[w]) == (1, 1), (s, w, r[s], r[w])      # UP on the strong side, DN on the weak side
    assert r['upv'] == 2e6 and r['dnv'] == 3e6 and r['totv'] == 5e6


def test_sides_disjoint_and_within_universe():
    c, spy = _walks(n_t=30, seed=3)
    rng = np.random.default_rng(1)
    v = pd.DataFrame(rng.uniform(2e5, 3e6, c.shape), index=c.index, columns=c.columns)
    cnt = mi.stock_counts(c, c * 1.012, c * 0.988, v, spy)
    for s, w in (('nh', 'nl'), ('a50', 'b50'), ('a200', 'b200'), ('gx', 'dx'), ('x_up', 'x_dn'), ('ph_hi', 'ph_lo'),
                 ('ld', 'lg'), ('ml', 'wl'), ('adv', 'dec')):
        assert (cnt[s] + cnt[w] <= cnt['n']).all(), (s, w)
    assert (cnt['ml'] <= cnt['ld']).all() and (cnt['wl'] <= cnt['lg']).all()
    assert (cnt['ph_hi'] <= cnt['nh20']).all() and (cnt['ph_lo'] <= cnt['nl20']).all()
    assert (cnt['upv'] + cnt['dnv'] <= cnt['totv'] + 2).all() and cnt['n'].iloc[-1] > 20     # each sum rounded


# ── the nightly path ───────────────────────────────────────────────────────────────────────────────────────────
def _price_data(n_t=40, n_d=520, seed=11):
    c, spy = _walks(n_t=n_t, n_d=n_d, seed=seed)
    idx = c.index.tz_localize('America/New_York')                     # yfinance-style index
    pdx = {t: pd.DataFrame({'Open': c[t].values, 'High': c[t].values * 1.01, 'Low': c[t].values * 0.99,
                            'Close': c[t].values, 'Volume': 1e6}, index=idx) for t in c.columns}
    pdx['SPY'] = pd.DataFrame({'Close': spy.values, 'High': spy.values, 'Low': spy.values, 'Volume': 1e8}, index=idx)
    return pdx, list(c.columns) + ['SPY']


def test_scan_rows_same_function_as_backfill():
    pdx, tick = _price_data()
    rows = mi.scan_rows(pdx, tick, pdx['SPY'])
    assert list(rows.columns) == mi.HIST_COLS and (rows['src'] == 'scan').all()
    f = mi.frames(pdx, [t for t in tick if t != 'SPY'])
    spy = pd.Series(pdx['SPY']['Close'].values, index=f['Close'].index)
    direct = mi.stock_counts(f['Close'], f['High'], f['Low'], f['Volume'], spy)
    direct = direct[direct['n'] > 0]
    got = rows.set_index('date')[mi.COUNT_COLS]
    assert got.index.equals(direct.index) and (got.to_numpy() == direct.to_numpy()).all()
    assert rows['spy_filter'].dropna().isin([0, 1]).all() and rows['date'].dt.tz is None


def test_append_only_and_guards(tmp_path):
    pdx, tick = _price_data()
    rows = mi.scan_rows(pdx, tick, pdx['SPY'])
    p = tmp_path / 'internals_history.csv'
    panel = rows.iloc[:-30].copy()
    panel['src'] = 'panel'
    mi._write(panel, p, mi.HIST_COLS)
    logs = []
    assert mi.append_new(rows, p, logs.append) == 30
    d = pd.read_csv(p, parse_dates=['date'])
    assert len(d) == len(rows) and (d['src'].iloc[-30:] == 'scan').all() and (d['src'].iloc[:-30] == 'panel').all()
    assert mi.append_new(rows, p, logs.append) == 0                   # nothing new: nothing rewritten
    before = p.read_bytes()
    # a partial last bar: half the names miss the newest session -> that session is not written
    pdx2, tick2 = _price_data(n_d=521)
    for t in tick2[:20]:
        pdx2[t] = pdx2[t].iloc[:-1]
    rows2 = mi.scan_rows(pdx2, tick2, pdx2['SPY'])
    assert mi.append_new(rows2, p, logs.append) == 0 and p.read_bytes() == before
    assert any('partial download' in x for x in logs)
    # a download short of names on every session (no step): compared with the file's last scan row
    pdx3, tick3 = _price_data(n_d=521)
    short = mi.scan_rows(pdx3, tick3, pdx3['SPY'])
    short['n'] = (short['n'] * 0.5).round().astype(int)
    assert mi.append_new(short, p, logs.append) == 0 and any('short of names' in x for x in logs)


def test_first_scan_rows_after_panel_bound(tmp_path):
    pdx, tick = _price_data()
    rows = mi.scan_rows(pdx, tick, pdx['SPY'])
    p = tmp_path / 'h.csv'
    panel = rows.iloc[:-5].copy()
    panel['src'], panel['n'] = 'panel', (panel['n'] * 1.2).round().astype(int)      # panel universe 20% larger: ok
    mi._write(panel, p, mi.HIST_COLS)
    assert mi.append_new(rows, p, print) == 5
    p2 = tmp_path / 'h2.csv'
    panel['n'] = panel['n'] * 2                                                  # scan at half the panel: refused
    mi._write(panel, p2, mi.HIST_COLS)
    assert mi.append_new(rows, p2, print) == 0


# ── industries and sectors ─────────────────────────────────────────────────────────────────────────────────────
def _etfs():
    idx = pd.bdate_range('2023-01-02', periods=400)
    k = np.arange(400)
    ifl = np.where(k < 300, 30 * 1.003 ** k, 30 * 1.003 ** 299 * 0.997 ** (k - 299))     # 1Y ahead, 6M / 3M behind
    return pd.DataFrame({'SPY': 400 * 1.0005 ** k, 'IUP': 30 * 1.002 ** k, 'IDN': 30 * 0.999 ** k, 'IFL': ifl,
                         'XLK': 100 * 1.001 ** k, 'XLU': 60 * 0.998 ** k}, index=idx)


def test_group_counts():
    g = mi.group_counts(_etfs(), ['IUP', 'IDN', 'IFL'], ['XLK', 'XLU'])
    r = g.iloc[-1]
    assert (r['ind_n'], r['ind_ld'], r['ind_lg']) == (3, 1, 1)           # IFL held score -0.5: neither side
    assert (r['sec_n'], r['sec_a200'], r['sec_b200']) == (2, 1, 1)
    assert list(g.columns) == mi.GROUP_COLS


def test_update_groups_keeps_file_when_download_fails(tmp_path):
    p = tmp_path / 'g.csv'
    e = _etfs()
    assert mi.update_groups(['IUP', 'IDN', 'IFL'], ['XLK', 'XLU'], p, print, download=lambda t: e) > 150 and p.exists()
    before = p.read_bytes()
    assert mi.update_groups(['IUP', 'IDN', 'IFL'], ['XLK', 'XLU'], p, print, download=lambda t: e.drop(columns=['SPY'])) == 0
    assert mi.update_groups(['IUP', 'IDN', 'IFL'], ['XLK', 'XLU'], p, print,
                            download=lambda t: e[['SPY', 'IUP']]) == 0
    assert p.read_bytes() == before


# ── the files in the repo (backfill) ───────────────────────────────────────────────────────────────────────────
def test_backfill_file():
    H, G = iv.load(OUT / 'internals_history.csv', OUT / 'internals_groups.csv')
    assert H is not None and list(H.reset_index().columns) == mi.HIST_COLS
    assert H.index.is_monotonic_increasing and not H.index.duplicated().any()
    assert H.index[0] == pd.Timestamp('2001-01-02') and H.index.max() >= pd.Timestamp('2026-11-12')
    pan = H[H['src'] == 'panel']
    assert pan.index[-1] == pd.Timestamp('2026-11-12') and int(pan['n'].iloc[-1]) == 1909
    assert int(pan.loc['2026-11-12', 'ph_hi']) == 286 and int(pan.loc['2026-11-12', 'ph_lo']) == 138   # as in design v0
    for s, w in (('a200', 'b200'), ('nh', 'nl'), ('ml', 'wl'), ('adv', 'dec')):
        assert (H[s] + H[w] <= H['n']).all()
    assert G is not None and G['sec_n'].iloc[-1] == 11


def _as_of_12nov(H, G):
    """8.20.1: the log and the groups as they stood before the first nightly scan rows, so these tests do not depend
    on how far the nightly runs have written."""
    return H.loc[:'2026-11-12'], G.loc[:'2026-12-04'].assign(ind_n=np.nan, ind_ld=np.nan, ind_lg=np.nan)


# ── the view ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_section_html_and_window():
    H, G = iv.load(OUT / 'internals_history.csv', OUT / 'internals_groups.csv')
    H, G = _as_of_12nov(H, G)
    ind = pd.read_csv(OUT / 'industry_rs.csv')
    for w, n in (('6 months', 126), ('1 year', 252), ('3 years', 756), ('All history', len(H))):
        assert len(iv.window(H, w)) == n
    html = iv.section_html(H, G, '1 year', ind_df=ind, scan_through='2026-12-08')
    assert html.count('class="mi-tile"') == 12 and len(iv.PAIRS) == 12
    for g in iv.GROUPS:
        assert g.upper() in html.upper()
    assert 'DESCRIPTIVE' in html.upper() and 'ST2 not run' in html and 'pctl' in html
    assert 'The internals log ends' in html                                    # log behind the scan: said so
    assert 'history from the first nightly run' in html                       # industries: no history yet
    assert sum(p['k'] in iv.RULES for p in iv.PAIRS) == 12
    notes = iv.notes_html(H, G)
    for p in iv.PAIRS:
        assert iv.ui.e(p['t']) in notes
    assert iv.DEFAULT_WINDOW == '1 year'


def test_tile_data_and_pctile():
    H, G = iv.load(OUT / 'internals_history.csv', OUT / 'internals_groups.csv')
    H, G = _as_of_12nov(H, G)
    p = [x for x in iv.PAIRS if x['k'] == 'm200'][0]
    d = iv.tile_data(H, G, p, '1 year')
    r = H.iloc[-1]
    assert d['hi'] == r['a200'] and d['lo'] == r['b200'] and abs(d['net'] - (r['a200'] - r['b200']) / r['n'] * 100) < 1e-9
    assert len(d['series']) == 252 and 0 <= d['pct'] <= 100
    assert iv.pctile(pd.Series([1, 2, 3, 4]), 3) == 75.0
    sec = iv.tile_data(H, G, [x for x in iv.PAIRS if x['k'] == 'sec'][0], '6 months')
    assert sec['n'] == 11 and sec['hist']
    ind = iv.tile_data(H, G, [x for x in iv.PAIRS if x['k'] == 'ind'][0], '6 months',
                       ind_df=pd.DataFrame({'Score': [1.5, 1.5, -1.5, 0.5, np.nan], 'as_of': '2026-12-09'}))
    assert (ind['hi'], ind['lo'], ind['n'], ind['hist']) == (2, 1, 4, False)
    assert iv._ratio(3, 0) == '3 : 0' and iv._ratio(2, 4) == '1 : 2.0' and iv._ratio(6, 4) == '1.5 : 1'


def test_figure():
    H, _ = iv.load(OUT / 'internals_history.csv')
    x = H.copy()
    x.iloc[-20:, x.columns.get_loc('src')] = 'scan'
    fig = iv.figure(x, '6 months')
    names = [t.name for t in fig.data]
    assert 'SPY' in names and '% above the 200-day' in names and len(fig.data) == 6       # highs - lows: two fills
    assert any('nightly scan from here' in (a.text or '') for a in fig.layout.annotations)
    assert len(fig.layout.shapes) >= 3


# ── rename and wiring ──────────────────────────────────────────────────────────────────────────────────────────
def test_phase_rename():
    assert scan_view.PHASE_LO == '60-day lows' and 'Breaking down' not in scan_view.PHASE_OPTS
    assert scan_view.norm_phase('Breaking down') == '60-day lows' and scan_view.norm_phase('At highs') == 'At highs'
    assert scan_view.norm_phase(np.nan) == ''


def test_wiring():
    app = (HERE / 'app.py').read_text(encoding='utf-8')
    assert 'import internals_view' in app and 'internals_view.section_html' in app and 'def load_internals' in app
    assert app.index('Market internals — breadth') < app.index('MOMENTUM & TREND SCANNER')
    assert app.index('Sectors and industries — relative strength vs SPY') < app.index('Market internals — breadth')
    assert "== 'Breaking down'" not in app
    sc = (HERE / 'StockScanner' / 'scanner.py').read_text(encoding='utf-8')
    assert sc.index('internals.update_from_scan') < sc.index('# Liquidity: drop names')
    assert 'internals.update_groups' in (HERE / 'StockScanner' / 'industry.py').read_text(encoding='utf-8')
    wf = HERE.parent / 'workflows_8.20.0' / 'scanner.yml'
    if wf.exists():
        t = wf.read_text(encoding='utf-8')
        assert 'git add StockScanner/output/internals_history.csv' in t and 'git add StockScanner/output/internals_groups.csv' in t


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
