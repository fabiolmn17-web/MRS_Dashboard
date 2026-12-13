#!/usr/bin/env python3
"""
run_shortlist.py — the nightly log of "Where to look today" (MRS 8.23.0, 13 Dec 2026)
======================================================================================
Usage (from the repo root, after the scanner and the industry job): python StockScanner/run_shortlist.py
Reads StockScanner/output/scan_results.csv, industry_rs.csv and industry_holdings.csv, takes the SPY state from Yahoo
(chart_view.fetch, the app's rules), and appends the names the section shows to StockScanner/output/shortlist_log.csv
(one row per name and list; a rerun for the same session replaces that session's rows). The lists come from
where_to_look.py, the same code the dashboard uses, so the log holds exactly what the page showed.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import where_to_look  # noqa: E402

OUT = ROOT / 'StockScanner' / 'output'


def main(out_dir=OUT, fetch=None, version=None):
    """Append tonight's lists. fetch: SPY daily OHLC loader (default chart_view.fetch); returns the rows written."""
    out_dir = Path(out_dir)
    scan = pd.read_csv(out_dir / 'scan_results.csv', low_memory=False)
    ind = pd.read_csv(out_dir / 'industry_rs.csv') if (out_dir / 'industry_rs.csv').exists() else None
    hold = pd.read_csv(out_dir / 'industry_holdings.csv') if (out_dir / 'industry_holdings.csv').exists() else None
    col = 'data_through' if 'data_through' in scan.columns and scan['data_through'].notna().any() else 'scan_date'
    date = str(scan[col].dropna().iloc[0])[:10]           # the price date of the scan (as the dashboard labels it)
    state = {}
    try:
        if fetch is None:
            import chart_view
            fetch = chart_view.fetch
        spy = fetch('SPY')
        if spy is not None and len(spy):
            spy = spy[pd.to_datetime(spy.index).normalize() <= pd.Timestamp(date)]   # the scanned session, no later bar
            state = where_to_look.spy_state(spy)
    except Exception as ex:
        print(f'SPY state not available: {ex}')
    if version is None:
        version = (ROOT / 'VERSION').read_text().strip() if (ROOT / 'VERSION').exists() else ''
    ls = where_to_look.lists(scan, ind, hold)
    rows = where_to_look.log_rows(ls, date, state, version)
    out = where_to_look.append_log(out_dir / 'shortlist_log.csv', rows)
    print(f'shortlist log: {len(rows)} rows for {date} (state {state.get("code")}, {state.get("stance")}); '
          f'{out["date"].nunique()} sessions in the file')
    return rows


if __name__ == '__main__':
    main()
