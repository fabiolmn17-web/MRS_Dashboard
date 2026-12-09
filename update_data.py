"""
update_data.py — Daily batch update (run by GitHub Actions at 5:30 PM ET)
=========================================================================
Usage:
    python update_data.py
Reads mrs_history.csv, auto-fetches all inputs, rescores, and saves.
No Excel, no manual entry required.
"""
import sys
import datetime
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, GoodFriday, USMartinLutherKingJr,
                                    USPresidentsDay, USMemorialDay, USLaborDay, USThanksgivingDay,
                                    nearest_workday, sunday_to_monday)
from pathlib import Path

import pipeline
import auto_fetch
import risk_panel

HIST_PATH = Path(__file__).parent / 'mrs_history.csv'


# ── NYSE holiday calendar (pandas built-in rules, no extra packages) ─────────
# 13 Nov 2026 (audit): the previous check used USFederalHolidayCalendar, which also contains Columbus Day and Veterans
# Day. NYSE is OPEN on both, so those sessions were skipped by the evening run (e.g. 12 Oct and 11 Nov 2026) and only
# filled by the next day's run. Good Friday now comes from the Easter rule (the hard-coded list ended in 2030).
# Not covered: one-off closures (national days of mourning, weather); a run on such a day finds no new bar and appends
# nothing.
class NYSECalendar(AbstractHolidayCalendar):
    rules = [
        Holiday('New Year', month=1, day=1, observance=sunday_to_monday),   # NYSE does not close the Friday before
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday('Juneteenth', month=6, day=19, start_date='2022-01-01', observance=nearest_workday),
        Holiday('Independence Day', month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday('Christmas', month=12, day=25, observance=nearest_workday),
    ]


_CAL = NYSECalendar()


def is_trading_day(dt: pd.Timestamp) -> bool:
    """Return True if dt is a NYSE trading session."""
    dt = pd.Timestamp(dt).normalize()
    if dt.weekday() >= 5:          # Saturday / Sunday
        return False
    return len(_CAL.holidays(start=dt, end=dt)) == 0


def main():
    # 7 Nov 2026: the session this run belongs to, in New York time (auto_fetch._session_date). The scheduled
    # 21:30 UTC run often starts after 00:00 UTC; on Fridays the runner's UTC date was already Saturday, so the guard
    # below skipped the run and the Friday session never got a row (6 Nov 2026). A manual run on a weekend now
    # fills the last Friday.
    today_date = auto_fetch._session_date()
    print(f'\n=== MRS Daily Update — session {today_date.date()} (runner date {datetime.date.today()}) ===\n')
    # 8.18.2: bars of a session that has not closed (16:30 ET) are never stored or logged
    cutoff = pipeline.closed_session_cutoff()
    print(f'  Last closed session (16:30 ET cut-off): {cutoff.date()}')

    # ── Guard: skip non-trading sessions (holidays) ──────────────────────────
    if not is_trading_day(today_date):
        print(f'  {today_date.date()} is not a NYSE trading day — nothing to do.')
        print('\n=== Skipped ===')
        sys.exit(0)

    if not HIST_PATH.exists():
        print(f'[ERROR] History file not found at {HIST_PATH}')
        print('  Place mrs_history.csv in the same folder as this script.')
        sys.exit(1)

    # 1. Load existing history
    hist = pipeline.load_history(HIST_PATH)
    print(f'  History: {len(hist)} rows | last date: {hist["date"].max().date()}')

    # 1b. Drop today's row if SPX is missing (mid-day or stale run)
    #     so update_history re-fetches it fresh after market close.
    if len(hist) > 0:
        last_row  = hist.iloc[-1]
        last_date = pd.Timestamp(last_row['date']).normalize()
        if last_date == today_date and pd.isna(last_row.get('spx', np.nan)):
            print(f'  Dropping today\'s incomplete row {today_date.date()} (NaN SPX) — will re-fetch at close')
            hist = hist.iloc[:-1].reset_index(drop=True)

    # 2. Auto-fetch all manual inputs
    inp_map = auto_fetch.build_inp_map(hist)

    # 3. Update history (append + rescore)
    hist = pipeline.update_history(hist, inp_map)

    # 3b. v5 forward log (risk panel lines for the last session). Never blocks the update.
    try:
        ind_p = Path(__file__).parent / 'StockScanner' / 'output' / 'industry_rs.csv'
        etfs = pd.read_csv(ind_p)['ETF'].dropna().unique().tolist() if ind_p.exists() else []
        spy, v3, closes = risk_panel.fetch_inputs(etfs)
        spy, v3, closes = (pipeline.trim_to_closed(x, cutoff) for x in (spy, v3, closes))   # 8.18.2
        snap = risk_panel.build_snapshot(hist, spy, v3, closes, pipeline.regime_label)
        row = risk_panel.log_row(snap)
        mask = pd.to_datetime(hist['date']).dt.normalize() == pd.Timestamp(snap['date']).normalize()
        if mask.any():
            for k, v in row.items():
                if k not in hist.columns:
                    hist[k] = np.nan
                if isinstance(v, str):
                    hist[k] = hist[k].astype(object)
                hist.loc[mask, k] = v
            print(f"  Forward log {pd.Timestamp(snap['date']).date()}: pedal {row['pedal']} | cell {row['cell']} | "
                  f"corr {row['ind_corr63']} (1M {row.get('ind_corr21')}) | n_eff {row['n_eff5']} | put cost {row['put3m_cost']} | invested {row['vt_invested']}")
        else:
            print(f"  Forward log skipped: SPY session {pd.Timestamp(snap['date']).date()} not in history")
    except Exception as e:
        print(f'  Forward log skipped: {e}')

    # 3c. Allocation rule forward log (allocation.py, 10 Nov 2026). Never blocks the update.
    try:
        import allocation
        al_states = allocation.build({t_: pipeline.trim_to_closed(df_, cutoff)          # 8.18.2: closed sessions
                                      for t_, df_ in allocation.fetch().items()})
        if al_states:
            arow = allocation.log_row(al_states)
            d0 = max(s_['date'] for s_ in al_states.values())
            mask = pd.to_datetime(hist['date']).dt.normalize() == pd.Timestamp(d0).normalize()
            if mask.any():
                for k, v in arow.items():
                    if k not in hist.columns:
                        hist[k] = np.nan
                    if isinstance(v, str):
                        hist[k] = hist[k].astype(object)
                    hist.loc[mask, k] = v
                print(f"  Allocation log {pd.Timestamp(d0).date()}: " + ' | '.join(f'{k}={v}' for k, v in arow.items()))
            else:
                print(f'  Allocation log skipped: session {pd.Timestamp(d0).date()} not in history')
    except Exception as e:
        print(f'  Allocation log skipped: {e}')

    # 3d. SPY put forward log (put_log.py, MRS v8, 15 Nov 2026): real put quotes, 20 / 60 sessions, ATM / 5% / 10% OTM.
    #     Columns pl_* in mrs_history.csv. Never blocks the update.
    try:
        import put_log
        pday, prow = put_log.fetch_row()
        if pd.Timestamp(pday).normalize() > cutoff:                                        # 8.18.2
            raise RuntimeError(f'session {pd.Timestamp(pday).date()} still trading, quotes are live')
        mask = pd.to_datetime(hist['date']).dt.normalize() == pd.Timestamp(pday).normalize()
        if mask.any():
            for k, v in prow.items():
                if k not in hist.columns:
                    hist[k] = np.nan
                if isinstance(v, str):
                    hist[k] = hist[k].astype(object)
                hist.loc[mask, k] = v
            print(f"  Put log {pd.Timestamp(pday).date()}: 60-session 5% OTM {prow.get('pl_p5_60_k')} mid "
                  f"{prow.get('pl_p5_60_mid')} (model {prow.get('pl_p5_60_mod')}) | {prow.get('pl_src')}")
        else:
            print(f'  Put log skipped: session {pd.Timestamp(pday).date()} not in history')
    except Exception as e:
        print(f'  Put log skipped: {e}')

    # 3e. Vol surface backup (vol_core.py, MRS 8.4.0, 16 Nov 2026): SPY smile / term structure from the Yahoo chain into
    #     vol_yahoo.json. The dashboard uses it only on days Gamma Live did not send its own (vol_gl.json). Never blocks.
    try:
        import vol_core
        vw, vspot, vday = vol_core.yahoo_frame()
        if pd.Timestamp(vday) > cutoff:                                                    # 8.18.2
            raise RuntimeError(f'session {vday} still trading, chain is live')
        vsnap = vol_core.snapshot(vw, vspot, vday, 'yahoo')
        if vol_core.usable(vsnap):                                                     # 8.19.1 (was: any expiry)
            vol_core.store(vsnap, 'yahoo')
            print(f"  Vol surface (Yahoo) {vday}: SPY {vspot:.2f}, {len(vsnap['term'])} expiries")
        else:
            print(f'  Vol surface (Yahoo) skipped: no implied vols in the chain for {vday} (quotes not available yet)')
    except Exception as e:
        print(f'  Vol surface (Yahoo) skipped: {e}')

    # 4. Save
    pipeline.save_history(hist, HIST_PATH)
    print(f'\n  Saved {len(hist)} rows to {HIST_PATH.name}')
    print(f'  Latest MRS: {hist["mrs_score"].iloc[-1]:+.2f} — {pipeline.regime_label(hist["mrs_score"].iloc[-1])}')
    print('\n=== Done ===')


if __name__ == '__main__':
    main()
