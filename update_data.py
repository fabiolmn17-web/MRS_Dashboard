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
import bars_fill          # 8.26.0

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


REFILL_SESSIONS = 3     # 8.25.0: stored sessions whose blank forward-log lines are filled when the bars allow it


def last_day(obj) -> pd.Timestamp:
    """Last date of a date-indexed frame / series, tz-naive and normalised."""
    idx = pd.to_datetime(obj.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return pd.Timestamp(idx.max()).normalize()


def log_sessions(hist: pd.DataFrame, col: str, last: pd.Timestamp, n: int = REFILL_SESSIONS) -> list:
    """8.25.0: stored sessions to write a forward-log line for, oldest first: the session of the fresh bars (`last`) if
    it is stored, plus any of the last `n` stored sessions up to `last` whose `col` is still blank."""
    d = pd.to_datetime(hist['date']).dt.normalize()
    out = {pd.Timestamp(last)} if pd.Timestamp(last) in set(d) else set()
    for i in hist.index[-n:]:
        di = pd.Timestamp(d.loc[i])
        if di <= last and (col not in hist.columns or pd.isna(hist.at[i, col])):
            out.add(di)
    return sorted(out)


def write_row(hist: pd.DataFrame, day, row: dict) -> bool:
    """Write the forward-log fields of `row` into the stored session `day` (in place). False if `day` is not stored."""
    mask = pd.to_datetime(hist['date']).dt.normalize() == pd.Timestamp(day).normalize()
    if not mask.any():
        return False
    for k, v in row.items():
        if k not in hist.columns:
            hist[k] = np.nan
        if isinstance(v, str):
            hist[k] = hist[k].astype(object)
        hist.loc[mask, k] = v
    return True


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

    # 2b. 8.26.0: page fill. When Yahoo's SPY ends before the last closed session, that session's EODHD bars for every
    #     ticker the page loads from Yahoo go to bars_fill.csv (the page and steps 3b / 3c add them). Never blocks.
    try:
        bars_fill.refresh(pipeline.last_closed_session(cutoff))
    except Exception as e:
        print(f'  Page fill skipped: {e}')

    # 3b. v5 forward log (risk panel lines). Never blocks the update. 8.25.0: also any of the last stored sessions whose
    #     line is still blank, computed as of that session (a session stored from EODHD before Yahoo had its bars gets
    #     its line at the next run that has them).
    try:
        ind_p = Path(__file__).parent / 'StockScanner' / 'output' / 'industry_rs.csv'
        etfs = pd.read_csv(ind_p)['ETF'].dropna().unique().tolist() if ind_p.exists() else []
        spy, v3, closes = risk_panel.fetch_inputs(etfs)
        spy, v3, closes = (pipeline.trim_to_closed(x, cutoff) for x in (spy, v3, closes))   # 8.18.2
        spy, v3, closes = bars_fill.apply_risk(spy, v3, closes)                            # 8.26.0
        days = log_sessions(hist, 'pedal', last_day(spy))
        if not days:
            print(f'  Forward log skipped: SPY session {last_day(spy).date()} not in history')
        for d0 in days:
            hs = hist.loc[(pd.to_datetime(hist['date']).dt.normalize() <= d0).values]
            snap = risk_panel.build_snapshot(hs, *(pipeline.trim_to_closed(x, d0) for x in (spy, v3, closes)),
                                             pipeline.regime_label)
            row = risk_panel.log_row(snap)
            if write_row(hist, snap['date'], row):
                print(f"  Forward log {pd.Timestamp(snap['date']).date()}: pedal {row['pedal']} | cell {row['cell']} | "
                      f"corr {row['ind_corr63']} (1M {row.get('ind_corr21')}) | n_eff {row['n_eff5']} | put cost {row['put3m_cost']} | invested {row['vt_invested']}")
    except Exception as e:
        print(f'  Forward log skipped: {e}')

    # 3c. Allocation rule forward log (allocation.py, 10 Nov 2026). Never blocks the update. 8.25.0: blank sessions too
    #     (as 3b), each replayed on the bars up to that session.
    try:
        import allocation
        frames = {t_: pipeline.trim_to_closed(df_, cutoff) for t_, df_ in allocation.fetch().items()}   # 8.18.2
        frames = bars_fill.apply_dict({t_: f_ for t_, f_ in frames.items() if f_ is not None and len(f_)})   # 8.26.0
        if frames:
            last = max(last_day(f_) for f_ in frames.values())
            key = 'SPY' if 'SPY' in frames else sorted(frames)[0]
            days = log_sessions(hist, f'alloc_{key.lower()}_pos', last)
            if not days:
                print(f'  Allocation log skipped: session {last.date()} not in history')
            for d0 in days:
                al_states = allocation.build({t_: pipeline.trim_to_closed(f_, d0) for t_, f_ in frames.items()})
                if not al_states:
                    continue
                arow = allocation.log_row(al_states)
                dd = max(s_['date'] for s_ in al_states.values())
                if write_row(hist, dd, arow):
                    print(f"  Allocation log {pd.Timestamp(dd).date()}: " + ' | '.join(f'{k}={v}' for k, v in arow.items()))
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
