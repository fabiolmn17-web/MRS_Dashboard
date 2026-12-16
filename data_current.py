"""
data_current.py — MRS 8.25.0 (16 Dec 2026): is the stored data current? Used by the two nightly workflows.
=========================================================================================================
    python data_current.py check daily|scanner      prints the state; writes current=true|false to $GITHUB_OUTPUT
    python data_current.py verify daily|scanner     exit 1 when the data is still behind and the run is late enough
                                                    that it should not be (from 00:00 ET the day after the session)
    python data_current.py label daily|scanner|industry   the data date, for the commit message

Why: Yahoo sometimes publishes a session's daily bars hours late and GitHub starts scheduled runs hours late. The
workflows now try several times a night; a scheduled try stops at once when the data is already current (check). A run
that still ends behind after midnight New York time (06:00 Berlin) fails (verify), so GitHub e-mails a failed run
instead of showing a green one with no new data. Commit messages carry the data date (label), not the run date.

Expected session = the last NYSE session whose close is final (16:30 ET, as pipeline.closed_session_cutoff).
'daily' = last date in mrs_history.csv; 'scanner' = data_through of scan_results.csv and the newest last_bar of
industry_rs.csv (both must be current); 'industry' = that last_bar alone.
"""
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import data_check

ET = ZoneInfo('America/New_York')
ROOT = Path(__file__).resolve().parent
FILES = {'daily': ROOT / 'mrs_history.csv',
         'scanner': ROOT / 'StockScanner' / 'output' / 'scan_results.csv',
         'industry': ROOT / 'StockScanner' / 'output' / 'industry_rs.csv'}
CLOSED_ET = (16, 30)


def expected(now=None) -> pd.Timestamp:
    """The last NYSE session whose close is final at `now` (New York time)."""
    now = (now or datetime.now(ET)).astimezone(ET)
    d = pd.Timestamp(now.date())
    if (now.hour, now.minute) < CLOSED_ET:
        d -= pd.Timedelta(days=1)
    while not data_check._trading(d):
        d -= pd.Timedelta(days=1)
    return d.normalize()


def data_date(what: str, files=None):
    """Date the stored file reaches for 'daily', 'scanner' or 'industry'; None if the file is missing or unreadable."""
    p = (files or FILES)[what]
    try:
        if what == 'daily':
            return pd.to_datetime(pd.read_csv(p, usecols=['date'])['date']).max().normalize()
        if what == 'scanner':
            return pd.Timestamp(pd.read_csv(p, usecols=['data_through'], nrows=1)['data_through'].iloc[0]).normalize()
        return pd.to_datetime(pd.read_csv(p, usecols=['last_bar'])['last_bar'], errors='coerce').max().normalize()
    except Exception:
        return None


def parts(what: str) -> list:
    return ['scanner', 'industry'] if what == 'scanner' else [what]


def state(what: str, now=None, files=None) -> dict:
    exp = expected(now)
    got = {p: data_date(p, files) for p in parts(what)}
    behind = [p for p, d in got.items() if d is None or pd.isna(d) or d < exp]
    return {'expected': exp, 'got': got, 'current': not behind, 'behind': behind}


def too_late(exp: pd.Timestamp, now=None) -> bool:
    """True from 00:00 New York time on the day after the expected session (06:00 Berlin)."""
    now = (now or datetime.now(ET)).astimezone(ET)
    return now.date() > exp.date()


def _fmt(d) -> str:
    return '—' if d is None or pd.isna(d) else f'{pd.Timestamp(d):%Y-%m-%d}'


def main(argv) -> int:
    cmd, what = (argv + ['', ''])[:2]
    if cmd not in ('check', 'verify', 'label') or what not in FILES:
        print(__doc__)
        return 2
    if cmd == 'label':
        print(_fmt(data_date(what)))
        return 0
    st = state(what)
    have = ', '.join(f'{p} {_fmt(d)}' for p, d in st['got'].items())
    if cmd == 'check':
        print(f"Expected session {_fmt(st['expected'])}; stored: {have} -> "
              f"{'current, nothing to do' if st['current'] else 'behind, running'}")
        out = os.environ.get('GITHUB_OUTPUT')
        if out:
            with open(out, 'a', encoding='utf-8') as f:
                f.write(f"current={'true' if st['current'] else 'false'}\n")
        return 0
    if st['current']:
        print(f"Data current: {have} (expected {_fmt(st['expected'])}).")
        return 0
    msg = (f"Data still behind after this run: {have}; the last closed session is {_fmt(st['expected'])} "
           f"(neither Yahoo nor EODHD had its bars).")
    if too_late(st['expected']):
        print(f'::error::{msg} A later scheduled try or a manual run fills it once the bars are published.')
        return 1
    print(f'::warning::{msg} Not failed yet: the scheduled tries later tonight retry.')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
