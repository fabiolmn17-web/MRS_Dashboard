"""wait_after_close.py — 8.21.1 (10 Dec 2026): wait step for the MRS Daily Update and CAN SLIM Scanner workflows.

Why: GitHub's schedule has started the 21:30 UTC daily update 8.5-24 hours late since 30 Nov 2026, so the MRS was often
not current by Fabio's morning check (06:30-07:00 CET), and his PC is off from about 22:15 CET. Gamma Live (5.14.1)
therefore starts both workflows at the close (16:00 ET = 22:00 CET; 13:00 ET on an early close). A run started on a
weekday between 12:00 ET and its target time waits on GitHub's machine until the target, then pulls the latest commits:
    daily update  16:31 ET (22:31 CET; Fabio's choice): pipeline.closed_session_cutoff stores a session from 16:30 ET
    scanner       17:00 ET (23:00 CET): the time of its own schedule
Any other start (the schedule, a manual run in the morning) goes on at once.

    python wait_after_close.py 16:31
"""
import sys
import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
WINDOW_FROM = dtime(12, 0)          # a start before this (morning, overnight) never waits
MAX_WAIT_S = 5 * 3600               # well inside GitHub's 6-hour job limit


def seconds_to_wait(now: datetime, target: dtime) -> int:
    """Seconds from `now` to `target` (New York time) when `now` is a weekday between 12:00 ET and the target; else 0."""
    now = now.astimezone(ET)
    if now.weekday() >= 5:
        return 0
    t = now.replace(hour=target.hour, minute=target.minute, second=0, microsecond=0)
    start = now.replace(hour=WINDOW_FROM.hour, minute=WINDOW_FROM.minute, second=0, microsecond=0)
    if start <= now < t:
        return min(int((t - now).total_seconds()) + 1, MAX_WAIT_S)
    return 0


def main(argv) -> int:
    hh, mm = (int(x) for x in argv[0].split(':'))
    now = datetime.now(ET)
    s = seconds_to_wait(now, dtime(hh, mm))
    if s:
        print(f'{now:%Y-%m-%d %H:%M} ET: started before {hh:02d}:{mm:02d} ET, waiting {s // 60} min {s % 60} s.', flush=True)
        time.sleep(s)
        print(f'{datetime.now(ET):%H:%M:%S} ET: going on.', flush=True)
    else:
        print(f'{now:%Y-%m-%d %H:%M} ET: no wait.', flush=True)
    return s


if __name__ == '__main__':
    main(sys.argv[1:] or ['16:31'])
