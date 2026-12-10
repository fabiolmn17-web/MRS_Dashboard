"""8.21.1 (10 Dec 2026): the after-close wait of the daily update and scanner workflows. Run: python -m pytest test_wait_after_close_8211.py"""
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from wait_after_close import MAX_WAIT_S, seconds_to_wait

ET, CET = ZoneInfo('America/New_York'), ZoneInfo('Europe/Berlin')
T_UPD, T_SCAN = dtime(16, 31), dtime(17, 0)
_GH = Path(__file__).resolve().parent / '.github' / 'workflows'
# the repo's own workflows once Fabio has copied them in; until then the copies next to the repo
WF = _GH if 'wait_after_close.py' in (_GH / 'daily_update.yml').read_text(encoding='utf-8') \
    else Path(__file__).resolve().parent.parent / 'workflows_8.21.1'


def test_dispatch_at_the_close_waits_until_the_target():
    close = datetime(2026, 12, 10, 22, 0, tzinfo=CET)                  # Gamma Live's start: 16:00 ET
    assert seconds_to_wait(close, T_UPD) == 31 * 60 + 1                  # update at 22:31 CET
    assert seconds_to_wait(close, T_SCAN) == 60 * 60 + 1                 # scanner at 23:00 CET
    early = datetime(2026, 11, 27, 13, 0, tzinfo=ET)                     # early close 13:00 ET
    assert seconds_to_wait(early, T_UPD) == (3 * 60 + 31) * 60 + 1


def test_other_starts_go_on_at_once():
    for now in (datetime(2026, 12, 10, 8, 30, tzinfo=CET),               # Fabio's morning run (02:30 ET)
                datetime(2026, 12, 10, 3, 17, tzinfo=ET),                # a late schedule overnight
                datetime(2026, 12, 10, 16, 31, tzinfo=ET),               # at the target
                datetime(2026, 12, 10, 21, 30, tzinfo=ET),               # evening
                datetime(2026, 12, 10, 11, 59, tzinfo=ET),               # before the window
                datetime(2026, 12, 12, 14, 0, tzinfo=ET)):               # Saturday
        assert seconds_to_wait(now, T_UPD) == 0, now


def test_summer_time_and_cap():
    assert seconds_to_wait(datetime(2027, 7, 1, 22, 0, tzinfo=CET), T_UPD) == 31 * 60 + 1   # CEST / EDT: still 6 h apart
    assert seconds_to_wait(datetime(2026, 12, 10, 12, 0, tzinfo=ET), T_SCAN) == MAX_WAIT_S


def test_workflow_copies():
    for name, target in (('daily_update.yml', '16:31'), ('scanner.yml', '17:00')):
        wf = yaml.safe_load((WF / name).read_text(encoding='utf-8'))
        steps = wf['jobs'][next(iter(wf['jobs']))]['steps']
        names = [s.get('name', s.get('uses', '')) for s in steps]
        i = next(k for k, s in enumerate(steps) if 'wait_after_close.py' in str(s.get('run', '')))
        assert names[0].startswith('actions/checkout') or 'Checkout' in names[0]
        assert i == 1, names                                            # right after checkout, before anything else
        st = steps[i]
        assert st['if'] == "github.event_name == 'workflow_dispatch'"
        assert f'wait_after_close.py {target}' in st['run'] and 'git pull --ff-only' in st['run']
        assert True in wf or 'on' in wf                                  # yaml reads "on" as True
        on = wf.get(True, wf.get('on'))
        assert 'schedule' in on and 'workflow_dispatch' in on            # the schedule stays as the backup
