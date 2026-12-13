"""MRS 8.22.1 (13 Dec 2026): every scanner button and filter has a "?" popup from scan_help.py, and each popup names
every option of its widget (the option lists are read from app.py, so a renamed option fails here).
Run: python -m pytest test_scan_help_8221.py"""
import ast
import os

import scan_help
import scan_view
import theme_filter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, 'app.py'), encoding='utf-8').read()
TREE = ast.parse(SRC)
KEYS = ['ms_pick_long', 'ms_pick_short', 'ms_earn', 'ms_sqz', 'ms_th_sec', 'ms_th_ind', 'ms_th_i44', 'ms_th_etf',
        'ms_th_lead', 'ms_th_role', 'ms_phase', 'ms_bpat', 'ms_bnofault', 'ms_bcorr', 'ms_dipshow', 'ms_dipdepth',
        'ms_chart', 'ms_lookup', 'ms_wtl']                                  # 8.23.0: + the Where-to-look list


def _assigned_list(name):
    for n in ast.walk(TREE):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            v = n.value.body if isinstance(n.value, ast.IfExp) else n.value
            return ast.literal_eval(v)
    raise AssertionError(name)


def test_every_scanner_widget_has_a_popup():
    found = {}
    for n in ast.walk(TREE):
        if isinstance(n, ast.Call):
            kw = {k.arg: k.value for k in n.keywords}
            k = kw.get('key')
            if isinstance(k, ast.Constant) and k.value in KEYS:
                found[k.value] = kw.get('help')
    assert set(found) == set(KEYS), set(KEYS) - set(found)
    for key, h in found.items():
        assert h is not None, key
        if key != 'ms_lookup':
            assert ast.unparse(h).startswith('scan_help.'), key


def test_popups_name_every_option():
    for o in theme_filter.ROLE_OPTS:
        assert f'**{o}**' in scan_help.ROLE, o
    for o in scan_view.PHASE_OPTS:
        assert f'**{o}**' in scan_help.PHASE, o
    for o in _assigned_list('_SQ_OPTS'):
        assert f'**{o}**' in scan_help.SQUEEZE, o
    for o in _assigned_list('_DIP_SHOW'):
        assert f'**{o}**' in scan_help.DIP_SHOW, o
    for o in _assigned_list('_DIP_DEPTH'):
        assert f'**{o}**' in scan_help.DEPTH, o
    for o in ('Deep dip', 'Pullbacks', 'Bases', 'Breakouts', 'Momentum list', 'All stocks'):
        assert f"('{o}', int(" in SRC or f"('{o}', len(" in SRC, o          # the button names in _SCANS
        assert f'**{o}**' in scan_help.LONG_SCANS, o
    for o in ('All', 'Bases', 'Breakdowns', 'Rallies'):
        assert f'**{o}**' in scan_help.SHORT_SCANS, o
    import where_to_look                                                 # 8.23.0: every list of the section
    for o in where_to_look.TITLES.values():
        assert o in scan_help.WTL_LIST, o


def test_popups_are_plain_strings_with_evidence():
    texts = {k: v for k, v in vars(scan_help).items() if k.isupper()}
    assert len(texts) == 18 and all(isinstance(v, str) and 40 < len(v) < 2000 for v in texts.values())   # 8.23.0: + WTL_LIST
    for k in ('SQUEEZE', 'SECTOR', 'INDUSTRY_GROUP', 'INDUSTRY_LISTS', 'LEADING_SECTORS', 'ROLE', 'PHASE', 'PATTERN',
              'FAULTS', 'CORRECTION', 'DEPTH', 'WTL_LIST'):
        assert any(t in texts[k] for t in ('Descriptive', 'Tested', 'Provisional')), k
