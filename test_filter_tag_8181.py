"""8.18.1: the 200-day filter tag carries the FP1 checks; ui.tag hover text."""
import numpy as np
import pandas as pd

import exposure_guide as eg
import ui


def test_tag_title_optional():
    plain = ui.tag('Tested · SPX 1963–2026')
    assert 'title=' not in plain and 'cursor:help' not in plain
    t = ui.tag('Tested · x', title='a "quoted" <b>check</b>')
    assert 'title="a &quot;quoted&quot; &lt;b&gt;check&lt;/b&gt;"' in t and 'cursor:help' in t
    assert 'atn-tested' in t or 'TESTED' in t.upper()


def test_filter_line_tag_and_hover():
    idx = pd.bdate_range('2024-01-01', periods=300)
    f = eg.filter200(pd.DataFrame({'Close': np.linspace(100, 160, 300)}, index=idx))
    h = eg.filter_html(f)
    assert 'placebo-checked' in h and '12 US ETFs' in h and 'SPX 1963–2026' in h
    for code in ('DF1', 'RB1', 'RB2', 'DS1', 'SV1', 'FP1'):
        assert code in eg.FILTER_CHECKS and code in h
    assert 'not available' in eg.filter_html(None)
