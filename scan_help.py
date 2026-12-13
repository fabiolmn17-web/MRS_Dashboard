"""
scan_help.py — the "?" popups of the scanner's buttons and filters (8.22.1, 13 Dec 2026)
=========================================================================================
Fabio (16:25): "add a popup description in each filter of the scanner". One text per widget: what it does, each option
in one line, the evidence tag. Streamlit renders the help text as markdown (bullets, bold). Kept here so the wording
can be tested against the option lists (test_scan_help_8221.py) and app.py stays readable.
"""

LONG_SCANS = (
    'Pick one or more. A stock is listed if it is in **any** chosen scan, scan by scan in this order; the Setups column '
    'shows every scan it is in.\n\n'
    '- **Deep dip**: a live trigger on the 200 or 250 SMA (an undercut, or a reclaim after 1–5 closes below, after 20 '
    'closes above), today or yesterday; any liquid stock 25% or more above its 52-week low.\n'
    '- **Pullbacks**: momentum-list stock down 2% or more over 5 sessions, closing within −1 to +0.5 ATR of a rising '
    '20- or 50-day SMA.\n'
    '- **Bases**: momentum-list stock with RS rating 70+ in a live base (in the base, or within 1.5 ATR below the '
    'pivot).\n'
    '- **Breakouts**: momentum-list stock with RS rating 70+ that closed above a base pivot (or a 52-week high that '
    'stood 4+ weeks) in the last 5 sessions and is still above it.\n'
    '- **Momentum list**: held RS score +1 or better, above the 200-day, 50-day above the 200-day.\n'
    '- **All stocks**: every scanned stock with 50-day volume of 500K or more, with or without a setup (no ADR% '
    'floor). Choosing it clears the setups, and the other way round.\n\n'
    'Setup scans keep only liquid, volatile names (50-day volume ≥ 500K and ADR% ≥ 3). The strip above shows how each '
    'scan did in the current state. Tested: the setups frame entry, stop and target; the return came from the market '
    'state, not the pattern.')

SHORT_SCANS = (
    'Pick one or more; never mixed with the long scans. Avoid them in the dip window (Tested, SB1).\n\n'
    '- **All**: the short list: held RS score −1 or worse, below the 200-day, 50-day below the 200-day.\n'
    '- **Bases**: short-list stock with RS rating 30 or lower in a live bear base (in the base, or within 1.5 ATR '
    'above the breakdown level).\n'
    '- **Breakdowns**: closed below a bear-base level (or a 52-week low that stood 4+ weeks) in the last 5 sessions '
    'and still below it.\n'
    '- **Rallies**: short-list stock up 2% or more over 5 sessions, closing within −0.5 to +1 ATR of a falling 20- or '
    '50-day SMA.')

EARNINGS = ('Hides stocks that report earnings in the next 0–7 days (date from the nightly scan). Applies to every scan '
            'and to the counts on the buttons.')

SQUEEZE = (
    'Volatility squeeze on daily bars: Bollinger (20, 2.0) inside Keltner (SMA 20 ± k × ATR 20); the level is the '
    'tightest Keltner it fits in: High k = 1.0, Mid 1.5, Low 2.0.\n\n'
    '- **Any**: no filter.\n'
    '- **In a squeeze (any level)**: inside the Keltner channel today, at any level.\n'
    '- **Mid or High compression**: the tighter squeezes only.\n'
    '- **High compression only**: the tightest.\n'
    '- **Squeeze started today**: the first session in a squeeze.\n'
    '- **Squeeze fired today**: out of the squeeze today after a squeeze yesterday.\n\n'
    'Applies to every scan and to the counts on the buttons. Descriptive.')

SECTOR = ('Only stocks in the chosen sectors (the stock\'s sector in the scan, shown with its sector ETF). Several '
          'sectors = any of them. The number beside each: stocks of this scan in that sector. Descriptive.')

INDUSTRY_GROUP = (
    'Only stocks in the chosen industry groups: the stock\'s own NASDAQ industry (about 100 groups built from the '
    'scanned stocks; groups under 5 names merged into "Other <sector>"). With sectors chosen, only their groups are '
    'listed. Several groups = one theme (e.g. Semiconductors + Computer Software). The number: stocks of this scan in '
    'each. Not the same as the 44 industries of the Leading / Laggards lists (next filter). Descriptive.')

INDUSTRY_LISTS = (
    'Only stocks in the chosen industries of the Leading / Laggards lists (44 industries, one ETF each), across the '
    'whole universe:\n\n'
    '- members = the ETF\'s top-10 holdings plus scanned stocks whose own industry maps to it;\n'
    '- thematic ETFs (Cybersecurity, Cloud Computing, Uranium, Nuclear, Lithium & Batteries, Natural Gas): top 10 '
    'only.\n\n'
    'Beside each: the industry\'s label score, then the stocks of this scan in it. With **All stocks**: every name of '
    'the industry, setup or not. Clicking an industry name in the Leading / Laggards lists sets this filter. '
    'Descriptive.')

ETF_BASKET = (
    'Only the top-10 holdings of the chosen industry ETFs (nightly holdings file), nothing else. The count chips in the '
    'Leading / Laggards lists set it. For the whole industry use "Industry (Leading / Laggards lists)". The number: '
    'stocks of this scan among the ten.')

LEADING_SECTORS = ('Only stocks whose sector has a held RS score of +1 or better vs SPY (the sector table\'s held '
                   'label). Descriptive.')

ROLE = (
    'Uses the stock\'s own NASDAQ industry group (not the 44 list industries).\n\n'
    '- **Any**: no filter.\n'
    '- **Industry leader**: the stock leads its group, whatever the group\'s state: RS rating in the top 20% of the '
    'group (at least the top 3), held RS score +1.0 or better, above the 200-day, within 25% of the 52-week high.\n'
    '- **Leader in a leading industry**: a leader as above, and its group is leading.\n'
    '- **In a leading industry (any stock)**: its group is leading; the stock can be anything.\n\n'
    'Leading group: the group\'s equal-weight index without the stock is held +1.5 with RS 1M not negative, or +0.5 '
    'and improving (3M stronger than 6M), as on the Leaders list. Descriptive, untested. Scans without industry groups: '
    'top-10 holding of a leader industry ETF.')

PHASE = (
    '- **Any**: no filter.\n'
    '- **At highs**: a new 52-week closing high within the last 20 sessions, close 4% or more above the 50-day SMA, '
    '50-day above the 200-day.\n'
    '- **60-day lows**: a new 60-session closing low within the last 20 sessions, close 5% or more below the 50-day '
    'SMA.\n'
    '- **Neither**: no Phase chip.\n\n'
    'The number: stocks of this scan with that phase. Descriptive: the conditions matched chart reads on blind charts; '
    'they sort charts, not a tested edge.')

PATTERN = (
    'Bases, Breakouts and the bear-base scans: show one pattern only. One base per stock, found in this order: cup with '
    'handle, double bottom, VCP, high tight flag, ascending base, flat base / tight area (base-on-base when it sits on '
    'the prior base, cup with handle when it is the handle of an earlier cup), cup still forming (no handle yet), IPO '
    'base. With Breakouts or Breakdowns chosen also **52-week high / low**: a first close beyond a 52-week extreme '
    'that stood 4+ weeks. Descriptive.')

FAULTS = ('Bases and Breakouts: hide bases with a fault: wedging handle, V / straight up from the low, wide and loose, '
          'left side over 13 weeks, 3rd+ stage, light-volume breakout, distribution, deeper than 2.5× the market. '
          'Descriptive, untested.')

CORRECTION = ('Bases and Breakouts: only bases that formed while SPY fell 8% or more (from its high inside the base '
              'window). Most sound bases in the model book formed during market corrections. Descriptive.')

DIP_SHOW = (
    '- **Triggers (today or yesterday)**: Deep dip entries that fired today or yesterday and are still live (no close '
    'back below, the 2 ATR stop not hit). Later entries had no edge in the study.\n'
    '- **Watch: within 1 ATR of the line**: the last 20 closes above the 200 or 250 SMA and the close now within 1 ATR '
    'above it; no trigger yet. To prepare for the next sessions.')

DEPTH = (
    'How far the close is below its own 50-day SMA, in ATR(14).\n\n'
    '- **Any depth**: no filter.\n'
    '- **2+ ATR below the 50-day**: the close is 2 ATR or more under it.\n'
    '- **3+ ATR below the 50-day**: 3 ATR or more under it.\n\n'
    'In the 13 Deep dip ETFs (2005–26), below −3 ATR the next 20 sessions gained more than 5% in 34% of cases against '
    '24% at the same VIX level (+10 pp, both halves; Provisional), mostly when SPY was stretched too. −1 to −2 ATR added '
    'nothing beyond the VIX. The end-of-month downside was not larger. Not tested on single stocks.')

CHART_PANEL = ('On: the table with a chart beside it; click a row, use ◀ / ▶ above the chart or the ← / → keys to step '
               'through the list in the table\'s order. Off: the table at full width.')

# 8.23.0 (13 Dec 2026): Where to look today (where_to_look.py)
WTL_LIST = (
    'One list from Where to look today (top of the scanner), on top of any scan: the scanner shows only its names, in '
    'the list\'s order. "open →" in the section sets All stocks + that list; chosen here, it also works with a setup '
    'scan (names in both). All lists are liquid names (50-day volume ≥ 500K, ADR% ≥ 3) from the nightly scan.\n\n'
    '- **Beaten-down pocket**: bottom 40% of the scanned universe by 6-month RS; names with a Deep dip trigger, watch '
    'or setup first. Tested in the DIP ZONE only (RS1-b′); outside it there is no RS edge either way.\n'
    '- **Leaders in leading industries with a setup**: leader of a leading NASDAQ industry group with a live Deep dip, '
    'pullback, base or breakout; by confluence (5 checks), then RS rating.\n'
    '- **Holding up**: a new 52-week closing high in the last 5 sessions (Phase At highs).\n'
    '- **Volume**: relative volume 3× or more today.\n'
    '- **Fastest**: top 2% by RS 1M.\n'
    '- **Breaking in leaders**: 60-day lows inside leading list industries (Structural leader / Outperforming).\n'
    '- **New Deep dip triggers, Breakouts today, New 52-week highs, New 60-day lows**: what changed in the last scan.\n\n'
    'Descriptive except the pocket line in the DIP ZONE. Every list is logged nightly to be tested later.')
