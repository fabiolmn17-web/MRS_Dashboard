# Changelog

Versions follow `docs/PROCESS.md`:
- MAJOR: scoring model or headline meaning;
- MINOR: new card, scan, rule or message;
- PATCH: fixes, wording, reliability.

The current version is in `VERSION` and in the page footer. Entries before 6.3.1 were reconstructed from the commit history and the project notes on 13 Nov 2026.

## 8.26.1 · 2026-12-16 (Fabio 12:44 Berlin: "the data are not updated, SPY closed at 688.53 … I cannot trust the computed data")
- **Fix: a Yahoo row with no close now counts as missing.** At 06:45 ET Yahoo's chart data had SPY 15 Dec with open 701.15, high 701.88, low 688.45 and volume 74.8M but `close: null` (its quote: 688.57). In 8.26.0 that row (a) made the nightly check `bars_fill.yahoo_last` read Yahoo as current, so the 11:33 UTC run wrote no fill, and (b) would have made `apply` skip the SPY / QQQ ticket frames and the Risk today frames, whose loaders keep such a row. Now `yahoo_last` counts only rows with a close; `apply` / `apply_closes` start from the last row with a close and put the fill bar in place of the empty row (the frame is returned unchanged when no fill bar applies).
- **Unchanged and correct before this fix:** the nightly files (the daily update and the scanner / industry job already drop rows without a close): the 15 Dec row in `mrs_history.csv` (SPY 688.57, VIX 25.40) and all 44 industry ETFs (e.g. IGV 96.60, SMH 409.58, KBE 55.77, CIBR 106.77, XBI 155.01, ITA 71.21, NLR 78.83, equal to TradingView's 15 Dec closes).
- Tests: `test_bars_fill_8261.py` (4) on Yahoo's real shape. End-to-end AppTest with a Yahoo stand-in that returns the empty-close 15 Dec row: without the file "DATA · 5 LATE" (Fabio's 12:44 screen); with a 15 Dec file "1 LATE" (Vol surface only), and the card, distance to the next stance, Risk today anchor and ticket stops all read SPY 688.57 (697.43 no longer on the page), 0 exceptions.
- Still needed from 8.26.0: `workflows_8.26.0/daily_update.yml` in `.github/workflows/` (it commits `bars_fill.csv`).

## 8.26.0 · 2026-12-16 (Fabio 12:22 Berlin: "I want the dashboard updated in every card and every chip with the last data price, as well as scanner, sectors and industry")
- **Why:** after 8.25.0 the nightly files had 15 Dec from EODHD, but the page loads SPY, QQQ, VIX3M, the sector and industry ETFs and the stock charts from Yahoo when it opens. With Yahoo still at 14 Dec, four chips (SPY prices, SPY tickets, Risk today, Sectors) and the card's phase / clock / levels stayed one session behind ("DATA · 5 LATE" on 16 Dec at 12:11).
- **Page fill file** (new `bars_fill.py`, file `bars_fill.csv` in the repo root). The daily update (step 2b) asks Yahoo for SPY's last bar; when it ends before the last closed session, it writes that session's EODHD bars for every ticker the page loads from Yahoo: SPY, QQQ, RSP, the 11 sector ETFs, the industry ETFs, every scanned stock and industry holding (one bulk call for the US market) and ^VIX3M. Split days are left out; the file keeps the last 5 sessions.
- **The page adds those bars after each Yahoo loader, outside its cache:** the SPY card frame (`_eg_spy`), SPY / QQQ for the tickets (`_alloc_inputs`), Risk today (`bars_fill.apply_risk`), the sector table and rotation (`apply_closes`), every stock / ETF chart (`_chart_history`). A bar is added only when the Yahoo frame ends on the session before it; a frame that already has the date is never changed, so Yahoo's bars win as soon as they exist; a bar more than 50% from the last close is not used. A chip whose date came from the file says so in its tooltip ("Last session from EODHD…").
- **Nightly forward logs** (steps 3b / 3c) use the same bars, so the risk-panel and allocation lines of a filled session are written the same night.
- **Not covered:** the Vol surface (option chains; the EODHD plan has no options): it comes from Gamma Live (5.16.1 sends it at 16:03 ET; catch-up at the next start).
- **To make it live:** copy `MRS_Dashboard/workflows_8.26.0/daily_update.yml` into `.github/workflows/` (one added line: `git add bars_fill.csv`), push, then run MRS Daily Update once by hand.
- Tests: `test_bars_fill_8260.py` (8). Full suite 186 passed (the 3 legacy `test_scoring.py` failures and the `test_inputs.py` script as before). End-to-end check with AppTest and a Yahoo stand-in ending on 14 Dec: without the file "DATA · 5 LATE" (the 16 Dec screen); with a 15 Dec file "DATA · 1 LATE" (only the Vol surface), 0 exceptions.

## 8.25.0 · 2026-12-16 (Fabio 10:38 Berlin: "what is the error here and how to fix it, lately it is happening too often"; 10:45: EODHD as fallback only, plus catch-up runs, loud failures and the Gamma Live push at close + 3 min)
- **Why:** on 16 Dec all ten data chips read 14 Dec. Yahoo had not published the 15 Dec daily bars (its SPY history still ended on 14 Dec at 04:37 ET, while its quote showed the 15 Dec close 688.57), so the overnight scanner and Fabio's manual morning update kept 14 Dec, and both runs still finished green. Since 30 Nov the same week also saw GitHub's schedule start runs 8–24 hours late, the 16:00 ET dispatched runs start before the close data existed (wait step not yet on GitHub), and the Gamma Live close push missed whenever the PC was off before 16:15 ET.
- **EODHD fallback for the last closed session** (new `eodhd_fallback.py`). Yahoo stays first. When a run finds no Yahoo bar for the last closed session, it asks EODHD for that session only: the daily update takes SPY (close, volume), S&P 500, VIX and SKEW (`pipeline.eodhd_fill`, step 1a); the scanner and the industry job take every lagging stock / ETF from one bulk call for the whole US market (`scanner.fill_from_eodhd`). A bar is not used on a split day or when it is more than 50% from the last close; a frame two sessions behind is not patched. A later run compares the stored row with Yahoo's bar (step 1b, S&P 500 close) and replaces it if they differ. The key comes from the GitHub secret `EODHD_API_KEY`; without it the fallback logs one line and does nothing. Errors are logged without the request URL.
- **Forward logs fill blank sessions.** The risk-panel and allocation lines in `mrs_history.csv` are now written for the fresh session and for any of the last three stored sessions still blank, each computed as of that session (`update_data.log_sessions` / `write_row`). A session first stored from EODHD gets its lines at the next run that has Yahoo's bars. On a normal night nothing changes (one session, the same inputs).
- **Catch-up runs.** Daily update: extra scheduled tries at 00:00, 03:30 and 05:00 UTC (01:00, 04:30, 06:00 Berlin), Tue–Sat. Scanner: 01:00 and 04:15 UTC (02:00, 05:15 Berlin). A scheduled try stops after "Already current?" (`data_current.py check`) when the data already has the last closed session; dispatched and manual runs always go on. One run at a time per workflow (`concurrency`).
- **Loud failures.** A run that still ends behind fails from 00:00 ET on the day after the session (06:00 Berlin; `data_current.py verify`), so GitHub e-mails a failed run instead of showing a green one with no new data. The 16:31 ET run only warns. Commit messages now carry the data date, not the run date: "MRS daily update 2026-12-15 (run 2026-12-16 09:31 UTC)", "scanner: 2026-12-14 (run …)", "industry: … (run …)".
- **To make it live:** add the repository secret `EODHD_API_KEY` (Settings → Secrets and variables → Actions) and copy `MRS_Dashboard/workflows_8.25.0/daily_update.yml` and `scanner.yml` into `.github/workflows/`. Code only otherwise: no card, no layout change.
- Tests: `test_eodhd_fallback_8250.py` (13: Yahoo and EODHD mocked; real SPY closes 14 / 15 Dec). Full suite 178 passed; the 3 failures in the legacy `test_scoring.py` (v2 scoring) and the `test_inputs.py` script fail the same way before this change. AppTest 0 exceptions.

## 8.24.0 · 2026-12-15 (Fabio 10:01 Berlin, after the 15 Dec morning brief: "is anything that should be fixed in our vol card in the MRS?"; 10:44: "yes, make the fix")
- **Vol surface: the term structure is read per trading session, from the ATM straddles.** Each expiry's straddle prices the move to that expiry; the difference between two straddles (in variance) is what options charge for the session(s) in between, turned into an annualised vol (straddle ≈ 0.80 × vol × √time, × √252), the unit of the VIX. New `vol_core.session_cols` / `session_event`; the card recomputes them from the stored term rows, so the 15 stored sessions read the same way.
- **Why:** the card compared calendar-annualised ATM IVs. Every Friday the next expiry spans the weekend and read low ("upward: calm front": −4.5 / −2.6 / −3.4 pts on 27 Nov, 4 Dec, 11 Dec, when per session the front sat +2.3 to +3.6 above); Mon–Thu it overstated the inversion (10 Dec +10.2 vs +3.8, 14 Dec +7.2 vs +1.9). The label disagreed with the per-session reading in 10 of 15 sessions, 5 of them in the opposite direction. The event hump came from one-session differences of interpolated ATM IV, which turned IV errors into false events (14 Dec: the 18 Dec IV sat about 2 pts under its straddle → "Hump at 12/21: forward vol 27% vs 20%: an event is priced"; the straddles priced the 21 Dec session at 21.3%, among the cheapest). Of the 5 humps flagged since 23 Nov, the straddles confirm 2 (25 Nov → 30 Nov, 10 Dec → 14 Dec).
- **Chart (right panel):** x = trading sessions to expiry; line = the average vol per session to each expiry (today solid, the session before dashed, same expiries); bars = the next 5 sessions' vol (value at the foot; a session that stands out in orange); "next" and "30d" points; the front − 30d box per session; the VIX line as before (over ~30 days calendar and per-session vol differ by under 1%).
- **Morning read:** "Term structure, per session" (next → 30d, same thresholds: > 1 inverted, > −1 flat, else upward); new line **Coming sessions** (vol per session for the next 5 sessions and the 30-day average); the hump wording is "‹day› stands out: x% per session vs y% median: options price extra for that session" or "No session in the next 10 days stands out". A fold, closed by default, says how it is computed. The next-expiry line (straddle, move, event premium) and the smile are unchanged.
- The Yahoo backup snapshot's hump uses the same rule (`vol_core.event`). Gamma Live 5.16.0 makes the same change in its vol surface panel and sends the hump on this basis in the close snapshot.
- Tests: new `test_vol_8240.py` (5: a flat week reads flat on any weekday while calendar IV swings; an event session is flagged and an IV error is not; the IV fallback; the 14 Dec 2026 snapshot (strip 22.9 / 22.3 / 21.7 / 24.2 / 21.3, slope +1.9, no hump; skipped until the local `vol_gl.json` has 14 Dec); the card's lines, traces, axis and fold). Changed by design: `test_design_84.py` (the read has 5 lines, was 4).

## 8.23.0 · 2026-12-13 (Fabio 16:49 Berlin: "how can we create a section that points directly where to look … best momentum stocks, the best sector, leading industries … an aggregate section where to look first every day"; 16:54: "my routine is mainly top down, but I like to look at single names to see outliers … regime and state first. Position: top of the scanner … the nightly shortlist log from day one: yes"; his choices on the question cards: leaders without a per-group cap (confluence, then RS rating), sectors as leading industries per sector, all four outlier lists)
- **Where to look today**, at the top of the scanner, top-down in six rows: (1) **State**: SPY phase, stance, risk label, close, E vs the 50-day, VIX band, and the tested where-to-look line (DIP ZONE: beaten-down names, not prior leaders, RS1-b′; outside it: no RS edge either way); (2) **Sectors**: leading or outperforming industries per sector ("4 of 4"); (3) **Industries**: the leaders by RS 3M, labels new in the last session, labels about to change (day n of 3); (4) **Names**: the beaten-down pocket (bottom 40% of the scanned universe by 6-month RS; names with a Deep dip trigger, watch or setup first) and the leaders in leading industries with a live setup (leader of a leading NASDAQ group, with a Deep dip, pullback, base or breakout; by confluence of 5 checks, then RS rating; no cap). The state's list comes first: the pocket in the DIP ZONE, the leaders otherwise; (5) **Outliers**: Holding up (new 52-week high in the last 5 sessions), Volume (RVOL ≥ 3×), Fastest (top 2% by RS 1M), Breaking in leaders (60-day lows inside leading list industries); (6) **Changed since the last scan**: new Deep dip triggers, breakouts today, new 52-week highs, new 60-day lows. All lists: liquid names only (50-day volume ≥ 500K, ADR% ≥ 3). Evidence tags: the pocket line Tested (DIP ZONE only), everything else Descriptive.
- **Every list opens in the scanner** ("open →"): All stocks + that list, in the list's order (a second click clears it). New filter **Where-to-look list** under More filters (any scan; with a setup scan, names in both), with a "?" popup; the scanner line says WHERE TO LOOK and the count; the TradingView export names the list.
- **Nightly log** from day one: new `StockScanner/run_shortlist.py` appends the names the section shows (≈ 50 rows a session: list, rank, ticker, close, ATR%, RS, setups, confluence, and the SPY state of the scanned session) to `StockScanner/output/shortlist_log.csv`; a rerun of the same session replaces its rows. Same code as the page (`where_to_look.py`). After 60+ sessions each list is to be compared with random entries in the same state; lists that do not earn their place are dropped. Needs the new workflow copy: `MRS_Dashboard/workflows_8.23.0/scanner.yml` (= the 8.21.1 copy + two steps), with the still-pending 8.21.1 `daily_update.yml` beside it.
- Tests: new `test_where_to_look_8230.py` (7: each list's rule and order, confluence, industries and sectors rows, the section in and out of the DIP ZONE and without a state, the log and its rerun, run_shortlist writes the price date, the app wiring and the popup).

## 8.22.1 · 2026-12-13 (Fabio 16:25 Berlin: "can you add a popup description in each filter of the scanner please?")
- **Every scanner button and filter has a "?" popup** saying what it does, each option in one line and the evidence tag: the long and short scan buttons (each scan's rule), Hide earnings ≤ 7 days, Squeeze (the six options), Sector, Industry group, Industry (Leading / Laggards lists), ETF basket (top 10), Leading sectors, Industry role (Any / Industry leader / Leader in a leading industry / In a leading industry), Phase (Any / At highs / 60-day lows / Neither), Pattern, Hide faulty bases, Base formed in a market correction, Show (triggers / watch), Depth of the sell-off (the three options), and the Chart panel switch. Before, the scan buttons, Hide earnings and the Chart panel switch had none.
- The texts live in the new `scan_help.py`. Wording only; no scan, count or rule changes.
- Tests: new `test_scan_help_8221.py` (3: every scanner widget has a popup; each popup names every option of its widget, with the option lists read from app.py; evidence tags present).

## 8.22.0 · 2026-12-13 (Fabio 15:33 Berlin: "scan for multiple setups, so that the scanners are not exclusive … scan all the stocks in our universe by industry … if I have a new industry popping as a leader, but no stocks or pullback in it, I still want to scan them … just screen charts in a specific sector or industry … the chart in the MRS looking like the one in TradingView … add also the watermark"; his choices on the question cards: any of the chosen setups + a Setups column, the 44 Leading-list industries, previous / next in the chart panel, All stocks with the volume floor only, the chart as in the mockup)
- **Several scans at once.** The long (and short) scan buttons take one or more: a stock is listed when it is in **any** chosen scan, scan by scan in the order of the buttons, each in its own order. The line under the buttons gives the count and the overlap; a fold holds each scan's rule. The settings of every chosen scan show together (pattern, faulty bases, correction, depth, triggers / watch). Long and short are never mixed.
- **Setups column** (2nd column, every scan): the scans of the row's side it is in — DD Deep dip, PB pullback, BASE live base, BO breakout, MOM momentum list (short: SHORT, BASE↓, BD, RALLY). Sortable (number of setups).
- **All stocks** (new long button): every scanned stock with 50-day average volume ≥ 500K, with or without a setup, highest RS rating first (1,626 names on the 11 Dec scan). No ADR% floor on this one: calm leaders fail ADR% ≥ 3 (Residential REITs 0 of 18, Water 2 of 12 on 11 Dec). The setup scans keep both rules. Choosing All stocks clears the setups and the other way round.
- **Industry (Leading / Laggards lists)** filter in the filter row: the 44 industries of the lists on the whole universe (`industry_universe.py`): the ETF's top-10 holdings plus scanned stocks whose own industry maps to it (thematic ETFs such as Cybersecurity, Cloud Computing, Uranium, Nuclear, Lithium, Natural Gas: top 10 only). Label score and the count of this scan beside each. The ETF basket (top 10) filter moved into "More filters" (the count chips of the lists still use it). Descriptive.
- **Industry names in the Leading / Laggards lists are links**: a click opens All stocks + that industry in the scanner (a second click clears it). The count chips work as before.
- **Previous / next** above the scan chart (◀ n of N ▶) and the ← / → keys step through the list in the table's current order; ↑ / ↓ still work after a click in the table.
- **Chart drawn like the TradingView chart**: the MA band (EMA 10 · 21 · SMA 50 · EMA 126 · SMA 200 · 250, Fabio's "Epistruct MA Band" v1.0 settings: five layers, teal where the faster average is above the slower, orange where below, the fastest layer 25% opaque and 5 points less per layer) replaces the EMA 21 / SMA 50 / 200 / 250 lines (the six averages are one "MA lines" legend entry, off by default); ATR(14) levels from the SMA 50 (+5 / +3 / +2 / −1 / −2 / −3 / −5) as short lines with a tag each ("+2 ATR 774.84", as Ext·RS v8.3) replace the shaded ATR strip; the 21-day high as a short dashed sand line with its tag; a watermark ("SPY, 1D" and the name) on the price pane. 34 empty sessions at the right edge (was 9). Scanner, watchlist and ticker lookup charts.
- Tests: new `test_scanner_8220.py` (11: the industry map covers the 44 list ETFs, members = holdings + mapped industries, thematic ETFs top 10 only, Setups codes / chips / column, previous / next hooks, theme filter, industry-name links, ribbon helpers, band / tags / watermark in the figure). Changed by design: `test_phase_8190.py` (the Phase column moved from 5 to 6) and `test_tv_export_8130.py` (the ATR strip check now checks the seven ATR tags).

## 8.21.1 · 2026-12-10 (Fabio 08:32–08:44 Berlin: the MRS is often not updated by his morning check; PC off ~22:15 CET, check 06:30–07:00 CET; "at 22.31 then")
- **Why:** GitHub's schedule started the 21:30 UTC daily update 4–8 h late through 28 Nov (always before 08:30 CET), then 8.5–24 h late from 30 Nov; 5 of the 8 sessions to 9 Dec were not in by 08:30 CET. Runs started on demand begin within seconds.
- **Gamma Live (5.14.1) now starts the MRS Daily Update and the CAN SLIM Scanner at the close** (16:00 ET = 22:00 CET; 13:00 ET on an early close), while the PC is still on. New first step in both workflows, after the checkout: `wait_after_close.py`. A run started on a weekday between 12:00 ET and its target waits on GitHub's machine until the target, then pulls the commits made meanwhile: daily update **16:31 ET = 22:31 CET** (it stores a session only from 16:30 ET); scanner **17:00 ET = 23:00 CET** (its own scheduled time). Any other start (the schedule, a manual run in the morning) goes on at once. The schedules stay as the backup; a second run for the same session changes nothing.
- Workflow files: `MRS_Dashboard/workflows_8.21.1/daily_update.yml`, `scanner.yml` (copy into `.github/workflows/`). New `wait_after_close.py`; tests `test_wait_after_close_8211.py` (4: the close start waits 31 / 60 min, other starts go on at once, summer time and the 5-hour cap, the workflow copies).

## 8.21.0 · 2026-12-09 (Fabio 21:06 Berlin: "Up vs down volume as stocks, not total volume, like in DeepVue"; rule chosen 21:10; 21:20: "add the 1-month correlation, same logic as the 3-month")
- **Market internals: "Up vs down on volume" counts stocks.** A stock is on the strong side when it closed up with more volume than the session before, on the weak side when it closed down with more volume than the session before (no volume the session before: not counted). Net in points of the universe, like the other pairs; 10-session average sparkline. It replaces the share-volume tile (advancing vs declining share volume); those columns stay in the log.
- **History:** the new counts (`uvn`, `dvn`) are backfilled for 2001 → 12 Nov 2026 from the same survivorship-free panel and function (`docs/market_internals/mi_backfill_8210_vol.py`; universe identical to the logged one on every session). Over that history about 47% of the universe counts on one side or the other on a median session; net median +2.3 pts (10–90%: −30.9 to +28.9).
- **Nightly:** new sessions carry the counts; the run also fills the empty cells of columns added later for sessions already in the log (`internals.fill_missing`: only empty cells, only where the recomputed universe is within 2% of the logged one). The scan rows from 13 Nov 2026 are filled at the next scanner run; until then the tile shows 12 Nov and says so ("as of 12 Nov").
- **Risk today · Effective bets: 1-month industry correlation.** Beside the 3-month (63-session) reading, the tile now shows the 1-month (21-session) average pairwise correlation of the same 44 industry ETFs, with its percentile against its own 2008-05-12 → 2026-10-23 history (`risk_panel.CORR_Q21`, same span and method as `CORR_Q`). Marked descriptive: effective bets and the stress month stay on the 3-month (the tested reading). On 8 Dec: 3-month 0.38 (17th), 1-month 0.54 (60th), reproduced from real closes. The nightly forward log adds `ind_corr21` to `mrs_history.csv` from the next daily run (`pipeline.HIST_COLS`, kept on re-processing in `backfill.py`, printed by `update_data.py`).
- Tests: new `test_corr21_8210.py` (5: the percentile tables, the window uses the last 21 sessions, the log row and the snapshot hook, both tiles with and without the 1-month); new `test_internals_8210.py` (7: the rule on known cases, sides within advances / declines, the fill writes only empty cells, skips a different universe, runs after the append, the tile counts stocks, the log's panel rows filled).

## 8.20.1 · 2026-12-09 (Fabio 14:07 Berlin: "in this chart SPY is above the 200sma")
- **Market internals chart: SPY is current even when the breadth log is behind.** The chart ended at the last logged session (12 Nov), when SPY was still above its 200-day; SPY closed below it on 4 Dec. SPY, its 200-day and the filter-OFF shading now come from the app's own daily SPY prices (the card's split-only frame) up to the latest close. The stretch the breadth log has not reached yet is shaded grey in the two breadth panels and labelled ("breadth logged to 12 Nov · SPY to 8 Dec"), and the latest close and 200-day are written at the end of the SPY line. In the all-history window the log's SPY fills the years before the app's 10-year frame.
- **Read line:** SPY's position is the latest close's, dated when it is later than the breadth ("SPY on 08 Dec: below its own 200-day, 200-day filter OFF"); the breadth figures keep their own date.
- **Window switch:** 6 months, 1 year (default), 3 years, all history (was 6 months, 2 years, all history; Fabio, 9 Dec 14:18).
- **No session still trading in the log:** the nightly append and the industries / sectors history drop any bar later than the last completed session (the scanner already did this for stock prices; the industries / sectors download did not).
- Tests: new `test_internals_8201.py` (7: the live frame, the dated read line, SPY to the latest close with the gap marked, no gap when up to date, no session after the last closed one in the stock rows and in the groups, the app wiring); two 8.20.0 tests now use the log as of 12 Nov, so they do not depend on how far the nightly runs have written.

## 8.20.0 · 2026-12-09 (Fabio 13:11 Berlin: design freeze for the breadth section, "all of it")
- **New section: Market internals**, in the Market detail fold after Sectors and industries.
  - **Twelve breadth pairs.** Each applies the same rule to the strong side and the weak side, over the same universe, on the same session:
    - Trend: above vs below the 50-day; above vs below the 200-day; 50-day above vs below the 200-day.
    - Extremes: new 52-week closing highs vs lows; At highs vs At lows (the chip's rule and its mirror); stretched 2 ATR above vs below the 50-day.
    - Relative to SPY: leaders vs laggards (held RS score ≥ +1 vs ≤ −1); momentum list vs weakness list; industry ETFs leading vs lagging.
    - Session and sectors: advances vs declines; up vs down volume; sector ETFs above vs below the 200-day.
  - **Each tile shows** a split bar around 50/50, the net in points of the universe, the ratio, the counts, a sparkline of the net and today's percentile in the window.
  - **Window switch:** 6 months, 2 years (default) or all history.
  - **Chart under the tiles:**
    - SPY with the 200-day filter OFF periods shaded (log scale in all history);
    - net new 52-week highs minus lows within 20 sessions;
    - % above the 200-day and the 50-day.
  - **DESCRIPTIVE:** breadth, not a tested signal. Nothing feeds the stance; ST2 (does breadth add to SPY's own state) comes later.
- **History from January 2001.**
  - **Backfill:** from the survivorship-free price panel to 12 Nov 2026, 6,505 sessions. Universe on each session: close ≥ $10, 50-day dollar volume ≥ $20M and 252 sessions of history. That gives 607 names in January 2001 and 1,909 on 12 Nov 2026.
  - **From the next nightly scan:** the scanner computes the same pairs with the same function (`StockScanner/internals.py`) from the two years of prices it already downloads. It appends only new sessions, so the first run fills 13 Nov onward. A session whose universe comes out under 90% of the session before (a partial download) is not written; the next run writes it.
  - **Seam check** on the last 366 panel sessions: keeping only the scan's tickers moves each net by a median of 0.2–1.3 points (correlation ≥ 0.996). The chart marks where the scan rows start.
  - **Dry run** of the nightly path on real prices for 1,857 tickers: the same counts as the backfill within 1 name, in 3.5 s.
- **Industries and sectors:** the nightly industry job recomputes their full history from Yahoo and rewrites `internals_groups.csv`. Until its first run:
  - sectors come from the TradingView ETF panel, to 4 Dec;
  - the industries tile shows today's labels, without history.
- **Phase chip:** "Breaking down" is now called **"60-day lows"**; the rule is unchanged. Scan files written before 8.20.0 are read with the new name. The mirrored At highs / At lows pair is used only in Market internals.
- **Workflow (copy by hand):** `workflows_8.20.0/scanner.yml` replaces `.github/workflows/scanner.yml`. It also commits `internals_history.csv` (scan step) and `internals_groups.csv` (industry step). Without it, the nightly computes the rows but does not commit them.
- **Tests:**
  - new: `test_internals_8200.py`:
    - the held RS score equals `rs_labels.label_info` at 40 checkpoints;
    - each pair on known cases, with both sides disjoint;
    - the nightly path gives the same counts as the backfill function;
    - append-only writes and both partial-download guards;
    - industries and sectors, and the file kept when a download fails;
    - the backfill file (12 Nov: 1,909 names, 286 at highs, 138 at lows, as in the v0 design);
    - the tiles, window, chart and notes;
    - the rename;
    - the wiring.
  - updated: `test_phase_8190.py`, for the new name.

## 8.19.1 · 2026-12-09 (Fabio 12:34 Berlin: "Build the dashboard fixes")
- **Industry holdings no longer go blank when the data source returns none.** On 9 Dec the nightly run got no top-10 holdings for any of the 44 industry ETFs and saved a file with a header only, while reporting success. Every industry row then showed "—" under Momentum list, Earnings next 10 days and Weakest holdings (seen first on Water and Cloud Computing, but it was every row). Now an ETF whose fetch comes back empty keeps its last saved top-10 list, with the date that list was fetched (new column `holdings_asof`); the run log says how many lists were fetched, carried and missing. Holdings change slowly, and the prices and momentum fields of the names are still computed fresh each night.
- **The lists say so.** The leading and laggard industry lists show one muted line when some lists were carried ("Top-10 holdings carried from an earlier run (date) for N of 44 ETFs") and an orange line when the file has no holdings at all.
- **Vol surface: no more empty chart from the Yahoo backup.** When Gamma Live sends no close snapshot, the nightly update stores a Yahoo snapshot instead. GitHub has been starting that job hours late (9 Dec: 05:59 UTC instead of 21:30), when Yahoo's option chain carries no implied vols, and the empty day was stored anyway (30 Nov, 2, 3, 7 and 8 Dec). A day is now stored only if it has at least 3 expiries with an ATM IV and one smile. The card skips days it cannot draw and shows the latest drawable session with its date in the header (Gamma Live first; a drawable Yahoo day fills a day Gamma Live missed), and the data-check strip dates the Vol surface by that day, so a missing day shows as stale instead of current.
- Tests: new `test_fixes_8191.py` (last saved lists read and carried with their date, a header-only file, nothing invented on an empty first night, the build keeps the column and never writes a stub, the two notes, an all-carried night, drawable vs empty snapshots, the card skipping empty days, and the real vol_yahoo.json days of 30 Nov – 7 Dec). 104 tests pass.

## 8.19.0 · 2026-12-08 (Fabio 14:50 Berlin: "build it please, it is good to have it as visual cue"; close-out of the SA1 stage-analysis work)
- **Phase chip in the scanner.** A new Phase column next to % 52W Hi, with two chips:
  - **At highs** (teal): a new 52-week closing high within the last 20 sessions, the close at least 4% above the 50-day SMA, and the 50-day above the 200-day.
  - **Breaking down** (orange): a new 60-session closing low within the last 20 sessions, and the close at least 5% below the 50-day.
  - Hover a chip for its conditions, how many sessions ago the high or low was made, and the close vs the 50-day. Click the header to sort (At highs first).
- **Counts** under the scanner header (universe and momentum list) and a **Phase filter** next to the theme filters: Any / At highs / Breaking down / Neither, with this scan's counts. It works on every scan, after the theme filter; the TradingView export follows it. The watchlist side panel and the ticker lookup show the chip too.
- **Why these two:** they are what survived the stage-analysis work (SA1, 7 Dec). Full stage labels (1–4) matched chart reads on new blind charts only about 60% of the time; these two conditions matched when they fired (9 of 9 and 7 of 10; small samples, found after scoring). No stage numbers. No "within 10% of the high" limit (untested either way): a stock can show At highs while well off a high made a few sessions ago, and % 52W Hi sits next to the chip. DESCRIPTIVE: the chip sorts charts; it is not a tested edge.
- **Scanner:** `StockScanner/momentum.py` writes three new columns (`hi252_age`, `lo60_age`, `phase`; `phase_fields`, the same rules as SA1's mock-up script). The chips appear after the next nightly scan or a manual run of the scanner workflow; until then the column shows "—", the filter is off and a line under the header says so.
- Tests: new `test_phase_8190.py` (the cases, including a spike 14% off its high that still shows At highs; the same result as the SA1 mock-up rules on 400 random price paths; the momentum fields; the table column, its position and cell count; the filter and the counts line).

## 8.18.2 · 2026-12-03
- **The daily update stores only sessions that have closed.** GitHub has been starting the scheduled run hours late (30 Nov 12.6 h, 1 Dec 19.5 h, 2 Dec not by the next morning). A run that landed while the next session was trading stored that session's live Yahoo bar as a row: 2 Dec was written at 11:57 ET with SPY 739.18, S&P 500 7,406.83, VIX 18.83 and volume 12.2M (closes 738.86, 7,401.26, 18.38, 22.1M), and no later run corrected it, because only new dates were appended. Before the open the same happened with the overnight VIX (1 Dec stored 21.32 before the open; close 19.26).
- A session now counts as closed from 16:30 New York time (`pipeline.closed_session_cutoff`). Bars dated after that are not stored, and a stored row of a session that has not closed is dropped and stored again after the close. An early close (13:00 ET) is picked up by the next run.
- Each run re-checks the last 3 stored sessions: a row whose S&P 500 value differs from the close was stored mid-session, and its SPY, S&P 500, VIX, volume and SKEW are replaced by the closing values. The 2 Dec row is corrected on the next run (MRS score −3.70 → −3.94 in a dry run on the current file with the IBKR closes). Rows whose S&P 500 matches are left alone: SPY is dividend-adjusted, and hand corrections such as the 25 Nov VIX stay.
- Days without an SPY close (NYSE holidays such as 26 Nov) are no longer stored as rows. Rows already in the file are not changed.
- The forward logs (risk panel / pedal, allocation) are built on closed sessions only; the put log and the Yahoo vol backup skip a session that is still trading (their quotes are live).
- Tests: new `test_closed_session_8182.py` (cut-off, mid-session run, stored 2 Dec row refreshed, pre-market row dropped, holiday bar, hand-fixed row kept, only the last 3 sessions re-checked).

## 8.18.1 · 2026-12-02
- **200-day filter: evidence tag updated after FP1** (Fabio's OK, 2 Dec). The tag on the stance card's filter line now reads TESTED · SPX 1963–2026 · 12 US ETFs · placebo-checked; hover it for the list of checks the filter has passed: both halves and the same VIX mix (DF1), 8 neighbouring settings (RB1), 12 US ETFs out of sample (RB2), the dip budget after selection (DS1), forward scoring on 113 sell-offs since 2001 (SV1), and the placebo, bear-market and volatility checks (FP1: the same ON / OFF pattern at random dates never matched the real split, p < 0.001; whole-cycle resampling −33.5 points [−52, −15], any one bear market left out −26 to −40; with volatility in the model, odds of a further 10% fall × 5.8, both eras). The rule itself does not change.
- Joint view fold: the 200-day line names FP1 beside DF1, RB1 and RB2.
- `ui.tag` takes an optional hover text (`title`, help cursor); every other tag is unchanged.
- Tests: new `test_filter_tag_8181.py`.

## 8.18.0 · 2026-12-02
- **Leading industries: Momentum list column** (Fabio's request) in place of "Strong holdings": how many of the industry ETF's top-10 holdings are on the scanner's momentum list (liquid names, as in the sector table). Click the number: the names open under the row (ticker, RS rating, RS 3M, PB = on the Pullbacks scan) and the scanner below switches to the Momentum list for that ETF basket, as in the sector table.
- **Laggards: Deep dip setups column**: how many of the ETF's top-10 holdings are on the scanner's Deep dip scan, triggers today or yesterday plus the watch list (20 closes above the 200 / 250 SMA, now within 1 ATR above it, no trigger yet); liquid names at least 25% above the 52-week low. Click the number: the names open under the row (setup, 1R % or ATR above the line) and the scanner switches to the Deep dip scan for that basket (triggers, or the watch list when there is no trigger). In the dip window the laggards list stays dimmed as a rebound list, except this column.
- Both lists now run in the same two-way component as the sector table (`sector_table/index.html`), so a click reaches the app without reloading the page; if it cannot load, the lists are shown static as before (the names still open on click). New functions `sector_view.deep_dip_map`, `count_cell`, `dip_list`, `mom_names`; `market_state.leaders_html(mom=)`, `avoid_html(dip=)`.
- Tests: new `test_industry_lists_8180.py` (counts and order of the Deep dip map, count cells, both lists with and without the new column, dimmed / not dimmed); 80 tests pass on the PC; AppTest 0 exceptions, including the scanner set to the Deep dip scan for one basket (SRVR: EQIX on watch) and to the Momentum list for another (CIBR: RBRK).

## 8.17.1 · 2026-12-01
- **Opening a momentum list in the sector table now sets the scanner too** (Fabio's request): click a number under Momentum list and the names open under the row, and the scanner below switches to the Momentum list for that sector or that industry ETF's top 10, without scrolling the page. "Go to the scanner ↓" in the list scrolls down to it. One list is open at a time (opening another replaces it); closing the list clears that filter in the scanner. The scanner's filters stay editable.
- The sector table now runs in a small two-way component (`sector_table/index.html`, like the scanner table), so a click can reach the app without reloading the page; the frame grows with the rows and lists opened, and it uses the page's fonts. If the component cannot load, the same table is shown as before (static).
- The "Show in the scanner" picker under the table is gone (the click does it now).

## 8.17.0 · 2026-12-01
- **Sectors and industries table moved up and always open:** it now sits right under the sector-rotation map in the Market detail section (it was a closed fold lower on the page).
- **New Momentum list column on the right:** sector rows show the names of the sector on the scanner's momentum list / the liquid names of the sector in the scan (Health Care 78 / 195 on the 30 Nov close); industry rows show how many of the ETF's top-10 holdings are on the list (Cybersecurity 5 / 10). The list is the one the scanner shows (held RS +1 or higher, above the 200-day, 50 > 200, liquid names only), so the numbers match the scanner's counts. The holdings drill-down marks the names on the list.
- **Click a number to see the names** right under the row (no reload): ticker, RS rating, RS 3M vs SPY and a PB tag for names on the Pullbacks scan, strongest RS 3M first; hover a name for the company, industry group and distance from the 50-day.
- **"Show in the scanner"** under the table: pick a sector or industry and the scanner switches to the Momentum list, filtered to that sector or to the ETF's top 10 holdings, and the page scrolls down to it. A new scanner filter, **ETF basket (top 10)**, holds the industry choice and stays editable like the other theme filters.
- One definition of the scanner's liquidity rule (`sector_view.liquid`) now serves both the scanner and the new column.

## 8.16.5 · 2026-11-29
- **Data fix, VIX close of 25 Nov:** the history file held 28.29 for 25 Nov, a value the nightly update read before the official close (Cboe close 26.80, the value the next run saw). The joint view's "Fear vs price" tab measured Friday 27 Nov against it: "VIX −4.5 pts, 5th percentile, less fear than usual". With the close it reads "VIX −3.0 pts, 20th percentile, a normal fear reaction for this move". Only the raw VIX value of that row changed; the retired score columns of the row are left as they were. No code change.

## 8.16.4 · 2026-11-28
- **Evidence tags trimmed:** grey notes next to the tags keep only the data range or a short source. Removed or shortened: "ON / OFF split: DF1, RB1, RB2" → 1963–2026 (joint view), "days like today" and "history, not a forecast" (DESCRIPTIVE already says it), "what options price" → options-implied (vol surface), "per trade · above a rising 200-day" → 2001–26 (clock tile), "(null)" → no edge (where to look). The scanner banner no longer ends with "Survivorship-free S1 / S2 / S3; see the Today card."

## 8.16.3 · 2026-11-28
- **Risk label (stance card banner):** the grey note "plain-language label; the stance sets the size" next to the DESCRIPTIVE tag is removed; the tag stays.

## 8.16.2 · 2026-11-28
- **ETF ticker next to every sector and industry name** (Fabio's request): "Financials (XLF)", "Regional Banks (KRE)". In the "Since last session" list (leaders list, sector label changes, labels confirming), the sector-rotation map labels and its quadrant lists, the strongest / weakest industries, the Sector column of the scanner and of the leaders / industries tables, the scanner's Sector filter and the heat-score breakdown. Tables that already show an ETF column next to the name (sector table, leaders list) are unchanged. Stock-level industry groups have no ETF and stay as they are. Names and tickers come from the same table the nightly industry scan uses (`etf_names.py`).

## 8.16.1 · 2026-11-28
- **Risk today fan chart, 200-day level fixed:** the fan drew the 200-day about 2.3 points too low (27 Nov: 731.0 against 733.34 on the stance card and on TradingView). The Risk today history is dividend-adjusted (total return, right for the odds), and the levels were taken from it. The 200-day, the dip line, the anchor and the 200-day filter used for the clock table now come from the card's SPY prices (not dividend-adjusted), so every level on the page agrees.

## 8.16.0 · 2026-11-27
- **Risk today, smooth VIX weights (study VK1):** the odds, the 20-session P10 / P90 and the fan chart no longer come from one of three VIX buckets (CALM / WIDE / STRESSED). Every past day of the same SPY phase counts, weighted by how close its VIX was to today's (full weight at today's level, about two thirds at 10% away, a fifth at 20%, almost nothing at 30%). The odds now move smoothly with the VIX instead of jumping when it crosses a bucket line (25 Nov: 23% → 35% on a 0.4-point VIX move). At extreme VIX levels the weighting widens until it rests on at least 10 separate past spells.
- Out of sample (every dip since 2001) the smooth weights were as accurate as the buckets; the pre-set "no worse" margin was not shown for the fast 7% drop, and the change was adopted as a display choice. The fast 7% drop keeps TESTED (it beats the average day under both methods).
- The 8.15.0 line that showed the neighbouring bucket's odds near a VIX line is gone (no lines left). The tile shows how many days the weights rest on in effect. Without the VIX column in the history file, the buckets are used as before.

## 8.15.0 · 2026-11-27
Card changes from the out-of-sample check of the card's odds (study SV1, 26–27 Nov). No rule, budget or stop changed.
- **Fan chart in "This state":** the distribution picture, which only changed when the state changed, is replaced by the next 20 sessions drawn from today's close: this state's P10–P90 and P25–P75 paths (S&P 500 since 1990), the median, all days' P10 / P90 dashed, SPY's last 20 sessions on the left, SPY prices on the right axis, and the 200-day and the dip line (50-day − 1 ATR) as levels. The cone re-anchors at every close and changes shape when the state changes. Descriptive; the 20-session band was checked out of sample (P10–P90 held 77% of outcomes, misses leaning down). Without the new history columns the old picture is shown.
- **Odds bars:** the 7% fast drop carries a TESTED tag (it forecast better than the average day on every dip since 2001); the caption says the two "ended ±5%" odds did not, so they describe the state rather than forecast it.
- **Near a VIX line:** when the VIX is within 5% of the median or of 1.5× the median, a line under the bars gives the odds of the cell on the other side of the line (the odds jump at the line: on 24–25 Nov "ended ≥5% up" moved from 23% to 35% on a 0.4-point VIX move).
- **"What dips did next, by the 200-day":** a note under the table says the "≥ 10% · 60d" column has run low since 2001 (29% of 113 dips vs 18% forecast; line lost 4 of 10; below a falling 200-day 63% vs 40%) and should be read as a floor. The numbers in the table are unchanged.
- **History file:** `risk_long.csv` rebuilt to 28 Oct 2026 (S&P 500 to 25 Nov, IBKR index bars after 13 Nov) with the VIX level and the 1–20 session paths. The width bucket of past days is now classified with the live VIX median (before: the median at the build date). `build_risk_long.py` gains a Yahoo mode for a monthly rebuild by GitHub Actions (`workflows_8_15/risk_long_monthly.yml`, copy into `.github/workflows/`); it never replaces the file with a shorter or older one. New tests: `test_build_risk_long_8150.py`, and in `test_risk_panel_v8.py` / `test_exposure_guide.py`.

## 8.14.1 · 2026-11-26
- **Chart legend on one row again:** since 8.13.1 the moving-average legend above each chart stacked one entry per line and took a large block of the chart panel (the ATR-strip labels carried a legend group, which makes a horizontal legend put every entry on its own row). The group is removed and the legend order fixed, and the legend names are shorter (52W hi, 21D hi, Deep dip, Dip-zone breakout, 50d reclaim, RSI < 35; the full explanation stays in the hover), so the legend takes two rows in the scanner panel instead of eight.

## 8.14.0 · 2026-11-26
- **Trend lines:** Shift + click on the chart sets the start of a trend line, a second Shift + click sets the end; the line runs only between the two points (no extension). A dashed preview follows the mouse after the first click; Esc cancels. The end point can sit in the empty space to the right of the last candle. Click the × at the end of a line to remove it. Trend lines are kept per ticker in this browser and follow zoom and pan, like the horizontal lines. The hint under each chart now lists both drawing tools.

## 8.13.2 · 2026-11-26
- **Crosshair fix:** the 8.13.1 crosshair did not appear on the live page: it was attached only when the page exposed the charting library globally, which Streamlit does not. It is now attached on its own, and re-attached after every refresh.
- **Horizontal lines:** Alt (Option on a Mac) + click on the chart draws a horizontal line at that price, with its price in a tag on the price axis; click the tag to remove it. Lines are kept per ticker in this browser and follow zoom and pan. A one-line hint sits under each chart.
- Candle classes are drawn without empty bars (no more broken-path warnings in the browser console); the order of the sessions is fixed explicitly.

## 8.13.1 · 2026-11-26
- **Stock chart, TradingView look:**
  - **Crosshair:** thin solid lines, and the price at the cursor shown on the price axis as you move (the date stays on the time axis).
  - **Price line:** a dotted line at the last close across the chart, with the price in a box on the price axis, teal or orange by the last candle.
  - **ATR zones:** drawn as a short strip in the empty space right of the last candle (+2 to +5 ATR above, −1 to −5 ATR below the SMA 50, darker further out), with the labels beside it, instead of shading across the whole chart. Same levels as before.

## 8.13.0 · 2026-11-26
- **Hollow candles** (TradingView style) on every chart: the stock chart panel (scanner, lookup, watchlist) and the SPY chart on the stance card. Colour = close against the prior close (teal up, orange down); the body is hollow when the close is at or above the open and filled when below. No levels, lines or markers changed.
- **Export to TradingView.** Under the scanner table, a button downloads the list as shown (the selected scan with the theme filter applied, in the table's order) as a TradingView watchlist file: one section named after the scan and the date. The watchlist has the same button next to Save / Discard (names ticked Remove are left out). In TradingView: watchlist menu → Import list. Class shares are written the TradingView way (BRK-B → BRK.B). Logic in `tv_export.py`, tests in `test_tv_export_8130.py`.

## 8.12.1 · 2026-11-25
- **Stance card, "What dips did next":** the middle row now shows today's case on its own when SPY is below a still-rising 200-day: **Line lost** (30 S&P 500 dips since 1963): another 3% within 20 sessions 47% (was 44% pooled), 5% 37%, 7.5% 13%, 10% 7%; another 10% within 60 sessions 23%. The old pooled row (34 dips) included 4 dips above a 200-day that was not rising; it is shown only when that is today's case, labelled as pooled. The label line under the badge and the next-close sentence use the same numbers. Descriptive (DF1b split).
- **Leading industries and laggards wording:** the stock-level result (beaten-down names beat prior leaders) is now stated for the DIP ZONE itself, where it was tested and confirmed out of sample (RS1-b, 2001–08); over the 20 sessions after the zone the gap was noise. In CAUTION the "where to look" line now points to beaten-down names in the DIP ZONE instead of the structural leaders; the leaders' replay result stays as context. No list, filter or condition changed.

## 8.12.0 · 2026-11-25
- **Theme filter on the scanner, every scan.** A row under the scan pills narrows the list to a market theme:
  - **Sector:** one or more sectors.
  - **Industry group:** one or more NASDAQ industry groups (type to search). With sectors chosen, only their groups are listed.
  - **Leading sectors:** sector RS score +1 or higher.
  - **Industry role:** industry leader, leader in a leading industry, or any stock in a leading industry.
- Each option shows how many stocks of the current scan sit in it. When a theme is on, a THEME line above the table says what is applied and how many stocks remain (e.g. 4 of 37). Parts combine with AND; several sectors or groups combine with OR.
- Brings back the sector and industry filters removed on 7 Nov 2026, now with several sectors and groups at once. Descriptive: a theme narrows where to look; it is not a tested edge. Logic in `theme_filter.py`, tests in `test_theme_filter.py`.

## 8.11.0 · 2026-11-22
- **Entry timing tile replaces the Hedge tile** (bottom row of the stance card). It reads "signal close or next open" on ordinary days. When the week's last session is a **weak Friday** (SPY's move in the bottom 10% of all daily moves, in ATR), it shows WEAK FRIDAY with the move and "long entries → Monday's open" until Monday's session starts. Evidence (WD1, tested): after a weak Friday, Monday opened 0.5 ATR or more lower 18% of the time vs 8% after other Fridays (SPY 1995–2026; S&P 500 checks since 1962), −0.11 ATR on average, both eras, same VIX mix; the median gap is still slightly up and Monday's session recovers part of it.
- **No standing hedge rule:** the ~60-session ~5% OTM put is off the card. The account test (CA1, 22 Nov) found it cost return in 2009–26 and deepened the drawdown in both eras. A grey line on the tile says so; the fold explains it. The daily put log keeps running as data.
- Weeks that end on a Thursday (Good Friday and other exchange holidays) are handled: the rule looks at the week's last session.

## 8.10.3 · 2026-11-21
- **Stance card evidence tag:** Clock · width · budget now reads TESTED · selection-adjusted (was TESTED · v8 sizing). DS1 (21 Nov) checked that the budget's edge over a flat 3% cap survives having been chosen from 15 tested budgets (Hansen SPA / Romano–Wolf, 2009–26; same direction 2001–08). No numbers or rules changed.

## 8.10.2 · 2026-11-21
- **Stance card layout (wide screens):** the SPY chart takes less width (0.56 : 1.44 instead of 0.8 : 1.35) and is taller, so it fills its tile. The Clock · width · budget tile gets the width: larger rings, larger text in the 200-day filter line, the dip-odds table, the distance-to-the-next-stance axis and the swing budget bars. The bottom row (SPY phase · tickets, Exit, Hedge) has larger chips, pills and text. Below 1,900 px the card keeps the previous split, so laptops are unchanged in layout. No numbers or wording changed.

## 8.10.1 · 2026-11-21
- **Joint view, filter tab:** one line in the reading says how it differs from Risk today: the chart is the worst point reached within 60 sessions (downside only), not where SPY ends; Risk today shows where it ended after 20 sessions, both ways.

## 8.10.0 · 2026-11-21
- **Joint view card (Descriptive; the filter split itself Tested).** Two joint plots under the Vol surface, each with today's point and a plain-language reading beside it:
  - **200-day filter:** S&P 500 DIP ZONE days since 1963, dip depth (ATR below the 50-day) against the worst further fall within 60 sessions, filter ON vs OFF. Today's depth is marked on today's panel with the median and worst-10% further fall of the 120 nearest days.
  - **Fear vs price:** S&P 500 daily return against the change in VIX since 1990, VIX CALM vs today's width. Today's point, the typical slope, and where today's VIX change sits among days with a similar SPY move (less fear / normal / more fear than usual).
- Brand colours: teal = filter ON / CALM, orange = filter OFF / STRESSED, copper = WIDE. A fold explains how to read a joint plot.
- History in `joint_long.csv`, built offline by `build_joint_long.py` (re-run once or twice a year, like `risk_long.csv`).

## 8.9.0 · 2026-11-20
- **Vol surface charts carry their own reading (Descriptive, stage 1).** Smile: the spot, the next-expiry move band (± the ATM straddle), the 30-day 25-delta put and call marked on the smile, and a box with the 30-day RR25 (call − put IV) and the −5% put skew over ATM. Term structure: the next and 30-day ATM IV labelled, a box with the front − 30d slope and its reading (inverted / flat / upward), the VIX close as a dotted line, and the event hump with its forward vol. The chart's download button gives the annotated image for the note. All from the snapshot the panel already reads; Gamma Live levels (walls, flips) are not on it (stage 2).
- **Morning read:** the term line now states the slope as front − 30d (positive = inverted), the same sign as the chart and the Gamma Live vol log.

## 8.8.0 · 2026-11-19
- **Risk label (Descriptive).** A plain-language risk-on / risk-off line under the stance badge, computed from the same two inputs as the stance (SPY phase and the 200-day filter), so the two never disagree: ticket B → RISK-ON · TREND; ticket A → RISK-ON · RECOVERY (either below a falling 200-day → NEUTRAL · BEAR RALLY); DIP ZONE → RISK-OFF · BUYABLE DIP (above a rising 200-day), LINE LOST (below a still-rising one), LINE NOT RISING, or DOWNTREND (below a falling one); no ticket → NEUTRAL · NO TICKET (below a falling 200-day → RISK-OFF · DOWNTREND). The VIX band sits beside it as width and never changes it. The stance alone sets the size: a buyable dip is risk-off in market terms and NORMAL size.
- **Scanner banner** starts with the same label (it showed the retired score's band before).
- **Explainer fold:** the full state → label table.

## 8.7.2 · 2026-11-19
- **Scanner:** all 21 columns are shown by default; the "More columns" switch is removed (Fabio). The ticker column stays fixed on the left while the table scrolls sideways.

## 8.7.1 · 2026-11-18
- **VIX median updates itself.** The line between CALM, WIDE and STRESSED is the median VIX close since 1990. It was a fixed number (17.56, measured on 13 Nov 2026); it is now recomputed at every run from `vix_1990.csv` (VIX closes 1990-01-03 to 2026-11-13) plus every later close in `mrs_history.csv`, the same expanding median the research uses. If the file cannot be read, the last value (17.56) stays. The card, the explainer fold ("median on <date>") and Risk today all read the same value. It moves by hundredths a year; `build_risk_long.py` (offline, Risk today history) keeps 17.56.

## 8.7.0 · 2026-11-18
- **"What dips did next, by the 200-day"** under the 200-day filter on the MRS v8 card (Descriptive · SPX dips 1963–2026, DF1b): the share of S&P 500 dips that fell a further 3 / 5 / 7.5 / 10% within 20 sessions (and 10% within 60), for each 200-day state, today's row highlighted. Above a rising 200-day: 36 / 17 / 8 / 4% (any day 39 / 20 / 9 / 5%); below a falling one: 67 / 44 / 29 / 16%. Outside the DIP ZONE the line reads "if SPY dips into the zone in this state".
- **Next-close level for the filter:** the SPY close needed next session to keep (or turn) the filter ON, both conditions included (close above tomorrow's 200-day, and that 200-day above its value 20 sessions earlier). One close decides (FB1: no buffer passed).

## 8.6.0 · 2026-11-17
- **Risk today, longer history.** "This state" now uses the S&P 500 since 1990 (906 days, 83 dips for the DIP ZONE with the VIX WIDE) instead of SPY since 2008; the numbers held in 1990–2007 and 2008–2026. Data in `risk_long.csv`, built offline by `build_risk_long.py` (re-run once or twice a year); without the file the panel falls back to SPY since 2008.
- **Wording fixed:** "≥5% up / down" is where the index *ended* after 20 sessions ("ended ≥5% up"); only the fast 7% drop counts any point in the 20 sessions.
- **Dip-zone line** under "SPY vs its 50-day" is computed from the same history (was a fixed SPY-2008 sentence).
- **Clock table:** random stock entries 2001–26 (both eras) instead of 2009–26 in sample, split by the 200-day filter. Filter ON: dip +0.30R, 1–20 +0.17R, 21–60 +0.10R, 60+ −0.06R (same sign in both eras). Filter OFF: the dip is not an edge.
- **Deep dip scan text:** the retired MILD RISK-OFF / RISK-OFF evidence replaced by the 2001–26 result (setups frame the trade; the state carries it).

## 8.5.4 · 2026-11-17

- **Sidebar:** the Daily Inputs form (B20%, ADL, zero gamma, PC ratio, Submit & Update) is removed. Those inputs fed only the retired composite MRS score; the automated nightly run keeps filling what it can, and the diagnostics tabs show the last values.
- **Sidebar data note:** freshness is now measured against the last completed NYSE session, the same rule as the data check strip. Before the US open it read "1 session behind" with current data.
- **Vol surface:** 16 Nov added to `vol_gl.json` from the Gamma Live close (the automatic push needs the `vol_snapshot.yml` workflow on GitHub).

## 8.5.3 · 2026-11-16

While the US session is open, the stance badge shows the stance at the **last close**, and a dashed label beside it shows the live reading, marked provisional: e.g. "Mon 16 Nov · live: NORMAL if SPY closes below 752.91 (now 744.98) · provisional". After 16:05 New York time the label disappears and the badge shows the day's stance. The rings, filter line, levels and budget bars keep showing the live bar. (Fabio, 16 Nov: the badge switched from EASE to NORMAL intraday while the header still showed Friday's date.)

## 8.5.2 · 2026-11-16

Layout (Fabio: smaller SPY chart, more room for the rings and visuals).
- MRS v8 card: the SPY chart column narrows (about 37% of the width instead of 47%); the clock / width / budget column widens.
- The "Distance to the next stance" axis is capped at 980 px wide, so its labels stay about 12 px on a 2560 px screen.

## 8.5.1 · 2026-11-16

Wording (Fabio: the setups still frame discretionary trades when the state is conducive).
- **Scanner strip:** the chip says whether the **state paid** for that scan's setups (▲ the state paid · ● about flat · ▼ lagged · ○ untested), not "works / no edge". Hover text adds: use it to frame entry, stop and target; the return came from the state. In the DIP ZONE the deep dip and pullback chips follow the 200-day filter (ON: ▲; OFF: ●, dips kept falling).
- **Card, Where to look** outside the dip zone: "setups frame the trade · the state carries it" (was "no pattern beats random").
- **Explainer:** the setups find clean structures and set entry, stop and target; the state decides whether to trade and how big.

## 8.5.0 · 2026-11-16

Rule change after the out-of-sample checks (2001–08 on the survivorship-free 2000 panel, and the S&P 500 since 1963). Notes: `claude/mrs_oos_2000_2008_findings.md`, `claude/mrs_df1_spx_dip_filter_findings.md`.
- **New 200-day filter** on the MRS v8 card: ON when SPY closes above its 200-day and the 200-day is higher than 20 sessions ago. On the S&P 500 since 1963, dips below a falling 200-day fell another 10% within 60 sessions 45% of the time, against 12% above a rising one.
- **Stance:** a DIP ZONE keeps NORMAL (0.75% a trade, ≤ 3%) only when the filter is ON. Otherwise it is EASE (0.375%, ≤ 1.5%, gross ≤ 60%). PRESS and EASE are unchanged. In the account simulation this beat the previous v8 budget in 2009–26 (CAGR 9.6% vs 9.1%, max drawdown −22.7% vs −25.9%) and in 2001–08 (−1.1% vs −2.9%, −31.9% vs −39.3%).
- **Clock:** reads with the filter. Above a rising 200-day, early entries were the best and late ones the worst in both periods; below a falling 200-day the early ring turns orange (the dip was not an edge in 2001–08).
- **Where to look:** in the DIP ZONE, beaten-down names (bottom 40% by 6-month return) rather than prior leaders, tested on 2001–08. Outside the zone: no RS edge, and no chart pattern beats a random entry. "Deep dips" is no longer a place to look.
- **Scanner strip and RS colours:** deep dip and pullback scans now read "no edge" (no better than a random entry in the same state, 2001–26). The flipped RS colours apply in the DIP ZONE only (the 20 sessions after it showed no RS gap out of sample).

## 8.4.1 · 2026-11-16

Layout pass on the live page (Fabio: smaller SPY chart, less unused black space, more room for the data visuals). Same numbers.
- **MRS v8 card:**
  - SPY chart: 120 sessions instead of 160, in a narrower tile (about half the card).
  - The right tile fills the space with two new visuals under compact rings:
    - **Distance to the next stance:** one price axis with SPY against the levels that change the stance (DIP ZONE line → NORMAL, 50-day / A unlock, B trigger → PRESS, open-ticket stops), each with its % distance;
    - **Swing budget by stance:** PRESS / NORMAL / EASE as bars (cap on a 0–4% scale), today's highlighted.
- **Risk today:**
  - "SPY vs its 50-day" and "Effective bets" are stacked in one column.
  - The distribution and the clock tiles use the full height.
  - New 60-session sparkline of SPY's distance from its 50-day in ATR, with the DIP ZONE shaded.

## 8.4.0 · 2026-11-16

Design audit: one ATN component set for the whole page, plus a new Vol surface panel (Fabio's picks: card B with candles + A's detail row; Risk today B curve + A bars; Gamma Live + Yahoo backup). Notes: `claude/mrs_design_8_4.md`.

- **One component set** (new `ui.py`, injected once):
  - tags: UPPERCASE 9.5px everywhere. TESTED copper fill, PROVISIONAL copper dashed, DESCRIPTIVE grey, MODELLED light-copper dashed; any qualifier in grey after it;
  - bars: one 10px track with a white pin and triangle head (the card's 12px and Risk today's 16px bars are gone);
  - tiles, labels, kickers: one size and spacing; numbers in IBM Plex Mono;
  - colours: ATN tokens only. The non-brand reds (#e07a5f, #7a3a2e, #ff4f5e) and the second muted teal are replaced; adverse = orange;
  - older cards (allocation, leaders, Market detail) are restyled through the same CSS, without changing their content.
- **MRS v8 card redrawn** (`exposure_guide.card_v9_html`):
  - stance badge and budget on top;
  - SPY candles of the last 160 sessions with the phase as background bands, and a dotted "today · clock" line;
  - three rings: clock, VIX, open-risk cap;
  - one detail row: SPY phase and tickets · exit and where to look · hedge;
  - the explainer fold (closed) explains the picture. `card_html` is kept for reference.
- **Risk today redrawn** (`risk_panel.panel_v9_html`): the "This state" tile is the distribution itself (SPY next 20 sessions, this state vs all days, P10 / P90 marked) with three odds bars (≥ 5% up, ≥ 5% down, 7% fast drop) pinned at the all-days rate. Same numbers as 8.2.0.
- **Vol surface panel** (new `vol_core.py`, `vol_view.py`), under Risk today, open. Descriptive.
  - **Content:** SPY smile (next, Friday, ~30-day expiries; dashed = the session before) and ATM term structure.
  - **Morning read:** next-expiry straddle and event premium, term slope, 30-day skew, VIX vs 30-day ATM, event hump.
  - **Maths:** ported unchanged from Gamma Live panels.py v5.9 (checked equal on 12 and 13 Nov).
  - **Sources:**
    - Gamma Live pushes its close snapshot after 16:15 ET (`mrs_push.py` v5.9.14 → new workflow `vol_snapshot.yml` → `vol_snapshot.py` → `vol_gl.json`);
    - the nightly update writes a Yahoo backup (`vol_yahoo.json`);
    - Gamma Live wins per date, and the panel names its source.
  - **Data check:** new "Vol surface" chip.
- Tests: `test_design_84.py`.

## 8.3.2 · 2026-11-15

- The Market detail fold is open by default; the Watchlist table and chart is folded by default (Fabio).

## 8.3.1 · 2026-11-15

Market detail fold brought in line with v8:
- **Allocation card footer:** "100% of the allocated capital while a ticket is open" is replaced by the v8 sizing (one unit per ticket risking 1.5% of NLV at its stop).
- **Leaders list in the dip window (Momentum CAUTION):**
  - the title reads "Leading industries — context in the dip window, not a buy list";
  - the text follows RS1 / R1 instead of the unconfirmed "+0.6 pp industry rebound";
  - "size by the swing-size line" (a retired MRS-band line) becomes "size by the MRS v8 card's swing budget".

## 8.3.0 · 2026-11-15

- **Morning data check** (new `data_check.py`): one strip on top of the page.
  - **What it checks:** every automatic source against the last completed NYSE session (New York close, NYSE holiday calendar): daily update, VIX, put log, SPY prices, SPY tickets, Risk today inputs, sectors, industries, scanner.
  - **Chip status:**
    - ✓ teal = current;
    - ! copper = one session late;
    - ✕ orange = older or missing;
    - · grey = put log waiting for its first nightly run.
  - **Header:** "DATA · ALL CURRENT", "n LATE" or "n ISSUES". The load-health issues list follows it; it replaces the v6.3.2 health line.
- **Chart (`chart_view.py`), as in the TradingView Ext·RS v8.0 indicator:**
  - **ATR zones:** the ATR(14) zones from the SMA 50 are faint shading under the candles (below −1/−2, −2/−3, −3/−5 teal, darker further down; above +2/+3, +3/+5 copper), with labels at the right edge. The dotted ATR lines are gone.
  - **21-day high:** dotted over the last 60 sessions, with a label.
- **Laggards banner (dip window):** it no longer cites the +0.7 pp industry rebound. R1 found laggard *industries* did not beat leading ones after beta; the banner now points to laggard *stocks* (RS1).
- New `test_data_check.py`: 2 checks.

## 8.2.0 · 2026-11-15

The retired MRS score is off the page, and **Risk today** is rebuilt on the v8 state and shown open under the MRS v8 card.

- **Risk today** (`risk_panel.py`), four visual tiles:
  - **SPY vs its 50-day:** the ATR gauge and the sell-off episode day. In the dip zone it adds the tested wide-both-ways numbers (5%+ up 31% vs 17%, 7%+ drop 27% vs 14%).
  - **This state:** SPY's next-20-session distribution since 2008 for today's SPY phase × VIX width (P10–P90 bar, ≥5% up / down, fast drop of 7%), against all days. Descriptive.
  - **Clock:** C1 per-trade quality by sessions since the last DIP ZONE day (mean R and P(≥3R)), with today's bucket lit. It is per trade, not size.
  - **Effective bets:** unchanged (Tested).
  - **Removed from display:**
    - the pedal (its NORMAL / DIP ZONE / EASE OFF names clashed with the v8 stance, and EASE OFF needed the retired RISK-OFF band);
    - the MRS-band cell;
    - the Insurance tile (the hedge is on the card);
    - the volatility-target guide (not part of the v8 framework).
  - The nightly forward-log columns are still written.
- **Since last session:** "MRS −3.77 → −4.54" is replaced by the v8 stance and clock ("MRS v8 EASE (unchanged) · clock EARLY 9"). The rotation and deep-state lines, both keyed to the retired band, are removed.
- **The MRS v6 score card is no longer drawn.** The bottom diagnostics toggle is renamed "Retired MRS v6 score … (reference only)" and is off.
- **Laggards note:** "outside RISK-OFF" now reads "outside the dip window", with the note that the test used the old band.
- New `test_risk_panel_v8.py`: 3 checks.

## 8.1.0 · 2026-11-15

The scanner and the leader and laggard lists now read the v8 market state (new `state_view.py`): colour and chips, nothing hidden or locked.

- **Scan strip** above the long scans: one chip per scan showing how it did in today's SPY state (▲ works here · ● no edge · ▼ lagged a random entry). Hover shows the evidence (S2 survivorship-free, RS1). Examples:
  - with ticket A open, breakouts ▼ and deep dips and pullbacks ▲;
  - with no ticket, bases and breakouts ▼;
  - in the dip window, momentum ▼.
- **RS colours by state** (RS label and RS rating, scanner and watchlist panel):
  - flipped in the dip window, when SPY is in the DIP ZONE or ≤ 20 sessions after it (teal = laggard, copper = leader). RS1: leaders did worst there;
  - grey in a calm trend (RS1-a: no difference);
  - as before otherwise.
- **Momentum light** (leaders list): it now uses the v8 dip window instead of the retired MRS RISK-OFF band.
- **Laggards list:** in the dip window it is shown dimmed under "rebound window, not an avoid list today"; otherwise it is "Avoid … outside the dip window".
- **Heat score:** muted chip, and the lookup chips are labelled "describes, no edge" (top-quartile heat earned the same as the universe).
- **FTD chip and lookup chip:** grey, labelled commentary (C2).
- **Short scans fold:** relabelled "tested (SB1): avoid in the dip window". It is not locked.
- Already in place and unchanged: the breakout 5-day-low stop (+0.06R, tested); deep dips with a stop wider than 10% greyed (S1); the "chasing" tag.
- New `test_state_view.py`: 5 checks.

## 8.0.0 · 2026-11-15

**MAJOR: the exposure driver changes.** The new **MRS v8 card** (`exposure_guide.py`) sits on top of the page. It replaces the composite MRS score as the guide for exposure. The card is visual; the words are in a fold under it, "What each part of the card means", closed by default. The v6 score card (Today card) moves into a fold, "retiring", for comparison until mid-December. Version 7.0.0 was built locally but never shipped; it is folded into this release. Evidence: `Studies/Index_Edge_Program_2026-11/MRS_v7/` (C1, SB1, C2, L3 chain check, v8 sizing) and `Studies/00_GOAL_anchor.md`.

- **Stance badge** (PRESS / NORMAL / EASE), set by the SPY phase:
  - PRESS: ticket A or B open, 0.75% a trade, swing open risk ≤ 4%;
  - NORMAL: DIP ZONE, 0.75% a trade, ≤ 3%;
  - EASE: no ticket, 0.375% a trade, ≤ 1.5%, swing gross ≤ 60%.
  - v8 sizing run, 500 paths: this beat a flat 3% cap (CAGR 9.1% vs 7.5%, max drawdown −25.9% vs −28.8%) and every clock-based budget.
- **Clock tile:** sessions since SPY's last DIP ZONE day (DIP / 1–20 / 21–60 / 60+). It is per-trade context (C1, in sample), not size.
- **SPY phase pills** and a **VIX width gauge** against the median since 1990 (17.56).
- **SPY tickets:** 1.5% risk each (Fabio, 15 Nov 2026), with unit size and stop or the buy level.
- **Exit ladder:** stop → +2R break-even → trail the 21 EMA → no cap.
- **Where to look:** laggards and dips in the dip and the early window; "no leader edge" later.
- **Hedge tile:**
  - a window shows only in the 5 sessions after a trend start or a trend end (the 60-session ~5% OTM put);
  - "never roll puts";
  - the real put price comes from the new daily put log.
- **Footer:** sessions since the dip; last follow-through day (commentary only).
- **New `put_log.py`:** the daily workflow logs SPY put quotes into `mrs_history.csv` (`pl_*` columns): 20 and 60 sessions, ATM / 5% / 10% OTM, mid, implied vol, model price. It needs no workflow change. Until the first logged session, the card shows the 13 Nov IBKR quote as a seed.
- **`risk_panel.py`:** the modelled "Insurance cost" tile is retired. It priced the hedge about 25% too cheap and advised rolling. `put3m_cost` is still logged.
- **Chart (`chart_view.py`):** back to Fabio's original lines: EMA 21 light teal, SMA 50 bright grey, SMA 200 orange, SMA 250 dashed orange. Candles are teal up / orange down; the SPY phase colours and the phase key are removed. The ATR lines and markers stay.
- **Not on the card by decision:** the composite score, the short book, the follow-through day as a rule, RS tilt, margin.
- `test_exposure_guide.py`: 6 checks (clock, stance, hedge window, budget, card render, put-log row).

## 6.5.0 · 2026-11-14

The daily chart (scanner, watchlist and ticker lookup) is drawn like the TradingView "Ext·RS" indicator v7.5 with Fabio's settings (`chart_view.py`).

- Candles in the SPY phase colour, from the same allocation replay as the Today card: Dip zone, Recovery, Trend, Out. Hollow on up days, filled on down days.
- SMA 50, SMA 200 and SMA 250 (dashed). The EMA 10 is removed; the EMA 21, the 52-week high and the 21-day high are in the legend (click to show).
- Dotted SMA 50 ± 2 to 5 ATR(14) lines over the last 20 sessions, labelled at the right edge (one legend entry toggles them).
- Markers: Deep dip trigger (grey when the 2 ATR stop is wider than 10%), breakout while SPY is in Dip zone / Recovery (stocks only), 50-day reclaim after RSI(14) < 35 (R1).
- Unchanged: 10/10 swing price labels, the base overlay, the volume pane, the zoom that carries over between tickers.
- Checked on the EODHD panel (PBR, NVDA, XLE): renders; Yahoo is blocked on the device, so not run inside the app here.

## 6.4.0 · 2026-11-14

Roadmap steps 1–3 (Claude Doc "MRS roadmap: from the Nov 2026 tests to the dashboard") and the page inventory (Step 0). The page now answers three questions in order: what can be done today, where to look, how to exit.

- **Today card** (new, `today_card.py`) replaces the decision strip, the Market context card, the pedal tile and the allocation card on the main path:
  - MRS score, band, DEEP badge, percentile, side;
  - SPY phase track (DIP ZONE → RECOVERY → TREND → OUT) and the levels that change it;
  - **This state:** EDGE / NO EDGE with the survivorship-free cell numbers (S3 panel B; about 0.05R lower than before);
  - **Risk per trade:** 1% on the risk-off side with SPY in DIP ZONE / RECOVERY / TREND, 0.7% risk-on with SPY in TREND, 0.5% elsewhere; open risk ≤ 3.5% of NLV counted to the current stops; ≤ 10 positions (P2, Provisional);
  - **Hard stop:** −15% from the account peak (Fabio's rule; P2 addendum on what it does and does not do);
  - **Where to look** (side-dependent: weaker names did better on the risk-off side) and **Exit** (2 ATR(14) ≤ 10%; hold the stop until +2R, then trail the 21 EMA);
  - alert lines only when active: EASE OFF, correlation stress, DEEP RISK-OFF, no shorts on laggards in RISK-OFF.
- **Folds:** Market detail (levels and changes, risk panel, SPY / QQQ tickets, leaders, avoid, rotation), Sectors and industries, Why the model says this. Sidebar: one "Show everything" switch replaces the Risk panel and Allocation toggles.
- **Context card:** cell numbers survivorship-free; "choose the name by leadership" replaced (it contradicted S3).
- **Scanner:**
  - long scans in order of the evidence: Deep dip, Pullbacks, Bases, Breakouts, Momentum list (All + Hot 50 merged, sorted by RS rating);
  - short scans folded into one group;
  - 12 default columns (Ticker, Setup, Base / pivot, Breakout, RS rtg, Ext, RVOL, Earnings, % 52W Hi, Squeeze, Industry, Heat); "More columns" shows all 21;
  - "More filters" fold (squeeze, base faults, correction, depth);
  - new chips: **✕ oversold** on a 50-day reclaim after RSI(14) < 35 in the 10 sessions before (R1, Provisional avoid); **breakout stop under the 5-day low** (S2, Tested);
  - context line: "Setups mark where the trade is wrong, not an edge".
- **Nightly scanner** (`StockScanner/momentum.py`): new fields `p50_os`, `p50_rsi10`, `low_5d`. The chips appear after the next scan.

## 6.3.2 · 2026-11-13

- **Load-health line** under the decision strip: "Data issues this run (n): section (reason)", or "✓ All sections loaded and current". It also flags a scan or industry file behind the MRS.
- **Pedal:**
  - Wilder ATR(14), the same as the scanner and the tickets.
  - The NORMAL line adds a computed sentence on today's downside against all days.
  - Wording made impersonal.
- **Scanner:** download retry; coverage guard (the previous scan is kept below 70% coverage, with a flag); an empty scan never overwrites.
- **Workflows:** the daily update pulls before pushing; the scanner commits the coverage flag.
- **Wording:** market statements made impersonal (regime lines, insurance, effective bets, avoid list).

## 6.3.1 · 2026-11-13

- **Market context card:** shows the cell for today's exact state (MRS side × SPY phase) with the strongest cell for scale. Sizing removed (owned by the pedal). One SPY-vs-50-day number (the pedal's).
- **Pedal:** REBOUND WINDOW renamed DIP ZONE; "your planned setups" wording.
- **Follow-through day label:** date only (the scan can be a session behind).
- **Allocation footer:** the tickets use ATR(10), as tested; stock setups use ATR(14).
- **Daily update:** NYSE trading calendar (Columbus / Veterans Day no longer skipped).
- **Fix:** the card no longer prints the percentile flag as the regime.

## 6.3 · 2026-11-13

- **New Market context card:** SPY phase track (dip zone → recovery → trend → out), what paid in the state, where to look, trade management.
- **Scanner:** grey-out of setups with a stop wider than 10%; "chasing" tag on breakouts in the dip zone or recovery; context line above the long scans (replaces the 10 Nov guide).
- **Market label:** follow-through day low status and odds.
- Removed: the "What it means for stock entries" line in the allocation card.

## 6.2.x · 2026-11-10 to 11-12

- **Allocation rule card** (SPY / QQQ rebound and breakout tickets, forward tracking).
- **Market label v5** (plain states).
- **Deep dip:** stop = trigger close − 2 ATR(14) (12 Nov; was ATR(10)).

## 6.0–6.1 · 2026-11-07 to 11-09

- **Scanner v3:**
  - fixed scans (All, Bases, Pullbacks, Deep dip, Hot 50 and the short mirrors);
  - liquidity filter;
  - Deep dip trigger scan;
  - setup chips;
  - RVOL column.
- **User guide v6.0;** evidence tags re-tested (audit v2).

## 5.x · 2026-10-30 to 11-06

- **Risk today panel** (pedal, today's state, effective bets, insurance cost, vol guide);
- **Avoid list;**
- **watchlist** on the `watchlist` branch;
- **bases and pivots;**
- **follow-through day state;**
- **band-confirming line;**
- **freshness flags;**
- **Friday-row fix.**

## 4.x and earlier · to 2026-10-29

- **Scoring MRS v4.0** (Sept 2026, Calibration Report v8.0);
- **branding (ATN);**
- **sector rotation map;**
- **industry drill-down;**
- **scanner and chart panel;**
- **Gamma Live zero gamma shadow.**
