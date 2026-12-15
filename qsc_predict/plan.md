# Plan: A-share daily valuation factors as qlib bins, and the tests that prove them right

Scope: the five custom factors produced by `qsc_predict/AkShareObtainFinacialData.py` and inspected by
`qsc_predict/check_financial_data.py`. Work top to bottom: sections 1-3 define the contract, section 4
records where the pipeline actually stands, section 5 lists defects that block testing, section 6 is the
test plan with acceptance criteria, and sections 7-8 are the checklist and the definition of done.

Everything below was read from the code or measured from the data on 2026-12-09. Numbers marked
"baseline" come from the 404-instrument snapshot of 2026-12-08 and will move as the fetch completes;
re-measure and update them rather than trusting them blindly.

---

## 1. Pipeline stages

| Stage | Command | Reads | Writes |
|---|---|---|---|
| fetch | `... AkShareObtainFinacialData.py fetch` | qlib `features/*/close.day.bin`, `factor.day.bin`, `instruments/all.txt`, cninfo, Sina, Eastmoney | `data/financial/shares/<SYMBOL>.csv`, `quarterly/<SYMBOL>.csv`, `daily/<SYMBOL>.csv`, `_skips.txt`, `_errors.txt` |
| dump | `... AkShareObtainFinacialData.py dump` | `data/financial/daily/*.csv`, `calendars/day.txt` | `<qlib_dir>/features/<symbol>/<field>.day.bin` |
| all | `... AkShareObtainFinacialData.py all` | the two above | the two above |
| status | `... AkShareObtainFinacialData.py status` | the three cache dirs | stdout counts |
| inspect | `python qsc_predict/check_financial_data.py` | cache + bins | stdout report (six sections) |
| read-back | `python qsc_predict/_verify_bins.py <root> SYMBOL...` | bins via qlib | stdout values |

Interpreter split matters: `fetch`/`dump`/`all`/`status`/`check_financial_data.py` need only pandas, numpy
and akshare, so they run in the akshare env; `_verify_bins.py` imports qlib and must run in the qlib env.

```
PY_AK   = D:/ProgramData/miniconda3/envs/akshare/python.exe
PY_QLIB = d:/ProgramData/miniconda3/envs/qlib/python.exe
QLIBDIR = C:\Users\25441\.qlib\qlib_data\cn_data
CACHE   = f:/treaWorkSpace/Qlib/data/financial
```

Because `REPO_ROOT` is derived from `Path(__file__).resolve().parent.parent`, commands must be run from
anywhere but with the script path, e.g.:

```
%PY_AK% qsc_predict/AkShareObtainFinacialData.py status
```

---

## 2. Factor specification

Let `close_t` be the unadjusted close, `S_t` the total share capital, `F_t` the float share capital,
`M_t = close_t * S_t` the total market cap, `NP^ttm` the trailing-four-quarter net profit attributable to
the parent, `EQ` the parent equity, and `REV^ttm` the trailing-four-quarter total operating revenue.

| qlib field | Chinese | Formula | Unit | Direction |
|---|---|---|---|---|
| `pe_ttm` | 市盈率 (TTM) | `M_t / NP^ttm` | 倍 (x) | lower is cheaper |
| `pb` | 市净率 | `M_t / EQ` | 倍 (x) | lower is cheaper |
| `circ_mv` | 流通市值 | `close_t * F_t` | CNY (元) | not a value signal; a size/liquidity proxy, smaller = small-cap tilt |
| `ps_ttm` | 市销率 (TTM) | `M_t / REV^ttm` | 倍 (x) | lower is cheaper |
| `main_margin_q` | 季度主营利润率 | `100 * (REV_q - COST_q - TAX_q) / REV_q` | percent (70.70 means 70.70%) | higher is better |

qlib expression names are the field names unchanged (`$pe_ttm`, `$pb`, `$circ_mv`, `$ps_ttm`,
`$main_margin_q`). No registration step is needed; qlib resolves an unknown `$field` by reading
`features/<instrument>/<field>.day.bin`.

Bin path, lowercased on both components:

```
<qlib_dir>/features/sh600519/pe_ttm.day.bin
<qlib_dir>/features/sh600519/pb.day.bin
<qlib_dir>/features/sh600519/circ_mv.day.bin
<qlib_dir>/features/sh600519/ps_ttm.day.bin
<qlib_dir>/features/sh600519/main_margin_q.day.bin
```

Coverage window: intended start `2011-01-01` (`DEFAULT_START`), end = last trading day in
`calendars/day.txt`. Each bin is truncated to its own first and last non-null value, so a bin that starts
in 2015 simply has a larger `start_index`; interior gaps are stored as float32 NaN.

### 2.1 pe_ttm — PE (TTM)

Raw inputs: `M_t` from `close` and total share capital; `NP^ttm` from the Eastmoney profit sheet,
`PARENT_NETPROFIT`, YTD-differenced to single quarters, then 4-quarter rolling sum.

Implementation: `total_mv = close * total_shares`; `pe_ttm = total_mv / np_ttm.where(np_ttm != 0)`.
Only exact zero is excluded. Negative earnings therefore produce a **negative PE** (17.53% of rows in the
baseline), which is deliberate: PE is signed information, and consumers filter with `$pe_ttm > 0` or use
`Rank`/`Sign` explicitly. Infinities are replaced with NaN. Pre-announcement days are NaN by construction.
Edge cases: `np_ttm` missing (no statement data, pre-listing) gives NaN; a balance-sheet-only failure does
not affect PE.

### 2.2 pb — 市净率

Raw inputs: `M_t` and `EQ` (`TOTAL_PARENT_EQUITY` from the Eastmoney balance sheet, PIT-aligned, not TTM).

Implementation: `pb = total_mv / equity.where(equity > 0)`. Strictly positive equity only, so zero and
negative equity (insolvent issuers) give NaN rather than a meaningless negative ratio.
Edge cases: if the balance sheet fetch returns nothing, `fetch_quarterly` still succeeds with an all-NaN
`equity` column, so `pb` is entirely NaN for that instrument while PE/PS/margin survive; the field-level
coverage table is the way to spot this. Financial issuers have equity, so they are covered.

### 2.3 circ_mv — 流通市值

Raw inputs: unadjusted close `close_t = $close / $factor` (this is why no price download is needed) and
float share capital `F_t` from cninfo `已流通股份` (unit 万股, multiplied by 1e4).

Implementation: `circ_mv = close * float_shares`, with no ratio guard.

Series construction: `_step_series` sorts by date, keeps the last record per date, then
`reindex(union).ffill().bfill()`. The `bfill` back-propagates the earliest known share count to earlier
trading days so the left edge of history is not NaN; that is an approximation for pre-IPO days but the
window starts at 2011, long after listing for the universe.

Edge cases: `factor == 0` gives NaN close; `已流通股份 <= 0` is nulled at source then forward-filled from the
last valid value, falling back to `total_shares` when the float column is empty; the Sina fallback sets
`total_shares = float_shares`, so for those names `circ_mv` stays exact while PE/PB/PS are computed on a
float-capital basis and are understated. Unit is CNY; divide by `1e8` in expressions to read 亿元.

### 2.4 ps_ttm — 市销率 (TTM)

Raw inputs: `M_t` and `REV^ttm`, where revenue is `TOTAL_OPERATE_INCOME` with a per-cell fallback to
`OPERATE_INCOME`.

Implementation: `ps_ttm = total_mv / rev_ttm.where(rev_ttm > 0)`. Zero and negative revenue give NaN.
Financial issuers do report total operating income, so PS exists for banks and insurers, but the number is
not comparable across sectors — do not rank PS without a sector neutralisation.

### 2.5 main_margin_q — 季度主营利润率

Raw inputs: single-quarter `REV_q`, `COST_q` (`OPERATE_COST`), `TAX_q` (`OPERATE_TAX_ADD`, `fillna(0)`).

Implementation: `margin_q = (profit_q / rev_q.where(rev_q > 0)) * 100` where
`profit_q = SQ(REV) - SQ(COST) - SQ(TAX)` and `SQ` is the YTD-to-single-quarter conversion.

Unit is percent, not a fraction. The field is quarterly but is emitted on every trading day: it is
forward-filled from the announcement date, so it steps four times a year. Edge cases: financial-sector
issuers have no `OPERATE_COST` line, so the column is NaN for them (verified: `SH601318` is NaN on every
date) — that is correct behaviour, not a bug; a missing tax column becomes 0 rather than NaN; the first
row of an instrument whose history does not start in Q1 keeps its YTD value as if it were single-quarter
(one bad quarter per instrument, at the very start of vendor history).

### 2.6 Integration into the Alpha158 factor set

The fields are ordinary qlib bins, so they are consumed as `$field` expressions exactly like `$close`;
no change to `qlib/contrib/data` is needed. Two handler classes do the work:

| File | Class | Columns | Content |
|---|---|---|---|
| `qsc_predict/alpha158_fin.py` | `Alpha158Fin` | 162 | the 158 standard price/volume features + the four raw ratios |
| `qsc_predict/alpha158_fin_rolling.py` | `Alpha158FinRolling` | 282 | the above + 120 rolling statistics of the four ratios |

Raw ratio features, appended after the standard block so the first 158 positions never shift:

| Expression | Column | Note |
|---|---|---|
| `$pe_ttm` | `PE_TTM0` | signed; negatives stay negative |
| `$pb` | `PB0` | |
| `$ps_ttm` | `PS_TTM0` | not comparable across sectors without neutralisation |
| `$main_margin_q` | `MAIN_MARGIN_Q0` | percent; NaN for insurers/brokers |

The four ratios are already unit-free, so unlike `$open/$close` they are not divided by close; scaling is
left to `ProcessInf` + `ZScoreNorm` + `Fillna` with `fit_start_time` / `fit_end_time` set.

**Universe.** `circ_mv` is a size/liquidity proxy, not a value signal, so it is a dynamic filter rather
than a feature: an instrument participates only on dates where `$circ_mv >= 8000000000` (80 亿元) and
drops out on dates where `circ_mv` is unknown (`keep=False`). Implementation: `circ_mv_filter()` returns
an `ExpressionDFilter` config, injected by `Alpha158Fin.__init__` unless `filter_pipe` is passed
(`filter_pipe=[]` disables it). On the 2026-12-12 dataset it keeps 3,717 of 6,181 instruments. The filter
evaluates `circ_mv` for every instrument and day, which costs about 195 s on full history at first handler
construction; `circ_mv_filter(fstart_time=..., fend_time=...)` bounds the window when only recent years
are needed.

**Rolling extension.** Windows are 5x the price windows of `Alpha158DL`, `(25, 50, 100, 150, 300)`,
because a ratio that refreshes quarterly barely moves over 5-60 days. Operators are `MA`, `STD`, `ROC`,
`RANK`, `BETA`, `RSQR`, giving 4 fields x 6 ops x 5 windows = 120 columns named `<FIELD>_<OP><d>`, e.g.
`PE_TTM_MA100`, `PB_STD150`, `MAIN_MARGIN_Q_RANK50`, `PE_TTM_BETA100`, `PB_RSQR100`. `ROC` is
`Ref($f, d)/$f` and `BETA` is `Slope($f, d)/$f`, both scale-free like Alpha158's price ROC/BETA;
`RSQR` is `Rsquare($f, d)` in 0 to 1.
Consequence: the 300-day window keeps the first ~1.2 years of any 2011 start as NaN, so either start the
train segment around 2012-03 or pass `windows=[25, 50, 100, 150]`.

Measured 2026-12-12 against the dataset ending 2026-12-11 (3,719 cached symbols):

| Check | Result |
|---|---|
| `dump` | 18,501 bins written, 94 skipped (existing/empty) |
| column counts | default `Alpha158DL` 158, `Alpha158Fin` 162, `Alpha158FinRolling` 282 |
| handler vs raw `D.features` expressions | bit-identical, max diff 0.0 for `PE_TTM_MA100`, `PB_STD100`, `PS_TTM_ROC300`, `MAIN_MARGIN_Q_RANK50`, `PE_TTM_BETA100`, `PB_RSQR100` |
| bin values vs daily CSVs | max relative diff 5e-8 (float32), `SH600519` / `SZ000002` / `SH601318` |
| universe floor | every loaded row >= 8e9; every excluded SH/SZ name with data stays below (max 6.96e9) |
| long windows alive | `PE_TTM_RANK300` std 0.242, `PS_TTM_ROC300` std 0.159 over 708 non-null days |

---

## 3. Shared mechanics

**PIT alignment.** `report_date` is the quarter end. The announcement date is
`NOTICE_DATE` if it is plausible, i.e. `report_date <= NOTICE_DATE <= statutory_deadline + 15 days`,
otherwise the statutory deadline itself (`Q1 04-30`, `H1 08-31`, `Q3 10-31`, annual `04-30` of the
following year). Then `lag` calendar days are added (default 1, `max(lag, 0)`). This exists because
Eastmoney's `NOTICE_DATE` is shifted one year earlier for reports before 2012: 浦发银行 2011 PE reads
13.96 raw and 10.19 after the plausibility test. `_pit_series` then forward-fills only — no `bfill` — so
nothing is visible before it was announced.

**YTD to single quarter.** On a complete quarter grid, `SQ_t = CUM_t - CUM_{t-1}` when the previous row is
the immediately preceding quarter, and `SQ_t = CUM_t` for Q1. Q4 is differenced against Q3, which is
correct because `qnum` is `DatetimeIndex.quarter` in `1..4`. A missing quarter is padded as NaN, which
poisons that quarter and the one after it; the year-end quarter recovers because annual cumulative minus
the valid Q3 cumulative is still the standalone Q4 (but four consecutive TTM windows are lost).

**TTM.** `rolling(4, min_periods=4).sum()` on single-quarter values, so the first three quarters of any
history are NaN and a single missing quarter kills four consecutive TTM windows.

**Share capital.** cninfo `stock_share_change_cninfo` gives `总股本` and `已流通股份` in 万股; both are
multiplied by 1e4 and non-positive values are nulled. Sina `stock_zh_a_daily.outstanding_share` is the
fallback and only provides the float count.

**Bin writer.** float32 little-endian, element 0 is the 0-based index into `calendars/day.txt`, the rest
are values. Written to `<name>.tmp` then `os.replace`, so a reader never sees a partial file. The window is
first-valid date to last-valid date inclusive.

**Destructive interaction.** `scripts/dump_bin.py dump_all` on the same dataset wipes `features/` and
therefore deletes every factor bin. This has already happened twice (2026-12-08 12:37 and 2026-12-09
10:10). Rule: after any price-data rebuild, re-run `dump` before using the factors.

---

## 4. Current state (measured 2026-12-09, 10:20 local; bins and dataset re-measured 2026-12-12)

| Item | Value |
|---|---|
| qlib dataset | 6,181 instruments in `instruments/all.txt`, 6,526 calendar days ending 2026-12-08 |
| eligible universe | 5,497 symbols (`SH60`, `SH68`, `SZ00`, `SZ30`, end date >= 2011-01-01) |
| fetch: share CSVs | 3,732 |
| fetch: quarterly CSVs | 3,722 |
| fetch: daily CSVs | 3,719 |
| fetch: skips | 220, all `no share capital / reports (JSONDecodeError)` |
| fetch: errors file | 1 stale line (`SH600005 KeyError '公告日期'`, written before the skip patch) |
| fetch: progress | 3,952 of 5,497 processed (71.9%), about 1,545 symbols remaining |
| fetch: process | not running; the last run stopped at 3,500/5,053 on the 10:16 log line |
| dump: factor bins | 18,501 for 3,719 symbols as of 2026-12-12 (94 skipped); the 2026-12-12 08:00 price rebuild had wiped them again, so `dump` was re-run |

Baseline quality from the 404-instrument snapshot (re-measure after the fetch completes): 1,517,331 rows,
2011-01-04 to 2026-12-04, 1,343 / 3,800 / 3,865 rows per instrument (min/median/max); coverage `pe_ttm`
100.00%, `pb` 99.32%, `circ_mv` 100.00%, `ps_ttm` 99.97%, `main_margin_q` 98.24%;
`pe_ttm` median 23.14 with 17.53% negative; 2,015 rows above PE 5,000; 577 rows with
`|main_margin_q| > 200`; zero `pb < 0`; zero `circ_mv <= 0`; 177 bins reconciled across 30
sampled instruments with zero mismatches and 3 absent.

What is still missing before the factor set counts as done:

1. About 1,778 eligible symbols still unfetched: the 2026-12-12 dump covers 3,719 daily CSVs of 5,497.
   A symbol with no CSV has no bins at all, so it is missing from `circ_mv` and the universe filter drops
   it entirely. Separately, confirm the 220 skips are genuinely delisted and not a transient Sina outage
   (all 220 carry `JSONDecodeError`, which is also the transient-failure signature).
2. `all` is currently broken (see section 5), so the two-step flow is the only reliable path.
3. No unit tests exist for the conversions or the guards.
4. `check_financial_data.py` has a hard-coded 2026-12 tail cutoff and no per-year pass/fail logic.
5. The baseline table in this document still describes 404 instruments, not the full universe.

---

## 5. Blocking defects to fix before testing

| # | Where | Symptom | Fix |
|---|---|---|---|
| 1 | `p_all` (argparse, ~L674) | `all` raises `AttributeError: 'Namespace' object has no attribute 'min_age'` after the entire fetch stage has already run | add `p_all.add_argument("--min-age", type=float, default=0.0)` or standardise on `fetch` then `dump` |
| 2 | `load_universe` L179 | `A_SHARE_PREFIXES` contains `"BJ"` but the filter slices `str[:4]`, so Beijing names never match | compare `str[:2]` against a 2-char set, or drop `"BJ"` and document the exclusion |
| 3 | `fetch_one` L469 | an existing `daily/<SYMBOL>.csv` short-circuits everything, so a changed `--start` or `--lag` and a corrupt quarterly cache are silently ignored | re-fetch with `--overwrite` when changing start or lag, or delete the daily CSV first |
| 4 | `cmd_fetch` L548 | `_errors.txt` is truncated on every completed run, so the current 1 line is stale history | treat it as per-run only, or append with timestamps |
| 5 | `cmd_dump` L593-601 | under `--dry-run` existing bins are not skipped and `written` counts non-writes | cosmetic, but do not quote the dry-run count as throughput |
| 6 | `check_financial_data.py` L116 | hard-coded `2026-12` / `2026-12-01` for the "stops early" count | derive from `calendar[-1]` |
| 7 | `_single_quarter` | first row of history that is not Q1 keeps YTD as single-quarter | documented limitation; assert it in a test so it stays known |

---

## 6. Test plan

### T1 — unit tests for the conversions and the guards

New file `qsc_predict/_test_factors.py`, importable without qlib and without network access (the module
only needs numpy and pandas for these functions). Run as
`%PY_AK% qsc_predict/_test_factors.py`, or `-m pytest qsc_predict/_test_factors.py -q` if pytest is
installed in that env.

Cases, all with exact expected values:

| ID | Target | Input | Expected |
|---|---|---|---|
| T1.1 | `_single_quarter` | cum `[100, 220, 360, 520, 600, 750, 930, 1140]` over 8 quarters | `[100, 120, 140, 160, 80, 150, 180, 210]`; Q1 keeps the cumulative, Q4 is differenced against Q3 |
| T1.2 | `_single_quarter` gap | same series with 2011Q2 removed before gridding | Q2 and Q3 single-quarter are NaN, Q4 recovers (annual minus Q3), and the next Q1 recovers too |
| T1.3 | `_single_quarter` edge | history starting at Q3 | first row equals the YTD value (documented limitation, asserted so it cannot change silently) |
| T1.4 | TTM | `rev_q = [10, 20, 30, 40, 50]` | `rev_ttm = [NaN, NaN, NaN, 100, 140]`, proving `min_periods=4` |
| T1.5 | TTM poisoning | one NaN inside the window | exactly four consecutive NaN TTM values |
| T1.6 | PE guard | `np_ttm = 0` vs `np_ttm < 0` | NaN vs negative PE (both intentional) |
| T1.7 | PB guard | equity `0`, `-5`, `100` with `M_t = 300` | NaN, NaN, `3.0` |
| T1.8 | PS guard | `rev_ttm` `0` and `-1` | NaN, NaN |
| T1.9 | `_effective_notice` | `NOTICE_DATE` NaT; before report date; equal to it; deadline +14d, +15d, +16d; annual report | deadline; deadline; accepted; accepted; accepted; deadline; deadline one year later |
| T1.10 | lag | `lag = 0, 1, 5` on the same row | effective dates offset by exactly 0, 1, 5 calendar days |
| T1.11 | `_step_series` / `_pit_series` | duplicate dates, and a date before the first announcement | duplicate keeps last; step series back-fills the left edge, PIT series leaves it NaN |
| T1.12 | bin round-trip | `write_bin` with `[1.5, NaN, -2.25]` at `start_index = 7`, then `read_bin` | start 7, values identical, NaN still NaN |

Acceptance: the suite exits 0, contains at least 25 assertions, and runs in under two seconds with no
network. Any failure is a specification change, not a test to relax.

### T2 — skip-list integrity

220 skips all carry the same `JSONDecodeError`, which is also what a transient Sina failure looks like.
Probe ten of them into a scratch tree:

```
%PY_AK% qsc_predict/AkShareObtainFinacialData.py fetch --out data/_skip_probe --overwrite ^
    --symbols SH600087 SH600068 SH600005 SH600069 SH600074 SH600086 SH600077 SH600090 SH600083 SH600070
```

Acceptance: all ten still fail, confirming they are genuinely de-indexed. If any one succeeds, delete
`data/financial/_skips.txt` and re-fetch the whole list with `--overwrite`, then re-run T7 — a skip list
contaminated by transient errors silently shrinks coverage.

### T3 — per-field, per-year coverage

Extend section 4 of the inspector to evaluate floors instead of only printing percentages. Coverage for a
year is measured on each instrument's last available trading day in that year.

| Field | Floor for 2011-2025 |
|---|---|
| `circ_mv` | 99.5% |
| `pe_ttm` | 97% |
| `pb` | 95% |
| `ps_ttm` | 95% |
| `main_margin_q` | 90% |

Acceptance: every row is at or above the floor and the instrument count per year never falls below 50% of
the previous year's count (a collapse indicates a fetch gap, not a market fact). The 2026 row is partial
and only needs to be above the floors minus 2 percentage points.

### T4 — plausibility bands

From section 2 of the inspector, on the full panel:

| Check | Band |
|---|---|
| `pe_ttm` median | 8 to 40 |
| `pe_ttm` p99 | at most 3,000 |
| rows with `pe_ttm > 5000` | at most 0.5% of rows |
| share of negative `pe_ttm` | 5% to 30% |
| `pb` median / p99 | 0.8 to 6 / at most 100 |
| `pb < 0` | exactly 0 |
| `ps_ttm` median | 0.5 to 8 |
| `circ_mv` median | 3e9 to 3e10 CNY |
| `circ_mv <= 0` or `> 5e12` | exactly 0 |
| `main_margin_q` median | 8 to 35 |
| rows with `abs(main_margin_q) > 200` | at most 1% |

### T5 — spot checks against known values

Independent truth first. 贵州茅台 `SH600519` on 2011-01-04: unadjusted close 185.50, total and float shares
both 943,800,000 (the cninfo row dated 2010-12-31), PE(TTM) about 37, PB about 10, PS about 15.7,
market cap about 175.1bn, main operating margin about 70%. Expected tolerance against public data: 2%
relative for the ratios, 1% for `circ_mv`, 2 percentage points for the margin.

Measured values from this pipeline (use as exact regression anchors, relative tolerance 1e-6):

| Symbol | Date | pe_ttm | pb | ps_ttm | circ_mv | main_margin_q |
|---|---|---|---|---|---|---|
| SH600519 | 2011-01-04 | 37.252604 | 9.991859 | 15.645133 | 1.750749e11 | 70.696084 |
| SZ000002 | 2011-01-04 | 17.14 | 2.40 | 2.32 | 9.659e10 | 29.04 |
| SZ000002 | 2026-12-04 | -0.405 | 0.368 | — | — | -7.39 |
| SH601318 | 2011-01-04 | 29.16 | 3.92 | — | — | NaN |
| SH601318 | 2026-12-04 | 10.13 | 0.956 | — | — | NaN |

Additional structural assertion: `SH601318.main_margin_q` is NaN on every date, because insurers have no
`OPERATE_COST` line. A non-NaN value there means the margin formula is picking up the wrong column.

### T6 — read-back through qlib expressions

```
%PY_QLIB% qsc_predict/_verify_bins.py "%QLIBDIR%" SH600519 SZ000002 SH601318
```

Expressions that must resolve without exception: `$pe_ttm`, `$pb`, `$circ_mv`, `$ps_ttm`,
`$main_margin_q`, `Ref($pe_ttm, 1)`, `Mean($pe_ttm, 20)`, `Mean($pe_ttm, 250)`, `$pe_ttm / Mean($pe_ttm, 250)`,
`Rank($pb, 5)`, `$circ_mv / 1e8`.

Acceptance: `Ref($pe_ttm, 1)` equals the previous trading day's CSV value; `Mean($pe_ttm, 20)` equals the
pandas `rolling(20).mean()` of the same CSV column within 1e-5 relative, including NaN runs (NaN in, NaN
out, no silent zero-fill); `Rank($pb, 5)` lies in 0 to 1; `SH600519` on 2026-12-04 gives
`Mean($pe_ttm, 20)` about 22.19 and `$circ_mv / 1e8` about 18,913.7 (亿元).

### T7 — CSV to bin reconciliation

```
%PY_AK% qsc_predict/check_financial_data.py --sample 50
```

Acceptance: per-field bin counts equal the number of daily CSVs that carry at least one non-null value for
that field (the baseline was 404/404/404/404/397 over 404 instruments, the shortfall being
the insurer margins); reconciliation reports zero mismatches and zero absent bins on the sampled
instruments; tolerance is 1e-6 relative with a 1e-6 absolute floor, which is the right order of magnitude
for float32 storage of a value near 1e11. Then check the window independently on three instruments: bin
length equals `calendar_index(last_valid) - calendar_index(first_valid) + 1` and `start_index` equals
`calendar_index(first_valid)`.

### T8 — dump idempotency and atomicity

Run `dump` twice: the second run must report zero written and every existing bin skipped. Run once with
`--dry-run` and confirm no file mtime changes. Interrupt a dump and confirm no file named `*.day.bin.tmp`
is picked up by a subsequent read (the glob only matches `*.day.bin`), then re-run to completion.

---

## 7. Ordered task checklist

1. Fix defect 1 (`all` missing `--min-age`) or decide to use only the two-step flow.
2. Fix defect 2 (BJ prefix) or record the exclusion as intentional.
3. Resume the fetch to completion: `%PY_AK% qsc_predict/AkShareObtainFinacialData.py fetch --workers 10`, restarted after any interruption.
4. Run T2 on ten skipped symbols; purge and re-fetch the skip list if any probe succeeds.
5. Confirm `status` shows the expected counts and read the last run line for the ok/error/skip split.
6. Re-dump all five fields: `%PY_AK% qsc_predict/AkShareObtainFinacialData.py dump` (add `--min-age 180` only if a fetch is running concurrently).
7. Run T7 and confirm bin counts and zero mismatches.
8. Run T3 and record the per-year table; investigate any year under its floor before continuing.
9. Run T4 and record the bands; re-tune the bands only with a written reason.
10. Run T5 on all five anchors and the insurer structural assertion.
11. Write `qsc_predict/_test_factors.py` and make T1 pass.
12. Run T6 in the qlib environment and confirm every expression resolves.
13. Run T8 and confirm idempotency and dry-run behaviour.
14. Replace the hard-coded date in `check_financial_data.py` section 3 and add pass/fail evaluation to
    section 4 (defects 6 and the T3 extension).
15. Add a stale-bin guard: compare the mtime of `calendars/day.txt` with `features/<any>/pe_ttm.day.bin`;
    if the calendar is newer, the dataset was rebuilt and `dump` must run again.
16. Fill the verification log in this file with dated results (one row per test ID, pass/fail, the number
    observed).
17. Commit the code, the tests and this plan together so the numbers and the code travel with each other.

## 8. Definition of done

The factor set is done when all of the following hold, checked in this order on the same dataset:

1. Every one of the 5,497 eligible symbols either has `daily/<SYMBOL>.csv` with all five columns, or is
   listed in `_skips.txt` with a reason that T2 confirmed is permanent; unfetched symbols: zero.
2. Bins exist for at least 95% of instruments for `pe_ttm`, `pb`, `circ_mv` and `ps_ttm`, and at least 90%
   for `main_margin_q` (insurance and broker names legitimately have no operating cost line).
3. T1 passes with at least 25 assertions and no network access.
4. T3 passes for every year 2011-2026 against the stated floors.
5. T4 passes on the full panel, with the observed values written into this file.
6. T5 reproduces all five anchors within tolerance, including the all-NaN insurer margin.
7. T6 resolves all twelve expressions in the qlib environment with the stated agreement against the CSVs.
8. T7 reports zero mismatches and zero absent bins at `--sample 50`.
9. `check_financial_data.py` runs clean on the final dataset and its output is pasted or summarised in the
   verification log.
10. The verification log has a dated row for every test ID, and no row is marked pass from an earlier
    dataset than the one currently in `cn_data`.

## 9. Verification log

One row per run, newest last. Never overwrite an older row; a pass only counts for the dataset it was run
against.

| Date | Test | Dataset date | Result | Observed |
|---|---|---|---|---|
| 2026-12-09 | T0 baseline | 2026-12-08 | recorded | 3,719 daily CSVs, 220 skips, 0 factor bins |
| 2026-12-12 | dump | 2026-12-11 | pass | 18,501 bins over 3,719 symbols, 94 skipped (re-run after the 08:00 price rebuild) |
| 2026-12-12 | 2.6 handler checks | 2026-12-11 | pass | 158 / 162 / 282 columns (4 ops, then + `BETA`/`RSQR`); handler equals raw expressions (diff 0.0); universe 3,717 / 6,181; excluded names max `circ_mv` 6.96e9 |
| 2026-12-13 | provider mirror + re-dump | 2026-12-07 | pass | `cn_data_fin` built with 80,329 hard links (0.88 GB shared, no extra disk); 18,501 bins re-dumped into `cn_data`; 3,719 symbols carry `circ_mv`; workflow default switched to the mirror |
| 2026-12-13 | workflow single window | 2026-12-04 | pass | CSI300, train 2021 / valid 2022 / test 2023; IC 0.0073, Rank IC 0.0106, 282 features, 244 days, no failed window, no `errors_*.log` |
| 2026-12-13 | workflow 10-window regression | 2026-12-04 | pass | CSI300, windows w00…w09 (test 2016…2025); 10/10 ok; mean IC 0.0273, mean Rank IC 0.0338, mean excess AR 6.8 %; decay analysed in §10 |

## 10. 滚动回测近期表现衰减归因（2026-12-13）

### 10.1 实验配置

| 项目 | 取值 |
|---|---|
| 运行目录 | `qsc_predict/runs/run_20261213-185602` |
| 股票池 | `csi300`（字符串口径，`circ_mv >= 80 亿` 动态过滤生效） |
| 窗口 | 训练 4 年 / 验证 1 年 / 测试 1 年，步长 1 年，共 10 个（w00 测试 2016 → w09 测试 2025） |
| 模型 | LightGBM，200 轮，`early_stopping_rounds=50`，`lr=0.05`，`num_leaves=63` |
| 标签 | `Ref($close,-5)/Ref($close,-1)-1`，即 **5 日前向收益** |
| 组合 | `TopkDropout(topk=50, n_drop=5)`，**每日调仓**；成本 0.05 % 开 / 0.15 % 平，最低 5 元 |
| 因子 | 282 列 = 158 量价 + 4 原始基本面比值 + 4 字段 × 6 算子 × 5 窗口 |

**口径说明（重要）**：下文 `Rank IC` 指“每个交易日对预测与 5 日标签做 Spearman 相关，再对交易日取均值”，与 qlib `SigAnaRecord` 输出的 `Rank IC` 逐窗口吻合（见 10.3 表）。分析过程中曾误用 1 日标签，得到偏低的数值，已全部按 5 日标签重算；表中数字为修正后的最终口径。

### 10.2 结论摘要

1. **衰减是持续性的，不是单年噪声**：日均 Rank IC 从 w00 的 0.0795（t=8.03）降至 w09 的 0.0005（t=0.05），IC 为正的天数占比从 70.5 % 降到 49.4 %。
2. **2023 年是制度性断裂**：w07 的 4 个季度全负（-0.021 / -0.026 / -0.048 / -0.015），而 w08（训练窗后移一年）4 个季度全正 —— 说明不是模型失效，而是因子方向与前 4 年相反，定长窗口无法及时适应。
3. **成本地板约 4.8 %/年**：毛超额在后期已低于该地板；信号是 5 日标签但策略每日调仓，成本与换手率无关（top50 换手从 39 % 降到 13 %，拖累仍为 0.00019–0.00020/日）。
4. **模型权重过度集中于基本面**：基本面衍生特征的分裂占比从 w04 的 47.9 % 升到 w08 的 83.7 %，而基本面覆盖率仅 87.8 %（`MAIN_MARGIN_Q` 73.0 %）、日频信息量薄，恰与最差的三年重合。
5. **预测向大盘漂移**：预测与 `log(circ_mv)` 的截面秩相关从 w00 的 0.056 升到 w09 的 0.187，而大盘股横截面 alpha 更薄。

### 10.3 逐窗口信号质量

| 窗口 | 测试年 | 日均 Rank IC | t 值 | IC>0 天数占比 | qlib `Rank IC` |
|---|---|---|---|---|---|
| w00_2011_2016 | 2016 | 0.0795 | 8.03 | 70.5 % | 0.0801 |
| w01_2012_2017 | 2017 | 0.0809 | 12.68 | 82.8 % | 0.0805 |
| w02_2013_2018 | 2018 | 0.0632 | 8.28 | 69.1 % | 0.0635 |
| w03_2014_2019 | 2019 | 0.0347 | 3.66 | 58.6 % | 0.0349 |
| w04_2015_2020 | 2020 | 0.0360 | 4.11 | 60.1 % | 0.0361 |
| w05_2016_2021 | 2021 | 0.0160 | 2.06 | 55.6 % | 0.0149 |
| w06_2017_2022 | 2022 | 0.0186 | 2.40 | 58.7 % | 0.0189 |
| w07_2018_2023 | 2023 | **-0.0189** | -2.41 | 41.7 % | -0.0192 |
| w08_2019_2024 | 2024 | 0.0282 | 4.08 | 59.9 % | 0.0281 |
| w09_2020_2025 | 2025 | 0.0005 | 0.05 | 49.4 % | 0.0006 |

负 IC 季度数：w00–w04 为 0，w05 为 1，w06 为 2，w07 为 4，w08 为 0，w09 为 2。

### 10.4 单因子 IC（5 日标签，CSI300）

早期（2016–2018）与近期（2023–2025）对比：

| 因子 | 2016-2018 | 2023-2025 | Δ |
|---|---|---|---|
| ROC20 | 0.033 | 0.007 | **-0.026** |
| QTLU60 | 0.015 | -0.007 | -0.022 |
| STD20 | -0.009 | -0.042 | -0.033 |
| KLEN | -0.026 | -0.049 | -0.023 |
| MAIN_MARGIN_Q0 | 0.012 | -0.008 | -0.020 |
| PB0 | -0.031 | -0.042 | -0.011 |
| MIN60 | 0.030 | 0.033 | +0.003 |
| PB_BETA300 | 0.027 | 0.040 | +0.014 |
| KMID | -0.023 | 0.008 | +0.032 |
| CORD30 | -0.049 | -0.021 | +0.028 |
| PE_TTM0 | -0.040 | -0.028 | +0.012 |
| PS_TTM0 | -0.030 | -0.018 | +0.012 |
| PS_TTM_STD50 | -0.034 | -0.034 | 0.000 |
| BETA60 | -0.000 | -0.004 | -0.003 |

关键因子的逐年序列（2016 → 2026）：

| 因子 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ROC20 | 0.073 | 0.010 | 0.016 | 0.035 | 0.005 | 0.016 | 0.030 | 0.005 | 0.003 | 0.013 | 0.013 |
| STD20 | -0.037 | -0.008 | 0.017 | -0.013 | 0.008 | -0.018 | -0.023 | -0.077 | -0.057 | 0.007 | -0.047 |
| QTLU60 | 0.050 | -0.012 | 0.006 | 0.023 | 0.005 | 0.035 | 0.036 | -0.022 | -0.017 | 0.018 | -0.027 |
| KLEN | -0.051 | -0.017 | -0.009 | -0.004 | 0.007 | -0.037 | -0.042 | -0.078 | -0.059 | -0.010 | -0.064 |
| MIN60 | 0.080 | 0.006 | 0.004 | 0.016 | -0.023 | 0.043 | 0.051 | 0.043 | 0.038 | 0.017 | 0.043 |
| PB0 | -0.048 | -0.010 | -0.033 | 0.029 | 0.061 | -0.040 | -0.053 | -0.075 | -0.054 | 0.004 | -0.057 |

解读：早期把 IC 顶到 0.08 的是 ROC/QTLU 这一族短周期量价因子，现已接近 0；波动类（STD20、KLEN）从弱负变强负，等于符号漂移。MIN60 与 `PB_BETA300` 是少数逆势增强的因子。

### 10.5 成本拖累（每日调仓 vs 5 日标签）

| 窗口 | 毛超额（日） | 净超额（日） | 年化拖累 |
|---|---|---|---|
| w00 | 0.00090 | 0.00076 | 3.5 % |
| w01 | 0.00019 | 0.00012 | 1.6 % |
| w02 | 0.00041 | 0.00028 | 3.5 % |
| w03 | 0.00002 | -0.00018 | 4.9 % |
| w04 | 0.00017 | -0.00003 | 5.1 % |
| w05 | 0.00044 | 0.00024 | 4.9 % |
| w06 | 0.00048 | 0.00028 | 5.0 % |
| w07 | -0.00001 | -0.00021 | 5.0 % |
| w08 | 0.00019 | 0.00000 | 4.7 % |
| w09 | 0.00006 | -0.00012 | 4.8 % |

top50 换手率 0.390 → 0.130，预测自相关（score persist）0.664 → 0.885，即预测越来越稳，但成本拖累几乎不变 —— 因为拖累来自“每日调仓”这一结构性设定，而非预测不稳定。

### 10.6 模型权重与风格

| 窗口 | 基本面分裂占比 | 规模倾斜（与 log circ_mv 秩相关） |
|---|---|---|
| w00 | 59.9 % | 0.056 |
| w01 | 56.8 % | 0.080 |
| w02 | 54.9 % | -0.003 |
| w03 | 50.4 % | 0.104 |
| w04 | 47.9 % | 0.097 |
| w05 | 53.3 % | 0.108 |
| w06 | 60.0 % | 0.034 |
| w07 | 61.2 % | -0.023 |
| w08 | **83.7 %** | 0.098 |
| w09 | 68.1 % | **0.187** |

基本面字段的面板覆盖率：`PE_TTM` / `PB` / `PS_TTM` 为 87.8 %，`MAIN_MARGIN_Q` 为 73.0 %。季度频率、5 日窗口内基本不变，单因子 IC 上限约 ±0.04，难以支撑 60–80 % 的分裂占比。

### 10.7 已排除的原因

| 假设 | 证据 | 结论 |
|---|---|---|
| 过拟合 | `l2.train` 0.89–0.95，`l2.valid` 0.99–1.02 | 排除 |
| 股票池缩水 | 过滤后每日标的数 247–268 | 排除 |
| 换手恶化 | 预测持续性上升、top50 换手下降 | 排除 |
| 横截面离散度塌陷 | CSI300 日收益截面标准差稳定在 1.6 %–2.7 % | 排除 |

### 10.8 改进建议（按性价比排序）

1. **让调仓频率匹配 5 日标签**：每 5 日调仓，或把 `n_drop` 提到 15–20。成本拖累可从约 4.8 %/年降到约 1 %/年，等于所有窗口白送 3.5–4 个百分点。
2. **缩短训练窗或用验证集选择**：2 年训练 + 1 年验证，按 `valid` IC 决定是否采用；w08 的证据说明更近的训练窗对制度切换更友好。
3. **剔除或降权不稳定因子族**：ROC / QTLU / KLEN 方向已漂移，可只保留 60 日以上窗口，或改用滚动 IC 加权（只改 handler 参数，不动流程）。
4. **提升基本面质量**：补齐 `MAIN_MARGIN_Q` 的 27 % 缺口，或让覆盖率更高的字段承担主力。
5. **风格中性化**：对预测或标签做市值/行业中性化，避免把 beta 当 alpha。

### 10.9 复现

| 用途 | 位置 |
|---|---|
| 主回归产物 | `qsc_predict/runs/run_20261213-185602/`（`metrics_*.csv`、10 × `pred_*.csv`、10 × `model_*.pkl`） |
| 逐窗口 IC / 规模倾斜 | `%TEMP%\qsc_decay_v2.py` |
| 因子逐年 IC | 同上（`PICK` 列表内） |
| 成本拖累 / 换手 / 风格 | `%TEMP%\qsc_decay_cost.py` |
| 季度 IC | `%TEMP%\qsc_decay_quarterly.py` |
| IC 口径校验 | `%TEMP%\qsc_ic_check.py` |
| 回归命令 | `python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2026-12-13 --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --instruments csi300 --keep-runs 5` |

方法论提醒：`l2.train` / `l2.valid` 是 MSE 量级指标，无法反映 IC 衰减；判断信号是否失效要看 `Rank IC` 的 t 值（本次从 12.7 掉到 0.05）。

---

## 11. Rolling-window decay attribution (2026-12-13, English)

### 11.1 Setup

| Item | Value |
|---|---|
| Run directory | `qsc_predict/runs/run_20261213-185602` |
| Universe | `csi300` (string form, so the dynamic `circ_mv >= 8e9` filter applies) |
| Windows | 4 y train / 1 y valid / 1 y test, step 1 y, 10 windows (w00 tests 2016 → w09 tests 2025) |
| Model | LightGBM, 200 rounds, `early_stopping_rounds=50`, `lr=0.05`, `num_leaves=63` |
| Label | `Ref($close,-5)/Ref($close,-1)-1`, i.e. **5-day forward return** |
| Portfolio | `TopkDropout(topk=50, n_drop=5)`, **daily rebalancing**; 0.05 % open / 0.15 % close, 5 CNY minimum |
| Features | 282 columns = 158 price-volume + 4 raw ratios + 4 fields × 6 operators × 5 windows |

**Measurement note.** `Rank IC` below means "per-day Spearman correlation between prediction and the 5-day label, averaged over days". It matches qlib's `SigAnaRecord` `Rank IC` window by window (see 11.3). An earlier pass of this analysis used a 1-day label and produced understated numbers; every figure here has been recomputed with the 5-day label.

### 11.2 Summary

1. **The decay is persistent, not one bad year**: mean daily Rank IC falls from 0.0795 (t = 8.03) in w00 to 0.0005 (t = 0.05) in w09; the share of positive-IC days drops from 70.5 % to 49.4 %.
2. **2023 is a regime break**: all four quarters of w07 are negative (-0.021 / -0.026 / -0.048 / -0.015), while w08 (train window shifted one year later) is positive in all four quarters. The model did not break; the factor directions reversed relative to the preceding four years and a fixed 4-year window cannot adapt in time.
3. **A ~4.8 %/year cost floor**: gross excess return in the late windows sits below it. The label is 5-day but the strategy trades every day, and the drag is independent of turnover (top-50 churn falls from 39 % to 13 %, drag stays at 0.00019–0.00020/day).
4. **Weight over-concentration in fundamentals**: fundamental split share rises from 47.9 % (w04) to 83.7 % (w08), yet coverage is only 87.8 % (`MAIN_MARGIN_Q` 73.0 %) and the daily information content is thin — exactly overlapping the three worst years.
5. **Predictions drift to large caps**: cross-sectional rank correlation with `log(circ_mv)` rises from 0.056 (w00) to 0.187 (w09), where cross-sectional alpha is thinner.

### 11.3 Signal quality per window

| Window | Test year | Mean Rank IC | t | Positive days | qlib `Rank IC` |
|---|---|---|---|---|---|
| w00_2011_2016 | 2016 | 0.0795 | 8.03 | 70.5 % | 0.0801 |
| w01_2012_2017 | 2017 | 0.0809 | 12.68 | 82.8 % | 0.0805 |
| w02_2013_2018 | 2018 | 0.0632 | 8.28 | 69.1 % | 0.0635 |
| w03_2014_2019 | 2019 | 0.0347 | 3.66 | 58.6 % | 0.0349 |
| w04_2015_2020 | 2020 | 0.0360 | 4.11 | 60.1 % | 0.0361 |
| w05_2016_2021 | 2021 | 0.0160 | 2.06 | 55.6 % | 0.0149 |
| w06_2017_2022 | 2022 | 0.0186 | 2.40 | 58.7 % | 0.0189 |
| w07_2018_2023 | 2023 | **-0.0189** | -2.41 | 41.7 % | -0.0192 |
| w08_2019_2024 | 2024 | 0.0282 | 4.08 | 59.9 % | 0.0281 |
| w09_2020_2025 | 2025 | 0.0005 | 0.05 | 49.4 % | 0.0006 |

Negative quarters: 0 for w00–w04, 1 for w05, 2 for w06, 4 for w07, 0 for w08, 2 for w09.

### 11.4 Single-factor IC (5-day label, CSI300)

Early (2016–2018) versus late (2023–2025):

| Factor | 2016-2018 | 2023-2025 | Δ |
|---|---|---|---|
| ROC20 | 0.033 | 0.007 | **-0.026** |
| QTLU60 | 0.015 | -0.007 | -0.022 |
| STD20 | -0.009 | -0.042 | -0.033 |
| KLEN | -0.026 | -0.049 | -0.023 |
| MAIN_MARGIN_Q0 | 0.012 | -0.008 | -0.020 |
| PB0 | -0.031 | -0.042 | -0.011 |
| MIN60 | 0.030 | 0.033 | +0.003 |
| PB_BETA300 | 0.027 | 0.040 | +0.014 |
| KMID | -0.023 | 0.008 | +0.032 |
| CORD30 | -0.049 | -0.021 | +0.028 |
| PE_TTM0 | -0.040 | -0.028 | +0.012 |
| PS_TTM0 | -0.030 | -0.018 | +0.012 |
| PS_TTM_STD50 | -0.034 | -0.034 | 0.000 |
| BETA60 | -0.000 | -0.004 | -0.003 |

Year-by-year series for the key factors (2016 → 2026):

| Factor | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ROC20 | 0.073 | 0.010 | 0.016 | 0.035 | 0.005 | 0.016 | 0.030 | 0.005 | 0.003 | 0.013 | 0.013 |
| STD20 | -0.037 | -0.008 | 0.017 | -0.013 | 0.008 | -0.018 | -0.023 | -0.077 | -0.057 | 0.007 | -0.047 |
| QTLU60 | 0.050 | -0.012 | 0.006 | 0.023 | 0.005 | 0.035 | 0.036 | -0.022 | -0.017 | 0.018 | -0.027 |
| KLEN | -0.051 | -0.017 | -0.009 | -0.004 | 0.007 | -0.037 | -0.042 | -0.078 | -0.059 | -0.010 | -0.064 |
| MIN60 | 0.080 | 0.006 | 0.004 | 0.016 | -0.023 | 0.043 | 0.051 | 0.043 | 0.038 | 0.017 | 0.043 |
| PB0 | -0.048 | -0.010 | -0.033 | 0.029 | 0.061 | -0.040 | -0.053 | -0.075 | -0.054 | 0.004 | -0.057 |

The short-horizon reversal/momentum family (ROC, QTLU) carried the early 0.08 IC and is now ~0. Volatility factors (STD20, KLEN) went from mildly negative to strongly negative, i.e. their sign flipped. MIN60 and `PB_BETA300` are the few that strengthened.

### 11.5 Cost drag (daily rebalancing versus 5-day label)

| Window | Gross excess (daily) | Net excess (daily) | Annualised drag |
|---|---|---|---|
| w00 | 0.00090 | 0.00076 | 3.5 % |
| w01 | 0.00019 | 0.00012 | 1.6 % |
| w02 | 0.00041 | 0.00028 | 3.5 % |
| w03 | 0.00002 | -0.00018 | 4.9 % |
| w04 | 0.00017 | -0.00003 | 5.1 % |
| w05 | 0.00044 | 0.00024 | 4.9 % |
| w06 | 0.00048 | 0.00028 | 5.0 % |
| w07 | -0.00001 | -0.00021 | 5.0 % |
| w08 | 0.00019 | 0.00000 | 4.7 % |
| w09 | 0.00006 | -0.00012 | 4.8 % |

Top-50 churn falls from 0.390 to 0.130 and score persistence rises from 0.664 to 0.885, so the forecasts became steadier while the drag stayed flat: it is structural, caused by rebalancing daily against a 5-day signal.

### 11.6 Model weights and style

| Window | Fundamental split share | Size tilt (rank corr with log circ_mv) |
|---|---|---|
| w00 | 59.9 % | 0.056 |
| w01 | 56.8 % | 0.080 |
| w02 | 54.9 % | -0.003 |
| w03 | 50.4 % | 0.104 |
| w04 | 47.9 % | 0.097 |
| w05 | 53.3 % | 0.108 |
| w06 | 60.0 % | 0.034 |
| w07 | 61.2 % | -0.023 |
| w08 | **83.7 %** | 0.098 |
| w09 | 68.1 % | **0.187** |

Panel coverage: `PE_TTM` / `PB` / `PS_TTM` 87.8 %, `MAIN_MARGIN_Q` 73.0 %. The fields are quarterly, constant within a 5-day window, and single-factor IC tops out around ±0.04 — not enough to justify 60–80 % of the splits.

### 11.7 Ruled out

| Hypothesis | Evidence | Verdict |
|---|---|---|
| Overfitting | `l2.train` 0.89–0.95, `l2.valid` 0.99–1.02 | ruled out |
| Universe shrinkage | 247–268 names per day after filtering | ruled out |
| Deteriorating turnover | persistence up, top-50 churn down | ruled out |
| Collapsing dispersion | CSI300 cross-sectional daily σ steady at 1.6 %–2.7 % | ruled out |

### 11.8 Recommendations, in order of expected payoff

1. **Match the rebalancing horizon to the 5-day label**: rebalance every 5 days, or raise `n_drop` to 15–20. Drag drops from ~4.8 % to ~1 %/year, worth 3.5–4 pp in every window.
2. **Shorten the training window or select with the validation year**: 2 y train + 1 y valid, adopt only when valid IC supports it; w08 shows a nearer window copes better with regime breaks.
3. **Drop or down-weight unstable families**: ROC / QTLU / KLEN have flipped sign; keep only windows ≥ 60 days, or move to rolling-IC weighting (handler parameters only, no workflow change).
4. **Improve fundamental coverage**: close the 27 % `MAIN_MARGIN_Q` gap, or let better-covered fields carry the weight.
5. **Neutralise style**: size/sector-neutralise the prediction or the label so beta is not booked as alpha.

### 11.9 Reproduction

| Purpose | Location |
|---|---|
| Main artefacts | `qsc_predict/runs/run_20261213-185602/` (`metrics_*.csv`, 10 × `pred_*.csv`, 10 × `model_*.pkl`) |
| Per-window IC / size tilt | `%TEMP%\qsc_decay_v2.py` |
| Factor IC by year | same script (`PICK` list) |
| Cost drag / churn / style | `%TEMP%\qsc_decay_cost.py` |
| Quarterly IC | `%TEMP%\qsc_decay_quarterly.py` |
| IC definition cross-check | `%TEMP%\qsc_ic_check.py` |
| Regression command | `python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2026-12-13 --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --instruments csi300 --keep-runs 5` |

Methodology reminder: `l2.train` / `l2.valid` are MSE-scale numbers and cannot reveal IC decay. Whether the signal still works has to be judged from the t-statistic of `Rank IC`, which moved from 12.7 to 0.05 here.

---

## 12. References

1. [AkShareObtainFinacialData.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/AkShareObtainFinacialData.py)
2. [check_financial_data.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/check_financial_data.py)
3. [qlib bin dump utility](file:///f:/treaWorkSpace/Qlib/scripts/dump_bin.py)
4. [Qlib documentation: data layer and .bin format](https://qlib.readthedocs.io/en/latest/component/data.html)
5. [AkShare documentation](https://akshare.akfamily.xyz/data/stock/stock.html)
6. [alpha158_fin.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin.py) — `Alpha158Fin` (section 2.6)
7. [alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin_rolling.py) — `Alpha158FinRolling` (section 2.6)
8. [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py) — rolling trainer used in §9 / §10
9. [sync_provider.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/sync_provider.py) — keeps `cn_data_fin` alive across price updates
