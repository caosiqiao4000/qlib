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
| 2026-12-13 | csi500 + only_tradable + 5-day cadence baseline | 2026-12-11 | pass | 10/10 ok, `runs/baseline/run_20261214-210726`: mean IC 0.0266, Rank IC 0.0354, gross 10.64 %, net 7.02 %, `corr(IC, net)` -0.21 |
| 2026-12-15 | label neutralisation (size+industry) | 2026-12-11 | rejected | processor verified (industry residual mean 3.9e-15, `corr(residual, log circ_mv)` -0.0000); 10/10 ok, net 7.02 % → 5.04 % (paired t -0.89, 6/10), mean abs size beta 0.055 → 0.053; default reverted to `none`, analysed in §12 |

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

## 12. 市值/行业中性化实验（2026-12-15）

§10 的第 5 条结论是"预测向大盘漂移，`corr(pred, log circ_mv)` 从 0.056 升到 0.187，且 `corr(IC, 净超额) = -0.21`"。据此假设：模型在交易风格而不是 alpha。本节记录针对该假设做的标签中性化实验 —— **结论是假设被否证，代码保留但默认关闭**。

### 12.1 设计与实现

| 项目 | 说明 |
|---|---|
| 处理位置 | `learn_processors`，即**只在训练段**生效；测试段保留原始 5 日收益，IC 与回测仍可与旧 run 对比 |
| 顺序 | `DropnaLabel → CSNeutralize → CSZScoreNorm`（先残差化再截面标准化，否则标准化会把残差里的风格重新放大） |
| 回归式 | 逐交易日 `r = a + b·log(circ_mv) + Σ γ_k·1[行业=k] + e`，用 `e` 替换标签 |
| 市值暴露 | `$circ_mv`（与股票池过滤同一个 PIT 字段）；缺失用当日截面中位数填补，避免把股票整个踢出训练 |
| 行业暴露 | 申万一级（6 位代码前 2 位），来自 `data/financial/industry_sw.csv`，由 `python qsc_predict/AkShareObtainFinacialData.py industry` 生成 |
| PIT 保证 | 申万分类是**历史表**，用 `pd.merge_asof(direction="backward")` 取当日生效的分类，而不是"今天的分类" |
| 小样本处理 | 当日截面 < 20 只跳过；行业成分 < 5 只并入 "other" 桶（否则两只股票的行业会被精确拟合、残差恒为 0） |
| 实现 | `qsc_predict/neutralize.py::CSNeutralize`；`workflow_alpha158_fin_rolling.py --neutralize none\|size\|industry\|size+industry` |

**过程中修复的缺陷**：`pd.merge_asof` 要求右表按 `start_date` **全局有序**，而行业表按 `(symbol, start_date)` 排序，首次运行直接抛 `ValueError: right keys must be sorted`。修复后逐日验证：行业残差均值 `3.9e-15`（原始 `1.58`），`corr(残差, log circ_mv) = -0.0000`（原始 `0.991`），`CSNeutralize` 单窗口耗时 56 s（相对 ~15 min 的特征加载可忽略）。

### 12.2 十窗口回归结果

基线 `runs/baseline/run_20261214-210726`（`csi500`，`neutralize="none"`）vs `runs/neutralize/run_20261215-105519`（同配置，`--neutralize size+industry`）。两者窗口划分、模型、组合、成本完全一致。

| 指标 | Baseline | 中性化 | 变化 |
|---|---:|---:|---:|
| 净超额均值 | 7.02 % | 5.04 % | **-1.98 pp** |
| 净超额中位数 | 4.64 % | 1.37 % | -3.27 pp |
| 净超额 t 值 | 1.37 | 0.90 | 下降 |
| 毛超额均值 | 10.64 % | 8.88 % | -1.76 pp |
| 成本拖累 | 3.61 pp | 3.84 pp | +0.23 pp |
| IC / Rank IC | 0.0266 / 0.0354 | 0.0250 / 0.0358 | 持平 |
| `corr(IC, 净超额)` | -0.207 | **-0.272** | 未改善 |
| 正净超额窗口 | 7/10 | 6/10 | -1 |
| 平均行业离散度 | 0.0579 | 0.0481 | -17 % |

配对比较（逐窗口 `净超额_中性化 - 净超额_基线`）：均值 **-1.98 pp**、中位数 **+0.38 pp**、标准差 7.01 pp、**t = -0.89**、胜率 **6/10** —— 不显著。主要拖累 w04（-15.0 pp）、w01（-9.7 pp）、w09（-6.6 pp）；主要改善 w06（+6.2 pp）、w08（+6.0 pp）。

单窗口配对（train 2021 / valid 2022 / test 2023）：`run_20261215-084954`（none）vs `run_20261215-094131`（size+industry），IC 0.0142 → 0.0045，Rank IC 0.0282 → 0.0208，毛超额 8.76 % → 6.63 %，`size beta` -0.060 → -0.016，行业离散度 0.090 → 0.043。该窗口一度显示成本从 3.4 pp 降到 1.6 pp，但**十窗口上不成立**（3.61 → 3.84 pp），属单窗口噪声。

### 12.3 为什么中性化没有解决市值暴露

关键诊断（`csi500`，2020–2023 训练段，日均 430 只，965 个交易日）：

| 诊断项 | 数值 | 含义 |
|---|---:|---|
| 5 日标签的 size beta（逐年） | 2020 **+0.00169**(t=2.5) / 2021 **-0.00168**(t=-1.9) / 2022 -0.00082 / 2023 -0.00111 | 市值溢价**逐年翻符号**，四年均值 -0.00047 ≈ 0 |
| size 腿解释的标签截面方差 | 中位数 **0.63 %**（均值 1.47 %） | 去掉 size 对目标的改动极小 |
| 行业哑变量解释的标签方差 | 中位数 **23.4 %**（均值 24.7 %） | 真正大的干预是行业，不是市值 |
| 残差化后 `corr(e, log mv)` | **0.00000000** | 线性正交化机械成立 |
| 残差化后 `corr(\|e\|, log mv)` | **+0.0919** | 波动率的市值签名**原封不动** |
| 残差标准差（市值五分位 Q1→Q5） | 4.10 % → 5.12 % | 同上，异方差仍在 |
| size 十分位哑变量对残差的 R² | **2.21 %**（48.4 % 的交易日 > 2 %） | **非线性** size 结构比被删掉的线性部分更大 |

由此得到四条机制：

1. **被删掉的是小的那块，留下的是大的那块。** 线性 size 只占标签方差 0.6 %，而残差里仍有 2.2 % 的方差能被 size 十分位解释。OLS 只抹掉线性投影，抹不掉"按市值分箱后条件均值仍非零"这一事实，而树模型拟合的正是 `E[e | 特征]`。
2. **特征本身就是市值代理。** Alpha158 建立在价、量、额上（turnover、波动率、流动性、价格水平、amount 分位），加上 PE/PB/PS 这类与市值强相关的比值。282 个特征里每隔几个就有一个是市值的单调函数，树可以在标签没有市值溢价的情况下重建"这是不是小盘股"的映射。改标签等于擦掉答案，但提示词还在。
3. **这个暴露是 regime 赌注，不是稳定倾斜。** 证据是符号与幅度分离：带符号均值从 +0.031 被抹到 **-0.0015**，但绝对值均值几乎没变（**0.055 → 0.053**），逐窗口在 -0.064 到 +0.156 之间翻转。中性化去掉的是方向，留下的是逐年翻符号的方向。由于训练段四年符号在翻转，池化 MSE 学到的是**训练期平均符号**、再押到测试年 —— 这类赌注无法通过"去掉当期标签里的 size"消除。
4. **度量层面还有放大。** 0.05 是打分层面的相关性，而组合只取 top-50 / ~430，是尾部截断操作，分数上 5 % 的相关性会在持仓上放大成明显得多的偏离。

### 12.4 结论与后续方向

- 标签中性化在这套框架里**打不到靶心**：问题在"特征→标签"的映射和 regime 池化，两者都在标签之外。
- 已改动：`DEFAULT_NEUTRALIZE` 改回 `"none"`，避免后续 run 静默套用这个已证伪的配置；`--neutralize` 保留用于复现与后续实验。
- 若继续推进，优先级应为：(a) 在**推理/组合层**约束 —— 对 `score` 做同样的截面残差化，或在组合构建时限制 size/行业暴露；(b) **特征端**处理 —— 对 turnover / volatility / amount 这类 size 代理做正交化；(c) 承认 regime 赌注，用更短训练窗或 regime 条件化，而不是指望中性化。
- 一个副产品：行业腿是这次实验里真正贵的那一项（23 % 的标签方差）。若只想保留 alpha、容忍行业集中，下一步应**只测行业中性化**并单独评估其换手与集中度影响。

### 12.5 复现

```powershell
# 单窗口 A/B（约 30 min/次）
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2021-01-01 --end-time 2023-12-31 `
  --train-years 1 --valid-years 1 --test-years 1 --run-group neutralize --neutralize none
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2021-01-01 --end-time 2023-12-31 `
  --train-years 1 --valid-years 1 --test-years 1 --run-group neutralize --neutralize size+industry

# 十窗口回归
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 `
  --run-group neutralize --neutralize size+industry

# 行业分类（中性化前置数据）
python qsc_predict/AkShareObtainFinacialData.py industry
```

| 用途 | 位置 |
|---|---|
| 实现 | `qsc_predict/neutralize.py`（`CSNeutralize` / `load_industry`） |
| 十窗口产物 | `qsc_predict/runs/neutralize/run_20261215-105519/` |
| 单窗口 A/B | `runs/neutralize/run_20261215-084954`（none）/ `run_20261215-094131`（size+industry） |
| 暴露度评估 | `%TEMP%\qsc_exposure_eval.py`（离线读 `circ_mv.day.bin`，不依赖 qlib 加载） |
| 残差诊断 | `%TEMP%\qsc_residual_size_check.py`、`%TEMP%\qsc_leg_r2_check.py` |

---

## 13. Size and industry neutralisation, and why it failed (2026-12-15, English)

§10 finding 5 said the prediction drifted towards large caps (`corr(pred, log circ_mv)` 0.056 → 0.187) while `corr(IC, net excess)` was -0.21, so the model was assumed to trade style instead of alpha. This section records the label-neutralisation experiment built on that hypothesis. **The hypothesis is refuted; the code is kept but disabled by default.**

### 13.1 Design and implementation

| Item | Detail |
|---|---|
| Where | `learn_processors`, i.e. **train span only**; the test span keeps the raw 5-day return so IC and the backtest stay comparable with older runs |
| Order | `DropnaLabel → CSNeutralize → CSZScoreNorm` (residualise before standardising, otherwise the standardisation re-inflates whatever style is left) |
| Regression | per trading day `r = a + b·log(circ_mv) + Σ γ_k·1[industry=k] + e`; `e` replaces the label |
| Size leg | `$circ_mv`, the same PIT field that drives the universe filter; missing values fall back to that day's cross-sectional median so the name is not dropped from training |
| Industry leg | 申万 level-1 (first two digits of the 6-digit code) from `data/financial/industry_sw.csv`, produced by `python qsc_predict/AkShareObtainFinacialData.py industry` |
| PIT | the vendor table is a classification **history**; `pd.merge_asof(direction="backward")` maps each date to the group that applied then, not to today's group |
| Small samples | dates with < 20 names are skipped; industries with < 5 members are pooled into an "other" bucket (a two-name industry is fitted exactly and its residual collapses to zero) |
| Code | `qsc_predict/neutralize.py::CSNeutralize`; `workflow_alpha158_fin_rolling.py --neutralize none\|size\|industry\|size+industry` |

**Defect found and fixed while doing this**: `pd.merge_asof` requires the right frame sorted on `start_date` *globally*, but the industry table is sorted on `(symbol, start_date)`, so the first run raised `ValueError: right keys must be sorted`. After the fix, per-date checks give an industry residual mean of `3.9e-15` (raw `1.58`) and `corr(residual, log circ_mv) = -0.0000` (raw `0.991`); `CSNeutralize` costs 56 s per window against ~15 min of feature loading.

### 13.2 Ten-window result

Baseline `runs/baseline/run_20261214-210726` (`csi500`, `neutralize="none"`) versus `runs/neutralize/run_20261215-105519` (identical config, `--neutralize size+industry`).

| Metric | Baseline | Neutralised | Delta |
|---|---:|---:|---:|
| Net excess mean | 7.02 % | 5.04 % | **-1.98 pp** |
| Net excess median | 4.64 % | 1.37 % | -3.27 pp |
| Net excess t | 1.37 | 0.90 | lower |
| Gross excess mean | 10.64 % | 8.88 % | -1.76 pp |
| Cost drag | 3.61 pp | 3.84 pp | +0.23 pp |
| IC / Rank IC | 0.0266 / 0.0354 | 0.0250 / 0.0358 | flat |
| `corr(IC, net)` | -0.207 | **-0.272** | not fixed |
| Windows with positive net | 7/10 | 6/10 | -1 |
| Mean industry spread | 0.0579 | 0.0481 | -17 % |

Paired per-window difference (neutralised minus baseline): mean **-1.98 pp**, median **+0.38 pp**, sd 7.01 pp, **t = -0.89**, **6/10 wins** — not significant. Worst w04 (-15.0 pp), w01 (-9.7 pp), w09 (-6.6 pp); best w06 (+6.2 pp), w08 (+6.0 pp).

Single-window pair (train 2021 / valid 2022 / test 2023): `run_20261215-084954` (none) vs `run_20261215-094131` (size+industry) — IC 0.0142 → 0.0045, Rank IC 0.0282 → 0.0208, gross 8.76 % → 6.63 %, size beta -0.060 → -0.016, industry spread 0.090 → 0.043. That window also suggested the cost drag halving (3.4 → 1.6 pp), which **did not replicate** over ten windows (3.61 → 3.84 pp) and was single-window noise.

### 13.3 Why the size exposure survived

Diagnostics on the w09 train span (`csi500`, 2020–2023, 430 names/day, 965 dates):

| Diagnostic | Value | Reading |
|---|---:|---|
| Size beta of the raw 5-day label, by year | 2020 **+0.00169**(t=2.5) / 2021 **-0.00168**(t=-1.9) / 2022 -0.00082 / 2023 -0.00111 | the size premium **flips sign year to year**; the 4-year mean is -0.00047 ≈ 0 |
| Label variance explained by the size leg | median **0.63 %** (mean 1.47 %) | removing size barely changes the target |
| Label variance explained by industry dummies | median **23.4 %** (mean 24.7 %) | the costly intervention is industry, not size |
| `corr(e, log mv)` after residualisation | **0.00000000** | linear orthogonalisation works mechanically |
| `corr(\|e\|, log mv)` after residualisation | **+0.0919** | the volatility signature of size is untouched |
| Residual sd across size quintiles (Q1→Q5) | 4.10 % → 5.12 % | same, heteroskedasticity remains |
| R² of size-decile dummies on the residual | **2.21 %** (48.4 % of dates above 2 %) | the **non-linear** size structure is larger than the linear part that was removed |

Four mechanisms follow:

1. **The small part was removed, the large part stayed.** Linear size is 0.6 % of label variance, yet 2.2 % of the residual's variance is still explained by size deciles. OLS removes a linear projection, not the fact that the conditional mean differs across size buckets — and a tree fits exactly `E[e | features]`.
2. **The features are size proxies.** Alpha158 is built on price, volume and amount (turnover, volatility, liquidity, price level, amount quantiles) plus PE/PB/PS-style ratios that are strongly size-linked. Several of the 282 features are monotone functions of market cap, so a tree reconstructs "is this a small cap" even when the target carries no size premium. Neutralising the label erases the answer but leaves the hints on the table.
3. **The exposure is a regime bet, not a stable tilt.** Signed mean fell from +0.031 to **-0.0015** while mean absolute beta barely moved (**0.055 → 0.053**), flipping between -0.064 and +0.156 across windows. Neutralisation removed the *direction*; what remains is a direction that flips year to year. Because the train span itself contains both signs, pooled MSE learns the **train-period average sign** and bets it on the test year — a bet that removing the *contemporaneous* label tilt cannot touch.
4. **Measurement amplifies it.** The 0.05 figure is score-level correlation; the portfolio takes top-50 of ~430, a tail-truncating operation, so a 5 % score-level tilt becomes a much larger holdings-level deviation.

### 13.4 Conclusion and next steps

- Label neutralisation **misses the target** in this setup: the problem lives in the feature→label mapping and in regime pooling, both outside the label.
- Changed: `DEFAULT_NEUTRALIZE` is back to `"none"` so future runs cannot silently inherit a configuration that lost; `--neutralize` stays for reproduction and further experiments.
- If pursued further, the order should be: (a) constrain at **inference / portfolio level** — residualise `score` cross-sectionally, or cap size and industry exposure when building the portfolio; (b) work on the **feature side** — orthogonalise turnover / volatility / amount against `log(circ_mv)`; (c) treat it as a regime bet and shorten the train span or condition on regime instead of neutralising.
- By-product: the industry leg is the expensive half (23 % of label variance). If the goal is to keep alpha and tolerate industry concentration, the next test should be **industry-only** neutralisation, evaluated on turnover and concentration as well as return.

### 13.5 Reproduction

```powershell
# single-window A/B (~30 min each)
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2021-01-01 --end-time 2023-12-31 `
  --train-years 1 --valid-years 1 --test-years 1 --run-group neutralize --neutralize none
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2021-01-01 --end-time 2023-12-31 `
  --train-years 1 --valid-years 1 --test-years 1 --run-group neutralize --neutralize size+industry

# ten-window regression
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 `
  --run-group neutralize --neutralize size+industry

# industry classification (prerequisite for the industry leg)
python qsc_predict/AkShareObtainFinacialData.py industry
```

| Purpose | Location |
|---|---|
| Implementation | `qsc_predict/neutralize.py` (`CSNeutralize` / `load_industry`) |
| Ten-window artefacts | `qsc_predict/runs/neutralize/run_20261215-105519/` |
| Single-window A/B | `runs/neutralize/run_20261215-084954` (none) / `run_20261215-094131` (size+industry) |
| Exposure scoring | `%TEMP%\qsc_exposure_eval.py` (reads `circ_mv.day.bin` offline, no qlib loading) |
| Residual diagnostics | `%TEMP%\qsc_residual_size_check.py`, `%TEMP%\qsc_leg_r2_check.py` |

---

## 14. 组合构建与双周期模型：一次负面结果（2026-12-16，中文）

### 14.1 背景与假设

无 `circ_mv` 过滤的 csi500 全成分上，282 特征单模型净超额仅 3.97 %/年（t_net 0.63）。
分成量价腿（158 列）与基本面腿（124 列滚动特征）两条独立模型再合成，净超额升到
5.27 %（t_net 0.98）——但净超额中位数只有 4.35 %，且成本高达 3.79 pp/年。

由此提出两个可证伪的假设：

| 假设 | 内容 | 检验方式 |
|---|---|---|
| H1 | 5 日前向收益标签与基本面信号的天然周期错配，拉长标签能让基本面腿出力 | 只改 `--label-days` |
| H2 | 5 日调仓 + topk50 在 1650 只池子里换手过高，成本吃掉边际 | 只改 `--rebalance-days` / `--topk` |

### 14.2 实现

- `--label-days N`：标签参数化为 `Ref($close,-N)/Ref($close,-1)-1`（`label_expr()`），默认仍为 5。
- `--blend-fundamental` / `--blend-weight`：`TwoLegBlend` 在验证集上按 Rank IC 选合成权重（网格 0.05 步长），不碰测试集；两腿分数先做截面 z-score 再加权。
- `--blend-alt-label-days N`：双周期。handler 通过 `alt_label_days` 输出第二列标签 `LABEL_ALT`，量价腿用 `LABEL0`（短），基本面腿用 `LABEL_ALT`（长），`SubsetDataset` 按腿过滤标签列——否则 `LGBModel` 会把两列标签 `ravel()` 成一个长度翻倍的目标向量，**静默出错而不报错**。合成权重在长标签（持仓周期）上选。

### 14.3 四组对照（10 窗口，无 `circ_mv` 过滤，同一模型种子）

| 组 | 标签 | 调仓/topk | IC | Rank IC | 毛均值 | 毛中位 | 净均值 | 净中位 | t_net | 成本(pp) | 正收益 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 5 日 | 5 日 / 50 | 0.0298 | 0.0431 | 9.06 % | 7.70 % | 5.27 % | 4.35 % | 0.98 | 3.79 | 5/10 |
| **B** | 5 日 | 20 日 / 100 | 0.0298 | 0.0431 | 7.34 % | 4.64 % | 6.30 % | **3.64 %** | **1.15** | 1.04 | **7/10** |
| **C** | 20 日 | 20 日 / 100 | 0.0304 | 0.0482 | 7.83 % | 2.95 % | **6.86 %** | 2.01 % | 1.14 | **0.98** | 7/10 |
| D | 混合 5+20 | 20 日 / 100 | 0.0248 | 0.0403 | **6.17 %** | 4.01 % | 5.17 % | 3.13 % | **0.90** | 1.00 | 6/10 |

### 14.4 结果解读

**H2 成立且显著。** A→B 只改组合构建：成本 3.79 → 1.04 pp，省下 2.75 pp；但毛超额同时
从 9.06 % 掉到 7.34 %（−1.72 pp），因为 5 日信号在 20 天持仓里衰减。净额净赚 1.03 pp。
**成本节省的约 60 % 被信号衰减抵消。** B 的 IC 与 A 逐位相同（0.029831 / 0.043092），
说明两组的模型与预测完全一致，差异纯来自持仓规则，对照非常干净。

**H1 部分成立但无收益。** 20 日标签下基本面腿拿到的权重明显上升（均值 0.86 → 0.68），
验证集上它的 IC 经常高于量价腿（例如 2018 年 0.0591 vs 0.0369）。但 C 相对 B 没有增量：
净均值仅 +0.56 pp，而**净中位数从 3.64 % 掉到 2.01 %**，t 值几乎相同。

**D（双周期）失败。** 三项指标全部低于 B 和 C：毛 6.17 %（B 7.34 %）、净 5.17 %（B 6.30 %）、
t_net 0.90（B 1.15）。逐窗口看原因很清楚：

| 测试年 | 量价腿权重 | 量价腿验证 IC(5 日) | 基本面腿验证 IC(20 日) | 净超额 |
|---|---:|---:|---:|---:|
| 2016 | 0.80 | 0.1046 | 0.0820 | +36.0 % |
| 2018 | 0.75 | 0.0369 | **0.0591** | −3.8 % |
| 2019 | 0.70 | 0.0475 | **0.0675** | −15.5 % |
| 2021 | 0.70 | 0.1180 | 0.0860 | +29.3 % |
| 2024 | **0.10** | 0.0085 | 0.0098 | +0.7 % |
| 2025 | 0.30 | 0.0496 | **0.0667** | +5.5 % |

优化器在 20 日标签下把 25 %–90 % 的权重分给基本面腿，这在**验证集**上是正确决策
（基本面腿的 IC 确实更高），但**样本外不成立**：2019 给了 70 % 权重，净超额 −15.5 %；
2024 给了 90 %，毛超额仅 +1.5 %。

根因是**权重选择的样本量不足**。一个验证段约 250 个交易日 × 1650 只股票，用来在 124 个
基本面特征上区分 IC 0.06 与 0.01，噪声远大于信号。优化器把验证集噪声当成可靠差异，
过度配置权重，等于用验证集过拟合了组合。

### 14.5 结论与后续

1. **成本是可优化项，且已优化到位**：5 日调仓成本 3.79 pp/年，10 日调仓 1.93 pp（§14.7）。这是本轮确定性的收益。
2. **信号本身是瓶颈**：5 日 / 20 日 / 混合三种标签策略的 t_net 落在 0.90–1.15，换标签不再有增量。
3. **生产配置取 `r10_k100_d50`**（5 日标签、10 日调仓、topk100、n_drop50）：净超额 7.12 %、t_net 1.52，优于 B（6.30 % / 1.15）与 C（6.86 % / 1.14）。已成为工作流默认值。
4. **不要再靠换标签或换因子突破**：组合参数还能挖出约 0.37 的 t，但再往上需要新信息，按性价比排序：(a) 引入 PIT 财报事件类特征（业绩预告/快报、超预期幅度、一致预期修正）；(b) 换定价效率更低的股票池（中证 1000/2000）；(c) 接受现状，把最优配置作为基线转向风控与资金管理。
5. 双周期代码保留：假设虽未验证，但结构本身没错，换成更强的基本面信号后可能才有意义。

### 14.6 复现

```powershell
# A: 5 日标签 / 5 日调仓 / topk50（双模型基准）
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --neutralize none `
  --run-group blend_fund --handler Alpha158FinRolling --blend-fundamental

# B: 5 日标签 / 20 日调仓 / topk100  ← 推荐配置
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --neutralize none `
  --run-group exp_B --handler Alpha158FinRolling --blend-fundamental `
  --label-days 5 --rebalance-days 20 --topk 100 --n-drop 50

# C: 20 日标签 / 20 日调仓 / topk100
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --neutralize none `
  --run-group exp_C --handler Alpha158FinRolling --blend-fundamental `
  --label-days 20 --rebalance-days 20 --topk 100 --n-drop 50

# D: 双周期（量价腿 5 日 + 基本面腿 20 日）
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --neutralize none `
  --run-group exp_D --handler Alpha158FinRolling --blend-fundamental `
  --label-days 5 --blend-alt-label-days 20 --rebalance-days 20 --topk 100 --n-drop 50
```

| 用途 | 位置 |
|---|---|
| 双模型合成 | `qsc_predict/blend.py`（`SubsetDataset` / `ColumnSubsetModel` / `TwoLegBlend`） |
| A 基准 | `runs/blend_fund/run_20261216-163314/` |
| B（推荐） | `runs/exp_B/run_20261216-182812/` |
| C | `runs/exp_C/run_20261216-173238/` |
| D（负面结果） | `runs/exp_D/run_20261216-192449/` |
| 四组汇总表 | `runs/single_factor_comparison.csv` |

### 14.7 组合参数扫描：10 日调仓是拐点（2026-12-17）

topk / n_drop / rebalance_days **不影响模型与预测**（§14.4 已用 A↔B 的逐位相同 IC 证明），
因此这组参数可以复用 B 已保存的 `pred_*.csv` 只重跑回测，无需重新训练。
10 配置 × 10 窗口 = 100 个独立回测，8 进程并行约 2 小时。

口径自校验（跑出值 vs 生产记录）：`B` 6.3032 % vs 6.30 %、`base_A` 5.2710 % vs 5.27 %，
两点吻合，说明扫描与生产回测完全同源。

| 配置 | 调仓 | topk | n_drop | 毛均值 | 毛中位 | 净均值 | 净中位 | 净波动 | t_net | 成本(pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **r10_k100_d50** | **10** | **100** | **50** | 9.05 % | 6.14 % | **7.12 %** | 4.26 % | **14.8 %** | **1.52** | 1.93 |
| r10_k100_d25 | 10 | 100 | 25 | 7.67 % | 6.32 % | 6.50 % | **5.16 %** | 14.7 % | 1.39 | 1.17 |
| r20_k150_d75 | 20 | 150 | 75 | 8.52 % | 5.73 % | 7.53 % | 4.78 % | 17.8 % | 1.34 | 0.99 |
| r20_k200_d100 | 20 | 200 | 100 | 8.31 % | 5.81 % | 7.38 % | 4.89 % | 17.5 % | 1.34 | 0.93 |
| r5_k100_d50 | 5 | 100 | 50 | 9.70 % | 7.03 % | 6.34 % | 3.71 % | 16.0 % | 1.25 | 3.36 |
| r20_k100_d75 | 20 | 100 | 75 | 7.87 % | 5.05 % | 6.71 % | 3.93 % | 17.3 % | 1.22 | 1.17 |
| B | 20 | 100 | 50 | 7.34 % | 4.64 % | 6.30 % | 3.64 % | 17.4 % | 1.15 | 1.04 |
| r20_k100_d25 | 20 | 100 | 25 | 6.15 % | 5.87 % | 5.57 % | 5.29 % | 17.0 % | 1.04 | 0.28 |
| base_A | 5 | 50 | 25 | 9.06 % | 7.70 % | 5.27 % | 4.35 % | 17.0 % | 0.98 | 3.79 |
| r20_k50_d25 | 20 | 50 | 25 | 6.05 % | 6.60 % | 4.97 % | 5.53 % | 17.7 % | 0.89 | 0.52 |

**成本-时效的权衡曲线**：

```
5 日：  毛 9.06%  成本 3.79pp  净 5.27%
10 日： 毛 9.05%  成本 1.93pp  净 7.12%   ← 毛超额一分不丢，成本砍半
20 日： 毛 7.34%  成本 1.04pp  净 6.30%   ← 成本更低，但信号衰减 1.7pp
```

10 日调仓几乎完整保住了 5 日调仓的毛超额，说明这套 5 日标签的信号有效期约两周。
t_net 从 1.15 跳到 1.52 有一半来自均值上升，另一半来自**窗口间波动从 17.4 % 降到 14.8 %**。

**降低换手不是免费午餐。** `r20_k100_d25` 成本只有 0.28 pp，但净均值掉到 5.57 %，t 仅 1.04：
省下的成本不够赔信号衰减。它唯一的优点是稳定（净中位 5.29 %，`r20_k50_d25` 甚至 5.53 %），
适合"只要稳、不要均值"的偏好。

**加宽 topk 提高均值但不降低离散度。** 150/200 的净均值 7.53 % / 7.38 % 都高于 B，
但净波动仍在 17.5–17.8 %，t 停在 1.34。

**选择偏差必须说明。** 1.52 是从 10 个配置里取最大值，按 10 次独立检验折算，名义 t=1.52
的实际显著性约 p≈0.08，不等于"先验设定的单次检验"。更可信的不是 t 值本身，而是
**10 日处于拐点这件事有结构性解释**：毛超额不衰减 + 成本减半。

**双模型是否值得保留？** 上面只比较了双模型的配置变体。用同一套扫描方法重跑
282 特征单模型（复用其预测，只改组合参数），可以回答这个架构问题。
口径自校验：单模型 `base_A` 跑出 3.9722 %，与生产记录 3.97 % 吻合（第三次独立验证）。

| 模型 | 配置 | 毛均值 | 净均值 | 净中位 | 净波动 | t_net | 成本(pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| 单模型 282 | 5 日 / 50 / 25 | 7.72 % | 3.97 % | **5.72 %** | 20.0 % | 0.63 | 3.75 |
| 单模型 282 | 10 日 / 100 / 50 | 7.26 % | 5.35 % | 3.91 % | 19.2 % | 0.88 | 1.91 |
| 双模型 | 5 日 / 50 / 25 | 9.06 % | 5.27 % | 4.35 % | 17.0 % | 0.98 | 3.79 |
| **双模型** | **10 日 / 100 / 50** | **9.05 %** | **7.12 %** | 4.26 % | **14.8 %** | **1.52** | 1.93 |

把两个杠杆拆开：

| | 5 日调仓 | 10 日调仓 | 组合参数的贡献 |
|---|---:|---:|---:|
| 单模型净超额 | 3.97 % | 5.35 % | +1.38 pp |
| 双模型净超额 | 5.27 % | 7.12 % | +1.85 pp |
| **双模型增益** | **+1.30 pp** | **+1.77 pp** | |

**双模型的收益随调仓放缓而放大，且属于 alpha 而非成本效应。** 10 日配置下两者成本几乎
相同（1.93 vs 1.91 pp），毛超额却是 9.05 % vs 7.26 %，差 1.79 pp 全是纯 alpha；
同时窗口间波动从 19.2 % 压到 14.8 %。合理解释是 10 日持仓给了基本面腿的信息足够的
实现时间，而 5 日调仓下这些信息还没兑现就被换掉了。

**结论：双模型架构保留。** 但需注意双模型净中位数 4.26 % 低于单模型 5 日配置的 5.72 %——
双模型的均值仍依赖少数好年份。这是目标函数取舍而非优劣：追求均值/夏普选双模型 10 日，
追求典型年份确定性可看单模型 5 日。

**复现**（无需重训，只重跑回测）：

```powershell
# 参数已设为工作流默认值，直接跑即可
python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 --end-time 2025-12-31 `
  --train-years 4 --valid-years 1 --test-years 1 --step-years 1 --neutralize none `
  --run-group blend_fund --handler Alpha158FinRolling --blend-fundamental
```

| 用途 | 位置 |
|---|---|
| 扫描结果（汇总 / 逐窗口） | `runs/exp_B/run_20261216-182812/sweep_20261216-182812.csv` / `sweep_raw_*.csv` |
| 单模型对照扫描 | `runs/baseline/run_20261216-144827/sweep_20261216-144827.csv` |
| 扫描脚本 | `%TEMP%\sweep2.py`（按 (配置, 窗口) 多进程并行，不加载标签；`--only` 可只跑指定配置） |

---

## 15. References

1. [AkShareObtainFinacialData.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/AkShareObtainFinacialData.py)
2. [check_financial_data.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/check_financial_data.py)
3. [qlib bin dump utility](file:///f:/treaWorkSpace/Qlib/scripts/dump_bin.py)
4. [Qlib documentation: data layer and .bin format](https://qlib.readthedocs.io/en/latest/component/data.html)
5. [AkShare documentation](https://akshare.akfamily.xyz/data/stock/stock.html)
6. [alpha158_fin.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin.py) — `Alpha158Fin` (section 2.6)
7. [alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin_rolling.py) — `Alpha158FinRolling` (section 2.6)
8. [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py) — rolling trainer used in §9 / §10 / §12
9. [sync_provider.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/sync_provider.py) — keeps `cn_data_fin` alive across price updates
10. [neutralize.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/neutralize.py) — `CSNeutralize` label residualisation (§12)
11. [industry_sw.csv](file:///f:/treaWorkSpace/Qlib/data/financial/industry_sw.csv) — PIT 申万 classification history, built by `AkShareObtainFinacialData.py industry`
12. [blend.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/blend.py) — `TwoLegBlend` 双模型合成与双周期结构（§14）
13. [processors.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/processors.py) — `FastProcessInf` 向量化替换（§14 性能）
