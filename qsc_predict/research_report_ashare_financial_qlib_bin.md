# A-Share Valuation Factors in a Qlib Binary Store: Verified Sources and a Reproducible 15-Year Pipeline

## Executive Summary

No free Chinese market data source serves daily valuation ratios for A-shares over fifteen
years, so the six requested fields are derived instead of scraped: unadjusted prices come out of
the existing qlib dataset itself (`raw_close = $close / $factor`), share capital comes from
cninfo, and fundamentals come from Eastmoney's profit and balance sheets aligned on announcement
date. The pipeline in `qsc_predict/AkShareObtainFinacialData.py` writes the result as ordinary
`features/<instrument>/<field>.day.bin` files directly into the existing dataset, which means
`$pe_ttm`, `$peg`, `$pb`, `$circ_mv`, `$ps_ttm` and `$main_margin_q` become first-class citizens
of the qlib expression engine alongside `$close` and `$volume`, with no registration step. Three
seemingly obvious shortcuts had to be abandoned after live testing (a removed Eastmoney endpoint,
a legulegu endpoint behind an anti-bot wall, and a Baidu series that silently downsamples to
fifteen-day spacing), and one vendor defect had to be corrected: Eastmoney's `NOTICE_DATE` is
shifted forward by a full year for pre-2012 reports, which inflated Shanghai Pudong Development
Bank's 2011 PE from a true 10.19 to 13.96 until statutory disclosure deadlines were used as a
validity check.

## Background

The starting point was a 108-line script that pulled five daily valuation columns from
`akshare.stock_value_em`. That endpoint no longer exists in akshare 1.15.31, and even when it did
it only reached back to 2018, which is not the fifteen years the task requires. Replacing it meant
answering a harder question: where do fifteen years of daily PE, PB, PS, PEG and market
capitalisation actually come from, given that the target is not a spreadsheet but a qlib binary
dataset whose values must line up day-for-day with the price columns already on disk.

The answer shapes everything that follows. Price-to-book is a price divided by a book value, and
book value is only known four times a year. A factor built naively on report periods leaks
information, because a March-quarter report is not public on 31 March but on some later
announcement date. The pipeline therefore had to be point-in-time correct, which in turn made the
vendor's announcement-date column the single most important field in the whole exercise.

## What Actually Works: Source Verification

Five candidate sources were tested live rather than trusted to documentation, and three of them
failed in ways that are invisible from the documentation alone. The results are summarised below;
all tests ran against akshare 1.15.31 on Python 3.12.4 with pandas 2.2.2.

| Candidate | Outcome | Reason |
|---|---|---|
| `ak.stock_value_em` | Removed | `AttributeError`; historical coverage also only reached 2018 |
| `ak.stock_a_indicator_lg` | Unusable | `json.decoder.JSONDecodeError` from a legulegu anti-bot wall |
| `ak.stock_zh_valuation_baidu` | Unusable | Works, but returns a downsampled series: 616 rows across 2001-2026, roughly fifteen-day spacing |
| `ak.stock_share_change_cninfo` | Usable | 44 columns, `总股本` and `已流通股份` in 万股 with `变动日期` |
| `ak.stock_profit_sheet_by_report_em` | Usable | 203 columns for 贵州茅台, 104 report periods from 1998 to 2026, includes `NOTICE_DATE` |

The Baidu result deserves emphasis because it is the most deceptive. A request for the whole
history returns a plausible-looking table with real prices and real ratios, and the row count of
616 does not look obviously wrong until it is divided by twenty-five years: the series is
resampled to roughly fifteen-day intervals, so using it would have produced a factor that is
flat for two weeks at a time and would have quietly destroyed any daily-frequency backtest.

Two secondary sources were retained as cross-checks rather than primary inputs.
`ak.stock_financial_analysis_indicator` publishes 主营业务利润率(%) directly (63 report periods,
86 columns, 2011 onward for 贵州茅台), and it independently confirms the recalculated margin, but
it carries only cumulative year-to-date ratios and no announcement date, so it cannot be used for
point-in-time alignment. Sina's `stock_zh_a_daily` carries point-in-time `outstanding_share`, which
serves as a fallback for share capital.

## The Qlib Binary Contract

Reading `scripts/dump_bin.py` and inspecting the live dataset established the exact contract that
hand-written files must satisfy. A `.day.bin` file is a raw little-endian float32 array with no
header, no magic number and no metadata: element zero is the calendar index at which the series
starts, and the remaining elements are the values themselves. Missing values must be stored as
IEEE NaN rather than zero, because qlib's operators propagate NaN but treat zero as a real
observation, which would silently poison rolling means and rankings.

Two consequences drove the design. First, adding `features/sh600519/pe_ttm.day.bin` requires no
registration anywhere: the expression engine resolves `$pe_ttm` by looking for that path. Second,
`dump_all` in `scripts/dump_bin.py` cannot be used, because it rewrites `calendars/day.txt` and
`instruments/all.txt` for the frame it was given, and any change to the calendar's contents shifts
the start index of every price binary already on disk. The pipeline therefore writes binaries
directly and additively, with an atomic temporary-file-plus-rename so that an interrupted run
cannot leave a half-written factor behind.

Prices required no download at all. The dataset's `$close` is a normalised series, but dividing by
the factor column recovers the raw traded price exactly: 贵州茅台 on 4 January 2011 gives
24.2368 / 0.130657 = 185.50 yuan, and 平安银行 on 4 January 2000 gives 1.0 / 0.054675 = 18.29
yuan. Both match the exchange record, which meant the entire price leg of the pipeline could read
from local files and stay perfectly aligned with the calendar.

## How Each Field Is Derived

Market capitalisation is raw close multiplied by share count, and total market capitalisation uses
total shares while 流通市值 uses 流通股本. The three ratio fields divide it by the corresponding
trailing-twelve-month figure: PE(TTM) by parent net profit, PB by parent equity from the latest
balance sheet, and PS(TTM) by total operating revenue. PEG is PE divided by the trailing net profit
growth rate in percent, defined only where profit is growing and PE is positive, which is the
standard Chinese-market convention.

Reconstructing trailing-twelve-month figures required care, because Eastmoney reports
year-to-date cumulative amounts. Single-quarter values are recovered by differencing consecutive
quarters within a fiscal year, guarding against gaps by checking that the previous row is genuinely
the preceding quarter. The series is then reindexed onto a complete quarter grid before a
four-period rolling sum, because a rolling window over a sparse index would otherwise sum four
available rows spanning more than a year.

季度主营利润率 is computed as revenue minus operating cost minus operating tax and surcharges,
divided by revenue, on a single-quarter basis and expressed in percent. The tax line is absent for
some issuers, so it is treated as zero rather than as missing.

## A Point-in-Time Trap in the Vendor Data

The most consequential defect found was in Eastmoney's `NOTICE_DATE`. For reports published before
about 2012, the field is shifted forward by roughly one year: 浦东发展银行's 2009 first-quarter
report carries an announcement date of 30 April 2010. Aligning on that value delays every
fundamental by four quarters and inflates valuations accordingly, which is exactly what happened
before the fix, producing a 2011 PE of 13.96 where the true value is 10.19.

The correction accepts a vendor announcement date only when it is plausible, meaning on or after
the period end and no later than the statutory deadline plus a small buffer. China's statutory
deadlines are fixed: 30 April for a first quarter, 31 August for a half year, 31 October for a
third quarter, and 30 April of the following year for an annual report. Where the vendor date fails
that test, the statutory deadline is used instead. That substitution is conservative by
construction, since the statutorily latest possible publication date can never leak future
information. A one-day lag is added on top by default and is adjustable with `--lag`.

## Verified Output

Values were checked against known history on a scratch copy of the dataset, first by reading the
CSVs and then again by reading the binaries back through qlib expressions to confirm that
`$pe_ttm`, `Ref($pe_ttm, 1)` and `Mean($pe_ttm, 20)` all resolve correctly.

| Instrument | Date | PE(TTM) | PB | PS(TTM) | 流通市值 | 主营利润率 |
|---|---|---|---|---|---|---|
| 贵州茅台 SH600519 | 2011-01-04 | 37.25 | 9.99 | 15.65 | 1750.7 亿 | 70.70% |
| 万科A SZ000002 | 2011-01-04 | 17.14 | 2.40 | 2.32 | 965.9 亿 | 29.04% |
| 中国平安 SH601318 | 2011-01-04 | 29.16 | 3.92 | 2.45 | 4350.3 亿 | 不适用 |
| 万科A SZ000002 | 2026-12-04 | -0.41 | 0.37 | 0.19 | 342.2 亿 | -7.39% |

The negative PE and sub-book PB for 万科 in December 2026, together with a negative operating
margin, are consistent with a developer reporting losses. 平安银行 and 浦东发展银行 were also
validated on the same date, with 浦东发展银行 returning PE 10.19 and PB 2.22 after the
announcement-date correction.

## Coverage Gaps That Cannot Be Filled From Free Sources

Three gaps are structural and are handled explicitly rather than papered over. Fully delisted
companies are unrecoverable: once a code is retired, cninfo returns zero records for it, Sina stops
serving its daily bars, and Eastmoney's statement endpoints return no `data` key at all. Symbols
such as 武钢股份, 宏图高科 and 天成控股 therefore produce nothing and are written to `_skips.txt`
instead of being retried on every pass. The share of the universe affected is not uniform: it is
concentrated in the oldest Shanghai code ranges, where a run through the first few hundred symbols
encounters more delisted names than live ones, and it thins out in later ranges. The exact count
for a given run is printed by the `status` subcommand, which matters for interpretation: a
cross-section that omits delisted names is survivorship-biased, and the omission is larger the
further back the backtest reaches.

Insurance and some financial issuers have no operating cost line in their income statement, so
季度主营利润率 is legitimately undefined and stored as NaN. Their valuation ratios remain valid.
Finally, for the small tail of names that fall back to Sina for share capital, total share count is
approximated by float share count, so 流通市值 stays exact while PE, PB and PS for those names rest
on a float-capital basis.

## Operating the Pipeline

The script has four subcommands and every stage is resumable, so an interrupted run simply
continues where it stopped.

```bash
# 1) smoke test, then materialise the binaries
python qsc_predict/AkShareObtainFinacialData.py all --limit 3 --verify SH600519

# 2) full backfill (resumable, several hours) and the dump that follows it
python qsc_predict/AkShareObtainFinacialData.py fetch --workers 10
python qsc_predict/AkShareObtainFinacialData.py dump

# 3) inspect state or rebuild a subset
python qsc_predict/AkShareObtainFinacialData.py status
python qsc_predict/AkShareObtainFinacialData.py dump --fields pe_ttm,pb --overwrite
```

Throughput is bound by per-symbol statement pagination: each instrument costs one cninfo request
plus roughly twenty-one pages each for the profit and balance sheet, which is about forty-three
HTTP round-trips and, with ten threads, settles near half a symbol per second. That puts the full
5,497-name universe in the range of three to five hours, dominated by the 2011-2026 window rather
than by any local computation. Because `fetch` writes one CSV per instrument per stage and `dump`
skips any binary that already exists, the entire job can be interrupted and resumed without
re-downloading anything.

Once dumped, the fields are consumed like any native qlib field:

```python
from qlib.data import D

D.features(
    D.instruments("csi300"),
    ["$close", "$pe_ttm", "$pb", "Ref($pe_ttm, 1)", "$main_margin_q"],
    start_time="2011-01-01",
    end_time="2026-12-04",
)
```

## Analysis

The decisive design choice was to stop looking for a provider of ready-made valuation ratios and to
treat the ratios as derived quantities. That inversion turns a data-availability problem into a
data-quality problem, which is preferable because it is inspectable: every number can be traced
back to a price, a share count and a report line, and every discrepancy is a bug that can be fixed
rather than a black box that must be trusted. It also makes the factors automatically consistent
with the price series they will be traded against, since both descend from the same calendar and
the same unadjusted close.

The cost of that choice is that correctness now depends on three details that a purchased dataset
would have handled invisibly: the year-to-date to single-quarter conversion, the four-quarter
reindexing that makes trailing sums meaningful, and the announcement-date validation that keeps the
panel point-in-time correct. Each of the three produced visibly wrong output when omitted, which is
reassuring in retrospect, because silent failures would have been far more dangerous than the
13.96-versus-10.19 discrepancy that exposed the vendor date problem.

An alternative design worth rejecting explicitly is to use `scripts/dump_bin.py` to build a fresh
dataset from scratch. It is the conventional qlib workflow and would have been less code, but it
rebuilds the calendar and instrument list, which shifts every start index and would have
invalidated the existing price binaries. Writing additively into the live dataset cost about forty
lines and preserved everything already on disk.

## Limitations

The pipeline inherits the vendor's universe and cannot see delisted names, so historical coverage
of the A-share cross-section is incomplete in the survivorship direction described above. Quarterly
margins are undefined for issuers without an operating cost line. PEG is inherently sparse, because
it is undefined whenever profit growth is negative or PE is negative, and it is NaN for roughly a
fifth to a third of trading days depending on the issuer. Announcement dates before 2012 rest on
statutory deadlines rather than vendor data, so they are conservative rather than precise. Finally,
none of the fields are adjusted for corporate actions, which is correct for valuation ratios but
means they must not be differenced across a share-issuance event without care.

## Conclusion

The six requested fields can be produced for fifteen years and dumped into the existing qlib
dataset as native binary factors, and the implementation does so in a way that is point-in-time
correct, resumable, additive and verified against known historical values. The three vendor
endpoints that appear to solve the problem directly all fail on inspection, and the one that
appears merely noisy, Baidu's valuation series, is in fact downsampled to fifteen-day spacing and
would have silently corrupted any daily-frequency study. Deriving the ratios from statements, share
capital and local prices is more work but yields a panel whose provenance is fully auditable, whose
alignment with the price series is exact, and whose one discovered vendor defect, the one-year
announcement-date shift before 2012, is now corrected and documented.

## References

1. [AKShare stock data documentation](https://akshare.akfamily.xyz/data/stock/stock.html)
2. [AKShare source repository](https://github.com/akfamily/akshare)
3. [Qlib data layer and binary storage format](https://qlib.readthedocs.io/en/latest/component/data.html)
4. [Qlib repository (dump_bin.py, dump_pit.py)](https://github.com/microsoft/qlib)
5. [cninfo web API documentation](https://webapi.cninfo.com.cn/)
6. [Eastmoney financial data centre](https://data.eastmoney.com/)
7. [Baostock-free alternative: legulegu valuation data](https://legulegu.com/stockdata)
8. [Baidu 股市通 valuation data](https://gushitong.baidu.com/)
9. [Sina Finance historical quotes](https://finance.sina.com.cn/)
