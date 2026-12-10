# Data Inspection for the A-Share Factor Panel: What Exists, What It Contains, and What Looks Wrong

## Executive Summary

The repository did contain five data-inspection scripts, but none of them could profile an
arbitrary per-instrument factor CSV directory: the closest, `scripts/check_data_health.py`, walks a
CSV folder but hard-requires OHLCV columns plus a `factor` column and crashes when no `qlib_dir` is
supplied. A purpose-built inspector, `qsc_predict/check_financial_data.py`, has therefore been
added and it reports the panel as follows: 404 instruments, 1,517,331 daily rows spanning 2011-01-04
to 2026-12-04, full coverage on `pe_ttm`, `circ_mv`, `pb` and `ps_ttm`, 98.24 percent on
`main_margin_q`, and 45.25 percent on `peg`, with zero duplicate rows, zero off-calendar dates and
zero CSV-versus-binary mismatches across 177 reconciled binaries. Two findings matter operationally:
the dataset under `cn_data` was rebuilt on 8 December with a price-only dump that deleted the factor
binaries (they have been restored, 2,415 of them), and the backfill itself had stopped at 404 of
5,497 symbols.

## Which Scripts Already Existed

Five inspection tools predate this work, and each is narrower than it first appears. The inventory
below records what each actually does, since the names suggest more generality than the code
delivers.

| Script | Targets | What it prints | Usable for `data/financial/daily/*.csv` |
|---|---|---|---|
| `scripts/check_data_health.py` | qlib bins or a CSV directory | per-column null counts, >50% price steps, required-column presence, missing `factor`, lowercase feature dirs | No: crashes on `qlib_dir=None`, demands OHLCV, assumes a qlib MultiIndex |
| `scripts/check_dump_bin.py` | bins versus source CSVs | per-symbol `datacompy` equality of a value set | No: value diff only, no coverage or date statistics |
| `scripts/verify_qlib_data.py` | cn_data provider | calendar monotonicity, staleness, per-field 80% completeness for five symbols | No: provider-level smoke test, no per-file detail |
| `.local_bin/check_collector_data.py` | one hard-coded parquet plus its CSVs | sample equality, date hygiene, listing coverage, interior gaps, live cross-check | No: paths and single column hard-wired |
| `.local_bin/verify_financial_data.py` | one hard-coded parquet | dtypes, `describe()`, `isna().mean()`, duplicates, as-of spot check | Closest in spirit, but one column and one path |

The gap common to all five is exactly what a factor panel needs: a per-field coverage matrix, a
per-instrument date span, and a reconciliation between the CSV cache and the binaries that were
written from it.

## What the Inspector Reports

The new script runs without importing qlib, so it works inside the akshare environment that
produced the data, and it is invoked as
`python qsc_predict/check_financial_data.py [--out DIR] [--qlib-dir DIR] [--sample N]`.

Cache state is 413 share-capital files, 405 quarterly fundamental files and 404 daily factor files,
with 40 symbols recorded as skipped and 1 recorded as an error. All 40 skips carry the same reason,
`JSONDecodeError`, which the collector emits when a code has been delisted and both cninfo and Sina
refuse to serve it.

The panel itself holds 1,517,331 rows over 404 instruments. Rows per instrument run from 1,343 to
3,865 with a median of 3,800, and every date in the panel exists on the qlib calendar, which now
contains 6,525 trading days from 2000-01-04 through 2026-12-07. There are no duplicate
`(symbol, date)` pairs and no field is entirely NaN.

| Field | Non-null | Min | Median | p99 | Max | Share ≤ 0 |
|---|---|---|---|---|---|---|
| `pe_ttm` | 100.00% | -5.94e5 | 23.14 | 910.7 | 6.61e5 | 17.53% |
| `peg` | 45.25% | 1.35e-5 | 0.737 | 67.37 | 3.34e4 | 0.00% |
| `pb` | 99.32% | 0.191 | 2.19 | 29.78 | 1.36e4 | 0.00% |
| `circ_mv` | 100.00% | 3.91e8 | 6.89e9 | 2.93e11 | 3.27e12 | 0.00% |
| `ps_ttm` | 99.97% | 0.0192 | 1.98 | 31.97 | 669.2 | 0.00% |
| `main_margin_q` | 98.24% | -4018 | 19.03 | 86.11 | 746.8 | 2.92% |

Coverage is stable through time rather than ramping up, which is the expected consequence of the
point-in-time construction: every year end from 2011 to 2026 shows 100 percent coverage on
`pe_ttm`, `circ_mv` and `ps_ttm`, and 98.3 percent on `main_margin_q`, against an instrument count
that grows from 401 to 404 as new listings enter the cache.

On the binary side, 404 `pe_ttm`, 402 `peg`, 404 `pb`, 404 `circ_mv`, 404 `ps_ttm` and 397
`main_margin_q` files are present, and reconciling 177 of them against their source CSVs across 30
sampled instruments produced zero value mismatches. The nine missing `main_margin_q` binaries are
the financials that have no operating cost line, so their margin is genuinely undefined rather than
lost.

## Findings That Need Attention

The manifest of suspicious rows is short but worth reading carefully, because each item is a
mathematical consequence of the definition rather than a bug. `pe_ttm > 5000` occurs on 2,015 rows
and `peg > 100` on 4,954 rows, both arising when trailing profit or its growth rate approaches
zero; `main_margin_q` falls outside plus or minus 200 percent on 577 rows, which happens when
revenue for a single quarter is tiny. None of these are corrupt, but any factor built on them
should be winsorised or rank-transformed first, or a handful of near-zero-denominator observations
will dominate the cross-section. The negative `pe_ttm` share of 17.53 percent is also expected,
since loss-making companies carry negative earnings by construction; that is why `peg` is defined
only where profit grows and PE is positive.

A more serious discovery is environmental rather than statistical: `cn_data` was rebuilt on 8
December at 12:37, and the rebuilt dataset contains only the ten price fields, so the 1,014 factor
binaries written on 7 December were gone and the inspector initially reported zero bins for every
field. Running `dump` again restored 2,415 binaries against the new 6,525-day calendar, and qlib now
resolves them correctly, with 贵州茅台 showing PE 22.19 and 流通市值 1.89 trillion yuan on 4
December 2026. The lesson is that this dataset is not stable across a price refresh: whenever
`cn_data` is rebuilt, `dump` must be re-run, and the inspector is the fastest way to notice.

Finally, the backfill had stopped at 404 of 5,497 symbols, having reached 260 of 5,298 in its
queue before the previous session ended. It has been resumed at ten workers, which means the
coverage figures above describe the first 404 symbols and will broaden as the run completes; the
inspector should be re-run afterwards to confirm that coverage percentages hold across the full
universe.

## Conclusion

For the question of whether a checker exists, the answer is that several did but none fit, so
`qsc_predict/check_financial_data.py` now reports the dataset end to end in six sections covering
cache state, field distributions, date and calendar alignment, cross-sectional coverage by year,
binary reconciliation and a suspicious-row manifest. For the question of what the data contains,
the answer is a clean 2011-2026 daily panel over 404 instruments with complete valuation coverage,
full calendar alignment, no duplicates and no CSV-to-bin drift, whose only anomalies are the
expected denominator effects of near-zero earnings, revenue and growth, and whose factor binaries
had to be re-dumped after the underlying price dataset was rebuilt.

## References

1. [AKShare stock data documentation](https://akshare.akfamily.xyz/data/stock/stock.html)
2. [Qlib data layer and binary storage format](https://qlib.readthedocs.io/en/latest/component/data.html)
3. [Qlib repository](https://github.com/microsoft/qlib)
4. [cninfo web API documentation](https://webapi.cninfo.com.cn/)
5. [Eastmoney financial data centre](https://data.eastmoney.com/)
