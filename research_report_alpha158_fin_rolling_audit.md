# Correctness Audit of `qsc_predict/workflow_alpha158_fin_rolling.py`

## Executive Summary

The workflow's internal logic is sound: window construction, anti-leakage preprocessing, record/artifact handling, retention and metric extraction all behave as intended, and I verified this end to end by actually running one full window (train, fit, signal, signal analysis, portfolio analysis, CSV/JSON/pickle artifacts, pruning). The decisive problem is not in the code but in its data precondition: the default provider `~/.qlib/qlib_data/cn_data` contains no fundamental fields at all, so the `circ_mv >= 8e9` filter selects zero instruments and every window would fail. Separately, the run is roughly ten times more expensive per window than it needs to be, because the universe filter is re-evaluated over the entire 2000–2026 calendar across all 6,182 instruments, twice per window, which consumed 592 of the 738 seconds a three-stock, two-month test window took to complete.

## Verdict by Stage

| Stage | Verdict | Evidence |
| --- | --- | --- |
| Window construction | Pass | 10 contiguous windows for defaults, no truncation, no overlap of train/valid/test |
| Universe filter plumbing | Pass in code | String universe reaches the loader with `filter_pipe`; verified in `qlib/data/dataset/loader.py` |
| Universe filter on current data | Fails | `cn_data` has zero fundamental fields, filter returns 0 of 5,355 instruments |
| Preprocessing / leakage | Pass | `ZScoreNorm` fit window pinned to train at both handler and processor level |
| Model training | Pass | LightGBM fit on `DK_L`, predict on `DK_I`; verified in run |
| Signal and signal analysis | Pass | `pred.pkl` saved then read back through the restricted unpickler; 117 prediction rows for 39 days |
| Portfolio analysis | Pass with caveat | Backtest runs; benchmark must exist inside the same dataset |
| Artifacts and retention | Pass with caveat | CSV, manifest, model, predictions written; pruning verified; MLflow storage never pruned |
| Failure semantics | Needs work | Prune failure demotes a good run; 9 of 10 failures still exit 0; `ok` does not prove a backtest exists |
| Cost per window | Fails | 738 s for a 3-name, 2-month window; loading alone 592 s |

## The Blocking Issue: the Default Dataset Has No Fundamentals

`DEFAULT_PROVIDER_URI` resolves to `~/.qlib/qlib_data/cn_data`. That store is a pure price/volume store. Inspecting the binary directory for `sh600519` shows only `adjclose, amount, change, close, factor, high, low, open, volume, vwap` as `.day.bin` files, and querying the five fields the workflow depends on across 2010–2026 returns a non-null ratio of exactly 0.000 for `$circ_mv`, `$pe_ttm`, `$pb`, `$ps_ttm` and `$main_margin_q`, while `$close` returns 0.989.

Consequently the filter does exactly what it was told. On a one-month window the unfiltered universe contains 5,355 instruments and the filtered universe contains zero; both `SH600519` and `BJ430017` are excluded. Every one of the ten default windows would therefore raise, and the run would end with "all 10 rolling windows failed". Any user who runs the documented command against the documented default will see a total failure that looks like a code bug but is a data gap.

The only local dataset that does carry fundamentals is `cn_data_fin_smoke`, and it holds three instruments (`SH600000`, `SH600519`, `SZ000001`) whose `instruments/all.txt` still lists 6,182 names. It also has no `SH000300`, so the default benchmark cannot be satisfied there. The workflow therefore cannot produce a meaningful result on either store that exists on this machine: it needs a full-universe store that carries `pe_ttm`, `pb`, `ps_ttm`, `circ_mv` and `main_margin_q`, plus an index series for the benchmark.

One detail did check out: `$circ_mv` is denominated in CNY, not in ten-thousands. `SH600519` reads 2.117e12 (about 2.12 trillion CNY) and `SH600000` reads 1.937e11 (about 194 billion CNY), both matching reality, so `MIN_CIRC_MV = 8e9` genuinely means eight billion CNY and the docstring is correct.

## End-to-End Run: It Works, but It Is Slow

To separate code correctness from data availability I ran one real window on the three-name store with the filter on, benchmark substituted by `SH600519`, `topk=2`, `n_drop=1` and 20 boosting rounds. It succeeded in 738.7 seconds with `status=ok`, an IC of −0.132 (meaningless on three names, but computed), an annualized excess return of 0.509 without cost and 0.482 with cost, and a maximum drawdown of −0.104. Predictions contained 117 rows, exactly 39 trading days times 3 instruments, starting 2024-10-08 which is the first session after the National Day holiday. The model pickle was 34,766 bytes. The metrics CSV carried the six display metrics plus the leading window/status columns. Retention behaved correctly: with three decoy run directories plus the new one and `keep_runs=2`, exactly the two oldest were removed. No error log was written, which is the correct behaviour when nothing fails.

The time split is the interesting part. Loading data took 592.4 seconds, `ProcessInf` took 120.0 seconds, `ZScoreNorm` 0.03, `Fillna` 0.07, `DropnaLabel` 0.000 and `CSZScoreNorm` 0.85 seconds; the 39-step backtest was effectively instant. Instrumenting the handler build for the same window isolated the cause: a single `D.features` call for the 282 feature expressions took 281.8 seconds, and a second call for the one-field label took 139.8 seconds. The pattern is per-universe, not per-field, cost.

The mechanism is in `qlib/data/data.py`. `build_handler` injects the filter as a market-level provider, which is the dict `{"market": "all", "filter_pipe": [...]}`. When `LocalDatasetProvider.dataset` receives that dict, `get_instruments_d` takes the `"market" in instruments` branch and calls `Inst.list_instruments(instruments=instruments, freq=freq, as_list=False)` without passing `start_time` or `end_time`. The filter is therefore evaluated over the full calendar, 6,529 sessions from 2000-01-04 to 2026-12-11, across all 6,182 listed instruments, even though the handler only wants 524 sessions and three instruments actually have data. Because `DLWParser.load` iterates the field groups, this happens once for the feature group and once for the label group, and the second one is still 139.8 seconds for a single expression.

Measured against a date-scoped evaluation of the same work, the scoped cost is 34.8 seconds for the filter and 6.4 seconds for all 282 feature expressions, that is 41.2 seconds versus the 421.6 seconds the loader actually spends, roughly a factor of ten. Scoping the universe once per window would remove most of the wall clock. The correct way to do it is to resolve the universe inside the window work with an explicit range, `D.list_instruments(D.instruments(market, filter_pipe=[...]), start_time=data_start, end_time=window.test_end, as_list=False)`, and hand the resulting dict to the handler. `get_instruments_d` accepts a dict without a `"market"` key as already resolved, so it neither re-resolves nor loses the per-instrument start/end spans that the market form would have carried. Passing a plain list would also work but drops those spans, and passing a list also disables `filter_pipe` with only a warning, which is a trap worth knowing about.

While on this subject, the filter's own range deserves a second look. It is set to `[train_start − 460 days, test_end]`, which lets an instrument qualify on data that predates the training period by fifteen months, and lets an instrument that listed after training qualify at all. Scoping the rule to `[train_start, test_end]` matches the economic intent, capitalisation screen on the days being trained and tested.

## The 460-Day Lookback Is Redundant

The module comment justifies `DEFAULT_LOOKBACK_DAYS = 460` by claiming that 400 was too short and left the first 33 training days of the 300-day features as NaN. That is not how this version of qlib behaves. `LocalExpressionProvider.expression` computes the extended window size of every expression, shifts the query start back by that amount and slices the result back to the requested range. I verified it directly: `Mean($pe_ttm, 300)`, `Rank($main_margin_q, 50)` and `Rsquare($pb, 100)` evaluated over five-day windows in both 2021 and 2024 return zero NaN, on a dataset whose usable history starts well before either date.

The cost of the redundant lookback is visible in the frame shapes. The handler loaded 1,572 rows for one window, of which train used 351, valid 192 and test 117, leaving 912 rows, fifty-eight percent of the loaded data, as warm-up that is loaded, filtered, processed by `ProcessInf`, z-scored and then discarded. Since the lookback also widens the range handed to the filter, it inflates the dominant cost described above as well. Removing it should be behaviourally neutral and cheaper on both axes.

## Label Horizon Versus Holding Period

The label is `Ref($close, -5)/Ref($close, -1) - 1`, which is the return from close of day t+1 to close of day t+5, a four-session horizon. The portfolio is `TopkDropoutStrategy` with `topk=50` and `n_drop=5`, which implies roughly ten percent daily turnover and an average holding period near ten sessions. Entry alignment is exact, the signal at close of day t is executed at the close of day t+1, which is where the label starts, so there is no look-ahead. But roughly sixty percent of each position's holding period lies outside the window the model was trained to predict. That is not a bug, and it is a very common configuration, yet it is worth stating explicitly because it systematically weakens the link between the model's objective and the strategy's payoff. Either shortening the label to one or two sessions or reducing turnover with a larger `hold_thresh` would align the two.

## Preprocessing and Leakage: Clean

`ZScoreNorm` is declared with an explicit train fit window and `DataHandlerLP` forwards the same `fit_start_time` and `fit_end_time` to `check_transform_proc`, which would override any processor-level value anyway, so handler-level and processor-level windows cannot diverge. The remaining processors are stateless or cross-sectional: `ProcessInf` replaces non-finite values with the same-day cross-sectional mean, `Fillna` fills the remainder with zero, `DropnaLabel` drops rows whose label is missing, `CSZScoreNorm` normalises the label within each date. None of them peeks forward in time. The label pickle that the records rely on is the raw `DK_R` version, and the prediction pickle loads cleanly through qlib's restricted unpickler because pandas and numpy frames are on the whitelist.

## Artifacts, Retention and Reproducibility

`runs/` retention works and is verified. What is not retained is MLflow. Every invocation calls `R.start(experiment_name=f"qsc-rolling-{run_id}")`, which creates a new experiment, and `prune_runs` only ever looks at `runs/run_*`. The repository's `mlruns` directory already holds fifteen experiment directories, 17,354 files and 3,432.7 MB, and a failed attempt at 16:48:38 today left its own experiment and recorder behind just as a successful one did. There is no `config.yaml` anywhere on the path, so `auto_init` falls back to `init` and MLflow writes to `./mlruns` relative to the working directory. A ten-window sweep creates ten experiments with per-window recorders, artifacts and pickles that nothing will ever reclaim.

The manifest is thinner than it looks. It records `provider_uri`, `handler_kwargs`, `model_kwargs`, `topk`, `n_drop`, `keep_runs`, `lookback_days`, `run_id` and the window list. It does not record the benchmark, the exchange costs, the processor configuration, the resolved data start, the filter threshold and range, or the qlib version. The metrics CSV has no `run_id` column. Together that means two runs cannot be told apart from their own artifacts, and a window's numbers cannot be attributed to a cost model.

## Failure Semantics

Several behaviours make a broken sweep look healthier than it is. The exit code is zero if any single window succeeded, so nine failures out of ten still report success to a scheduler. A pruning failure after all windows have succeeded raises a `RuntimeError` and discards the return value of an otherwise good run. The metrics CSV and the manifest are written before the all-windows-failed check, so that path leaves artifacts behind without pruning. `ok` is not proof that a backtest exists, because `ACRecordTemp.generate` logs a warning and returns when a dependency is missing, which is exactly what would happen if the benchmark symbol has no data in the chosen store. The run identifier has one-second resolution and the run directory is created with `exist_ok=True`, so two runs started in the same second silently share a directory and overwrite each other's CSVs. And with `--end-time` defaulting to today, the ten default windows end at test 2025-12-31, so 2026 is never evaluated at all.

There is also an initialisation hazard. `run()` calls `auto_init`, which defaults `skip_if_reg=True`, and `init()` returns early with a warning whenever qlib is already registered. In a notebook that has already called `qlib.init` on a different store, the workflow's `--provider-uri` argument is silently ignored and the run silently uses someone else's data. Given that the whole point of the argument is to pin the dataset, this deserves an explicit `C.registered` check or an unconditional `init`.

## Trading Cost and Fill Assumptions

The exchange configuration charges 5 bp on open, 15 bp on close, rejects moves beyond 9.5 percent and fills at the close with a 5 CNY minimum. Filling at the close means the fill price is the same close the signal was computed on, so there is no slippage and no market impact beyond the fixed charges. This is directly observable in the results: the price-advantage indicator `pa` and the positive-rate indicator `pos` are both exactly 0.0 while the fulfil rate is 1.0. The cost model is not unrealistic for a 50-name large-cap book, and the measured effect is a 2.7 percentage point drag on annualized excess return, but the absence of any impact term means results for larger universes or faster turnover will be optimistic.

Since the WeChat article search backend returned no results for the three queries I issued, I could not cross-check Chinese market cost practice against dated sources. On statutory grounds the built-in 15 bp close-side charge is conservative relative to stamp duty of 5 bp on sales since August 2023 plus roughly 2.5 bp of commission and 0.1 bp of transfer fee, so the cost assumption errs on the safe side.

## A Windows-Specific Trap Worth Documenting

While building the harness for this audit, a smoke script that imported the workflow and called the runner at module level entered a recursive spawn storm on Windows. qlib fan-outs through `ParallelExt`, which is joblib with a spawn start method on Windows, and every child re-imports the entry module with `run_name="__mp_main__"`, so module-level work is executed once per worker. The workflow's own `if __name__ == "__main__": sys.exit(main())` guard makes the CLI safe, but the module docstring advertises import-based use, which invites exactly this failure. A one-line note in the docstring would save the next person an hour.

## Prioritised Recommendations

1. Point `DEFAULT_PROVIDER_URI` at a store that actually carries the five fundamental fields, or fail fast with a clear message when `$circ_mv` is entirely missing, and add `SH000300` (or an argument) for the benchmark.
2. Resolve the universe once per window with an explicit `[train_start, test_end]` range and pass the resolved dict to the handler instead of the market form.
3. Drop `DEFAULT_LOOKBACK_DAYS` to zero, or keep it only as an explicit opt-in, since qlib extends rolling windows itself.
4. Prune MLflow experiments too, or pin the tracking URI to a directory that is rotated with `runs/`.
5. Record benchmark, exchange costs, filter threshold and range, processor config and qlib version in the manifest, and add a `run_id` column to the CSV.
6. Separate "a window succeeded" from "the sweep is healthy": fail on zero backtests, keep the return value when pruning fails, and do not write artifacts before the all-failed decision.
7. Align the label horizon with the holding period, or raise `hold_thresh`, so the model predicts the return it is actually monetising.
8. Guard the output directory against second-resolution collisions.

## Conclusion

Every processing stage in this workflow is correct in the sense that it does what it was written to do, and the one end-to-end window I executed confirms the mechanics: filtering, loading, leakage-free scaling, training, prediction, signal analysis, portfolio analysis, artifact writing, metrics aggregation and retention all produced the expected shapes and values. What does not hold is the environment the workflow assumes. The default store has no fundamentals, so the capitalisation filter empties the universe and every window fails for a reason that is invisible in the traceback, and the one store that has fundamentals has three names and no index benchmark. Fix the dataset and the workflow will run; fix the universe resolution, the redundant lookback and the benchmark manifest and it will also run in minutes rather than hours, and be reproducible afterwards.

## Limitations

The end-to-end verification ran on a three-instrument store with a stock in place of the index, a two-month test window, `topk=2` and 20 boosting rounds, so it validates mechanics, not investment performance; the reported IC, excess return and drawdown carry no statistical meaning. A 300-name run was not attempted because the measured per-window cost makes it a multi-hour exercise, and the extrapolations to that scale are projections from measured per-cell cost rather than observations. The WeChat article search backend returned no results, so the cost-model discussion rests on statutory rates rather than dated published sources. Line-level references were taken from the 630-line on-disk version of the workflow, which is newer than the 511-line copy some editors cache, so quoted identifiers rather than line numbers are used throughout.

## References

1. [qlib data loader — `QlibDataLoader.load_group_df` and filter handling](file:///f:/treaWorkSpace/Qlib/qlib/data/dataset/loader.py)
2. [qlib data providers — `get_instruments_d`, `LocalDatasetProvider.dataset`, `LocalExpressionProvider.expression`](file:///f:/treaWorkSpace/Qlib/qlib/data/data.py)
3. [qlib instrument filter — `SeriesDFilter.filter_main` and date clamping](file:///f:/treaWorkSpace/Qlib/qlib/data/filter.py)
4. [qlib initialization — `init` and `auto_init` with `skip_if_reg`](file:///f:/treaWorkSpace/Qlib/qlib/__init__.py)
5. [qlib record templates — `SignalRecord`, `SigAnaRecord`, `PortAnaRecord`, `ACRecordTemp`](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py)
6. [qlib dataset processors — `ProcessInf`, `Fillna`, `ZScoreNorm`, `CSZScoreNorm`](file:///f:/treaWorkSpace/Qlib/qlib/data/dataset/processor.py)
7. [qlib `Alpha158` handler and `check_transform_proc`](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/handler.py)
8. [Workflow under audit](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py)
9. [Fundamental fields, capitalisation filter and label definition](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin.py)
10. [Rolling fundamental feature generator](file:///f:/treaWorkSpace/Qlib/qsc_predict/alpha158_fin_rolling.py)
11. [Qlib documentation — data and workflow components](https://qlib.readthedocs.io/en/latest/component/data.html)
12. [China stamp duty reduction on securities transactions, effective 28 August 2023](https://www.gov.cn/zhengce/zhengceku/202308/content_6900744.htm)
