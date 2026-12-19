# Benchmarks in `qsc_predict`: backtest index, evaluation metrics, and comparison baselines

## Executive Summary

In `qsc_predict` the word "benchmark" has three distinct meanings. The market benchmark used by every backtest is `SH000300` (the CSI 300 price index), hard-coded as `DEFAULT_BENCHMARK = "SH000300"` in [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py), and all `excess_return_*` metrics are portfolio return minus this index's return. The benchmark is not exposed on the command line and is not written into any run manifest, so every run relies on the code default. Separately, the research log records deliberately matched comparison runs (groups A to D and the backtest parameter sweep) that act as experimental baselines, with the current workflow defaults corresponding to the `r10_k100_d50` configuration (10-day rebalance, topk 100, n_drop 50; net excess 7.12%, t_net 1.52). One caveat matters: all recent runs use the `csi500` universe while measuring excess return against `SH000300`, so "excess" is relative to CSI 300, not CSI 500.

## Background and context

The folder is a Qlib-based A-share research pipeline that augments Alpha158 with five custom valuation factors (`pe_ttm`, `pb`, `circ_mv`, `ps_ttm`, `main_margin_q`) and runs walk-forward training over ten annual windows (w00 tests 2016 through w09 tests 2025, 4-year train / 1-year valid / 1-year test). Because the workflow produces excess-return columns per window, the benchmark identity determines the meaning of the headline performance numbers.

## 1. Market benchmark index used by the backtests

The single market benchmark is `SH000300`. It is defined at [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py) line 176-177 with the comment "benchmark used by the backtest of each window", passed into `RollingRunner.__init__(..., benchmark: str = DEFAULT_BENCHMARK)` at line 506, stored as `self.benchmark` at line 550, and injected into the `PortAnaRecord` configuration at lines 923-930 as `"backtest": {"start_time": ..., "end_time": ..., "account": DEFAULT_ACCOUNT, "benchmark": self.benchmark, "exchange_kwargs": ...}` (line 927). The initial capital is `DEFAULT_ACCOUNT = 100,000,000` (line 180).

There is no `--benchmark` argparse flag; the `main()` argument parser around line 1130 only exposes handler, provider, instruments, topk, n-drop, rebalance-days, label-days, neutralize and blend options. A caller using the Python API can override `benchmark=` in `RollingRunner`, but any CLI invocation always uses `SH000300`. No run manifest records the field (verified by searching `runs/`), so historical runs can only be attributed to `SH000300` through the code default.

The benchmark data is available in the dataset actually used by the workflow: the default provider is `~/.qlib/qlib_data/cn_data_fin` (line 145), and `C:\Users\25441\.qlib\qlib_data\cn_data_fin\features\sh000300\` contains `close.day.bin`, `open.day.bin`, `change.day.bin`, `factor.day.bin` and the other standard fields, hard-linked from `cn_data` by [sync_provider.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/sync_provider.py).

Only `qsc_predict/workflow_alpha158_fin_rolling.py` references a benchmark; `strategy.py`, `blend.py`, `neutralize.py`, `processors.py`, `alpha158_fin.py`, `alpha158_fin_rolling.py` and `sync_provider.py` contain no benchmark-related code.

## 2. How qlib consumes the benchmark and what it produces

`PortAnaRecord` in [qlib/workflow/record_temp.py](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py) (class at line 365, its own default `"benchmark": "SH000300"` at line 417) forwards the `backtest` dict to the simulator executor (`normal_backtest`, lines 495-497). `create_account_instance` in [qlib/backtest/__init__.py](file:///f:/treaWorkSpace/Qlib/qlib/backtest/__init__.py) (lines 165-173) builds the benchmark config, and `Report.init_bench` in [qlib/backtest/report.py](file:///f:/treaWorkSpace/Qlib/qlib/backtest/report.py) (lines 48-65) loads the `SH000300` price series from the active provider and turns its daily change into the `bench` column. `PortAnaRecord.generate` then computes (lines 512-519) `excess_return_without_cost = risk_analysis(return - bench)` and `excess_return_with_cost = risk_analysis(return - bench - cost)`.

Consequently the metrics CSV of each run carries, per window, the columns `1day.excess_return_without_cost.{annualized_return, information_ratio, max_drawdown, mean, std}` and `1day.excess_return_with_cost.{...}` (header at [`metrics_20261216-182812.csv`](file:///f:/treaWorkSpace/Qlib/qsc_predict/runs/exp_B/run_20261216-182812/metrics_20261216-182812.csv) line 1). In the workspace's own analysis (`plan.md` §14.3, §14.7), "gross mean" is the annualized `excess_return_without_cost`, "net mean" is the annualized `excess_return_with_cost`, "cost" is gross minus net, and `t_net` is the t-statistic of the ten per-window net excess returns. Signal-quality benchmark metrics reported alongside are `IC`, `ICIR`, `Rank IC`, `Rank ICIR`, `l2.train`, `l2.valid`, plus blend diagnostics `blend_weight`, `price_valid_ic`, `fundamental_valid_ic`.

For the currently recommended setup, `exp_B` (10 windows, `csi500`), the per-window annualized excess over `SH000300` (gross / net) is: w00 32.79% / 31.71%, w01 -19.19% / -20.29%, w02 -7.90% / -9.00%, w03 -8.21% / -9.29%, w04 5.94% / 4.83%, w05 32.48% / 31.37%, w06 22.12% / 21.11%, w07 2.64% / 1.71%, w08 3.34% / 2.45%, w09 9.38% / 8.39%; the mean is 7.34% gross and 6.30% net.

## 3. Comparison baselines used as experimental benchmarks

The experiment log in [plan.md](file:///f:/treaWorkSpace/Qlib/qsc_predict/plan.md) also uses "baseline" in the benchmarking sense. Four matched ten-window groups (same model seed, no `circ_mv` filter, `csi500`) were compared (§14.3, summarized in [single_factor_comparison.csv](file:///f:/treaWorkSpace/Qlib/qsc_predict/runs/single_factor_comparison.csv)):

| Group | Run directory | Label | Rebalance / topk | IC | Rank IC | Gross mean | Net mean | t_net | Cost (pp) | Positive windows |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | `runs/blend_fund/run_20261216-163314` | 5d | 5d / 50 | 0.0298 | 0.0431 | 9.06% | 5.27% | 0.98 | 3.79 | 5/10 |
| B | `runs/exp_B/run_20261216-182812` | 5d | 20d / 100 | 0.0298 | 0.0431 | 7.34% | 6.30% | 1.15 | 1.04 | 7/10 |
| C | `runs/exp_C/run_20261216-173238` | 20d | 20d / 100 | 0.0304 | 0.0482 | 7.83% | 6.86% | 1.14 | 0.98 | 7/10 |
| D | `runs/exp_D/run_20261216-192449` | dual 5d + 20d | 20d / 100 | 0.0248 | 0.0403 | 6.17% | 5.17% | 0.90 | 1.00 | 6/10 |

The earlier `runs/baseline/run_20261214-210726` (`csi500`, 5-day rebalance, topk 50, n_drop 25, neutralize none) serves as the pre-blend reference: mean IC 0.0266, Rank IC 0.0354, gross 10.64%, net 7.02%, net t 1.37, and `corr(IC, net)` -0.21 (plan.md §12.2, §13.2). The neutralisation experiment (`runs/neutralize/run_20261215-105519`) was benchmarked against it and rejected (net 7.02% to 5.04%, paired t = -0.89, 6/10 wins). A backtest-only parameter sweep reusing group B's saved predictions (§14.7, 10 configs x 10 windows) selected `r10_k100_d50` (10-day rebalance, topk 100, n_drop 50) as the new default: gross mean 9.05%, net mean 7.12%, net median 4.26%, window volatility 14.8%, t_net 1.52, cost 1.93 pp; these values are now the code defaults at [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py) lines 187-200.

Other run artifacts such as `runs/smoke`, `runs/_speedcheck`, `runs/_blendcheck`, `runs/single_pe_ttm`, `runs/single_pb` are single-window diagnostics or factor checks, not benchmarks.

## 4. Caveats

The `csi500` universe versus `SH000300` benchmark mismatch is the most important interpretive caveat: every "excess return" in the latest runs (baseline, neutralize, blend_fund, exp_B/C/D) is measured against the CSI 300 index even though the portfolio selects from CSI 500 constituents. The older `runs/run_20261213-185602` decay study used the `csi300` universe, where the benchmark matches the universe. Since the benchmark is neither persisted in manifests nor exposed via CLI, an audit of historical runs must rely on the code default. All benchmark-relative return figures also depend on the `cn_data_fin` mirror retaining the hard-linked `sh000300` price bins, which `sync_provider.py` preserves across price updates.

## Conclusion

In `qsc_predict`, the benchmark is `SH000300` (CSI 300), defined as `DEFAULT_BENCHMARK` in `workflow_alpha158_fin_rolling.py` and passed to Qlib's `PortAnaRecord`; Qlib subtracts its daily return from the portfolio return to produce the gross and net excess-return columns reported per window (the current default `r10_k100_d50` shows 7.12% mean net excess, t_net 1.52 over ten windows). The experimental benchmarks are the matched comparison runs in `qsc_predict/runs/` (baseline `run_20261214-210726`, groups A to D, and the parameter sweep), summarized in `plan.md` §14 and `runs/single_factor_comparison.csv`. Because the runs trade a `csi500` universe against an `SH000300` benchmark and do not serialize the benchmark into manifests, any comparison should state that excess returns are relative to CSI 300.

## References

1. [workflow_alpha158_fin_rolling.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py)
2. [plan.md](file:///f:/treaWorkSpace/Qlib/qsc_predict/plan.md)
3. [single_factor_comparison.csv](file:///f:/treaWorkSpace/Qlib/qsc_predict/runs/single_factor_comparison.csv)
4. [qlib/workflow/record_temp.py](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py)
5. [qlib/backtest/__init__.py](file:///f:/treaWorkSpace/Qlib/qlib/backtest/__init__.py)
6. [qlib/backtest/report.py](file:///f:/treaWorkSpace/Qlib/qlib/backtest/report.py)
7. [sync_provider.py](file:///f:/treaWorkSpace/Qlib/qsc_predict/sync_provider.py)
8. [metrics_20261216-182812.csv (exp_B)](file:///f:/treaWorkSpace/Qlib/qsc_predict/runs/exp_B/run_20261216-182812/metrics_20261216-182812.csv)
9. [manifest_20261214-210726.json (baseline)](file:///f:/treaWorkSpace/Qlib/qsc_predict/runs/baseline/run_20261214-210726/manifest_20261214-210726.json)
