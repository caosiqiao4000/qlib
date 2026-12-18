# Research plan: what "benchmarks" means in qsc_predict

## Query breakdown
- User attached `f:\treaWorkSpace\Qlib\qsc_predict` and asked "What is the benchmarks".
- Interpretation: identify (a) the market benchmark index used by the backtests, (b) the baseline / comparison experiments that act as benchmarks, and (c) the benchmark-relative metrics reported per window.
- Query type: straightforward, local codebase fact-finding and verification. No external web or WeChat article retrieval is needed; the `wechat-article-search` skill is intentionally not used because every fact lives in the local repository and qlib source.

## Steps
1. Read `qsc_predict/plan.md` for the experiment history and comparisons (§10-§15).
2. Trace `benchmark` through `qsc_predict/workflow_alpha158_fin_rolling.py`: constant, constructor argument, PortAnaRecord config; check whether argparse exposes it.
3. Confirm how qlib consumes `backtest.benchmark` (`qlib/workflow/record_temp.py::PortAnaRecord`, `qlib/backtest/__init__.py`, `qlib/backtest/report.py`) and what excess-return columns mean.
4. Confirm `sh000300` exists in the default provider `~/.qlib/qlib_data/cn_data_fin`.
5. Catalog runs in `qsc_predict/runs/` (baseline, blend_fund, exp_B/C/D, neutralize, sweep) and their manifests/metrics; verify whether the benchmark is serialized into manifests.
6. Write the report to `research_report_qsc_predict_benchmarks.md` in the workspace root.
