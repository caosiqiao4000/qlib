# Research Plan: Correctness Audit of `qsc_predict/workflow_alpha158_fin_rolling.py`

## Objective

Determine whether every processing stage of the walk-forward training workflow in
`f:/treaWorkSpace/Qlib/qsc_predict/workflow_alpha158_fin_rolling.py` is correct: window
construction, per-window handler fit (no leakage), universe filtering, model training,
signal/portfolio records, artifact retention, and CLI behaviour. Report concrete defects
with file/line evidence, plus verification gaps.

## Query Type

Depth-first (single artifact, many independent correctness dimensions) with a
breadth-first data-availability branch. Evidence must come from (a) the local qlib source
at `f:/treaWorkSpace/Qlib/qlib`, (b) the local dataset at `~/.qlib/qlib_data/cn_data`,
and (c) an actual runtime probe, not from assumptions.

## Preconditions discovered

- The IDE file reader returned a stale 511-line copy; the on-disk file is 630 lines
  (refactored, uses `auto_init`, `logger`, `cached_property`, 460-day lookback,
  qlib default costs). All line references must come from the on-disk content.
- Interpreter: `D:\ProgramData\miniconda3\envs\qlib\python.exe`
  (qlib 0.9.9.dev15, Python 3.12.15, numpy 2.5.4, pandas 3.1.0, lightgbm 4.7.0).

## Verification Matrix

| # | Stage | Check | Method |
|---|-------|-------|--------|
| 1 | `build_rolling_windows` | contiguous, non-overlapping, last window fits `end_time` | run function, inspect output |
| 2 | Handler construction | `filter_pipe` reaches `QlibDataLoader`, processors fitted on train only | read `qlib/data/dataset/loader.py`, `qlib/contrib/data/handler.py`, `check_transform_proc` |
| 3 | Lookback / warm-up | is `lookback_days=460` necessary given qlib auto-extension? | read `LocalExpressionProvider.expression`, probe `Mean($pe_ttm,300)` on a short window |
| 4 | Universe filter | `$circ_mv >= 8e9` fires per date; NaN market cap excluded | probe `D.list_instruments` with/without filter |
| 5 | Model | `LGBModel.fit` uses `DK_L` (learn processors) and predict uses `DK_I` | read `qlib/contrib/model/gbdt.py` |
| 6 | Records | `SignalRecord/SigAnaRecord/PortAnaRecord` signatures, `pred.pkl` reload after `R.end` | read `record_temp.py`, `workflow/__init__.py`, `recorder.py`, `pickle_utils.py` |
| 7 | Backtest | `SH000300` exists over each test span; cost/limit model sane | probe `D.features` on `SH000300` |
| 8 | Artifacts | metrics/manifest/errors written; partial artifacts removed; `prune_runs` ordering | read code + runtime smoke |
| 9 | End-to-end | one short window through `RollingRunner.run()` completes and yields IC | `.local_bin/smoke_rolling_window.py` |

## Execution

1. Local source verification (lead, in progress): all qlib call signatures and semantics.
2. Data probe (lead): `.local_bin/audit_rolling_data.py` — calendar, instrument coverage,
   fundamental coverage, filter effect, expression parsing, feature count.
3. Independent static review (research_subagent): read the 630-line on-disk file and the
   handler modules, list defects/risks with evidence; no edits.
4. End-to-end smoke run (lead): `RollingRunner` with `csi300`, one ~1-year window,
   `num_boost_round=20`, temp output root, `keep_runs=2`.
5. WeChat Official Account search (`wechat-article-search` skill) to sanity-check the
   A-share cost model (commission + stamp duty + slippage) that `open_cost=0.0005` /
   `close_cost=0.0015` implies, and the convention for 5-day forward-return labels in
   multi-factor A-share research. Time range: latest 12 months; keywords
   `A股 交易成本 佣金 印花税`, `多因子 标签 未来N日收益`.
6. Synthesis: merge static findings, runtime evidence, and market-convention notes into
   `research_report_alpha158_fin_rolling_audit.md`.

## Combination / Analysis Rules

- Code semantics win over docstrings: any docstring claim contradicted by the runtime
  probe is reported as a documentation defect, not accepted at face value.
- A stage is "correct" only if both the static reading and (where feasible) a runtime
  observation agree; otherwise it is reported as a risk with the missing evidence named.
- External (WeChat) sources are used only for market-convention judgements (costs,
  label horizon), never for framework semantics.

## Out of Scope

Changing any code. This is a verification-only engagement.
