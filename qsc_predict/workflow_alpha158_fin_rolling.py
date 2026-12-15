#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.
"""Walk-forward (rolling) training workflow for ``Alpha158FinRolling``.

``examples/workflow_by_code.py`` trains one model once over a fixed train/valid/test
split.  This module keeps the same building blocks -- ``qlib.init``, a handler, a
``DatasetH``, ``init_instance_by_config`` and the ``R.start`` recorder templates -- but
repeats them over a sequence of rolling windows and keeps the artefacts on disk:

    window 0   train 2021-2022   valid 2023   test 2024
    window 1   train 2022-2023   valid 2024   test 2025
    window 2   train 2023-2024   valid 2025   test 2026

Design notes
------------
* **One handler per window.**  ``Alpha158FinRolling`` is rebuilt for every window so that
  ``ProcessInf`` / ``ZScoreNorm`` / ``Fillna`` are fitted on that window's train span only;
  a single handler fitted once would leak later history into the earlier windows.
* **Lookback.**  ``start_time`` is pulled back by ``lookback_days`` (default 460 calendar
  days, i.e. ~305 trading days) so the 300-day fundamental windows and the 60-day price
  windows are warm on the first train date instead of being NaN.
* **Universe.**  ``circ_mv >= 8e9`` comes from ``Alpha158Fin``; it is evaluated per window
  on that window's span, which is also the point-in-time correct behaviour.  The filter is
  built with :func:`qsc_predict.alpha158_fin.circ_mv_filter` instead of re-spelling the
  expression here, so the threshold and the "missing market cap is excluded" rule can only
  be defined once.
* **Neutralisation.**  ``learn_processors`` residualise the label against ``log(circ_mv)``
  and 申万 level-1 industry on the train span (``neutralize="size+industry"``), so the model
  is fitted on the part of the forward return that size and industry do not explain.  The
  test span keeps the raw return, so IC and the backtest stay comparable with runs that set
  ``neutralize="none"``.
* **Artefacts.**  Every invocation writes ``qsc_predict/runs/run_<YYYYmmdd-HHMMSS>/``
  containing ``manifest_<id>.json``, ``metrics_<id>.csv`` and per-window ``pred_*.csv`` /
  ``model_*.pkl``.  ``prune_runs`` keeps only the newest ``keep_runs`` directories, which
  is the retention policy: old runs are rotated out instead of accumulating forever.
  A window that raises writes its full traceback to ``errors_<id>.log`` instead of into a
  CSV cell, and its partially written ``pred_*`` / ``model_*`` artefacts are removed.
* **Logging.**  Progress goes through :mod:`qlib.log` (``--log-level``), while the final
  metrics table is still printed as plain CLI output.

Usage::

    from qsc_predict.workflow_alpha158_fin_rolling import build_rolling_windows, RollingRunner

    runner = RollingRunner(
        windows=build_rolling_windows("2021-01-01", "2026-12-11",
                                      train_years=2, valid_years=1, test_years=1,
                                      step_years=1),
        model_kwargs={"num_boost_round": 200},
        keep_runs=12,
    )
    metrics, run_dir, removed = runner.run()

or from the command line::

    python qsc_predict/workflow_alpha158_fin_rolling.py --start-time 2011-01-01 \
        --train-years 4 --step-years 1 --keep-runs 12 --run-group baseline

Runs land in ``runs/run_<id>/`` by default.  ``--output-root PATH`` and ``--run-group
NAME`` (shorthand for ``--output-root runs/NAME``) let independent experiments live in
separate roots; retention is applied per root, so smoke tests cannot prune a baseline.

``PROVIDER_URI`` in the environment overrides the default dataset location, matching the
convention of ``examples/benchmarks_dynamic/baseline/rolling_benchmark.py``.
"""

import argparse
import json
import logging
import os
import pickle
import shutil
import sys
import traceback
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# MLflow 3.12+ disables the local file-store backend by default; the workflow uses the
# default file-store tracking URI, so opt back in (same as examples/workflow_by_code.py).
# This must stay above the qlib imports: qlib.workflow imports mlflow at import time.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

#: directory containing this module (``qsc_predict``)
DIRNAME = Path(__file__).absolute().resolve().parent
REPO_ROOT = DIRNAME.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from qlib import auto_init
from qlib.constant import REG_CN
from qlib.data.dataset import DatasetH
from qlib.log import get_module_logger
from qlib.utils import flatten_dict, init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import PortAnaRecord, SigAnaRecord, SignalRecord
from qsc_predict.alpha158_fin import MIN_CIRC_MV, circ_mv_filter
from qsc_predict.alpha158_fin_rolling import Alpha158FinRolling

__all__ = [
    "RollingWindow",
    "RollingRunner",
    "build_rolling_windows",
    "prune_runs",
    "resolve_output_root",
    "main",
]

logger = get_module_logger("qsc_predict.rolling")

#: where the local qlib dataset lives; ``PROVIDER_URI`` wins when it is exported.
#: ``cn_data_fin`` is the private mirror built by ``qsc_predict/sync_provider.py``: it
#: follows the official prices but owns the dumped fundamentals, so the daily price
#: update (which replaces ``cn_data`` wholesale) no longer wipes ``circ_mv`` / ``pe_ttm``.
DEFAULT_PROVIDER_URI = os.environ.get("PROVIDER_URI") or "~/.qlib/qlib_data/cn_data_fin"

#: root directory holding one ``run_<timestamp>`` folder per invocation
DEFAULT_OUTPUT_ROOT = DIRNAME / "runs"

#: how many ``run_*`` directories to retain. Smoke tests and full 10-window runs share
#: this quota, so a small value silently deletes the baselines a single-window test is
#: being compared against.
DEFAULT_KEEP_RUNS = 12

#: universe by default. ``csi300`` leaves ~250 names after the ``circ_mv`` floor, so
#: ``topk=50`` would select the top fifth of a very narrow pool; ``csi500`` roughly
#: doubles it. Must stay a *string*: qlib only applies ``filter_pipe`` to a string
#: universe, and an explicit symbol list would silently bypass the market-cap floor.
DEFAULT_INSTRUMENTS = "csi500"

#: prefix of a run directory; the timestamp follows so names sort chronologically
RUN_PREFIX = "run_"
RUN_ID_FORMAT = "%Y%m%d-%H%M%S"
METRICS_PREFIX = "metrics_"
MANIFEST_PREFIX = "manifest_"
ERROR_LOG_PREFIX = "errors_"

#: benchmark used by the backtest of each window
DEFAULT_BENCHMARK = "SH000300"

#: initial capital of every window's backtest
DEFAULT_ACCOUNT = 100_000_000

#: calendar days pulled back before ``train_start`` so rolling features are warm.
#: 300 trading days (the longest fundamental window) is ~460 calendar days; 400 was short
#: and left the first ~33 train days of the 300-day features NaN.
DEFAULT_LOOKBACK_DAYS = 460

#: portfolio construction defaults of the backtest
DEFAULT_TOPK = 50
#: n_drop counts names sold per decision and qlib assumes a daily decision, so it scales
#: with the cadence. Measured on 10 rolling windows: (5 days, 25) beats the daily
#: baseline in 7/10 windows (+2.68 pp mean), (5 days, 5) loses (-2.60 pp).
DEFAULT_N_DROP = 25

#: trading days between rebalances, matching the 5-day label
DEFAULT_REBALANCE_DAYS = 5

#: skip names that are suspended or limit-locked when picking the rebalance basket.
#: With a 5-day cadence a blocked sell can only be retried on the next rebalance, so a
#: stuck position costs up to 10 trading days instead of 2 under a daily cadence.
DEFAULT_ONLY_TRADABLE = True

#: exposures regressed out of the label before training.  The 10-window baseline showed the
#: model was mostly trading style rather than alpha: corr(prediction, log(circ_mv)) rose to
#: 0.19 and corr(IC, net excess) went negative (-0.21) while IC stayed flat.  ``"none"``
#: restores the raw forward return.  ``"industry"`` needs
#: ``python qsc_predict/AkShareObtainFinacialData.py industry`` to have run.
DEFAULT_NEUTRALIZE = "size+industry"
NEUTRALIZE_CHOICES = ("none", "size", "industry", "size+industry")

#: columns printed by ``main`` after a run
DISPLAY_METRICS = ("window", "status", "IC", "ICIR", "Rank IC", "Rank ICIR")

#: default LightGBM settings, matching the GBDT task of examples/workflow_by_code.py
DEFAULT_MODEL_CONFIG = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 63,
        "num_threads": 8,
        "num_boost_round": 200,
        "early_stopping_rounds": 50,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "seed": 42,
    },
}

#: cost model used by every window's backtest
DEFAULT_EXCHANGE_KWARGS = {
    "freq": "day",
    "limit_threshold": 0.095,
    "deal_price": "close",
    "open_cost": 0.0005,
    "close_cost": 0.0015,
    "min_cost": 5,
}


@dataclass
class RollingWindow:
    """One train/valid/test split of a walk-forward run."""

    index: int
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str

    @property
    def name(self) -> str:
        """Stable, filesystem-safe and chronologically sortable identifier."""
        return f"w{self.index:02d}_{self.train_start[:4]}_{self.test_end[:4]}"

    @property
    def segments(self) -> Dict[str, tuple]:
        """Segments in the format ``DatasetH`` expects."""
        return {
            "train": (self.train_start, self.train_end),
            "valid": (self.valid_start, self.valid_end),
            "test": (self.test_start, self.test_end),
        }

    @cached_property
    def train_start_ts(self) -> pd.Timestamp:
        """``train_start`` parsed once; ``pd.Timestamp`` is re-used for the lookback."""
        return pd.Timestamp(self.train_start)

    def describe(self) -> str:
        """One-line human readable summary, shared by the CLI and the run log."""
        return (
            f"{self.name} train {self.train_start}~{self.train_end} "
            f"valid {self.valid_start}~{self.valid_end} "
            f"test {self.test_start}~{self.test_end}"
        )


def build_rolling_windows(
    start_time: str,
    end_time: str,
    train_years: int = 4,
    valid_years: int = 1,
    test_years: int = 1,
    step_years: int = 1,
) -> List[RollingWindow]:
    """Lay out consecutive train/valid/test windows covering ``[start_time, end_time]``.

    The first window starts at ``start_time``; each subsequent one moves forward by
    ``step_years``.  Windows are emitted only while the whole test span still ends on or
    before ``end_time``, so the last window is never truncated.
    """
    if train_years < 1 or valid_years < 1 or test_years < 1 or step_years < 1:
        raise ValueError("train_years, valid_years, test_years and step_years must be >= 1")

    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    if start >= end:
        raise ValueError(f"start_time must be before end_time: {start_time} >= {end_time}")

    span = train_years + valid_years + test_years
    windows: List[RollingWindow] = []
    cursor = start
    index = 0
    while True:
        test_end = cursor + pd.DateOffset(years=span) - pd.Timedelta(days=1)
        if test_end > end:
            break
        train_end = cursor + pd.DateOffset(years=train_years) - pd.Timedelta(days=1)
        valid_start = train_end + pd.Timedelta(days=1)
        valid_end = cursor + pd.DateOffset(years=train_years + valid_years) - pd.Timedelta(days=1)
        test_start = valid_end + pd.Timedelta(days=1)
        windows.append(
            RollingWindow(
                index=index,
                train_start=cursor.strftime("%Y-%m-%d"),
                train_end=train_end.strftime("%Y-%m-%d"),
                valid_start=valid_start.strftime("%Y-%m-%d"),
                valid_end=valid_end.strftime("%Y-%m-%d"),
                test_start=test_start.strftime("%Y-%m-%d"),
                test_end=test_end.strftime("%Y-%m-%d"),
            )
        )
        index += 1
        cursor = cursor + pd.DateOffset(years=step_years)

    if not windows:
        raise ValueError(
            f"no complete rolling window fits in [{start_time}, {end_time}]; "
            f"each window needs {span} years"
        )
    return windows


def prune_runs(output_root: Union[str, Path], keep: int = DEFAULT_KEEP_RUNS) -> List[Path]:
    """Delete all but the newest ``keep`` ``run_*`` directories under ``output_root``.

    Names sort chronologically (``run_YYYYmmdd-HHMMSS``), so no mtime is needed.  Returns
    the removed paths; failures are collected and raised together after the sweep so one
    locked directory cannot silently defeat the retention policy.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep!r}")

    root = Path(output_root)
    if not root.is_dir():
        return []

    runs = sorted((p for p in root.glob(RUN_PREFIX + "*") if p.is_dir()), key=lambda p: p.name)
    doomed = runs[:-keep] if keep < len(runs) else []
    removed: List[Path] = []
    errors: List[str] = []
    for path in doomed:
        try:
            shutil.rmtree(str(path))
            removed.append(path)
        except OSError as exc:  # pragma: no cover - depends on the filesystem
            errors.append(f"{path}: {exc}")
    if removed:
        logger.info("pruned %d run(s): %s", len(removed), ", ".join(p.name for p in removed))
    if errors:
        raise RuntimeError("failed to prune old runs:\n" + "\n".join(errors))
    return removed


def configure_logging(level: str = "INFO") -> None:
    """Send progress to stderr with a timestamp; ``main`` exposes this as ``--log-level``."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=numeric, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.setLevel(numeric)


def resolve_output_root(output_root: Optional[Union[str, Path]] = None, run_group: Optional[str] = None) -> Path:
    """Resolve where ``run_*`` folders live.

    ``output_root`` wins when given, so an absolute path stays possible; otherwise
    ``run_group`` nests under :data:`DEFAULT_OUTPUT_ROOT`.  Retention is per output root,
    which is the point of grouping: a baseline in ``runs/baseline`` is never pruned by
    smoke tests in ``runs/``.
    """
    if output_root:
        return Path(output_root)
    if run_group:
        # a group must stay a single path component, otherwise "runs/../../x" would write
        # outside the workspace and the retention sweep would follow it
        if Path(run_group).name != run_group or run_group in (".", ".."):
            raise ValueError(f"run_group must be a single directory name, got {run_group!r}")
        return DEFAULT_OUTPUT_ROOT / run_group
    return Path(DEFAULT_OUTPUT_ROOT)


class RollingRunner:
    """Retrain ``Alpha158FinRolling`` once per rolling window and keep the artefacts.

    Parameters
    ----------
    windows : sequence of RollingWindow
        Windows produced by :func:`build_rolling_windows`.
    provider_uri : str
        qlib dataset directory passed to ``qlib.init``.
    output_root : path-like
        Directory holding ``run_<timestamp>`` folders.
    keep_runs : int
        Retention policy: after a successful run only the newest ``keep_runs`` folders stay.
    handler_kwargs : dict
        Overrides for the ``Alpha158FinRolling`` constructor (``instruments``,
        ``windows``, ``include``, ``min_circ_mv``, ``filter_pipe``, processors, ...).
        ``start_time`` / ``end_time`` / ``fit_*`` are always derived from the window.
    model_kwargs : dict
        Overrides merged into the LightGBM kwargs.
    topk, n_drop : int
        Portfolio construction of the backtest.
    rebalance_days : int
        Trading days between rebalances; defaults to the 5-day label horizon.
    only_tradable : bool
        Skip suspended / limit-locked names when picking the rebalance basket.
    neutralize : str
        Exposures regressed out of the label on the train span (``"none"``, ``"size"``,
        ``"industry"`` or ``"size+industry"``).  Ignored when ``handler_kwargs`` already
        carries ``learn_processors``.
    lookback_days : int
        Calendar days pulled back before ``train_start`` so rolling features are warm.
    log_level : str
        Logging level handed to ``qlib.init`` so ``--log-level DEBUG`` really takes effect.
    """

    def __init__(
        self,
        windows: Sequence[RollingWindow],
        provider_uri: str = DEFAULT_PROVIDER_URI,
        output_root: Union[str, Path] = DEFAULT_OUTPUT_ROOT,
        keep_runs: int = DEFAULT_KEEP_RUNS,
        handler_kwargs: Optional[dict] = None,
        model_kwargs: Optional[dict] = None,
        topk: int = DEFAULT_TOPK,
        n_drop: int = DEFAULT_N_DROP,
        rebalance_days: int = DEFAULT_REBALANCE_DAYS,
        only_tradable: bool = DEFAULT_ONLY_TRADABLE,
        neutralize: str = DEFAULT_NEUTRALIZE,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
        benchmark: str = DEFAULT_BENCHMARK,
        exchange_kwargs: Optional[dict] = None,
        log_level: str = "INFO",
    ):
        if not windows:
            raise ValueError("windows must not be empty")
        if keep_runs < 1:
            raise ValueError(f"keep_runs must be >= 1, got {keep_runs!r}")
        if topk < 1:
            raise ValueError(f"topk must be >= 1, got {topk!r}")
        if n_drop < 0:
            raise ValueError(f"n_drop must be >= 0, got {n_drop!r}")
        if rebalance_days < 1:
            raise ValueError(f"rebalance_days must be >= 1, got {rebalance_days!r}")
        if lookback_days < 0:
            raise ValueError(f"lookback_days must be >= 0, got {lookback_days!r}")
        if neutralize not in NEUTRALIZE_CHOICES:
            raise ValueError(f"neutralize must be one of {NEUTRALIZE_CHOICES}, got {neutralize!r}")

        self.windows = list(windows)
        self.provider_uri = provider_uri
        self.output_root = Path(output_root)
        self.keep_runs = keep_runs
        self.handler_kwargs = dict(handler_kwargs or {})
        self.model_kwargs = dict(model_kwargs or {})
        self.topk = topk
        self.n_drop = n_drop
        self.rebalance_days = rebalance_days
        self.only_tradable = only_tradable
        self.neutralize = neutralize
        self.lookback_days = lookback_days
        self.benchmark = benchmark
        # merge instead of replace, so a caller overriding one cost keeps the other defaults
        self.exchange_kwargs = {**DEFAULT_EXCHANGE_KWARGS, **dict(exchange_kwargs or {})}
        self.log_level = log_level
        # the model config is identical for every window: build the template once and only
        # deep-copy it per window (the previous json.dumps/json.loads round-trip did the same
        # thing far more slowly)
        self._model_config = deepcopy(DEFAULT_MODEL_CONFIG)
        self._model_config["kwargs"].update(self.model_kwargs)

    # ---------------------------------------------------------------- window pieces
    def lookback_start(self, window: RollingWindow) -> str:
        """First date loaded for ``window``: ``train_start`` minus ``lookback_days``."""
        return (window.train_start_ts - pd.Timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")

    def build_handler(self, window: RollingWindow):
        """A handler whose preprocessing is fitted on this window's train span only."""
        data_start = self.lookback_start(window)
        kwargs = dict(self.handler_kwargs)

        # ``min_circ_mv`` is consumed here: Alpha158Fin turns it into the filter config, and
        # reusing circ_mv_filter keeps the threshold and the NaN rule in one place.  Only a
        # string universe ("all", "csi300", ...) can carry the filter -- qlib ignores
        # filter_pipe for a symbol list and ignores it for a dict config (warning in both
        # cases), so injecting it there would either do nothing or just add noise.
        min_circ_mv = kwargs.pop("min_circ_mv", MIN_CIRC_MV)
        if isinstance(kwargs.get("instruments", "csi300"), str):
            kwargs.setdefault(
                "filter_pipe",
                [circ_mv_filter(min_circ_mv, fstart_time=data_start, fend_time=window.test_end)],
            )
        kwargs.setdefault(
            "infer_processors",
            [
                {"class": "ProcessInf", "kwargs": {}},
                {
                    "class": "ZScoreNorm",
                    "kwargs": {
                        "fit_start_time": window.train_start,
                        "fit_end_time": window.train_end,
                        "fields_group": "feature",
                    },
                },
                {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
            ],
        )
        kwargs.setdefault("learn_processors", self.build_learn_processors())
        kwargs.update(
            {
                "start_time": data_start,
                "end_time": window.test_end,
                "fit_start_time": window.train_start,
                "fit_end_time": window.train_end,
            }
        )
        return Alpha158FinRolling(**kwargs)

    def build_learn_processors(self) -> List[dict]:
        """Label pipeline of the train span: drop NaN, neutralise, then cross-sectionally scale.

        Neutralising before ``CSZScoreNorm`` matters: the residual is what gets standardised,
        otherwise a style-heavy label would be re-inflated by the normalisation step.
        """
        processors: List[dict] = [{"class": "DropnaLabel"}]
        if self.neutralize != "none":
            processors.append(
                {
                    "class": "CSNeutralize",
                    "module_path": "qsc_predict.neutralize",
                    "kwargs": {"fields_group": "label", "mode": self.neutralize},
                }
            )
        processors.append({"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}})
        return processors

    def build_model(self):
        """A fresh, untrained model; LightGBM's RNG state must not leak between windows."""
        return init_instance_by_config(deepcopy(self._model_config))

    def build_port_analysis_config(self, window: RollingWindow, model, dataset) -> dict:
        """The ``PortAnaRecord`` config, with the backtest pinned to the test span."""
        return {
            "executor": {
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            "strategy": {
                # periodic variant: the 5-day label needs a matching cadence
                "class": "PeriodicTopkDropoutStrategy",
                "module_path": "qsc_predict.strategy",
                "kwargs": {
                    "signal": (model, dataset),
                    "topk": self.topk,
                    "n_drop": self.n_drop,
                    "rebalance_days": self.rebalance_days,
                    "only_tradable": self.only_tradable,
                },
            },
            "backtest": {
                "start_time": window.test_start,
                "end_time": window.test_end,
                "account": DEFAULT_ACCOUNT,
                "benchmark": self.benchmark,
                "exchange_kwargs": dict(self.exchange_kwargs),
            },
        }

    # ------------------------------------------------------------------- execution
    def run(self) -> Tuple[pd.DataFrame, Path, List[Path]]:
        """Run every window, write the artefacts and apply the retention policy.

        Returns ``(metrics_df, run_dir, removed_run_dirs)``.  A failing window does not
        abort the run -- it is recorded with ``status="failed"`` and its traceback -- but
        if every window fails a ``RuntimeError`` is raised so callers never mistake an
        empty result for success.
        """
        run_id = datetime.now().strftime(RUN_ID_FORMAT)
        run_dir = self.output_root / (RUN_PREFIX + run_id)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"cannot create run directory {run_dir}: {exc}") from exc

        try:
            # auto_init skips re-initialisation when qlib is already registered, which
            # matters when this module is imported from a notebook that already ran
            # qlib.init; DIRNAME is passed so an unrelated ./config.yaml cannot hijack it.
            auto_init(
                provider_uri=self.provider_uri,
                region=REG_CN,
                logging_level=getattr(logging, self.log_level.upper(), logging.INFO),
                cur_path=str(DIRNAME),
            )
        except Exception as exc:  # noqa: BLE001 - surface the configured path in the message
            raise RuntimeError(
                f"qlib failed to initialise with provider_uri={self.provider_uri!r}: {exc}"
            ) from exc
        logger.info("run %s: %d window(s), provider_uri=%s", run_id, len(self.windows), self.provider_uri)

        records: List[dict] = []
        tracebacks: List[str] = []
        for window in self.windows:
            record = self._run_window(window, run_id, run_dir)
            traceback_text = record.pop("traceback", None)
            if traceback_text:
                tracebacks.append(traceback_text)
            records.append(record)
            if record["status"] == "ok":
                logger.info("[%s] %s -> ok (IC=%s)", run_id, window.name, record.get("IC"))
            else:
                logger.error("[%s] %s -> failed: %s", run_id, window.name, record.get("error"))

        metrics = pd.DataFrame(records)
        # keep the identifying columns on the left and the error last: stable, readable CSV
        leading = [c for c in ("window", "status", "error") if c in metrics.columns]
        metrics = metrics[leading + [c for c in metrics.columns if c not in leading]]
        metrics_path = run_dir / f"{METRICS_PREFIX}{run_id}.csv"
        metrics.to_csv(metrics_path, index=False)

        if tracebacks:
            # full tracebacks go to a log file; a multi-line stack in a CSV cell is
            # unreadable and inflates the metrics table for no benefit
            (run_dir / f"{ERROR_LOG_PREFIX}{run_id}.log").write_text(
                "\n".join(tracebacks), encoding="utf-8"
            )

        manifest = {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "provider_uri": self.provider_uri,
            "keep_runs": self.keep_runs,
            "lookback_days": self.lookback_days,
            "topk": self.topk,
            "n_drop": self.n_drop,
            "rebalance_days": self.rebalance_days,
            "only_tradable": self.only_tradable,
            "neutralize": self.neutralize,
            "handler_kwargs": self.handler_kwargs,
            "model_kwargs": self.model_kwargs,
            "windows": [asdict(w) for w in self.windows],
            "metrics_file": metrics_path.name,
        }
        (run_dir / f"{MANIFEST_PREFIX}{run_id}.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if not any(r["status"] == "ok" for r in records):
            raise RuntimeError(f"all {len(records)} rolling windows failed; see {run_dir}")

        removed = prune_runs(self.output_root, self.keep_runs)
        return metrics, run_dir, removed

    def _run_window(self, window: RollingWindow, run_id: str, run_dir: Path) -> dict:
        """Train, predict, analyse and backtest a single window; never raises."""
        record = {"window": window.name, "status": "failed"}
        record.update(asdict(window))
        pred_path = run_dir / f"pred_{window.name}.csv"
        model_path = run_dir / f"model_{window.name}.pkl"
        try:
            handler = self.build_handler(window)
            dataset = DatasetH(handler=handler, segments=window.segments)
            model = self.build_model()

            with R.start(experiment_name=f"qsc-rolling-{run_id}", recorder_name=window.name):
                R.log_params(**flatten_dict({"window": asdict(window), "model": self.model_kwargs}))
                model.fit(dataset)
                recorder = R.get_recorder()

                SignalRecord(model, dataset, recorder).generate()
                SigAnaRecord(recorder).generate()
                PortAnaRecord(recorder, self.build_port_analysis_config(window, model, dataset), "day").generate()

                metrics = recorder.list_metrics()
                prediction = recorder.load_object("pred.pkl")

            prediction.to_csv(pred_path)
            with open(model_path, "wb") as fh:
                pickle.dump(model, fh)

            record["status"] = "ok"
            record.update(metrics)
        except Exception as exc:  # noqa: BLE001 - one bad window must not kill the run
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()
            logger.debug("window %s failed", window.name, exc_info=True)
            # a failed window must not leave half-written artefacts that look like results
            for path in (pred_path, model_path):
                try:
                    path.unlink(missing_ok=True)
                except OSError as unlink_exc:  # pragma: no cover - depends on the filesystem
                    logger.warning("cannot remove stale artefact %s: %s", path, unlink_exc)
        return record


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Walk-forward training of Alpha158FinRolling")
    parser.add_argument("--provider-uri", default=DEFAULT_PROVIDER_URI)
    parser.add_argument(
        "--output-root",
        default=None,
        help=f"where run_* folders go (default: {DEFAULT_OUTPUT_ROOT}); takes precedence over --run-group",
    )
    parser.add_argument(
        "--run-group",
        default=None,
        help="sugar for --output-root <default>/<group>, e.g. --run-group baseline keeps "
        "experiments apart so each group prunes only its own runs",
    )
    parser.add_argument("--start-time", default="2011-01-01")
    parser.add_argument("--end-time", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--train-years", type=int, default=4)
    parser.add_argument("--valid-years", type=int, default=1)
    parser.add_argument("--test-years", type=int, default=1)
    parser.add_argument("--step-years", type=int, default=1)
    parser.add_argument("--keep-runs", type=int, default=DEFAULT_KEEP_RUNS)
    parser.add_argument("--instruments", default=DEFAULT_INSTRUMENTS)
    parser.add_argument("--num-boost-round", type=int, default=DEFAULT_MODEL_CONFIG["kwargs"]["num_boost_round"])
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--n-drop", type=int, default=DEFAULT_N_DROP)
    parser.add_argument("--rebalance-days", type=int, default=DEFAULT_REBALANCE_DAYS)
    parser.add_argument(
        "--neutralize",
        default=DEFAULT_NEUTRALIZE,
        choices=NEUTRALIZE_CHOICES,
        help="exposures regressed out of the label before training",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    output_root = resolve_output_root(args.output_root, args.run_group)

    windows = build_rolling_windows(
        args.start_time,
        args.end_time,
        train_years=args.train_years,
        valid_years=args.valid_years,
        test_years=args.test_years,
        step_years=args.step_years,
    )
    print(f"rolling windows: {len(windows)}")
    for window in windows:
        print(f"  {window.describe()}")

    runner = RollingRunner(
        windows=windows,
        provider_uri=args.provider_uri,
        output_root=output_root,
        keep_runs=args.keep_runs,
        handler_kwargs={"instruments": args.instruments},
        model_kwargs={"num_boost_round": args.num_boost_round},
        topk=args.topk,
        n_drop=args.n_drop,
        rebalance_days=args.rebalance_days,
        neutralize=args.neutralize,
        log_level=args.log_level,
    )
    metrics, run_dir, removed = runner.run()

    display = [c for c in DISPLAY_METRICS if c in metrics.columns]
    print("\nmetrics:")
    print(metrics[display].to_string(index=False))
    print(f"\nrun directory: {run_dir}")
    if removed:
        print(f"pruned {len(removed)} old run(s): {', '.join(p.name for p in removed)}")
    else:
        print("pruned 0 old run(s)")
    return 0 if (metrics["status"] == "ok").any() else 1


if __name__ == "__main__":
    sys.exit(main())
