#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.
"""Walk-forward (rolling) training workflow for the qsc_predict handlers.

``examples/workflow_by_code.py`` trains one model once over a fixed train/valid/test
split.  This module keeps the same building blocks -- ``qlib.init``, a handler, a
``DatasetH``, ``init_instance_by_config`` and the ``R.start`` recorder templates -- but
repeats them over a sequence of rolling windows and keeps the artefacts on disk:

    window 0   train 2021-2022   valid 2023   test 2024
    window 1   train 2022-2023   valid 2024   test 2025
    window 2   train 2023-2024   valid 2025   test 2026

Design notes
------------
* **One handler per window.**  The handler class (``handler=`` / ``--handler``, default
  ``Alpha158FinRolling``) is rebuilt for every window so that
  ``ProcessInf`` / ``ZScoreNorm`` / ``Fillna`` are fitted on that window's train span only;
  a single handler fitted once would leak later history into the earlier windows.
* **Lookback.**  ``start_time`` is pulled back by ``lookback_days`` (default 460 calendar
  days, i.e. ~305 trading days) so the 300-day fundamental windows and the 60-day price
  windows are warm on the first train date instead of being NaN.
* **Universe.**  ``circ_mv >= 8e9`` comes from the handler's own filter; it is evaluated per
  window on that window's span, which is also the point-in-time correct behaviour.  The filter
  is built with :func:`qsc_predict.alpha158_fin.circ_mv_filter` instead of re-spelling the
  expression here, so the threshold and the "missing market cap is excluded" rule can only
  be defined once.
* **Neutralisation (available, off by default).**  ``--neutralize size+industry`` residualises
  the label against ``log(circ_mv)`` and 申万 level-1 industry on the train span only, so the
  test span keeps the raw return and IC stays comparable.  Tested on 10 windows and rejected:
  net excess fell 7.02% -> 5.04% while the prediction's size exposure was unchanged, because
  the size premium in the label is tiny and sign-unstable and the tilt actually lives in the
  feature->label mapping.  See ``plan.md`` §12 for the measurements.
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
import importlib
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
from qlib.config import C
from qlib.constant import REG_CN
from qlib.data import D
from qlib.data.data import Inst
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.loader import StaticDataLoader
from qlib.log import get_module_logger
from qlib.utils import flatten_dict, init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import PortAnaRecord, SigAnaRecord, SignalRecord
from qsc_predict.alpha158_fin import (
    ALT_LABEL_NAME,
    DEFAULT_LABEL_DAYS,
    LABEL_NAME,
    MIN_CIRC_MV,
    filter_pipe_for,
    normalize_fields,
    universe_label,
)
from qsc_predict.blend import TwoLegBlend
from qsc_predict.alpha158_fin_rolling import Alpha158FinRolling

#: handler built for every window.  Anything with the qlib handler signature works: a dotted
#: path (``pkg.module.Class``) or a bare name looked up in the two modules below.  The
#: alternatives are ``Alpha158Fin`` (Alpha158 + ratios, no rolling block) and ``AlphaFin``
#: (fundamental ratios only -- the single-factor case).
DEFAULT_HANDLER = "Alpha158FinRolling"
HANDLER_MODULES = ("qsc_predict.alpha158_fin_rolling", "qsc_predict.alpha158_fin")

__all__ = [
    "RollingWindow",
    "RollingRunner",
    "build_rolling_windows",
    "prune_runs",
    "resolve_handler",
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
#: per-run feature importance table (mean gain share across windows)
IMPORTANCE_PREFIX = "feature_importance_"
#: per-window feature importance table
IMPORTANCE_WINDOW_PREFIX = "importance_"
#: how many factors ``main`` prints after a run
DEFAULT_TOP_FEATURES = 15
#: feature-name prefixes that identify the fundamental block in a blended handler
DEFAULT_FUND_PREFIXES = ("PE_TTM", "PB", "PS_TTM", "MAIN_MARGIN_Q")

#: benchmark used by the backtest of each window
DEFAULT_BENCHMARK = "SH000300"

#: initial capital of every window's backtest
DEFAULT_ACCOUNT = 100_000_000

#: calendar days pulled back before ``train_start`` so rolling features are warm.
#: 300 trading days (the longest fundamental window) is ~460 calendar days; 400 was short
#: and left the first ~33 train days of the 300-day features NaN.
DEFAULT_LOOKBACK_DAYS = 460

#: portfolio construction defaults of the backtest.
#: Chosen by a backtest-only sweep over 10 configs x 10 windows (plan.md §14.7): the
#: 10-day cadence keeps essentially all of the 5-day gross excess (9.05 % vs 9.06 %) while
#: halving the cost (3.79 pp -> 1.93 pp), for 7.12 % net at t_net 1.52.
DEFAULT_TOPK = 100
#: n_drop counts names sold per decision and qlib assumes a daily decision, so it scales
#: with the cadence. n_drop = topk / 2 keeps the turnover ratio constant across cadences;
#: lowering it further (d25 at 20 days) saved cost but lost more alpha than it saved
#: (5.57 % vs 6.30 % net).
DEFAULT_N_DROP = 50

#: trading days between rebalances. 5 days pays 3.79 pp/yr in cost, 20 days loses 1.7 pp
#: of gross excess to signal decay; 10 days is the knee of that trade-off.
DEFAULT_REBALANCE_DAYS = 10

#: skip names that are suspended or limit-locked when picking the rebalance basket.
#: With a multi-day cadence a blocked sell can only be retried on the next rebalance, so a
#: stuck position costs up to two cadences instead of 2 trading days under a daily cadence.
DEFAULT_ONLY_TRADABLE = True

#: exposures regressed out of the label before training.  **Off by default.**
#: ``"size+industry"`` was tried against the 10-window baseline (csi500, 2026-12-15 runs) and
#: lost: net excess 7.02% -> 5.04% (paired t = -0.89, 6/10 wins), corr(IC, net) -0.21 -> -0.27,
#: while mean |corr(prediction, log(circ_mv))| barely moved (0.055 -> 0.053).  The size leg only
#: explains 0.6% (median) of the label's cross-sectional variance and its sign flips year to
#: year, so removing it is nearly a no-op; the industry leg is the big intervention (23%) and it
#: is what costs the return.  Keep ``"none"`` unless re-testing the idea deliberately.
#: ``"industry"`` needs ``python qsc_predict/AkShareObtainFinacialData.py industry`` first.
DEFAULT_NEUTRALIZE = "none"
NEUTRALIZE_CHOICES = ("none", "size", "industry", "size+industry")

#: joblib backend qlib uses for its per-instrument data fan-out.  qlib builds a brand-new
#: pool on every ``D.features`` call, so the choice is dominated by what the workers do:
#:
#: * narrow handlers (``AlphaFin``, 1-4 ratio columns) -- the work per instrument is a few
#:   bin reads, and the pool spawn dominates completely.  Threads skip the spawn entirely:
#:   one csi500 / ``$pb`` load goes 57.0s -> 4.1s, the ``circ_mv`` filter 57.0s -> 2.8s, and
#:   a whole 5.5-year window builds in ~10s instead of ~460s (8 cores, measured).
#: * wide handlers (``Alpha158*``, 158-282 columns) -- the work is pandas-heavy and GIL
#:   bound, so real processes win: 402s vs ~640s for one 282-column window.
#:
#: ``"auto"`` picks between the two from the handler class, which is the only signal
#: available before the handler (and therefore its column count) exists.
DEFAULT_JOBLIB_BACKEND = "auto"
JOBLIB_BACKEND_CHOICES = ("auto", "threading", "multiprocessing", "loky")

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


def resolve_handler(handler: Union[str, type]) -> type:
    """Turn ``handler`` into a class: dotted path, bare name, or an already-imported class.

    A bare name (``"AlphaFin"``) is looked up in :data:`HANDLER_MODULES` so the CLI stays
    short; a dotted path (``"qlib.contrib.data.handler.Alpha158"``) allows any handler in the
    environment.  Resolution happens in ``RollingRunner.__init__`` rather than per window, so
    a typo fails immediately instead of after the first 6-minute feature load.
    """
    if not isinstance(handler, str):
        if not isinstance(handler, type):
            raise ValueError(f"handler must be a class or an import path, got {handler!r}")
        return handler

    module_path, _, cls_name = handler.rpartition(".")
    if module_path:
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ValueError(f"cannot import handler module {module_path!r}: {exc}") from exc
        try:
            return getattr(module, cls_name)
        except AttributeError as exc:
            raise ValueError(f"{module_path!r} has no attribute {cls_name!r}") from exc

    for mod_name in HANDLER_MODULES:
        candidate = getattr(importlib.import_module(mod_name), cls_name, None)
        if isinstance(candidate, type):
            return candidate
    raise ValueError(
        f"unknown handler {handler!r}; use a dotted path or one of the names in "
        f"{', '.join(HANDLER_MODULES)}"
    )


class RollingRunner:
    """Retrain one handler class once per rolling window and keep the artefacts.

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
    handler : str | type
        Handler class rebuilt for every window.  Defaults to ``Alpha158FinRolling``; accepts a
        dotted path or one of the bare names in :data:`HANDLER_MODULES`, e.g. ``"AlphaFin"``
        for a fundamental-only model or ``"Alpha158Fin"`` to drop the rolling block.
    handler_kwargs : dict
        Overrides for the handler constructor (``instruments``, ``fields``, ``windows``,
        ``include``, ``min_circ_mv``, ``filter_pipe``, processors, ...).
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
        handler: Union[str, type] = DEFAULT_HANDLER,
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
        joblib_backend: str = DEFAULT_JOBLIB_BACKEND,
        cache_raw: bool = True,
        top_features: int = DEFAULT_TOP_FEATURES,
        blend_fundamental: bool = False,
        blend_weight: Optional[float] = None,
        blend_alt_label_days: Optional[int] = None,
        fund_prefixes=DEFAULT_FUND_PREFIXES,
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
        self.handler_spec = handler if isinstance(handler, str) else f"{handler.__module__}.{handler.__name__}"
        self.handler = resolve_handler(handler)
        self.handler_kwargs = dict(handler_kwargs or {})
        if "fields" in self.handler_kwargs:
            # a typo here would otherwise surface once per window, after the run directory
            # already exists; normalising eagerly keeps config errors in the "fail fast" class
            self.handler_kwargs["fields"] = normalize_fields(self.handler_kwargs["fields"])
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
        self.joblib_backend = joblib_backend
        self.cache_raw = cache_raw
        self.top_features = top_features
        self.blend_fundamental = blend_fundamental
        self.blend_weight = blend_weight
        self.blend_alt_label_days = blend_alt_label_days
        self.fund_prefixes = tuple(fund_prefixes)
        # resolved once per run from the union of every window's span -- see
        # ``_static_instruments`` / ``build_raw_data``; populated lazily by ``run``.
        self._instruments_cache: Optional[dict] = None
        self._raw_data: Optional[pd.DataFrame] = None
        # window name -> feature importance table, collected while the run executes
        self._importances: Dict[str, pd.DataFrame] = {}
        # the model config is identical for every window: build the template once and only
        # deep-copy it per window (the previous json.dumps/json.loads round-trip did the same
        # thing far more slowly)
        self._model_config = deepcopy(DEFAULT_MODEL_CONFIG)
        self._model_config["kwargs"].update(self.model_kwargs)
        #: set by ``build_model`` after a blend window so ``_run_window`` can record it
        self._last_blend: Optional[dict] = None

    # ---------------------------------------------------------------- window pieces
    def lookback_start(self, window: RollingWindow) -> str:
        """First date loaded for ``window``: ``train_start`` minus ``lookback_days``."""
        return (window.train_start_ts - pd.Timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")

    @property
    def union_span(self) -> tuple:
        """First and last date any window loads -- the widest span the run touches."""
        return (
            min(self.lookback_start(w) for w in self.windows),
            max(w.test_end for w in self.windows),
        )

    def resolve_joblib_backend(self) -> str:
        """Concrete joblib backend for this run -- expands the ``"auto"`` default.

        Wide ``Alpha158*`` handlers do pandas-heavy per-instrument work and need real
        processes; the fundamental-only ``AlphaFin`` does almost no work per instrument, so
        the process spawn (which qlib repeats on every load) is what costs, and threads skip
        it.  See :data:`DEFAULT_JOBLIB_BACKEND` for the measurements behind the split.
        """
        if self.joblib_backend != "auto":
            return self.joblib_backend
        return "multiprocessing" if "Alpha158" in self.handler_spec else "threading"

    def resolve_static_instruments(self) -> Optional[dict]:
        """Resolve the universe once per run and freeze the result.

        A ``{"market": ..., "filter_pipe": [...]}`` instruments spec is re-evaluated on every
        ``D.features`` call, and that evaluation is expensive: it loads the filter field for the
        whole market and folds it into per-instrument date spans.  Doing it once for the union
        span and handing the resolved ``{instrument: [(start, end), ...]}`` dict straight to
        every window turns 10 passes into 1, and drops the per-window load from 37.2s to 1.2s
        on csi500 / ``$pb`` (8 cores, threading backend).

        The ``circ_mv`` floor is off by default (``min_circ_mv=None``): the universe is the
        index membership as-is, with no liquidity screen on top.

        Returns ``None`` when the universe is not a plain market string (an explicit list or a
        caller-supplied dict already carries its own membership, so there is nothing to fix).
        """
        kwargs = dict(self.handler_kwargs)
        market = kwargs.get("instruments", DEFAULT_INSTRUMENTS)
        if not isinstance(market, str):
            return None
        min_circ_mv = kwargs.get("min_circ_mv", MIN_CIRC_MV)
        start, end = self.union_span
        spec = D.instruments(market, filter_pipe=filter_pipe_for(min_circ_mv, start, end))
        # The filter evaluation is one bin read per instrument -- exactly the spawn-dominated
        # shape where threads win (12s vs 61s on csi500), even when the run itself is using
        # processes for a wide handler.
        backend = C["joblib_backend"]
        C["joblib_backend"] = "threading"
        try:
            resolved = Inst.list_instruments(spec, start_time=start, end_time=end, freq="day", as_list=False)
        finally:
            C["joblib_backend"] = backend
        logger.info(
            "resolved %d instruments for %s (%s) over %s..%s",
            len(resolved), market, universe_label(min_circ_mv), start, end,
        )
        return resolved

    def build_raw_data(self) -> Optional[pd.DataFrame]:
        """Load the raw (pre-processor) frame for the whole union span, once.

        Each window currently re-reads ``[lookback_start, test_end]`` from disk, and those
        spans overlap by ~90%.  For a wide handler that load is the dominant cost (388s of a
        663s window for the 282-column Alpha158 stack), so this pays it once for the union
        span -- 2009-09-28..2025-12-31 on the default config, 1.16M rows x 282 cols,
        ~2.6 GB -- and lets every window slice its own range out of it.

        Returns ``None`` when there is nothing to share: an explicit universe list/dict, or
        ``cache_raw=False``.  The caller then falls back to per-window loading.
        """
        if not self.cache_raw or self._instruments_cache is None:
            return None
        start, end = self.union_span
        kwargs = dict(self.handler_kwargs)
        kwargs.pop("min_circ_mv", None)
        kwargs.update(
            {
                # the resolved {instrument: [spans]} dict, not None: qlib would otherwise
                # fall back to the "all" market and silently cache the whole exchange
                "instruments": self._instruments_cache,
                "filter_pipe": [],
                "start_time": start,
                "end_time": end,
                "fit_start_time": None,
                "fit_end_time": None,
                # raw only: the window-specific processors are built per window later
                "infer_processors": [],
                "learn_processors": [],
            }
        )
        logger.info("loading the union-span raw frame once (%s..%s)", start, end)
        handler = self.handler(**kwargs)
        data = handler._data
        # drop the throwaway handler so its (empty) processor state is not kept alive
        del handler
        size_gb = data.memory_usage(deep=False).sum() / 1e9
        logger.info("raw frame cached: %d rows x %d cols, %.2f GB", len(data), data.shape[1], size_gb)
        return data

    def build_handler(self, window: RollingWindow):
        """A handler whose preprocessing is fitted on this window's train span only."""
        data_start = self.lookback_start(window)
        kwargs = dict(self.handler_kwargs)

        # ``min_circ_mv`` is consumed here: the handler turns it into the filter config, and
        # reusing circ_mv_filter keeps the threshold and the NaN rule in one place.  Only a
        # string universe ("all", "csi300", ...) can carry the filter -- qlib ignores
        # filter_pipe for a symbol list and ignores it for a dict config (warning in both
        # cases), so injecting it there would either do nothing or just add noise.
        min_circ_mv = kwargs.pop("min_circ_mv", MIN_CIRC_MV)
        if isinstance(kwargs.get("instruments", DEFAULT_INSTRUMENTS), str):
            if self._instruments_cache is not None:
                # pre-resolved universe: no filter expression to evaluate, and the dict form
                # carries each instrument's tradable spans so qlib masks them row by row
                kwargs["instruments"] = self._instruments_cache
                kwargs["filter_pipe"] = []
            else:
                kwargs.setdefault(
                    "filter_pipe",
                    filter_pipe_for(min_circ_mv, fstart_time=data_start, fend_time=window.test_end),
                )
        kwargs.setdefault(
            "infer_processors",
            [
                # vectorised stand-in for qlib's ProcessInf: identical output, 19x faster
                # on a 282-column matrix (265s -> 14s) because it does not loop over
                # columns per date inside a month-wise joblib fan-out
                {"class": "FastProcessInf", "module_path": "qsc_predict.processors", "kwargs": {}},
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

        if self._raw_data is None:
            return self.handler(**kwargs)

        # Skip the per-window disk read: build the handler without initialising its data,
        # swap in a loader backed by the shared frame, then run the normal setup (slice +
        # window-specific processors).  ``init_data`` is a documented DataHandler argument
        # forwarded through every handler's ``**kwargs``, so this works for any handler
        # class without modifying it.
        kwargs["instruments"] = None  # the shared frame already holds only tradable rows
        kwargs["filter_pipe"] = []
        kwargs["init_data"] = False
        handler = self.handler(**kwargs)
        handler.instruments = None
        handler.data_loader = StaticDataLoader(self._raw_data)
        handler.setup_data()
        return handler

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
        self._last_blend = None
        if not self.blend_fundamental:
            return init_instance_by_config(deepcopy(self._model_config))
        # dual-horizon: the price leg keeps the short label, the fundamental leg gets the
        # long one, and the blend weight is chosen against the long (holding) horizon
        dual = self.blend_alt_label_days is not None
        return TwoLegBlend(
            self._model_config,
            split_features=self.split_feature_names,
            weight=self.blend_weight,
            label_names=(LABEL_NAME, ALT_LABEL_NAME) if dual else (None, None),
            blend_label=ALT_LABEL_NAME if dual else None,
        )

    def split_feature_names(self, dataset: DatasetH) -> tuple:
        """Split the handler's columns into the price-volume block and the fundamental block.

        Classification is by prefix because the two blocks are disjoint by construction: the
        fundamental columns are ``<FIELD><suffix>`` for the four ratio fields, and no
        Alpha158 column starts with those names.
        """
        names = self.feature_names(dataset)
        fundamental = [n for n in names if n.startswith(self.fund_prefixes)]
        price = [n for n in names if not n.startswith(self.fund_prefixes)]
        return price, fundamental

    def _booster_importance(self, booster, names, leg=None) -> Optional[pd.DataFrame]:
        """Gain/split importance for one fitted booster, aligned to ``names``."""
        if booster is None or not hasattr(booster, "feature_importance"):
            return None
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        if len(names) != len(gain):
            logger.warning("cannot align %d names with %d importances", len(names), len(gain))
            return None
        total = float(gain.sum())
        table = pd.DataFrame({"feature": list(names), "gain": gain, "split": split})
        table["gain_share"] = table["gain"] / total if total > 0 else 0.0
        if leg is not None:
            table["leg"] = leg
        return table

    @staticmethod
    def feature_names(dataset: DatasetH) -> List[str]:
        """Column names the model was trained on, in the order it saw them.

        qlib's ``LGBModel`` hands LightGBM a bare ``x.values`` matrix, so the fitted booster
        only knows ``Column_0..Column_N``; the labels live on the prepared frame, and this
        recovers them by asking for the same segment/key pair ``_prepare_data`` uses.
        """
        df = dataset.prepare("train", col_set="feature", data_key=DataHandlerLP.DK_L)
        return [str(c) for c in df.columns]

    def extract_importance(self, model, dataset: DatasetH, window: RollingWindow) -> Optional[pd.DataFrame]:
        """LightGBM gain/split importance per feature for one window.

        ``gain`` is the total reduction in loss a feature is responsible for, so it is the
        one that answers "which factors actually matter"; ``split`` just counts how often it
        was used and rewards features that merely cut a lot.  ``gain_share`` is normalised
        within each fitted model, so the values can be averaged across windows of different
        sizes -- and, for a blended run, across legs that see different feature counts.
        """
        if isinstance(model, TwoLegBlend):
            parts = []
            for leg, leg_model in (
                ("price", model.price_model),
                ("fundamental", model.fundamental_model),
            ):
                table = self._booster_importance(getattr(leg_model, "model", None), leg_model.feature_names, leg)
                if table is not None:
                    parts.append(table)
            if not parts:
                logger.warning("blended model exposes no LightGBM booster; skipping importance")
                return None
            return (
                pd.concat(parts, ignore_index=True)
                .sort_values("gain_share", ascending=False)
                .reset_index(drop=True)
            )

        booster = getattr(model, "model", None)
        table = self._booster_importance(booster, self.feature_names(dataset))
        if table is None:
            logger.warning("model %s exposes no usable LightGBM booster; skipping importance", type(model).__name__)
            return None
        return table.sort_values("gain", ascending=False).reset_index(drop=True)

    def summarise_importance(self) -> Optional[pd.DataFrame]:
        """Average the per-window importance tables into one ranked factor list.

        ``mean_gain_share`` is the share of the model's total gain a factor carries, averaged
        over the windows that produced a table; since every window's shares sum to 1, the
        column reads as "percent of the model, per window".  ``top10_windows`` counts how many
        windows ranked the factor in their own top 10 -- a factor with a moderate average but
        present in all ten is usually more trustworthy than one that spikes once.
        """
        if not self._importances:
            return None
        frames = []
        for window_name, table in self._importances.items():
            t = table.copy()
            t["rank"] = t["gain"].rank(ascending=False, method="min").astype(int)
            t["window"] = window_name
            frames.append(t)
        stacked = pd.concat(frames, ignore_index=True)
        agg_kwargs = dict(
            mean_gain_share=("gain_share", "mean"),
            median_rank=("rank", "median"),
            n_windows=("rank", "size"),
            top10_windows=("rank", lambda r: int((r <= 10).sum())),
            top50_windows=("rank", lambda r: int((r <= 50).sum())),
        )
        if "leg" in stacked.columns:
            # blended runs: keep which leg a factor belongs to alongside its ranking
            agg_kwargs["leg"] = ("leg", "first")
        summary = (
            stacked.groupby("feature", as_index=False)
            .agg(**agg_kwargs)
            .sort_values("mean_gain_share", ascending=False)
            .reset_index(drop=True)
        )
        summary.insert(0, "rank", range(1, len(summary) + 1))
        return summary

    def _log_top_features(self, summary: pd.DataFrame, run_id: str) -> None:
        """Write the ranked factor list to the run log, not just to CSV."""
        n = min(self.top_features, len(summary))
        if n <= 0:
            return
        lines = [f"[{run_id}] top {n} factors by mean gain share:"]
        for _, row in summary.head(n).iterrows():
            lines.append(
                f"  {int(row['rank']):>2d}. {row['feature']:<26s} {row['mean_gain_share']:>7.2%}"
                f"   top10 in {int(row['top10_windows'])}/{int(row['n_windows'])} windows"
            )
        logger.info("\n".join(lines))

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
        run_id = self._unique_run_id()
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

        # qlib rebuilds its per-instrument process pool on every D.features call, so the
        # backend choice is worth a lot -- see DEFAULT_JOBLIB_BACKEND for the measurements.
        C["joblib_backend"] = self.resolve_joblib_backend()
        logger.info("data loader backend=%s, kernels=%s", C["joblib_backend"], C["kernels"])

        # evaluate the dynamic universe filter once instead of once per window
        self._instruments_cache = self.resolve_static_instruments()
        # and read the raw data once for the union span; every window then slices it
        self._raw_data = self.build_raw_data()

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

        importance_summary = self.summarise_importance()
        importance_path = None
        if importance_summary is not None:
            importance_path = run_dir / f"{IMPORTANCE_PREFIX}{run_id}.csv"
            importance_summary.to_csv(importance_path, index=False)
            self._log_top_features(importance_summary, run_id)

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
            "handler": self.handler_spec,
            "handler_kwargs": self.handler_kwargs,
            "model_kwargs": self.model_kwargs,
            "windows": [asdict(w) for w in self.windows],
            "metrics_file": metrics_path.name,
            "importance_file": importance_path.name if importance_path else None,
            "universe": universe_label(self.handler_kwargs.get("min_circ_mv", MIN_CIRC_MV)),
            "label_days": self.handler_kwargs.get("label_days", DEFAULT_LABEL_DAYS),
            "alt_label_days": self.handler_kwargs.get("alt_label_days"),
        }
        (run_dir / f"{MANIFEST_PREFIX}{run_id}.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if not any(r["status"] == "ok" for r in records):
            raise RuntimeError(f"all {len(records)} rolling windows failed; see {run_dir}")

        removed = prune_runs(self.output_root, self.keep_runs)
        return metrics, run_dir, removed

    def _unique_run_id(self) -> str:
        """Timestamp run id that cannot collide with an existing directory.

        Two invocations started in the same second share ``%Y%m%d-%H%M%S``; without this
        guard they would also share the run directory and overwrite each other's artifacts.
        """
        stamp = datetime.now().strftime(RUN_ID_FORMAT)
        candidate, n = stamp, 0
        while (self.output_root / (RUN_PREFIX + candidate)).exists():
            n += 1
            candidate = f"{stamp}-{n}"
        return candidate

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

            # the experiment name carries the run group: two runs started in the same second
            # would otherwise collide inside mlflow (ExpAlreadyExistError) and the second one
            # would lose every window.  Runs stay grouped per ``--run-group`` as well.
            experiment_name = f"qsc-rolling-{self.output_root.name}-{run_id}"
            with R.start(experiment_name=experiment_name, recorder_name=window.name):
                R.log_params(**flatten_dict({"window": asdict(window), "model": self.model_kwargs}))
                model.fit(dataset)

                # which factors the model actually used; cheap, and the only record of it
                importance = self.extract_importance(model, dataset, window)
                if importance is not None:
                    self._importances[window.name] = importance
                    importance.to_csv(run_dir / f"{IMPORTANCE_WINDOW_PREFIX}{window.name}.csv", index=False)

                if isinstance(model, TwoLegBlend):
                    self._last_blend = dict(model.history_)
                    info = self._last_blend
                    logger.info(
                        "[%s] blend weight=%.2f (%s) | price IC=%.4f (%d feat), "
                        "fundamental IC=%.4f (%d feat), blended valid IC=%.4f",
                        window.name, info["weight"], info["weight_source"],
                        info["price_valid_ic"], info["n_price"],
                        info["fundamental_valid_ic"], info["n_fundamental"],
                        info["blended_valid_ic"],
                    )

                recorder = R.get_recorder()

                SignalRecord(model, dataset, recorder).generate()
                SigAnaRecord(recorder).generate()
                PortAnaRecord(recorder, self.build_port_analysis_config(window, model, dataset), "day").generate()

                recorder_id = recorder.id
                prediction = recorder.load_object("pred.pkl")

            # Metrics must be read *after* the recorder closes.  qlib logs asynchronously
            # (``AsyncCaller``), so ``list_metrics()`` inside the block races the flush and
            # silently returns a subset -- historic runs are missing ``with_cost.*`` keys at
            # random, which is exactly the excess-return-after-cost column the analysis needs.
            metrics = R.get_recorder(
                recorder_id=recorder_id, experiment_name=experiment_name
            ).list_metrics()

            prediction.to_csv(pred_path)
            with open(model_path, "wb") as fh:
                pickle.dump(model, fh)

            record["status"] = "ok"
            record.update(metrics)
            if self._last_blend is not None:
                # the blend weight is a per-window decision, so it belongs in the metrics table
                record["blend_weight"] = self._last_blend["weight"]
                record["price_valid_ic"] = self._last_blend["price_valid_ic"]
                record["fundamental_valid_ic"] = self._last_blend["fundamental_valid_ic"]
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
    parser = argparse.ArgumentParser(description="Walk-forward training of a qlib handler")
    parser.add_argument(
        "--handler",
        default=DEFAULT_HANDLER,
        help=f"handler class rebuilt per window (default: {DEFAULT_HANDLER}); bare name from "
        f"{', '.join(HANDLER_MODULES)} or a dotted path, e.g. AlphaFin for a fundamental-only model",
    )
    parser.add_argument(
        "--handler-fields",
        default=None,
        help="comma-separated fundamental fields for the handler, e.g. pb or pe_ttm,pb "
        "(only meaningful for AlphaFin / Alpha158Fin / Alpha158FinRolling)",
    )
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
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=DEFAULT_MODEL_CONFIG["kwargs"]["early_stopping_rounds"],
        help="patience on the validation set; 0 disables early stopping entirely",
    )
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--n-drop", type=int, default=DEFAULT_N_DROP)
    parser.add_argument("--rebalance-days", type=int, default=DEFAULT_REBALANCE_DAYS)
    parser.add_argument(
        "--label-days",
        type=int,
        default=DEFAULT_LABEL_DAYS,
        help="forward-return horizon of the training label, in trading days (default 5); "
        "widen it when the signal is slow-moving, e.g. 20 for fundamental factors",
    )
    parser.add_argument(
        "--neutralize",
        default=DEFAULT_NEUTRALIZE,
        choices=NEUTRALIZE_CHOICES,
        help="exposures regressed out of the label before training",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument(
        "--joblib-backend",
        default=DEFAULT_JOBLIB_BACKEND,
        choices=list(JOBLIB_BACKEND_CHOICES),
        help="qlib's per-instrument data fan-out backend; 'auto' (default) uses threads for "
        "the narrow fundamental handlers and processes for the wide Alpha158 ones",
    )
    parser.add_argument(
        "--no-cache-raw",
        dest="cache_raw",
        action="store_false",
        help="load each window's data from disk instead of slicing one union-span frame "
        "(slower, but lower peak memory)",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=DEFAULT_TOP_FEATURES,
        help="how many factors to rank by LightGBM gain when the run finishes (0 to disable)",
    )
    parser.add_argument(
        "--blend-fundamental",
        action="store_true",
        help="train a separate fundamental model next to the price-volume one and blend the "
        "two scores; needs a handler exposing both blocks (Alpha158FinRolling)",
    )
    parser.add_argument(
        "--blend-weight",
        type=float,
        default=None,
        help="fixed weight of the price-volume leg, in [0, 1]; omit to pick it on each "
        "window's validation segment (0 = price-volume only, 1 = fundamental only)",
    )
    parser.add_argument(
        "--blend-alt-label-days",
        type=int,
        default=None,
        help="dual-horizon blend: train the fundamental leg on this longer label while the "
        "price-volume leg keeps --label-days; the blend weight is chosen on this horizon",
    )
    parser.add_argument(
        "--fund-prefixes",
        default=",".join(DEFAULT_FUND_PREFIXES),
        help="comma-separated name prefixes that mark the fundamental block",
    )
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

    handler_kwargs: Dict[str, object] = {"instruments": args.instruments}
    if args.handler_fields:
        handler_kwargs["fields"] = tuple(
            f.strip() for f in args.handler_fields.split(",") if f.strip()
        )
    handler_kwargs["label_days"] = args.label_days
    if args.blend_alt_label_days is not None:
        handler_kwargs["alt_label_days"] = args.blend_alt_label_days

    runner = RollingRunner(
        windows=windows,
        provider_uri=args.provider_uri,
        output_root=output_root,
        keep_runs=args.keep_runs,
        handler=args.handler,
        handler_kwargs=handler_kwargs,
        model_kwargs={
            "num_boost_round": args.num_boost_round,
            # 0 disables; the validation MSE optimum is not the strategy's ranking objective
            "early_stopping_rounds": args.early_stopping_rounds or None,
        },
        topk=args.topk,
        n_drop=args.n_drop,
        rebalance_days=args.rebalance_days,
        neutralize=args.neutralize,
        log_level=args.log_level,
        joblib_backend=args.joblib_backend,
        cache_raw=args.cache_raw,
        top_features=args.top_features,
        blend_fundamental=args.blend_fundamental,
        blend_weight=args.blend_weight,
        blend_alt_label_days=args.blend_alt_label_days,
        fund_prefixes=tuple(p.strip() for p in args.fund_prefixes.split(",") if p.strip()),
    )
    metrics, run_dir, removed = runner.run()

    display = [c for c in DISPLAY_METRICS if c in metrics.columns]
    print("\nmetrics:")
    print(metrics[display].to_string(index=False))

    if args.top_features > 0:
        summary = runner.summarise_importance()
        if summary is not None:
            top = summary.head(args.top_features).copy()
            top["mean_gain_share"] = (top["mean_gain_share"] * 100).round(2)
            print(f"\ntop {len(top)} factors (mean LightGBM gain share, %):")
            print(
                top[["rank", "feature", "mean_gain_share", "top10_windows", "n_windows"]]
                .rename(columns={"mean_gain_share": "gain_%", "top10_windows": "top10"})
                .to_string(index=False)
            )

    print(f"\nrun directory: {run_dir}")
    if removed:
        print(f"pruned {len(removed)} old run(s): {', '.join(p.name for p in removed)}")
    else:
        print("pruned 0 old run(s)")
    return 0 if (metrics["status"] == "ok").any() else 1


if __name__ == "__main__":
    sys.exit(main())
