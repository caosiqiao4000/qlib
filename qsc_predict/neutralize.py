#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.
"""Cross-sectional neutralisation of the label against size and industry.

The 10-window baseline showed the model was not trading alpha but style: the correction
between predictions and ``log(circ_mv)`` grew to 0.19, and ``corr(IC, net excess)`` across
windows turned *negative* (-0.21) even though IC stayed flat.  Rebalancing alpha and style
beta requires a residual label: every trading day, regress the forward return on the
exposures that are supposed to be free and train on what is left.

    r_{i,t} = a_t + b_t * log(circ_mv_{i,t}) + sum_k g_{k,t} * 1[i in industry k] + e_{i,t}

``CSNeutralize`` computes ``e`` and writes it back into the label column.  It runs as a
``learn_processor`` of the handler, i.e. on the train span only -- the test span keeps the
raw forward return, so IC / backtest metrics stay comparable with un-neutralised runs.

Exposures
---------
* **size** -- read straight from the ``$circ_mv`` bin through ``D.features``, the same
  point-in-time float market cap that drives the universe filter.  Rows without a market
  cap fall back to that day's cross-sectional median so they are still industry-neutralised.
* **industry** -- 申万 level-1 (2-digit prefix of the 6-digit code) from
  ``data/financial/industry_sw.csv``, produced by
  ``python qsc_predict/AkShareObtainFinacialData.py industry``.  The vendor table is a
  classification *history*, so a name is mapped with the group that applied on each date
  rather than today's group.  Groups with fewer than ``min_industry_names`` members on a
  date are pooled into an "other" bucket, otherwise a two-name industry is fitted exactly
  and its residual collapses to zero.

Usage::

    {"class": "CSNeutralize",
     "module_path": "qsc_predict.neutralize",
     "kwargs": {"fields_group": "label", "mode": "size+industry"}}
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from qlib.data import D
from qlib.data.dataset.processor import Processor, get_group_columns
from qlib.log import get_module_logger

__all__ = ["CSNeutralize", "DEFAULT_INDUSTRY_PATH", "load_industry"]

logger = get_module_logger("qsc_predict.neutralize")

REPO_ROOT = Path(__file__).absolute().resolve().parent.parent

#: written by ``AkShareObtainFinacialData.py industry``
DEFAULT_INDUSTRY_PATH = REPO_ROOT / "data" / "financial" / "industry_sw.csv"

#: float market cap, the size exposure (also the universe filter, so it is already loaded)
DEFAULT_SIZE_FIELD = "$circ_mv"

#: supported exposure combinations
MODES = ("size", "industry", "size+industry")


def load_industry(path=DEFAULT_INDUSTRY_PATH) -> Optional[pd.DataFrame]:
    """PIT industry table (``symbol, start_date, industry_l1``) or ``None`` when missing."""
    path = Path(path or DEFAULT_INDUSTRY_PATH).expanduser()
    if not path.exists():
        logger.warning(
            "industry table %s not found, falling back to size-only neutralisation; "
            "run `python qsc_predict/AkShareObtainFinacialData.py industry` to create it",
            path,
        )
        return None
    df = pd.read_csv(path, parse_dates=["start_date"])
    missing = {"symbol", "start_date", "industry_l1"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing column(s) {sorted(missing)}")
    df = df.dropna(subset=["symbol", "start_date", "industry_l1"])
    if df.empty:
        logger.warning("industry table %s is empty, falling back to size-only", path)
        return None
    return df.sort_values(["symbol", "start_date"], kind="mergesort")


def _align_to_index(series: pd.Series, index: pd.MultiIndex) -> np.ndarray:
    """Reindex a ``(datetime, instrument)`` series onto ``index``, whatever the level order."""
    src = pd.Series(
        series.to_numpy(dtype="float64"),
        index=pd.MultiIndex.from_arrays(
            [series.index.get_level_values("datetime"), series.index.get_level_values("instrument")]
        ),
    )
    src = src[~src.index.duplicated(keep="last")]
    target = pd.MultiIndex.from_arrays(
        [index.get_level_values("datetime"), index.get_level_values("instrument")]
    )
    return src.reindex(target).to_numpy(dtype="float64")


class CSNeutralize(Processor):
    """Replace the label with its cross-sectional residual against size and industry.

    Parameters
    ----------
    fields_group : str
        Column group to neutralise, normally ``"label"``.
    mode : str
        ``"size"``, ``"industry"`` or ``"size+industry"``.
    size_field : str
        qlib expression of the size exposure, default ``$circ_mv``.
    industry_path : path-like
        PIT industry table; defaults to :data:`DEFAULT_INDUSTRY_PATH`.
    min_names : int
        Dates with fewer cross-sections than this are left untouched (a 5-name regression
        would produce residuals that say more about the design matrix than about returns).
    min_industry_names : int
        Industries smaller than this on a date are pooled into one "other" bucket.
    verbose : bool
        Log the residual exposures once per call (diagnostics, keep ``False`` in runs).
    """

    def __init__(
        self,
        fields_group: str = "label",
        mode: str = "size+industry",
        size_field: str = DEFAULT_SIZE_FIELD,
        industry_path=None,
        min_names: int = 20,
        min_industry_names: int = 5,
        verbose: bool = False,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.fields_group = fields_group
        self.mode = mode
        self.size_field = size_field
        self.industry_path = str(industry_path or DEFAULT_INDUSTRY_PATH)
        self.min_names = int(min_names)
        self.min_industry_names = int(min_industry_names)
        self.verbose = bool(verbose)
        self._industry: Optional[pd.DataFrame] = None
        self._industry_loaded = False
        self.stats: dict = {}

    # ------------------------------------------------------------------ processors API
    def is_for_infer(self) -> bool:
        """Neutralisation is a training-time transform; inference keeps the raw label."""
        return False

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:  # noqa: D102 - Processor API
        cols = get_group_columns(df, self.fields_group)
        if df.empty or len(cols) == 0:
            return df
        names = df.index.names or []
        if "datetime" not in names or "instrument" not in names:
            logger.warning("CSNeutralize needs a (datetime, instrument) index, got %s; skipping", names)
            return df

        index = df.index
        datetimes = index.get_level_values("datetime")
        instruments = index.get_level_values("instrument")

        size = self._size_exposure(instruments, datetimes, index)
        industry = self._industry_exposure(datetimes, instruments)
        if size is None and industry is None:
            logger.warning("no exposure available, label left un-neutralised")
            return df

        values = df[cols].to_numpy(dtype="float64")
        residual = self._residualize(values, size, industry, datetimes)
        for j, col in enumerate(cols):
            df[col] = residual[:, j]
        return df

    # --------------------------------------------------------------------- exposures
    def _size_exposure(
        self, instruments: pd.Series, datetimes: pd.Series, index: pd.MultiIndex
    ) -> Optional[np.ndarray]:
        if self.mode == "industry":
            return None
        unique = [str(s) for s in pd.Index(instruments.unique())]
        try:
            raw = D.features(
                unique,
                [self.size_field],
                start_time=pd.Timestamp(datetimes.min()).strftime("%Y-%m-%d"),
                end_time=pd.Timestamp(datetimes.max()).strftime("%Y-%m-%d"),
                freq="day",
            )
        except Exception as exc:  # noqa: BLE001 - a missing bin must not kill the run
            logger.warning("cannot read %s for neutralisation (%s); size exposure dropped", self.size_field, exc)
            return None
        if raw is None or raw.empty or raw.shape[1] == 0:
            logger.warning("%s is empty over the requested span; size exposure dropped", self.size_field)
            return None
        series = raw.iloc[:, 0]
        series.index.names = ["instrument", "datetime"]
        return _align_to_index(series, index)

    def _industry_exposure(self, datetimes: pd.Series, instruments: pd.Series) -> Optional[np.ndarray]:
        if self.mode == "size":
            return None
        if not self._industry_loaded:
            self._industry = load_industry(self.industry_path)
            self._industry_loaded = True
        table = self._industry
        if table is None:
            return None

        obs = pd.DataFrame(
            {
                "datetime": pd.Series(datetimes).to_numpy(),
                "instrument": pd.Series(instruments).to_numpy(),
            }
        ).drop_duplicates()
        # merge_asof picks the last industry row whose start_date <= the trading date, which
        # is how a classification history becomes a point-in-time exposure.  Both frames must
        # be sorted on their own key -- the right one on ``start_date`` *globally*, not on
        # ``(symbol, start_date)``, or pandas raises "right keys must be sorted".
        obs = obs.sort_values("datetime", kind="mergesort")
        right = table.rename(columns={"symbol": "instrument"}).sort_values("start_date", kind="mergesort")
        merged = pd.merge_asof(
            obs,
            right,
            left_on="datetime",
            right_on="start_date",
            by="instrument",
            direction="backward",
        )
        key = pd.MultiIndex.from_arrays([merged["datetime"], merged["instrument"]])
        lookup = pd.Series(merged["industry_l1"].to_numpy(dtype="float64"), index=key)
        lookup = lookup[~lookup.index.duplicated(keep="last")]
        target = pd.MultiIndex.from_arrays(
            [pd.Series(datetimes).to_numpy(), pd.Series(instruments).to_numpy()]
        )
        return lookup.reindex(target).to_numpy(dtype="float64")

    # --------------------------------------------------------------------- regression
    def _residualize(
        self,
        values: np.ndarray,
        size: Optional[np.ndarray],
        industry: Optional[np.ndarray],
        datetimes: pd.Series,
    ) -> np.ndarray:
        out = values.copy()
        codes, _ = pd.factorize(pd.Series(datetimes).to_numpy(), sort=False)
        order = np.argsort(codes, kind="stable")
        bounds = np.flatnonzero(np.diff(codes[order])) + 1
        groups = np.split(order, bounds)

        used = skipped = 0
        for pos in groups:
            n = len(pos)
            if n < self.min_names:
                skipped += 1
                continue
            y = values[pos]
            design = self._design(size[pos] if size is not None else None, industry[pos] if industry is not None else None)
            if design is None or design.shape[1] == 0:
                skipped += 1
                continue
            ok = np.isfinite(y).all(axis=1) & np.isfinite(design).all(axis=1)
            if ok.sum() <= design.shape[1] + 5:
                skipped += 1
                continue
            beta, *_ = np.linalg.lstsq(design[ok], y[ok], rcond=None)
            out[pos] = y - design @ beta
            used += 1

        self.stats = {"dates": used, "skipped": skipped}
        if self.verbose:
            logger.info("CSNeutralize(%s): %d date(s) neutralised, %d skipped", self.mode, used, skipped)
        return out

    def _design(self, size: Optional[np.ndarray], industry: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Design matrix ``[1, log(size), industry dummies]`` for one trading date."""
        n_rows = len(size) if size is not None else (len(industry) if industry is not None else 0)
        if n_rows == 0:
            return None
        parts = [np.ones((n_rows, 1))]
        if size is not None:
            log_size = np.where(size > 0, np.log(np.where(size > 0, size, 1.0)), np.nan)
            finite = np.isfinite(log_size)
            if finite.sum() < self.min_names:
                log_size = np.full_like(log_size, np.nan)
            else:
                # a missing market cap must not silently remove the name from training
                log_size[~finite] = np.nanmedian(log_size[finite])
            parts.append(log_size.reshape(-1, 1))
        if industry is not None:
            dummies = self._dummies(industry)
            if dummies is not None:
                parts.append(dummies)
        return np.hstack(parts)

    def _dummies(self, industry: np.ndarray) -> Optional[np.ndarray]:
        groups = np.asarray(industry, dtype="float64")
        known = np.isfinite(groups)
        if not known.any():
            return None
        values, counts = np.unique(groups[known], return_counts=True)
        small = values[counts < self.min_industry_names]
        if len(small):
            groups = np.where(np.isin(groups, small), -1.0, groups)
        # a missing classification (newly listed, or a name the 申万 history does not cover)
        # joins the "other" bucket instead of dropping out of the fit
        groups = np.where(known, groups, -1.0)
        codes, uniques = pd.factorize(groups)
        if len(uniques) < 2:
            return None
        # drop the first level: it is absorbed by the intercept
        dummies = np.zeros((len(groups), len(uniques) - 1))
        for k in range(1, len(uniques)):
            dummies[:, k - 1] = (codes == k).astype("float64")
        return dummies
