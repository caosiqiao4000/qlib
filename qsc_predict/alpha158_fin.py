#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.
"""Alpha158 plus the four A-share fundamental factors from the financial pipeline.

``AkShareObtainFinacialData.py`` writes ``pe_ttm``, ``pb``, ``circ_mv``, ``ps_ttm`` and
``main_margin_q`` into the same qlib dataset as the price bins, so qlib resolves ``$pe_ttm``
and friends with no registration step -- exactly like ``$close``.  ``Alpha158Fin`` appends
four of them to the standard 158 price/volume features, keeping ``qlib/contrib/data``
untouched:

    standard Alpha158       158 columns  (KMID, OPEN0, ROC5, ...)
    + $pe_ttm  -> PE_TTM0
    + $pb      -> PB0
    + $ps_ttm  -> PS_TTM0
    + $main_margin_q -> MAIN_MARGIN_Q0

The four ratios are already unit-free (倍 / 倍 / 倍 / %), so unlike ``$open/$close`` they
need no price normalisation; centring and scaling is left to the infer processors that the
workflow configures (e.g. ``ProcessInf`` + ``ZScoreNorm`` + ``Fillna``).

Two handlers share the same filter, label and naming rule:

* :class:`Alpha158Fin` -- ``Alpha158`` + the four ratios (162 columns).  Built for the
  combined model; also accepts ``fields="pb"`` to append a single ratio.
* :class:`AlphaFin` -- the four ratios **only**, as a standalone ``DataHandlerLP`` that does
  not inherit ``Alpha158`` (1 column per selected field).  This is the one to use when a
  single fundamental factor is being scored or backtested on its own.

``circ_mv`` is *not* a signal -- it is a size/liquidity proxy.  It used to drive a dynamic
instrument filter (an instrument participates only on dates where its float market cap is at
least ``min_circ_mv``), but that screen is **off by default** (:data:`MIN_CIRC_MV` is
``None``): the universe is the index membership exactly as the provider stores it.  Pass
``min_circ_mv=8e9`` to a handler to re-enable the floor; dates without a known ``circ_mv``
are then excluded rather than kept, because a missing market cap cannot be verified.

Usage::

    from qsc_predict.alpha158_fin import Alpha158Fin

    handler = Alpha158Fin(
        instruments="all",              # universe as stored (no circ_mv floor by default)
        start_time="2011-01-01",
        end_time="2026-12-11",
        fit_start_time="2011-01-01",
        fit_end_time="2018-12-31",
        infer_processors=[
            {"class": "ProcessInf", "kwargs": {}},
            {"class": "ZScoreNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
        ],
        learn_processors=[
            {"class": "DropnaLabel"},
            {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
        ],
    )

The same class is usable from a YAML task:

    handler:
        class: Alpha158Fin
        module_path: qsc_predict.alpha158_fin
        kwargs:
            instruments: all
            ...

Single-factor work skips Alpha158 entirely::

    from qsc_predict.alpha158_fin import AlphaFin

    handler = AlphaFin(
        instruments="csi500",
        fields=("pb",),                 # one column: PB0
        start_time="2016-01-01",
        end_time="2026-12-11",
        fit_start_time="2016-01-01",
        fit_end_time="2020-12-31",
    )
    dataset = DatasetH(handler=handler, segments={"train": (...), "test": (...)})
"""

from typing import Optional

from qlib.contrib.data.handler import Alpha158, check_transform_proc
from qlib.contrib.data.loader import Alpha158DL
from qlib.data.dataset.handler import DataHandlerLP

#: the four ratios that become features (``circ_mv`` is a filter, not a feature)
FUND_FIELDS = ("pe_ttm", "pb", "ps_ttm", "main_margin_q")

#: float market cap floor in CNY (8e9 = 80 亿元).  **Off by default**: ``MIN_CIRC_MV`` is
#: ``None``, so the universe is the index membership unchanged.  Set this (or pass
#: ``min_circ_mv=8e9`` / ``--min-circ-mv 8e9``) to re-enable the liquidity screen.
MIN_CIRC_MV = None

#: default label horizon in trading days: 5-day forward return
DEFAULT_LABEL_DAYS = 5
LABEL_NAME = "LABEL0"
#: second label column, emitted only when a handler is asked for a second horizon
ALT_LABEL_NAME = "LABEL_ALT"


def label_expr(days: int = DEFAULT_LABEL_DAYS) -> str:
    """Forward return over ``days`` trading days, the target every handler predicts.

    The horizon has to match the signal it is meant to reward: a 5-day label asks the model
    for short-horizon reversal, so slow-moving fundamental signals (even their rates of
    change) get little weight.  ``days=20`` gives them a monthly window to work in.
    """
    if days < 1:
        raise ValueError(f"label horizon must be at least 1 trading day, got {days}")
    return f"Ref($close, -{days})/Ref($close, -1) - 1"


#: kept for callers that want the default-horizon expression
LABEL_EXPR = label_expr(DEFAULT_LABEL_DAYS)

#: qlib's own label pipeline: drop rows without a label, then cross-sectional z-score
DEFAULT_LEARN_PROCESSORS = [
    {"class": "DropnaLabel"},
    {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
]

#: Alpha158DL's own rolling windows. Kept for reference; the residual style factors are
#: computed over ``ROLLING_WINDOWS`` instead.
PRICE_WINDOWS = (5, 10, 20, 30, 60)

#: rolling windows shared by the price/volume block and the fundamental block: 5x
#: ``PRICE_WINDOWS``, because a ratio that refreshes quarterly barely moves over 5-60
#: days. Defining it here (rather than in ``alpha158_fin_rolling``) lets both handlers
#: use one list without a circular import; that module re-exports it.
ROLLING_WINDOWS = tuple(w * 5 for w in PRICE_WINDOWS)


def circ_mv_filter(min_circ_mv: float = 8e9, fstart_time: str = None, fend_time: str = None) -> dict:
    """Dynamic instruments filter config keeping dates where ``circ_mv >= min_circ_mv``.

    The returned dict is the qlib filter config format consumed by
    ``InstrumentProvider.instruments(..., filter_pipe=[...])``.  ``keep=False`` drops an
    instrument from a date it cannot prove is above the floor, including NaN ``circ_mv``.

    ``fstart_time`` / ``fend_time`` bound the dates qlib has to evaluate.  They default to
    the whole calendar, which is correct but evaluates ``circ_mv`` for every instrument and
    day in the dataset; set them to the dataset window to cut that cost.

    Not applied unless asked for: :data:`MIN_CIRC_MV` is ``None``, so callers should go
    through :func:`filter_pipe_for`, which returns an empty pipeline in that case.
    """
    return {
        "filter_type": "ExpressionDFilter",
        "rule_expression": f"$circ_mv >= {min_circ_mv:.0f}",
        "filter_start_time": fstart_time,
        "filter_end_time": fend_time,
        "keep": False,
    }


def filter_pipe_for(min_circ_mv: Optional[float], fstart_time: str = None, fend_time: str = None) -> list:
    """The filter pipeline to hand qlib: empty when no ``circ_mv`` floor is configured.

    ``min_circ_mv=None`` (the default) means the universe is the index membership exactly as
    the provider stores it -- no size/liquidity screen.
    """
    if min_circ_mv is None:
        return []
    return [circ_mv_filter(min_circ_mv, fstart_time, fend_time)]


def universe_label(min_circ_mv: Optional[float]) -> str:
    """Human-readable description of the universe rule, for logs and manifests."""
    if min_circ_mv is None:
        return "index membership, no circ_mv floor"
    return f"circ_mv >= {min_circ_mv:.0f}"


def normalize_fields(fields=FUND_FIELDS) -> tuple:
    """Validate a fundamental-field selection: lower-case, ``$``-free, de-duplicated, ordered.

    Accepts a single name as well as a sequence, so ``fields="pb"`` and ``fields=("pb",)``
    mean the same thing.  Unknown names raise instead of silently producing an empty handler.
    """
    if isinstance(fields, str):
        fields = (fields,)
    picked = []
    for f in fields:
        f = str(f).lower().lstrip("$")
        if f not in FUND_FIELDS:
            raise ValueError(f"unknown fundamental field {f!r}; choose from {FUND_FIELDS}")
        if f not in picked:
            picked.append(f)
    if not picked:
        raise ValueError("fields must select at least one fundamental factor")
    return tuple(picked)


def fundamental_feature_config(fields=FUND_FIELDS) -> tuple:
    """Expressions / names for the raw ratios: ``$pe_ttm -> PE_TTM0``, ``$pb -> PB0``, ...

    Shared by :class:`AlphaFin` and :class:`Alpha158Fin` so the naming rule (upper-case field
    plus a ``0`` suffix) can only be defined once.
    """
    fields = normalize_fields(fields)
    return ["$%s" % f for f in fields], ["%s0" % f.upper() for f in fields]


class AlphaFin(DataHandlerLP):
    """The four fundamental ratios **without** the Alpha158 price/volume block.

    ``Alpha158Fin`` inherits ``Alpha158``, which is convenient for a combined model but
    unusable for single-factor work: every dataset carries 158 price features whether or not
    the factor under test needs them.  This class wires the same ``circ_mv`` filter and the
    same 5-day label but emits only ``fields``, so ``AlphaFin(fields="pb")`` is a one-column
    feature matrix that can be scored, backtested or neutralised on its own.

    Parameters
    ----------
    fields : str | sequence of str
        Subset of :data:`FUND_FIELDS`.  Order is preserved and duplicates are dropped;
        a single name gives a single-factor handler.
    min_circ_mv : float
        Float market cap floor in CNY, same semantics as :class:`Alpha158Fin`.
    filter_pipe : list
        Overrides the default ``circ_mv`` filter.  Pass ``[]`` to disable it -- useful when a
        factor is meant to be scored across the *whole* market rather than the tradable pool.
    infer_processors, learn_processors, fit_start_time, fit_end_time, process_type
        Forwarded to ``DataHandlerLP`` exactly like ``Alpha158`` does.

    Examples
    --------
    Single factor, tradable universe, default pipeline::

        handler = AlphaFin(instruments="csi500", fields="pb",
                           start_time="2016-01-01", end_time="2026-12-11")

    All four ratios side by side (a multi-factor baseline)::

        handler = AlphaFin(instruments="csi500", fields=FUND_FIELDS, ...)
    """

    def __init__(
        self,
        instruments="csi500",
        start_time=None,
        end_time=None,
        freq="day",
        fields=FUND_FIELDS,
        infer_processors=(),
        learn_processors=None,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        min_circ_mv: Optional[float] = MIN_CIRC_MV,
        label_days: int = DEFAULT_LABEL_DAYS,
        alt_label_days: Optional[int] = None,
        **kwargs,
    ):
        # validate before the loader is built so a typo cannot produce an empty dataset
        self._fin_fields = normalize_fields(fields)
        self._label_days = int(label_days)
        self._alt_label_days = None if alt_label_days is None else int(alt_label_days)
        if filter_pipe is None:
            filter_pipe = filter_pipe_for(min_circ_mv)
        learn_processors = list(DEFAULT_LEARN_PROCESSORS if learn_processors is None else learn_processors)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)
        infer_processors = check_transform_proc(list(infer_processors), fit_start_time, fit_end_time)

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": self.get_feature_config(),
                    "label": kwargs.pop("label", self.get_label_config()),
                },
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    @property
    def fields(self) -> tuple:
        """The fundamental fields this handler emits, in order."""
        return self._fin_fields

    def get_feature_config(self):
        return fundamental_feature_config(self._fin_fields)

    def get_label_config(self):
        # a second label column lets a dual-horizon blend train each leg on its own target
        exprs, names = [label_expr(self._label_days)], [LABEL_NAME]
        if self._alt_label_days is not None:
            exprs.append(label_expr(self._alt_label_days))
            names.append(ALT_LABEL_NAME)
        return exprs, names


class Alpha158Fin(Alpha158):
    """``Alpha158`` + ``$pe_ttm``, ``$pb``, ``$ps_ttm``, ``$main_margin_q``.

    Parameters
    ----------
    min_circ_mv : float
        Float market cap floor in CNY applied as a dynamic filter; ignored when an explicit
        ``filter_pipe`` is passed.
    filter_pipe : list
        Overrides the default ``circ_mv`` filter.  Pass ``[]`` to disable universe filtering.
    fields : str | sequence of str
        Which ratios to append.  Defaults to all four; pass a single name to test one factor
        alongside the price/volume block (e.g. ``fields="pb"`` -> 159 columns).
    """

    def __init__(
        self,
        *args,
        min_circ_mv: Optional[float] = MIN_CIRC_MV,
        filter_pipe=None,
        fields=FUND_FIELDS,
        label_days: int = DEFAULT_LABEL_DAYS,
        alt_label_days: Optional[int] = None,
        **kwargs,
    ):
        self._fin_fields = normalize_fields(fields)
        self._label_days = int(label_days)
        self._alt_label_days = None if alt_label_days is None else int(alt_label_days)
        if filter_pipe is None:
            filter_pipe = filter_pipe_for(min_circ_mv)
        super().__init__(*args, filter_pipe=filter_pipe, **kwargs)

    @property
    def fields(self) -> tuple:
        """The fundamental fields appended after the Alpha158 columns."""
        return self._fin_fields

    def get_feature_config(self):
        conf = {
            "kbar": {},
            "price": {
                "windows": [0],
                "feature": ["OPEN", "HIGH", "LOW", "VWAP"],
            },
            # the same horizon scale as the fundamental rolling block (MA25/STD100/ROC300
            # rather than Alpha158DL's default MA5/STD20/ROC60)
            "rolling": {"windows": list(ROLLING_WINDOWS)},
        }
        fields, names = Alpha158DL.get_feature_config(conf)
        f_fields, f_names = fundamental_feature_config(getattr(self, "_fin_fields", FUND_FIELDS))
        return fields + f_fields, names + f_names

    def get_label_config(self):
        # forward return over ``label_days``: measured over 10 rolling windows, the 1-day
        # label qlib defaults to carries lower signal-to-noise (gross excess 4.97 %/yr vs
        # 6.76 %/yr at 5 days).  ``alt_label_days`` adds a second column for dual-horizon runs.
        exprs, names = [label_expr(self._label_days)], [LABEL_NAME]
        if self._alt_label_days is not None:
            exprs.append(label_expr(self._alt_label_days))
            names.append(ALT_LABEL_NAME)
        return exprs, names
