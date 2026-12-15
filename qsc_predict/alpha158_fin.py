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

``circ_mv`` is *not* a signal -- it is a size/liquidity proxy -- so it is used as a dynamic
instrument filter instead: an instrument only participates on dates where its float market
cap is at least ``min_circ_mv`` (default 8e9 CNY, i.e. 80 亿元).  Dates without a known
``circ_mv`` are excluded rather than kept, because a missing market cap cannot be verified
against the floor.

Usage::

    from qsc_predict.alpha158_fin import Alpha158Fin

    handler = Alpha158Fin(
        instruments="all",              # circ_mv >= 8e9 is applied on top of this market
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
"""

from qlib.contrib.data.handler import Alpha158
from qlib.contrib.data.loader import Alpha158DL

#: the four ratios that become features (``circ_mv`` is a filter, not a feature)
FUND_FIELDS = ("pe_ttm", "pb", "ps_ttm", "main_margin_q")

#: float market cap floor in CNY (8e9 = 80 亿元)
MIN_CIRC_MV = 8e9

#: Alpha158DL's own rolling windows. Kept for reference; the residual style factors are
#: computed over ``ROLLING_WINDOWS`` instead.
PRICE_WINDOWS = (5, 10, 20, 30, 60)

#: rolling windows shared by the price/volume block and the fundamental block: 5x
#: ``PRICE_WINDOWS``, because a ratio that refreshes quarterly barely moves over 5-60
#: days. Defining it here (rather than in ``alpha158_fin_rolling``) lets both handlers
#: use one list without a circular import; that module re-exports it.
ROLLING_WINDOWS = tuple(w * 5 for w in PRICE_WINDOWS)


def circ_mv_filter(min_circ_mv: float = MIN_CIRC_MV, fstart_time: str = None, fend_time: str = None) -> dict:
    """Dynamic instruments filter config keeping dates where ``circ_mv >= min_circ_mv``.

    The returned dict is the qlib filter config format consumed by
    ``InstrumentProvider.instruments(..., filter_pipe=[...])``.  ``keep=False`` drops an
    instrument from a date it cannot prove is above the floor, including NaN ``circ_mv``.

    ``fstart_time`` / ``fend_time`` bound the dates qlib has to evaluate.  They default to
    the whole calendar, which is correct but evaluates ``circ_mv`` for every instrument and
    day in the dataset; set them to the dataset window to cut that cost.
    """
    return {
        "filter_type": "ExpressionDFilter",
        "rule_expression": f"$circ_mv >= {min_circ_mv:.0f}",
        "filter_start_time": fstart_time,
        "filter_end_time": fend_time,
        "keep": False,
    }


class Alpha158Fin(Alpha158):
    """``Alpha158`` + ``$pe_ttm``, ``$pb``, ``$ps_ttm``, ``$main_margin_q``.

    Parameters
    ----------
    min_circ_mv : float
        Float market cap floor in CNY applied as a dynamic filter; ignored when an explicit
        ``filter_pipe`` is passed.
    filter_pipe : list
        Overrides the default ``circ_mv`` filter.  Pass ``[]`` to disable universe filtering.
    """

    def __init__(self, *args, min_circ_mv: float = MIN_CIRC_MV, filter_pipe=None, **kwargs):
        if filter_pipe is None:
            filter_pipe = [circ_mv_filter(min_circ_mv)]
        super().__init__(*args, filter_pipe=filter_pipe, **kwargs)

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
        fields = fields + ["$%s" % f for f in FUND_FIELDS]
        names = names + ["%s0" % f.upper() for f in FUND_FIELDS]
        return fields, names
    
    def get_label_config(self):
        # 5-day forward return: measured over 10 rolling windows, the 1-day label qlib
        # defaults to carries lower signal-to-noise (gross excess 4.97 %/yr vs 6.76 %/yr)
        return ["Ref($close, -5)/Ref($close, -1) - 1"], ["LABEL0"]
    
