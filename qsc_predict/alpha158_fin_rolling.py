#  Copyright (c) Microsoft Corporation.
#  Licensed under the MIT License.
"""Alpha158Fin plus rolling statistics of the fundamental factors.

``Alpha158DL``'s ``rolling`` block turns ``$close``/``$volume`` into windowed factors
(``MA5``, ``STD20``, ``ROC60``, ...) but only reads price and volume bins.  The fundamental
fields are ordinary qlib bins too, so the same rolling operators apply.  This module extends
``Alpha158Fin`` (which emits the four raw ratios) with their windowed variants, without
touching ``qlib/contrib/data``:

    PE_TTM_MA25    Mean($pe_ttm, 25)          smoothed valuation level
    PB_STD100      Std($pb, 100)              valuation dispersion
    PS_TTM_ROC300  Ref($ps_ttm, 300)/$ps_ttm  re-rating speed, scale-free like Alpha158 ROC
    MAIN_MARGIN_Q_RANK50  Rank($main_margin_q, 50)   percentile in its own 50d history
    PE_TTM_BETA100 Slope($pe_ttm, 100)/$pe_ttm       trend per day, relative to level
    PB_RSQR100     Rsquare($pb, 100)          how linear that trend is, 0 to 1

The generated set is 158 + len(FUND_FIELDS) * len(include) * len(windows) columns and is
appended after the standard Alpha158 columns, so nothing upstream shifts.  Both blocks use
``ROLLING_WINDOWS = (25, 50, 100, 150, 300)``, i.e. 5x Alpha158DL's price windows, so the
price/volume factors share the horizon scale of the quarterly fundamentals.

Usage::

    from qsc_predict.alpha158_fin_rolling import Alpha158FinRolling

    handler = Alpha158FinRolling(
        instruments="all",
        start_time="2011-01-01",
        end_time="2026-12-11",
        fit_start_time="2011-01-01",
        fit_end_time="2018-12-31",
        windows=[25, 100, 300],
        include=["MA", "STD", "ROC", "RANK", "BETA", "RSQR"],
    )

The ``circ_mv >= 8e9`` universe filter is inherited from ``Alpha158Fin``.
"""

from qsc_predict.alpha158_fin import FUND_FIELDS, PRICE_WINDOWS, ROLLING_WINDOWS, Alpha158Fin

__all__ = [
    "Alpha158FinRolling",
    "PRICE_WINDOWS",
    "ROLLING_WINDOWS",
    "ROLLING_OPS",
    "rolling_fundamental_features",
]

#: default rolling operators, all of them scale-free or level-preserving
ROLLING_OPS = ("MA", "STD", "ROC", "RANK", "BETA", "RSQR")


def rolling_fundamental_features(feature=FUND_FIELDS, windows=ROLLING_WINDOWS, include=ROLLING_OPS):
    """Build the expressions/names for rolling features of the fundamental factors.

    ``include`` picks the operators, mirroring the ``include`` key of the ``rolling`` block;
    an operator not in ``include`` is skipped.  Names are prefixed with the field so they
    cannot collide with the ``$close``-based ``MA25``/``STD100``/``ROC300`` columns.
    """
    fields = []
    names = []
    for f in feature:
        f = f.lower()
        for op in include:
            for d in windows:
                if op == "MA":
                    fields += ["Mean($%s, %d)" % (f, d)]
                elif op == "STD":
                    fields += ["Std($%s, %d)" % (f, d)]
                elif op == "ROC":
                    fields += ["Ref($%s, %d)/$%s" % (f, d, f)]
                elif op == "RANK":
                    fields += ["Rank($%s, %d)" % (f, d)]
                elif op == "BETA":
                    # <FIELD>_BETA<d>, e.g. PE_TTM_BETA100 = Slope($pe_ttm, 100)/$pe_ttm:
                    # daily trend of the ratio divided by its level, so it is unit-free
                    fields += ["Slope($%s, %d)/$%s" % (f, d, f)]
                elif op == "RSQR":
                    # <FIELD>_RSQR<d>, e.g. PB_RSQR100 = Rsquare($pb, 100): how linear that
                    # trend is, 0 (noisy) to 1 (a straight line)
                    fields += ["Rsquare($%s, %d)" % (f, d)]
                else:
                    raise ValueError("Unknown rolling operator for fundamentals: %s" % op)
                names += ["%s_%s%d" % (f.upper(), op, d)]
    return fields, names


class Alpha158FinRolling(Alpha158Fin):
    """``Alpha158Fin`` + rolling statistics of ``$pe_ttm``, ``$pb``, ``$ps_ttm``, ``$main_margin_q``.

    Parameters
    ----------
    windows : sequence of int
        Rolling windows applied to each fundamental field.
    include : sequence of str
        Rolling operators, a subset of ``("MA", "STD", "ROC", "RANK", "BETA", "RSQR")``.
    """

    def __init__(self, *args, windows=ROLLING_WINDOWS, include=ROLLING_OPS, **kwargs):
        self._fund_windows = list(windows)
        self._fund_include = list(include)
        super().__init__(*args, **kwargs)

    def get_feature_config(self):
        fields, names = super().get_feature_config()
        # honour the parent's field selection so `fields="pb"` stays a single-factor test
        # instead of silently rolling all four ratios
        r_fields, r_names = rolling_fundamental_features(self.fields, self._fund_windows, self._fund_include)
        return fields + r_fields, names + r_names
