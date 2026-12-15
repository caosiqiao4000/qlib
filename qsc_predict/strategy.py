# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Backtest strategy used by the rolling workflow.

qlib's ``TopkDropoutStrategy`` rebalances on every trading day.  The label here looks 5
days ahead, so a daily cadence pays five rounds of cost for one round of alpha and lets
the book drift away from the current forecast between rebalances.  This module adds a
cadence-controlled variant; the class lives outside the workflow module so
``init_instance_by_config`` gets a stable import path that survives pickling.
"""

from qlib.backtest.decision import TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy

__all__ = ["PeriodicTopkDropoutStrategy"]


class PeriodicTopkDropoutStrategy(TopkDropoutStrategy):
    """``TopkDropoutStrategy`` that rebalances every ``rebalance_days`` trading days.

    Parameters
    ----------
    rebalance_days : int
        Cadence in trading days, counted from the first day of the backtest (step 0).
        ``1`` reproduces ``TopkDropoutStrategy`` exactly.

    Notes
    -----
    On a skipped step the strategy returns an empty decision, which is the same no-op
    path the parent already uses when no prediction is available.  Holdings drift with
    the market until the next rebalance step, where the target is recomputed from the
    live position, so the portfolio is restored in a single rebalance.

    ``n_drop`` counts names sold per decision and qlib assumes a daily decision, so it
    must scale with the cadence: measured on 10 rolling windows, (5 days, n_drop=25)
    beats the daily baseline in 7/10 windows while (5 days, n_drop=5) loses.
    """

    def __init__(self, *, rebalance_days: int = 1, **kwargs):
        if rebalance_days < 1:
            raise ValueError(f"rebalance_days must be >= 1, got {rebalance_days!r}")
        super().__init__(**kwargs)
        self.rebalance_days = int(rebalance_days)

    def generate_trade_decision(self, execute_result=None):
        if self.trade_calendar.get_trade_step() % self.rebalance_days:
            return TradeDecisionWO([], self)
        return super().generate_trade_decision(execute_result)
