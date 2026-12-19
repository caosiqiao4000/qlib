"""Two-leg model blending: a price-volume model and a fundamental model.

The 282-feature stack trains one LightGBM over everything, and feature importance shows the
158 price-volume columns dominate while the fundamental block is drowned out (the raw ratios
do not even reach the top 30).  Training the two blocks separately and composing their scores
lets each model use its own signal without the other one crowding it out, and makes the
contribution of the fundamental block measurable instead of implicit.

The blend weight is chosen on the *validation* segment of each window -- never on test -- so
the walk-forward protocol stays honest.  A fixed weight can be supplied instead, which is what
you want for a controlled comparison (0 = price-volume only, 1 = fundamental only).

Usage::

    from qsc_predict.blend import TwoLegBlend

    model = TwoLegBlend(
        model_config=LGB_CONFIG,          # the same config each leg instantiates
        split_features=my_split_fn,       # (dataset) -> (price_names, fundamental_names)
    )
    model.fit(dataset)
    model.predict(dataset)                # blended score, ready for the backtest
"""

from copy import deepcopy

import numpy as np
import pandas as pd

from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

__all__ = ["SubsetDataset", "ColumnSubsetModel", "TwoLegBlend"]

#: candidate blend weights searched on the validation segment
DEFAULT_WEIGHT_GRID = tuple(round(i * 0.05, 2) for i in range(21))


def _cross_sectional_zscore(score: pd.Series) -> pd.Series:
    """Z-score each date's cross-section so two legs' raw scores become comparable.

    Both legs predict the same label, but their scales differ per model and per window, so
    adding raw scores would let whichever model happens to output a wider range dominate.
    Ranking is unaffected by the transform, which is all ``PeriodicTopkDropoutStrategy``
    ultimately uses.
    """
    score = score.astype("float64")
    grouped = score.groupby(level="datetime")
    std = grouped.transform("std").replace(0.0, np.nan)
    return (score - grouped.transform("mean")) / std


def _mean_rank_ic(pred: pd.Series, label: pd.Series) -> float:
    """Average per-date Spearman correlation between score and label."""
    frame = pd.concat({"p": pred, "y": label}, axis=1).dropna()
    if frame.empty:
        return float("nan")

    def _per_date(group: pd.DataFrame) -> float:
        if len(group) < 5:
            return np.nan
        return group["p"].corr(group["y"], method="spearman")

    return frame.groupby(level="datetime").apply(_per_date).mean()


class SubsetDataset:
    """A ``DatasetH`` view restricted to a subset of feature columns, and optionally one label.

    A dual-horizon run puts two label columns on the handler; each leg must see exactly one,
    otherwise ``LGBModel`` would ravel a two-column label into the wrong target vector.
    """

    def __init__(self, dataset, feature_names, label_name=None):
        self._dataset = dataset
        self._keep = set(str(n) for n in feature_names)
        self._label_name = None if label_name is None else str(label_name)

    def prepare(self, segments, col_set=None, data_key=None, **kwargs):
        df = self._dataset.prepare(segments, col_set=col_set, data_key=data_key, **kwargs)
        if not isinstance(df, pd.DataFrame):
            return df
        if isinstance(df.columns, pd.MultiIndex):
            # (block, name) pairs -- keep every non-feature block, then the wanted features
            keep = []
            for col in df.columns:
                block, name = col[0], str(col[1])
                if block == "feature":
                    if name in self._keep:
                        keep.append(col)
                elif block == "label":
                    if self._label_name is None or name == self._label_name:
                        keep.append(col)
                else:
                    keep.append(col)
            return df.loc[:, keep]
        if self._label_name is not None:
            df = df.loc[:, [c for c in df.columns if str(c) in self._keep or str(c) == self._label_name]]
            return df
        return df.loc[:, [c for c in df.columns if str(c) in self._keep]]

    def __getattr__(self, item):
        return getattr(self._dataset, item)


class ColumnSubsetModel:
    """A qlib model that only ever sees ``feature_names`` (and one label) from its dataset."""

    def __init__(self, model_config: dict, feature_names, label_name=None):
        self._config = deepcopy(model_config)
        self._feature_names = [str(n) for n in feature_names]
        self._label_name = label_name
        self._model = None

    @property
    def feature_names(self):
        return list(self._feature_names)

    def _view(self, dataset):
        return SubsetDataset(dataset, self._feature_names, self._label_name)

    def fit(self, dataset, **kwargs):
        self._model = init_instance_by_config(deepcopy(self._config))
        self._model.fit(self._view(dataset), **kwargs)
        return self

    def predict(self, dataset, segment="test"):
        return self._model.predict(self._view(dataset), segment=segment)

    def __getattr__(self, item):
        # expose the fitted booster (feature_importance, feature_name, ...) to callers
        if item == "_model":
            raise AttributeError(item)
        return getattr(self._model, item)


class TwoLegBlend:
    """Blend a price-volume leg and a fundamental leg into one score.

    ``split_features`` receives the training dataset and returns ``(price_names,
    fundamental_names)``; it is called once per ``fit`` because the column order lives on the
    prepared frame, not in the handler config.
    """

    def __init__(
        self,
        model_config: dict,
        split_features,
        weight=None,
        weight_grid=DEFAULT_WEIGHT_GRID,
        label_names=(None, None),
        blend_label=None,
    ):
        self._config = deepcopy(model_config)
        self._split_features = split_features
        self._fixed_weight = weight
        self._grid = tuple(weight_grid)
        self._label_names = tuple(label_names)
        #: label used to pick the weight -- the holding horizon, not the training horizon
        self._blend_label = blend_label
        self.price_model = None
        self.fundamental_model = None
        self.weight_ = None
        #: diagnostics, one dict per fitted window
        self.history_ = {}

    def fit(self, dataset, **kwargs):
        price_names, fund_names = self._split_features(dataset)
        if not price_names or not fund_names:
            raise ValueError(
                f"blend needs both blocks, got {len(price_names)} price-volume and "
                f"{len(fund_names)} fundamental features -- the handler must expose both "
                "(e.g. Alpha158FinRolling), not a single-factor handler"
            )
        self.price_model = ColumnSubsetModel(self._config, price_names, self._label_names[0]).fit(dataset, **kwargs)
        self.fundamental_model = ColumnSubsetModel(self._config, fund_names, self._label_names[1]).fit(dataset, **kwargs)

        price_valid = _cross_sectional_zscore(self.price_model.predict(dataset, "valid"))
        fund_valid = _cross_sectional_zscore(self.fundamental_model.predict(dataset, "valid"))
        label = dataset.prepare("valid", col_set="label", data_key=DataHandlerLP.DK_L)
        if isinstance(label, pd.DataFrame):
            if self._blend_label is not None and self._blend_label in label.columns:
                label = label[self._blend_label]
            else:
                label = label.iloc[:, 0]

        price_ic = _mean_rank_ic(price_valid, label)
        fund_ic = _mean_rank_ic(fund_valid, label)
        if self._fixed_weight is None:
            scores = {w: _mean_rank_ic(w * price_valid + (1 - w) * fund_valid, label) for w in self._grid}
            # a NaN weight cannot be compared; drop those before picking the maximum
            usable = {w: v for w, v in scores.items() if np.isfinite(v)}
            self.weight_ = max(usable, key=usable.get) if usable else 0.5
            self.history_ = {
                "weight": self.weight_,
                "weight_source": "valid_ic",
                "price_valid_ic": price_ic,
                "fundamental_valid_ic": fund_ic,
                "blended_valid_ic": usable.get(self.weight_, float("nan")),
                "n_price": len(price_names),
                "n_fundamental": len(fund_names),
            }
        else:
            self.weight_ = float(self._fixed_weight)
            self.history_ = {
                "weight": self.weight_,
                "weight_source": "fixed",
                "price_valid_ic": price_ic,
                "fundamental_valid_ic": fund_ic,
                "blended_valid_ic": _mean_rank_ic(
                    self.weight_ * price_valid + (1 - self.weight_) * fund_valid, label
                ),
                "n_price": len(price_names),
                "n_fundamental": len(fund_names),
            }
        return self

    def predict(self, dataset, segment="test"):
        price = _cross_sectional_zscore(self.price_model.predict(dataset, segment))
        fund = _cross_sectional_zscore(self.fundamental_model.predict(dataset, segment))
        return (self.weight_ * price + (1 - self.weight_) * fund).rename("score")
