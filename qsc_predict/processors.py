"""Drop-in replacements for qlib's slowest data processors.

qlib's ``ProcessInf`` groups the frame by date and then loops over every column in
Python (``DataFrame.replace`` + ``.mean()`` per column per date), and it wraps that in a
resample-by-month joblib fan-out.  On a 282-column Alpha158 matrix that is ~1800 dates x
282 columns of pandas calls for a block of data that usually contains no ``inf`` at all --
measured at 267s per rolling window, more than a third of the whole handler build.

:class:`FastProcessInf` computes the identical result in one vectorised pass, and skips
the work entirely when the frame has no infinities (the common case).
"""

import numpy as np

from qlib.data.dataset.processor import Processor

__all__ = ["FastProcessInf"]


class FastProcessInf(Processor):
    """Replace ``+inf`` / ``-inf`` with that date's cross-sectional mean of finite values.

    Semantically identical to :class:`qlib.data.dataset.processor.ProcessInf`, which
    substitutes, for every date and every column, the mean of the non-infinite entries of
    that column on that date.  This version does it with one ``groupby(...).transform``
    instead of a per-date Python loop, and returns immediately when nothing is infinite.
    """

    def __call__(self, df):
        is_inf = np.isinf(df)
        if not is_inf.to_numpy().any():
            # nothing to repair: skip the groupby entirely
            return df

        finite = df.mask(is_inf)
        if "datetime" in df.index.names:
            replacement = finite.groupby(level="datetime").transform("mean")
        else:
            replacement = finite.mean(axis=0)
        return df.where(~is_inf, replacement)
