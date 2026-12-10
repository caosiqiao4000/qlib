"""Verify that the dumped fundamental bins are readable as qlib expressions.

Usage:  python _verify_bins.py [qlib_dir] SYMBOL [SYMBOL ...]

Note: qlib's default ``kernels`` uses a ProcessPoolExecutor; on Windows a module-level
script is re-imported by the spawned children, so everything must live under a
``__main__`` guard (or ``kernels`` must be pinned to 1).
"""
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    import qlib
    from qlib.data import D

    args = sys.argv[1:]
    root = Path.home() / ".qlib" / "qlib_data" / "cn_data"
    if args and Path(args[0]).exists():
        root = Path(args.pop(0))
    symbols = args or ["SH600000", "SH600004", "SZ000002"]

    qlib.init(provider_uri=str(root), region="cn", kernels=1)
    pd.set_option("display.width", 220)

    expr = ["$close", "$pe_ttm", "$pb", "$ps_ttm", "$circ_mv", "$main_margin_q", "Mean($pe_ttm, 20)"]
    print(f"--- {root} | {symbols} | 2011-01-04 ---")
    print(D.features(symbols, expr, start_time="2011-01-04", end_time="2011-01-06", freq="day"))
    print("\n--- latest window ---")
    print(D.features(symbols, expr, start_time="2026-12-01", end_time="2026-12-04", freq="day"))
    print("\n--- cross-sectional / time-series ops over new fields ---")
    print(
        D.features(
            symbols,
            ["$pe_ttm / Mean($pe_ttm, 250)", "Rank($pb, 5)", "Ref($ps_ttm, 5)", "$circ_mv / 1e8"],
            start_time="2026-12-03",
            end_time="2026-12-04",
            freq="day",
        )
    )


if __name__ == "__main__":
    main()
