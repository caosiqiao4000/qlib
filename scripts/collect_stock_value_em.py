# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Collect daily valuation metrics from Eastmoney's 估值分析 (akshare.stock_value_em).

Fields: PE(TTM), PEG, PB(MRQ), 流通市值, PS(TTM).
Note: the underlying report (RPT_VALUEANALYSIS_DET) only starts in 2018-01.

Examples
--------
    python collect_stock_value_em.py --workers 8
    python collect_stock_value_em.py --start 2018-01-01 --limit 20
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import pandas as pd
from loguru import logger

DEFAULT_INSTRUMENTS = Path("~/.qlib/qlib_data/cn_data/instruments/all.txt").expanduser()
DEFAULT_OUT = Path(__file__).resolve().parent.parent.joinpath("data", "valuation")
FIELDS = {
    "PE(TTM)": "pe_ttm",
    "PEG值": "peg",
    "市净率": "pb",
    "流通市值": "circ_mv",
    "市销率": "ps_ttm",
}
A_SHARE_PREFIXES = ("SH60", "SH68", "SZ00", "SZ30")


def load_symbols(instruments: Path):
    df = pd.read_csv(instruments, sep="\t", header=None, names=["symbol", "start", "end"])
    df = df[df["symbol"].str[:4].isin(A_SHARE_PREFIXES)]
    return df["symbol"].tolist()


def fetch_one(symbol: str, start: str):
    code = symbol[2:]
    df = ak.stock_value_em(symbol=code)
    if df is None or df.empty:
        raise ValueError("empty")
    df = df.rename(columns=FIELDS)
    cols = ["date"] + list(FIELDS.values())
    df = df.rename(columns={"数据日期": "date"})[cols]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["date"] >= pd.Timestamp(start)].sort_values("date")
    if df.empty:
        raise ValueError(f"no rows after {start}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruments", default=str(DEFAULT_INSTRUMENTS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--start", default="2011-12-01")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    daily = out.joinpath("daily")
    daily.mkdir(parents=True, exist_ok=True)
    symbols = load_symbols(Path(args.instruments))
    if args.limit:
        symbols = symbols[: args.limit]
    todo = [s for s in symbols if not daily.joinpath(f"{s}.csv").exists()]
    logger.info(f"{len(symbols)} symbols, {len(symbols) - len(todo)} cached, {len(todo)} to fetch")

    errors = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, s, args.start): s for s in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            symbol = futures[fut]
            try:
                df = fut.result()
                df.to_csv(daily.joinpath(f"{symbol}.csv"), index=False)
            except Exception as e:
                errors.append(f"{symbol}\t{type(e).__name__}\t{e}")
            if i % 200 == 0:
                rate = i / (time.time() - t0)
                logger.info(f"{i}/{len(todo)} done, {rate:.1f}/s, errors {len(errors)}")

    out.joinpath("_errors.txt").write_text("\n".join(errors), encoding="utf-8")
    logger.info(f"fetched {len(todo) - len(errors)}, errors {len(errors)}, see {out / '_errors.txt'}")

    frames = []
    for f in sorted(daily.glob("*.csv")):
        df = pd.read_csv(f, parse_dates=["date"])
        df.insert(0, "symbol", f.stem)
        frames.append(df)
    if frames:
        merged = pd.concat(frames, ignore_index=True)
        merged.to_parquet(out.joinpath("stock_value_em.parquet"), index=False)
        logger.info(
            f"merged {len(merged):,} rows x {merged.shape[1]} cols -> {out / 'stock_value_em.parquet'}, "
            f"{merged['symbol'].nunique()} symbols, {merged['date'].min()} -> {merged['date'].max()}"
        )


if __name__ == "__main__":
    main()
