# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Download PIT fundamental data for an explicit symbol universe.

The upstream PitCollector discovers its universe through ``get_hs_stock_symbols``,
which scrapes eastmoney. That endpoint is frequently unavailable, so this driver
reads the universe from a local qlib instruments file instead and allows sharding
across several processes (each process owns its own baostock session).

Examples
--------
    python run_by_symbols.py download --source_dir ~/.qlib/stock_data/source/pit --start 2011-12-01 --shard 0 --num_shards 4
    python run_by_symbols.py normalize --source_dir ~/.qlib/stock_data/source/pit --normalize_dir ~/.qlib/stock_data/source/pit_normalized
"""

import sys
import time
from pathlib import Path
from typing import List, Optional

import fire
import pandas as pd
import baostock as bs
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent.parent))

from data_collector.base import Normalize  # noqa: E402
from data_collector.pit.collector import PitCollector, PitNormalize  # noqa: E402
from qlib.utils import code_to_fname  # noqa: E402

DEFAULT_SYMBOLS_FILE = Path("~/.qlib/qlib_data/cn_data/instruments/all.txt").expanduser()
PREFIX_TO_SUFFIX = (("SH", ".ss"), ("SZ", ".sz"))


class LocalPitCollector(PitCollector):
    """PitCollector whose universe comes from a given list instead of the network."""

    def __init__(self, symbols: List[str], **kwargs):
        self._symbols = symbols
        super().__init__(**kwargs)

    def get_instrument_list(self) -> List[str]:
        return self._symbols

    def get_data(self, symbol: str, interval: str, start_datetime, end_datetime) -> pd.DataFrame:
        df = pd.DataFrame()
        for attempt in range(3):
            try:
                df = super().get_data(symbol, interval, start_datetime, end_datetime)
            except Exception as e:  # baostock drops connections from time to time
                logger.warning(f"{symbol}: attempt {attempt + 1} failed: {e}")
                df = pd.DataFrame()
            if not df.empty:
                return df
            if self._session_alive(symbol):
                break  # the session is fine, this symbol simply has no statements
            logger.warning(f"{symbol}: baostock session looks dead, reconnecting")
            time.sleep(3)
            self._relogin()
        return df

    @staticmethod
    def _session_alive(probe_symbol: str) -> bool:
        code, exchange = probe_symbol.split(".")
        code = f"{'sh' if exchange == 'ss' else 'sz'}.{code}"
        rs = bs.query_stock_basic(code=code)
        return rs.error_code == "0" and len(getattr(rs, "data", []) or []) > 0

    @staticmethod
    def _relogin():
        bs.logout()
        for _ in range(3):
            if bs.login().error_code == "0":
                return
            time.sleep(10)
        raise RuntimeError("baostock re-login failed")


def load_symbols(symbols_file: Optional[str] = None) -> List[str]:
    """Read a qlib instruments file and keep only SH/SZ A-share stocks."""
    path = Path(symbols_file).expanduser() if symbols_file else DEFAULT_SYMBOLS_FILE
    codes = pd.read_csv(path, sep="\t", header=None, names=["symbol", "start", "end"])["symbol"].tolist()
    symbols = []
    for code in codes:
        code = code.strip().upper()
        for prefix, suffix in PREFIX_TO_SUFFIX:
            if code.startswith(prefix):
                number = code[len(prefix) :]
                if number[:2] in ("60", "68", "00", "30"):
                    symbols.append(number + suffix)
                break
    return sorted(set(symbols))


def get_data_files(source_dir: Path) -> List[Path]:
    return sorted(source_dir.glob("*.csv"))


def download(
    source_dir: str,
    start: str = "2011-12-01",
    end: Optional[str] = None,
    symbols_file: Optional[str] = None,
    interval: str = "quarterly",
    shard: int = 0,
    num_shards: int = 1,
):
    source_dir = Path(source_dir).expanduser()
    source_dir.mkdir(parents=True, exist_ok=True)
    logger.add(source_dir.joinpath(f"download_shard{shard}.log"), level="INFO")
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    symbols = load_symbols(symbols_file)
    symbols = [s for i, s in enumerate(symbols) if i % int(num_shards) == int(shard)]

    collector = LocalPitCollector(
        symbols,
        save_dir=source_dir,
        start=start,
        end=end,
        interval=interval,
        max_workers=1,
        max_collector_count=1,
    )

    # resume: skip symbols whose csv is already present and non-empty
    existing = {f.stem.upper() for f in get_data_files(source_dir) if f.stat().st_size > 0}
    todo = [s for s in symbols if code_to_fname(collector.normalize_symbol(s)).upper() not in existing]
    logger.info(f"shard {shard}: {len(symbols)} symbols, {len(symbols) - len(todo)} already done, {len(todo)} to go")

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login.error_msg}")
    try:
        collector.instrument_list = todo
        collector.collector_data()
    finally:
        bs.logout()

    failed = [s for s in todo if not _saved(collector, source_dir, s)]
    if failed:
        fail_file = source_dir.joinpath(f"_failed_shard{shard}.txt")
        fail_file.write_text("\n".join(failed), encoding="utf-8")
        logger.warning(f"{len(failed)} symbols produced no data, listed in {fail_file}")


def _saved(collector: LocalPitCollector, source_dir: str, symbol: str) -> bool:
    fname = code_to_fname(collector.normalize_symbol(symbol))
    path = Path(source_dir).expanduser().joinpath(f"{fname}.csv")
    return path.exists() and path.stat().st_size > 0


def normalize(source_dir: str, normalize_dir: str, interval: str = "quarterly", max_workers: int = 8):
    Normalize(
        source_dir=source_dir,
        target_dir=normalize_dir,
        normalize_class=PitNormalize,
        max_workers=max_workers,
        interval=interval,
    ).normalize()


if __name__ == "__main__":
    fire.Fire({"download": download, "normalize": normalize, "symbols": load_symbols})
