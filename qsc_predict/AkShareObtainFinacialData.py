# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Build 15 years of A-share valuation / profitability factors and dump them as qlib binaries.

Fields produced (daily, one ``<field>.day.bin`` per instrument, dropped straight into a
qlib dataset so they can be combined with ``$close`` / ``$volume`` in expressions):

===============  =====================================================
field            definition
===============  =====================================================
pe_ttm           PE(TTM)     = 总市值 / 归母净利润(TTM)
pb               市净率      = 总市值 / 归母净资产(最新一期)
circ_mv          流通市值    = 未复权收盘价 * 流通股本            (元)
ps_ttm           市销率(TTM) = 总市值 / 营业总收入(TTM)
main_margin_q    季度主营利润率 = (营业收入-营业成本-税金及附加)/营业收入 (%)，单季
===============  =====================================================

Why the ratios are derived instead of scraped
---------------------------------------------
The Eastmoney 估值分析 endpoint used by the previous version of this script
(``akshare.stock_value_em``) was removed in akshare >= 1.15 and in any case only went
back to 2018. The two other free per-stock valuation sources are unusable for a daily
15-year panel: ``stock_a_indicator_lg`` is behind a legulegu anti-bot wall, and
``stock_zh_valuation_baidu`` returns a *downsampled* series (~15-day spacing). So the
ratios are recomputed from three raw inputs that all reach back before 2011:

* prices          -> read locally from the qlib dataset (``raw_close = $close / $factor``),
                      so no price download is needed and the factors line up with ``$close``
* share capital   -> ``stock_share_change_cninfo`` (总股本 / 已流通股份, 万股 -> 股)
* fundamentals    -> Eastmoney 利润表 + 资产负债表, aligned by **公告日 NOTICE_DATE**
                      (+``--lag`` days) instead of 报告期, which keeps the factors PIT-safe

Data flow
---------
``fetch`` writes ``<out>/{shares,quarterly,daily}/<SYMBOL>.csv``; ``dump`` converts
``<out>/daily`` into ``<qlib_dir>/features/<symbol>/<field>.day.bin``. Every stage is
resumable: an existing cache file is reused unless ``--overwrite`` is given.

Symbols with no vendor data at all -- almost always fully delisted names, which cninfo stops
serving and Sina / Eastmoney no longer list -- are recorded in ``<out>/_skips.txt`` and skipped
on later runs instead of being retried. Transient failures land in ``<out>/_errors.txt`` and are
retried by simply running ``fetch`` again.

The dump stage is *additive*: it only creates new ``.bin`` files and never rewrites
``calendars/day.txt`` or ``instruments/all.txt`` (rewriting them would silently shift
the ``start_index`` of every existing price bin). Writes are atomic (tmp + replace).

Examples
--------
    # 1) smoke test on 3 names, then materialise the bins
    python AkShareObtainFinacialData.py all --limit 3

    # 2) full backfill (~5000 A-shares, several hours, resumable)
    python AkShareObtainFinacialData.py fetch --workers 6
    python AkShareObtainFinacialData.py dump

    # 3) inspect a single instrument after dumping
    python AkShareObtainFinacialData.py dump --verify SH600519

    # 4) dump while `fetch` is still running (ignores freshly written CSVs)
    python AkShareObtainFinacialData.py dump --min-age 300
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import akshare as ak
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
#: private mirror (prices synced by ``sync_provider.py``) -- dumping here instead of the
#: official ``cn_data`` keeps the factor bins alive across the daily price update
DEFAULT_QLIB_DIR = Path("~/.qlib/qlib_data/cn_data_fin").expanduser()
DEFAULT_OUT = REPO_ROOT / "data" / "financial"
DEFAULT_START = "2011-01-01"  # ~15 years

# qlib field names (must stay python identifiers so that `$pe_ttm` parses)
FIELDS: Dict[str, str] = {
    "pe_ttm": "PE(TTM)",
    "pb": "市净率",
    "circ_mv": "流通市值(元)",
    "ps_ttm": "市销率(TTM)",
    "main_margin_q": "季度主营利润率(%)",
}

A_SHARE_PREFIXES = ("SH60", "SH68", "SZ00", "SZ30", "BJ")

SHARES_SUBDIR = "shares"
QUARTERLY_SUBDIR = "quarterly"
DAILY_SUBDIR = "daily"

#: 申万 industry history, consumed by ``qsc_predict.neutralize.CSNeutralize``
INDUSTRY_FILE = "industry_sw.csv"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _retry(fn, tries: int = 3, sleep: float = 1.0):
    """Retry a throttled / flaky vendor call with exponential backoff."""
    last: Optional[Exception] = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - vendor libs raise many types
            last = e
            time.sleep(sleep * (2**i))
    raise last  # type: ignore[misc]


# --------------------------------------------------------------------------------------
# qlib binary I/O
# --------------------------------------------------------------------------------------
def read_calendar(qlib_dir: Path) -> List[pd.Timestamp]:
    path = Path(qlib_dir).expanduser() / "calendars" / "day.txt"
    cal = [pd.Timestamp(x.strip()) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not cal:
        raise ValueError(f"empty calendar: {path}")
    return cal


def read_instruments(qlib_dir: Path) -> pd.DataFrame:
    path = Path(qlib_dir).expanduser() / "instruments" / "all.txt"
    df = pd.read_csv(path, sep="\t", header=None, names=["symbol", "start", "end"])
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    return df


def read_bin(path: Path, calendar: List[pd.Timestamp]) -> pd.Series:
    """Read a qlib ``.day.bin`` (float32: [start_index, values...]) into a date-indexed series."""
    path = Path(path)
    if not path.exists():
        return pd.Series(dtype="float64")
    raw = np.fromfile(path, dtype="<f")
    if raw.size < 2:
        return pd.Series(dtype="float64")
    start = int(raw[0])
    values = raw[1:].astype("float64")
    dates = calendar[start : start + len(values)]
    return pd.Series(values[: len(dates)], index=pd.DatetimeIndex(dates), name=path.stem)


def write_bin(path: Path, start_index: int, values: np.ndarray) -> None:
    """Atomically write ``[start_index, *values]`` as a little-endian float32 qlib bin."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.hstack([[float(start_index)], np.asarray(values, dtype="float64")]).astype("<f")
    tmp = path.with_name(path.name + ".tmp")
    payload.tofile(str(tmp))
    os.replace(tmp, path)


def read_raw_close(qlib_dir: Path, symbol: str, calendar: List[pd.Timestamp]) -> pd.Series:
    """Unadjusted close for ``symbol``: ``$close / $factor`` (cn_data stores both normalised).

    Verified on cn_data: SH600519 2011-01-04 -> 24.2368 / 0.130657 = 185.50 and SZ000001
    2000-01-04 -> 1.0 / 0.054675 = 18.29, i.e. exactly the traded prices. Without ``factor``
    the price is an adjusted one and every market cap would be wrong, so refuse the symbol.
    """
    feat = Path(qlib_dir).expanduser() / "features" / symbol.lower()
    close = read_bin(feat / "close.day.bin", calendar)
    if close.empty:
        return pd.Series(dtype="float64")
    factor = read_bin(feat / "factor.day.bin", calendar)
    if factor.empty:
        raise ValueError(f"{symbol}: factor.day.bin missing, cannot recover unadjusted close")
    raw = close / factor.replace(0, np.nan)
    return raw.replace([np.inf, -np.inf], np.nan).rename("raw_close")


def load_universe(qlib_dir: Path, start: str, limit: int = 0) -> List[str]:
    inst = read_instruments(qlib_dir)
    inst = inst[inst["symbol"].str.upper().str[:4].isin(A_SHARE_PREFIXES)]
    inst = inst[inst["end"] >= pd.Timestamp(start)]
    symbols = sorted(inst["symbol"].str.upper().unique().tolist())
    return symbols[:limit] if limit else symbols


# --------------------------------------------------------------------------------------
# fetch stage
# --------------------------------------------------------------------------------------
def _shares_from_cninfo(symbol: str) -> pd.DataFrame:
    """Primary source: cninfo 股本变动 history (total + float shares)."""
    code = symbol[2:]
    end = (pd.Timestamp.today() + pd.Timedelta(days=30)).strftime("%Y%m%d")
    df = _retry(lambda: ak.stock_share_change_cninfo(symbol=code, start_date="19900101", end_date=end))
    if df is None or df.empty:
        raise ValueError("empty share-change table")
    for col in ("变动日期", "总股本", "已流通股份"):
        if col not in df.columns:
            raise KeyError(f"missing column {col!r} in stock_share_change_cninfo")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["变动日期"], errors="coerce"),
            "total_shares": pd.to_numeric(df["总股本"], errors="coerce") * 1e4,  # 万股 -> 股
            "float_shares": pd.to_numeric(df["已流通股份"], errors="coerce") * 1e4,
        }
    )
    out = out.dropna(subset=["date"]).sort_values("date")
    out = out.drop_duplicates("date", keep="last")
    # 0 is emitted for "not reported yet" rows; treat it as missing so ffill works
    for col in ("total_shares", "float_shares"):
        out[col] = pd.to_numeric(out[col], errors="coerce").where(out[col] > 0)
    out["total_shares"] = out["total_shares"].ffill().bfill()
    out["float_shares"] = out["float_shares"].ffill().bfill()
    out["float_shares"] = out["float_shares"].fillna(out["total_shares"])
    out = out[out["total_shares"].fillna(0) > 0]
    if out.empty:
        raise ValueError("no usable share capital rows")
    return out.reset_index(drop=True)


def _shares_from_sina(symbol: str) -> pd.DataFrame:
    """Fallback for names cninfo no longer serves (mostly delisted): Sina bars carry
    point-in-time ``outstanding_share`` (流通股本). 总股本 is not published there, so it is
    approximated by 流通股本 -- ``circ_mv`` stays exact while PE/PB/PS of these names use a
    float-capital basis. Only a few percent of the universe ends up on this path.
    """
    sina_symbol = f"{symbol[:2].lower()}{symbol[2:]}"
    end = (pd.Timestamp.today() + pd.Timedelta(days=30)).strftime("%Y%m%d")
    df = _retry(
        lambda: ak.stock_zh_a_daily(symbol=sina_symbol, start_date="19900101", end_date=end, adjust="")
    )
    if df is None or df.empty or "outstanding_share" not in df.columns:
        raise ValueError("empty sina daily")
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["date"], errors="coerce"),
            "float_shares": pd.to_numeric(df["outstanding_share"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["date", "float_shares"]).sort_values("date")
    out = out[out["float_shares"] > 0].drop_duplicates("date", keep="last")
    # keep only the points where the share count actually changed
    out = out[out["float_shares"].ne(out["float_shares"].shift())]
    if out.empty:
        raise ValueError("no usable outstanding_share")
    out["total_shares"] = out["float_shares"]
    return out.reset_index(drop=True)


def fetch_shares(symbol: str) -> pd.DataFrame:
    """Share capital history. Returns ``date, total_shares, float_shares`` (units: shares)."""
    try:
        return _shares_from_cninfo(symbol)
    except Exception as exc:  # noqa: BLE001 - cninfo 404s for delisted tickers
        log(f"{symbol}: cninfo share history unavailable ({type(exc).__name__}), falling back to sina")
        return _shares_from_sina(symbol)


def _quarterly_grid(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.period_range(index.min(), index.max(), freq="Q").to_timestamp(how="end").normalize()


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    """Numeric view of a statement column; all-NaN when the field is absent."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


# Statutory disclosure deadline per report quarter: (month, day, year offset).
# Q1 -> 04-30, H1 -> 08-31, Q3 -> 10-31, annual -> 04-30 of the following year.
_DEADLINE = {3: (4, 30, 0), 6: (8, 31, 0), 9: (10, 31, 0), 12: (4, 30, 1)}


def _statutory_deadline(report_date: pd.Timestamp) -> pd.Timestamp:
    month, day, year_shift = _DEADLINE.get(report_date.month, (4, 30, 1))
    return pd.Timestamp(year=report_date.year + year_shift, month=month, day=day)


def _effective_notice(report_dates: pd.DatetimeIndex, notice: pd.Series, lag: int) -> pd.Series:
    """Publication date actually used for PIT alignment.

    Eastmoney's ``NOTICE_DATE`` is off by roughly +1 year for reports published before
    2012 (e.g. SH600000 2009一季报 carries NOTICE_DATE 2010-04-30). Accept a vendor date
    only when it is plausible -- on/after the period end and no later than the statutory
    deadline plus a small buffer -- otherwise fall back to the statutory deadline, which
    is the latest date the data could legally have become public and therefore never leaks.
    """
    deadline = pd.Series([_statutory_deadline(d) for d in report_dates], index=report_dates)
    plausible = notice.notna() & (notice >= pd.Series(report_dates, index=report_dates))
    plausible &= notice <= deadline + pd.Timedelta(days=15)
    effective = notice.where(plausible, deadline)
    return effective + pd.Timedelta(days=max(int(lag), 0))


def _single_quarter(cum: pd.Series, qnum: pd.Series) -> pd.Series:
    """Convert a YTD-cumulative column into single-quarter values."""
    prev, prev_q = cum.shift(1), qnum.shift(1)
    out = cum.copy()
    mask = (qnum > 1) & (prev_q == qnum - 1)
    out[mask] = cum[mask].to_numpy() - prev[mask].to_numpy()
    out[qnum == 1] = cum[qnum == 1]
    return out


def fetch_quarterly(symbol: str, lag: int = 1) -> pd.DataFrame:
    """PIT quarterly fundamentals + derived ratios, indexed by announcement date."""
    profit = _retry(lambda: ak.stock_profit_sheet_by_report_em(symbol=symbol))
    balance = _retry(lambda: ak.stock_balance_sheet_by_report_em(symbol=symbol))
    if profit is None or profit.empty:
        raise ValueError("empty profit sheet")

    pcols = [
        "REPORT_DATE",
        "NOTICE_DATE",
        "TOTAL_OPERATE_INCOME",
        "OPERATE_INCOME",
        "OPERATE_COST",
        "OPERATE_TAX_ADD",
        "PARENT_NETPROFIT",
    ]
    prof = profit[[c for c in pcols if c in profit.columns]].copy()
    prof["REPORT_DATE"] = pd.to_datetime(prof["REPORT_DATE"], errors="coerce")
    if "NOTICE_DATE" in prof.columns:
        prof["NOTICE_DATE"] = pd.to_datetime(prof["NOTICE_DATE"], errors="coerce")
    else:
        prof["NOTICE_DATE"] = pd.NaT
    prof = prof.dropna(subset=["REPORT_DATE"]).sort_values("REPORT_DATE")
    prof = prof.drop_duplicates("REPORT_DATE", keep="last")

    bal = pd.DataFrame({"REPORT_DATE": prof["REPORT_DATE"], "TOTAL_PARENT_EQUITY": np.nan})
    if balance is not None and not balance.empty and "TOTAL_PARENT_EQUITY" in balance.columns:
        b = balance[["REPORT_DATE", "TOTAL_PARENT_EQUITY"]].copy()
        b["REPORT_DATE"] = pd.to_datetime(b["REPORT_DATE"], errors="coerce")
        b = b.dropna(subset=["REPORT_DATE"]).sort_values("REPORT_DATE")
        b = b.drop_duplicates("REPORT_DATE", keep="last")
        bal = b

    df = prof.merge(bal, on="REPORT_DATE", how="left").set_index("REPORT_DATE").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # 营业收入: 营业总收入 is the headline figure; fall back to 营业收入 when absent
    rev_cum = _num(df, "TOTAL_OPERATE_INCOME")
    df["rev"] = rev_cum.where(rev_cum.notna(), _num(df, "OPERATE_INCOME"))
    df["cost"] = _num(df, "OPERATE_COST")
    df["tax"] = _num(df, "OPERATE_TAX_ADD").fillna(0.0)
    df["np"] = _num(df, "PARENT_NETPROFIT")
    df["equity"] = _num(df, "TOTAL_PARENT_EQUITY")

    # pad to a complete quarter grid so `.rolling(4)` really means 4 consecutive quarters
    df = df.reindex(_quarterly_grid(df.index))
    qnum = pd.Series(df.index.quarter, index=df.index)

    rev_q = _single_quarter(df["rev"], qnum)
    np_q = _single_quarter(df["np"], qnum)
    profit_q = _single_quarter(df["rev"], qnum) - _single_quarter(df["cost"], qnum) - _single_quarter(df["tax"], qnum)
    margin_q = (profit_q / rev_q.where(rev_q > 0)) * 100.0

    rev_ttm = rev_q.rolling(4, min_periods=4).sum()
    np_ttm = np_q.rolling(4, min_periods=4).sum()

    notice = df["NOTICE_DATE"]
    effective = _effective_notice(df.index, notice, lag)

    out = pd.DataFrame(
        {
            "effective": pd.to_datetime(effective),
            "report_date": df.index,
            "rev_ttm": rev_ttm,
            "np_ttm": np_ttm,
            "equity": df["equity"],
            "main_margin_q": margin_q,
        }
    )
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(subset=["effective"]).reset_index(drop=True)


def _step_series(df: pd.DataFrame, col: str, index: pd.DatetimeIndex) -> pd.Series:
    """Forward-fill a step function (share capital) onto a trading calendar."""
    s = df.set_index("date")[col].astype("float64").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s.reindex(s.index.union(index)).ffill().bfill()
    return s.reindex(index)


QUARTERLY_COLUMNS = ["effective", "report_date", "rev_ttm", "np_ttm", "equity", "main_margin_q"]


def _pit_series(df: pd.DataFrame, col: str, index: pd.DatetimeIndex) -> pd.Series:
    """Map a PIT quarterly series onto a trading calendar using its announcement date."""
    if df is None or df.empty or "effective" not in df.columns or col not in df.columns:
        return pd.Series(np.nan, index=index)
    s = df.set_index("effective")[col].astype("float64").dropna().sort_index()
    if s.empty:
        return pd.Series(np.nan, index=index)
    s = s[~s.index.duplicated(keep="last")]
    s = s.reindex(s.index.union(index)).ffill()
    return s.reindex(index)


def build_daily(
    symbol: str,
    qlib_dir: Path,
    calendar: List[pd.Timestamp],
    shares: pd.DataFrame,
    quarterly: pd.DataFrame,
    start: str = DEFAULT_START,
) -> pd.DataFrame:
    """Combine prices + share capital + PIT fundamentals into one daily factor panel."""
    close = read_raw_close(qlib_dir, symbol, calendar)
    if close.empty:
        raise ValueError("no price bins")
    close = close.dropna()
    if close.empty:
        raise ValueError("no valid close")

    idx = close.index
    total_shares = _step_series(shares, "total_shares", idx)
    float_shares = _step_series(shares, "float_shares", idx)

    np_ttm = _pit_series(quarterly, "np_ttm", idx)
    rev_ttm = _pit_series(quarterly, "rev_ttm", idx)
    equity = _pit_series(quarterly, "equity", idx)
    margin = _pit_series(quarterly, "main_margin_q", idx)

    total_mv = close * total_shares
    out = pd.DataFrame(index=idx)
    out["circ_mv"] = close * float_shares
    out["pe_ttm"] = total_mv / np_ttm.where(np_ttm != 0)
    out["pb"] = total_mv / equity.where(equity > 0)
    out["ps_ttm"] = total_mv / rev_ttm.where(rev_ttm > 0)
    out["main_margin_q"] = margin

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out[out.index >= pd.Timestamp(start)]
    out.index.name = "date"
    return out.reset_index()


# --------------------------------------------------------------------------------------
# stage drivers
# --------------------------------------------------------------------------------------
def _cache_path(out: Path, kind: str, symbol: str) -> Path:
    return out / kind / f"{symbol}.csv"


def _safe_symbol(symbol: str) -> str:
    return symbol.upper()


def fetch_one(
    symbol: str,
    qlib_dir: Path,
    out: Path,
    calendar: List[pd.Timestamp],
    start: str,
    lag: int,
    overwrite: bool,
):
    """Fetch + derive one instrument, caching each stage. Returns a status string."""
    shares_path = _cache_path(out, SHARES_SUBDIR, symbol)
    quarter_path = _cache_path(out, QUARTERLY_SUBDIR, symbol)
    daily_path = _cache_path(out, DAILY_SUBDIR, symbol)
    if daily_path.exists() and not overwrite:
        return "cached"

    if shares_path.exists() and not overwrite:
        shares = pd.read_csv(shares_path, parse_dates=["date"])
    else:
        try:
            shares = fetch_shares(symbol)
        except Exception as exc:  # noqa: BLE001 - fully delisted names are de-indexed everywhere
            # cninfo stops serving a code once it is delisted and Sina / Eastmoney reports drop
            # it too, so there is neither share capital nor a balance sheet to build on. Nothing
            # can be derived for these names -> record them and move on instead of retrying.
            return f"skip: no share capital / reports ({type(exc).__name__})"
        shares.to_csv(shares_path, index=False)

    if quarter_path.exists() and not overwrite:
        quarterly = pd.read_csv(quarter_path, parse_dates=["effective", "report_date"])
    else:
        try:
            quarterly = fetch_quarterly(symbol, lag=lag)
        except Exception as exc:  # noqa: BLE001 - keep circ_mv even when reports are missing
            log(f"{symbol}: fundamentals unavailable ({type(exc).__name__}: {exc}), dumping price-only fields")
            quarterly = pd.DataFrame(columns=QUARTERLY_COLUMNS)
        quarterly.to_csv(quarter_path, index=False)

    daily = build_daily(_safe_symbol(symbol), qlib_dir, calendar, shares, quarterly, start=start)
    daily.to_csv(daily_path, index=False)
    return "ok"


def cmd_fetch(args) -> None:
    qlib_dir = Path(args.qlib_dir).expanduser()
    out = Path(args.out).expanduser()
    for sub in (SHARES_SUBDIR, QUARTERLY_SUBDIR, DAILY_SUBDIR):
        (out / sub).mkdir(parents=True, exist_ok=True)

    calendar = read_calendar(qlib_dir)
    symbols = args.symbols or load_universe(qlib_dir, args.start, limit=args.limit)
    if args.limit and args.symbols:
        symbols = symbols[: args.limit]
    skips_path = out / "_skips.txt"
    known_skips = set()
    if skips_path.exists() and not args.overwrite:
        known_skips = {line.split("\t")[0] for line in skips_path.read_text(encoding="utf-8").splitlines() if line}
    todo = [
        s
        for s in symbols
        if (args.overwrite or not _cache_path(out, DAILY_SUBDIR, s).exists()) and (args.overwrite or s not in known_skips)
    ]
    log(f"{len(symbols)} symbols, {len(symbols) - len(todo)} cached/skipped, {len(todo)} to fetch -> {out}")

    errors: List[str] = []
    skips: List[str] = []
    n_skips = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
        futures = {
            pool.submit(fetch_one, s, qlib_dir, out, calendar, args.start, args.lag, args.overwrite): s for s in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            symbol = futures[fut]
            detail = ""
            try:
                status = fut.result()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{symbol}\t{type(e).__name__}\t{e}")
                status, detail = "error", f" -> {type(e).__name__}: {e}"
            if status.startswith("skip"):
                n_skips += 1
                skips.append(f"{symbol}\t{status[6:]}")
                detail = f" ({status})"
                if len(skips) % 20 == 0:  # flush often: a long run may be interrupted
                    with skips_path.open("a", encoding="utf-8") as fh:
                        fh.write("\n".join(skips) + "\n")
                    skips.clear()
            if i % 25 == 0 or status == "error" or status.startswith("skip"):
                elapsed = time.time() - t0
                log(f"{i}/{len(todo)} {status} ({symbol}) {i / elapsed:.2f}/s, errors {len(errors)}{detail}")

        (out / "_errors.txt").write_text("\n".join(errors), encoding="utf-8")
        if skips:
            with skips_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(skips) + "\n")
    log(f"done: {len(todo) - len(errors) - n_skips} ok, {len(errors)} errors, {n_skips} skipped -> {out}")


def cmd_dump(args) -> None:
    qlib_dir = Path(args.qlib_dir).expanduser()
    out = Path(args.out).expanduser()
    daily_dir = out / DAILY_SUBDIR
    fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    unknown = [f for f in fields if f not in FIELDS]
    if unknown:
        raise SystemExit(f"unknown fields: {unknown}; choose from {list(FIELDS)}")

    calendar = read_calendar(qlib_dir)
    cal_index = pd.Series(np.arange(len(calendar)), index=pd.DatetimeIndex(calendar))
    files = sorted(daily_dir.glob("*.csv"))
    if args.min_age > 0:
        # a concurrent `fetch` may still be writing a CSV; only touch files that have settled
        cutoff = time.time() - float(args.min_age)
        files = [f for f in files if f.stat().st_mtime <= cutoff]
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"nothing to dump, run `fetch` first ({daily_dir} is empty)")
    log(f"dumping {len(files)} instruments x {len(fields)} fields into {qlib_dir / 'features'}")

    written = skipped = 0
    for n, path in enumerate(files, 1):
        symbol = path.stem
        df = pd.read_csv(path, parse_dates=["date"])
        if df.empty:
            continue
        df = df.set_index("date").sort_index()
        df = df[df.index.isin(cal_index.index)]
        for field in fields:
            if field not in df.columns:
                continue
            series = pd.to_numeric(df[field], errors="coerce").astype("float64").dropna()
            if series.empty:
                skipped += 1
                continue
            target = qlib_dir / "features" / symbol.lower() / f"{field.lower()}.day.bin"
            if target.exists() and not args.overwrite and not args.dry_run:
                skipped += 1
                continue
            i0, i1 = int(cal_index[series.index.min()]), int(cal_index[series.index.max()])
            window = pd.DatetimeIndex(calendar[i0 : i1 + 1])
            values = series.reindex(window).to_numpy(dtype="float64")
            if not args.dry_run:
                write_bin(target, i0, values)
            written += 1
        if n % 500 == 0:
            log(f"{n}/{len(files)} instruments, {written} bins written, {skipped} skipped")

    log(f"dump finished: {written} bins written, {skipped} skipped (existing/empty)")
    if args.verify:
        verify_bins(qlib_dir, args.verify, fields, calendar)


def verify_bins(qlib_dir: Path, symbol: str, fields: Iterable[str], calendar: List[pd.Timestamp]) -> None:
    symbol = symbol.upper()
    feat = qlib_dir / "features" / symbol.lower()
    for field in fields:
        path = feat / f"{field.lower()}.day.bin"
        if not path.exists():
            log(f"{symbol} {field}: MISSING ({path})")
            continue
        raw = np.fromfile(path, dtype="<f")
        start = int(raw[0])
        series = pd.Series(raw[1:], index=pd.DatetimeIndex(calendar[start : start + len(raw) - 1]))
        valid = series.dropna()
        log(
            f"{symbol} {field}: start_index={start} ({calendar[start].date()}) "
            f"values={len(series)} valid={len(valid)} "
            f"first={valid.iloc[0]:.4f}@{valid.index[0].date()} last={valid.iloc[-1]:.4f}@{valid.index[-1].date()}"
        )


def _qlib_symbol(code: str) -> Optional[str]:
    """6-digit vendor code -> qlib symbol (``SH600000`` / ``SZ000001`` / ``BJ430047``)."""
    code = str(code).strip().zfill(6)
    if code.startswith(("600", "601", "603", "605", "688", "689")):
        return "SH" + code
    if code.startswith(("000", "001", "002", "003", "300", "301")):
        return "SZ" + code
    if code.startswith(("43", "83", "87", "88", "92")):
        return "BJ" + code
    return None


def fetch_industry(out: Path) -> pd.DataFrame:
    """申万 industry classification history, one request for the whole market.

    ``stock_industry_clf_hist_sw`` returns ``symbol / start_date / industry_code`` rows where
    each row is valid from ``start_date`` until the next row of that symbol, so the result is
    point-in-time instead of today's snapshot.  ``industry_l1`` is the 2-digit prefix of the
    6-digit 申万 code (e.g. ``480301 -> 48``, 银行), which is the granularity used for
    neutralisation: L2 would leave some groups with a handful of names.
    """
    raw = _retry(lambda: ak.stock_industry_clf_hist_sw())
    if raw is None or raw.empty:
        raise ValueError("empty 申万 classification history")
    for col in ("symbol", "start_date", "industry_code"):
        if col not in raw.columns:
            raise KeyError(f"missing column {col!r} in stock_industry_clf_hist_sw")

    df = pd.DataFrame(
        {
            "code": raw["symbol"].astype(str).str.strip().str.zfill(6),
            "start_date": pd.to_datetime(raw["start_date"], errors="coerce"),
            "industry_code": pd.to_numeric(raw["industry_code"], errors="coerce"),
        }
    )
    df = df.dropna(subset=["start_date", "industry_code"])
    df["symbol"] = df["code"].map(_qlib_symbol)
    df = df.dropna(subset=["symbol"])
    df["industry_l1"] = (df["industry_code"].astype("int64") // 10000).astype("int64")
    df = df[df["industry_l1"] > 0]
    df = df.sort_values(["symbol", "start_date"]).drop_duplicates(["symbol", "start_date"], keep="last")
    df = df[["symbol", "start_date", "industry_code", "industry_l1"]].reset_index(drop=True)

    path = Path(out).expanduser() / INDUSTRY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log(
        f"industry: {df['symbol'].nunique()} symbols, {df['industry_l1'].nunique()} L1 groups, "
        f"{df['start_date'].min().date()} -> {df['start_date'].max().date()} -> {path}"
    )
    return df


def cmd_industry(args) -> None:
    fetch_industry(Path(args.out).expanduser())


def cmd_status(args) -> None:
    out = Path(args.out).expanduser()
    for kind in (SHARES_SUBDIR, QUARTERLY_SUBDIR, DAILY_SUBDIR):
        n = len(list((out / kind).glob("*.csv")))
        log(f"{kind:>10}: {n} instruments")
    err = out / "_errors.txt"
    if err.exists():
        lines = [x for x in err.read_text(encoding="utf-8").splitlines() if x.strip()]
        log(f"      errors: {len(lines)}")
        for line in lines[:10]:
            log(f"        {line}")
    skips = out / "_skips.txt"
    if skips.exists():
        lines = [x for x in skips.read_text(encoding="utf-8").splitlines() if x.strip()]
        log(f"      skipped (no vendor data, mostly delisted): {len(lines)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--qlib-dir", default=str(DEFAULT_QLIB_DIR), help="qlib dataset (source prices + dump target)")
        p.add_argument("--out", default=str(DEFAULT_OUT), help="cache directory")
        p.add_argument("--start", default=DEFAULT_START, help="first date to emit")
        p.add_argument("--limit", type=int, default=0, help="only process the first N instruments")
        p.add_argument("--symbols", nargs="*", default=None, help="explicit symbols, e.g. SH600519 SZ000001")
        p.add_argument("--overwrite", action="store_true", help="re-fetch / re-dump existing outputs")

    p_fetch = sub.add_parser("fetch", help="download share capital + fundamentals and derive daily factors")
    common(p_fetch)
    p_fetch.add_argument("--workers", type=int, default=6, help="parallel vendor requests (4-6 keeps throttling low)")
    p_fetch.add_argument("--lag", type=int, default=1, help="extra calendar days after NOTICE_DATE (PIT safety)")
    p_fetch.set_defaults(func=cmd_fetch)

    p_dump = sub.add_parser("dump", help="convert cached daily factors into qlib .bin files")
    common(p_dump)
    p_dump.add_argument("--fields", default=",".join(FIELDS), help="comma separated subset of fields")
    p_dump.add_argument("--verify", default="", help="print bin contents for this symbol after dumping")
    p_dump.add_argument("--dry-run", action="store_true", help="report what would be written without writing")
    p_dump.add_argument(
        "--min-age", type=float, default=0.0, help="ignore CSVs modified in the last N seconds (safe while `fetch` runs)"
    )
    p_dump.set_defaults(func=cmd_dump)

    p_all = sub.add_parser("all", help="fetch then dump")
    common(p_all)
    p_all.add_argument("--workers", type=int, default=6)
    p_all.add_argument("--lag", type=int, default=1)
    p_all.add_argument("--fields", default=",".join(FIELDS))
    p_all.add_argument("--verify", default="")
    p_all.add_argument("--dry-run", action="store_true")

    p_status = sub.add_parser("status", help="show cache state")
    p_status.add_argument("--out", default=str(DEFAULT_OUT))
    p_status.set_defaults(func=cmd_status)

    #: 申万 industry history, used as the industry exposure of label neutralisation
    p_industry = sub.add_parser("industry", help="fetch the 申万 industry classification history")
    p_industry.add_argument("--out", default=str(DEFAULT_OUT), help="cache directory")
    p_industry.set_defaults(func=cmd_industry)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "all":
        args.func = cmd_fetch
        cmd_fetch(args)
        args.func = cmd_dump
        cmd_dump(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
