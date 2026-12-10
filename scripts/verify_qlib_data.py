"""Verify that a Qlib cn_data directory is complete and usable.

Checks performed (in order):
1. qlib.init on the target provider_uri
2. trading calendar integrity (non-empty, sorted, unique, up to date)
3. csi300 index constituents can be resolved
4. OHLCV + vwap + factor fields can be loaded with reasonable NaN ratios

Usage (must run outside this repository and with the qlib conda env):
    D:\\ProgramData\\miniconda3\\envs\\qlib\\python.exe F:/treaWorkSpace/Qlib/scripts/verify_qlib_data.py
"""

import argparse
import traceback
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_PROVIDER_URI = str(Path.home() / ".qlib" / "qlib_data" / "cn_data")
FIELDS = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor"]

RESULTS = []


def run_check(name, fn):
    try:
        detail = fn()
        RESULTS.append((name, True, detail))
        print(f"[PASS] {name}: {detail}")
    except Exception as exc:  # noqa: BLE001 - report any failure for the caller
        RESULTS.append((name, False, str(exc)))
        print(f"[FAIL] {name}: {exc}")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Verify a Qlib cn_data directory")
    parser.add_argument("--provider-uri", default=DEFAULT_PROVIDER_URI)
    parser.add_argument("--market", default="csi300")
    parser.add_argument("--max-stale-days", type=int, default=30)
    args = parser.parse_args()

    provider_uri = Path(args.provider_uri).expanduser()
    print(f"provider_uri = {provider_uri}")

    for sub in ("calendars", "features", "instruments"):
        if not (provider_uri / sub).is_dir():
            print(f"[FAIL] directory check: missing {provider_uri / sub}")
            print("RESULT: FAIL")
            return 1

    import qlib
    from qlib.data import D

    def check_init():
        qlib.init(
            provider_uri=str(provider_uri),
            region="cn",
            expression_cache=None,
            dataset_cache=None,
        )
        return "initialized with region=cn"

    run_check("qlib.init", check_init)

    def check_calendar():
        cal = pd.DatetimeIndex(D.calendar(freq="day"))
        if len(cal) < 1000:
            raise ValueError(f"calendar too short: {len(cal)} rows")
        if not cal.is_monotonic_increasing:
            raise ValueError("calendar is not monotonically increasing")
        if cal.duplicated().any():
            raise ValueError(f"calendar has {int(cal.duplicated().sum())} duplicate dates")
        last_date = cal[-1].date()
        stale_days = (date.today() - last_date).days
        if stale_days > args.max_stale_days:
            raise ValueError(f"calendar last date {last_date} is {stale_days} days old")
        return f"{len(cal)} trading days, {cal[0].date()} -> {last_date}"

    run_check("calendar", check_calendar)

    def get_cal_last():
        return pd.DatetimeIndex(D.calendar(freq="day"))[-1]

    last_day = get_cal_last()

    def check_csi300():
        inst = D.instruments(market=args.market)
        symbols = D.list_instruments(
            instruments=inst,
            start_time=last_day,
            end_time=last_day,
            as_list=True,
            freq="day",
        )
        if not 200 <= len(symbols) <= 400:
            raise ValueError(f"unexpected constituent count on {last_day.date()}: {len(symbols)}")
        return f"{len(symbols)} symbols on {last_day.date()} (e.g. {', '.join(symbols[:3])})"

    run_check(f"{args.market} constituents", check_csi300)

    def check_fields():
        inst = D.instruments(market=args.market)
        symbols = D.list_instruments(
            instruments=inst,
            start_time=last_day,
            end_time=last_day,
            as_list=True,
            freq="day",
        )[:5]
        if not symbols:
            raise ValueError("no symbols available to load features")
        start_time = D.calendar(freq="day")[-60]
        df = D.features(symbols, FIELDS, start_time=start_time, end_time=last_day, freq="day")
        if df.empty:
            raise ValueError("feature frame is empty")

        missing = [f for f in FIELDS if f not in df.columns]
        if missing:
            raise ValueError(f"missing fields: {missing}")

        ratios = {f: float(df[f].notna().mean()) for f in FIELDS}
        bad = {f: r for f, r in ratios.items() if r < 0.8}
        if bad:
            raise ValueError(f"NaN ratio too high: {bad}")
        if not (df["$close"].dropna() > 0).all():
            raise ValueError("non-positive close prices found")
        if not (df["$volume"].dropna() >= 0).all():
            raise ValueError("negative volume found")

        summary = ", ".join(f"{f.lstrip('$')}={r:.2%}" for f, r in ratios.items())
        return f"{len(symbols)} symbols x {len(df) // len(symbols)} days, valid ratio: {summary}"

    run_check("OHLCV+vwap+factor fields", check_fields)

    failed = [name for name, ok, _ in RESULTS if not ok]
    print("-" * 60)
    print(f"checks passed: {len(RESULTS) - len(failed)}/{len(RESULTS)}")
    print(f"latest trading day: {last_day.date()}")
    if failed:
        print(f"failed checks: {', '.join(failed)}")
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
