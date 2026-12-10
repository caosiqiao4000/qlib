"""Print a full data report for the derived A-share factor panel and its qlib binaries.

Answers "what is actually in this dataset" without importing qlib, so it runs in the same
akshare environment that produced the data:

    python qsc_predict/check_financial_data.py
    python qsc_predict/check_financial_data.py --sample 60 --qlib-dir ~/.qlib/qlib_data/cn_data

Sections
--------
1. cache        per-stage CSV counts, skips and unrecovered errors
2. fields       per-field coverage, quantiles, non-positive / infinite share
3. dates        per-instrument date span, rows, and whether every date is a real trading day
4. cross-section  how many instruments carry each field at each year end (PIT coverage ramp)
5. bins         binaries present per field, plus a sampled CSV-vs-bin value reconciliation
6. flags        rows that look wrong on inspection (extreme PE / PB / margin / market cap)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "data" / "financial"
DEFAULT_QLIB_DIR = Path("~/.qlib/qlib_data/cn_data").expanduser()
FIELDS = ["pe_ttm", "peg", "pb", "circ_mv", "ps_ttm", "main_margin_q"]
STAGES = ["shares", "quarterly", "daily"]


def hr(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load_calendar(qlib_dir: Path) -> pd.DatetimeIndex:
    path = qlib_dir / "calendars" / "day.txt"
    if not path.exists():
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(pd.to_datetime(path.read_text().split()))


def read_bin(path: Path, calendar: pd.DatetimeIndex) -> pd.Series:
    raw = np.fromfile(path, dtype="<f")
    start = int(raw[0])
    values = raw[1:].astype("float64")
    dates = calendar[start : start + len(values)]
    return pd.Series(values[: len(dates)], index=dates, name=path.stem)


def load_panel(daily_dir: Path) -> pd.DataFrame:
    files = sorted(daily_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSVs in {daily_dir}; run `fetch` first")
    frames = []
    for path in files:
        df = pd.read_csv(path, parse_dates=["date"])
        df["symbol"] = path.stem
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def section_cache(out: Path) -> None:
    hr("1. CACHE")
    for stage in STAGES:
        n = len(list((out / stage).glob("*.csv")))
        print(f"  {stage:<10} {n:>6} files")
    for name, label in (("_skips.txt", "skipped (no vendor data)"), ("_errors.txt", "errors (retry fetch)")):
        path = out / name
        if not path.exists():
            print(f"  {label:<22} 0")
            continue
        lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        print(f"  {label:<22} {len(lines)}")
        reasons: Dict[str, int] = {}
        for line in lines:
            parts = line.split("\t")
            key = parts[1] if len(parts) > 1 else "unknown"
            key = key.replace("no share capital / reports ", "").strip("()")
            reasons[key] = reasons.get(key, 0) + 1
        for key, count in sorted(reasons.items(), key=lambda kv: -kv[1])[:5]:
            print(f"      {key}: {count}")


def section_fields(panel: pd.DataFrame) -> None:
    hr("2. FIELDS")
    cols = [c for c in FIELDS if c in panel.columns]
    print(f"  rows {len(panel):,}   instruments {panel['symbol'].nunique():,}   columns {list(panel.columns)}\n")
    head = f"  {'field':<14}{'non-null %':>11}{'min':>14}{'p1':>13}{'median':>13}{'p99':>14}{'max':>14}{'<=0 %':>9}{'inf':>6}"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for col in cols:
        s = pd.to_numeric(panel[col], errors="coerce")
        valid = s.dropna()
        inf_n = int(np.isinf(valid).sum()) if len(valid) else 0
        finite = valid.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            print(f"  {col:<14}{0.0:>10.2f}%{'all NaN':>14}")
            continue
        q = finite.quantile([0.01, 0.5, 0.99])
        print(
            f"  {col:<14}{100 * s.notna().mean():>10.2f}%{finite.min():>14.4g}{q.loc[0.01]:>13.4g}"
            f"{q.loc[0.5]:>13.4g}{q.loc[0.99]:>14.4g}{finite.max():>14.4g}"
            f"{100 * (finite <= 0).mean():>8.2f}%{inf_n:>6}"
        )


def section_dates(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> None:
    hr("3. DATES AND CALENDAR ALIGNMENT")
    span = panel.groupby("symbol")["date"].agg(["min", "max", "count"])
    print(f"  span: {span['min'].min().date()} -> {span['max'].max().date()}")
    print(f"  rows per instrument: min {span['count'].min():,}  median {int(span['count'].median()):,}  max {span['count'].max():,}")
    print(f"  instruments starting in 2011: {(span['min'] < '2012-01-01').sum():,}")
    print(f"  instruments ending before 2026-12 (delisted / suspended tail): {(span['max'] < '2026-12-01').sum():,}")
    if len(calendar):
        bad = ~panel["date"].isin(calendar)
        print(f"  calendar days: {len(calendar):,} ({calendar[0].date()} -> {calendar[-1].date()})")
        print(f"  panel dates not on the qlib calendar: {int(bad.sum()):,}")
    else:
        print("  calendar: not found (skipping alignment check)")
    dup = panel.duplicated(["symbol", "date"]).sum()
    print(f"  duplicate (symbol, date) rows: {int(dup):,}")
    empty = [c for c in FIELDS if c in panel.columns and panel[c].isna().all()]
    print(f"  fields that are entirely NaN: {empty or 'none'}")


def section_cross_section(panel: pd.DataFrame) -> None:
    hr("4. CROSS-SECTION COVERAGE BY YEAR END")
    p = panel.copy()
    p["year"] = p["date"].dt.year
    cols = [c for c in FIELDS if c in p.columns]
    last = p.sort_values("date").groupby(["symbol", "year"]).tail(1)
    cov = last.groupby("year")[cols].apply(lambda g: g.notna().mean() * 100)
    counts = last.groupby("year")["symbol"].nunique()
    print("  year  instruments  " + "".join(f"{c[:9]:>11}" for c in cols))
    print("  " + "-" * (16 + 11 * len(cols)))
    for year in cov.index:
        if year < 2011:
            continue
        row = "".join(f"{cov.loc[year, c]:>10.1f}%" for c in cols)
        print(f"  {year}  {counts.loc[year]:>11,}  {row}")


def section_bins(qlib_dir: Path, out: Path, panel: pd.DataFrame, calendar: pd.DatetimeIndex, sample: int) -> None:
    hr("5. QLIB BINARIES")
    feat = qlib_dir / "features"
    if not feat.exists():
        print(f"  no features dir at {feat}")
        return
    print(f"  features dir: {feat}")
    for col in FIELDS:
        bins = list(feat.glob(f"*/{col}.day.bin"))
        print(f"  {col:<14}{len(bins):>6} bins")
    if len(calendar) == 0:
        print("  calendar missing, cannot reconcile bins")
        return

    instruments = panel["symbol"].drop_duplicates().tolist()
    step = max(len(instruments) // max(sample, 1), 1)
    picked = instruments[::step][:sample]
    checked = mismatch = missing = 0
    problems: List[str] = []
    for symbol in picked:
        src = panel[panel["symbol"] == symbol].set_index("date")
        for col in FIELDS:
            path = feat / symbol.lower() / f"{col}.day.bin"
            if not path.exists():
                missing += 1
                continue
            series = read_bin(path, calendar).dropna()
            expected = pd.to_numeric(src[col], errors="coerce").dropna()
            if series.empty or expected.empty:
                continue
            checked += 1
            common = series.index.intersection(expected.index)
            if common.empty:
                mismatch += 1
                problems.append(f"{symbol} {col}: no overlapping dates")
                continue
            tol = np.maximum(np.abs(expected.loc[common]) * 1e-6, 1e-6)
            delta = (series.loc[common] - expected.loc[common]).abs()
            bad = int((delta > tol).sum())
            if bad:
                mismatch += 1
                worst = delta.idxmax()
                problems.append(
                    f"{symbol} {col}: {bad}/{len(common)} differ, worst {delta.max():.3g} at {worst.date()}"
                )
    print(f"\n  reconciled {checked} bins on {len(picked)} sampled instruments: {mismatch} mismatched, {missing} absent")
    for line in problems[:10]:
        print(f"    {line}")


def section_flags(panel: pd.DataFrame) -> None:
    hr("6. SUSPICIOUS ROWS")
    checks = [
        ("pe_ttm > 5000", panel.get("pe_ttm", pd.Series(dtype=float)) > 5000),
        ("pb < 0", panel.get("pb", pd.Series(dtype=float)) < 0),
        ("circ_mv <= 0", panel.get("circ_mv", pd.Series(dtype=float)) <= 0),
        ("circ_mv > 5e12", panel.get("circ_mv", pd.Series(dtype=float)) > 5e12),
        ("main_margin_q outside [-200, 200]", panel.get("main_margin_q", pd.Series(dtype=float)).abs() > 200),
        ("peg > 100", panel.get("peg", pd.Series(dtype=float)) > 100),
    ]
    any_flag = False
    for label, mask in checks:
        if mask.empty:
            continue
        n = int(mask.fillna(False).sum())
        any_flag = any_flag or n > 0
        print(f"  {label:<36}{n:>10,}")
        if n:
            sample = panel.loc[mask.fillna(False), ["symbol", "date"]].head(3)
            for _, row in sample.iterrows():
                print(f"      e.g. {row['symbol']} {row['date'].date()}")
    if not any_flag:
        print("  none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="cache directory written by the fetch stage")
    parser.add_argument("--qlib-dir", default=str(DEFAULT_QLIB_DIR), help="qlib dataset holding the binaries")
    parser.add_argument("--sample", type=int, default=25, help="instruments sampled for the CSV-vs-bin reconciliation")
    args = parser.parse_args()

    out = Path(args.out).expanduser()
    qlib_dir = Path(args.qlib_dir).expanduser()
    calendar = load_calendar(qlib_dir)
    panel = load_panel(out / "daily")

    section_cache(out)
    section_fields(panel)
    section_dates(panel, calendar)
    section_cross_section(panel)
    section_bins(qlib_dir, out, panel, calendar, args.sample)
    section_flags(panel)
    print()


if __name__ == "__main__":
    main()
