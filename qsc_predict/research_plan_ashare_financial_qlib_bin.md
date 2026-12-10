# Research & Implementation Plan: A-share 15y fundamentals into a qlib bin dataset

## Query type
Straightforward-to-medium implementation task with a hard empirical constraint:
the originally referenced akshare endpoint no longer exists, so source selection had to be verified live.

## Hard constraints discovered (verified on akshare 1.15.31, Python 3.12)
| Candidate | Verdict |
|---|---|
| `ak.stock_value_em` (Eastmoney 估值分析) | `AttributeError` — removed. Also only covered 2018+, not 15y. |
| `ak.stock_a_indicator_lg` (legulegu) | Exists but returns JSONDecodeError (anti-bot). Unusable. |
| `ak.stock_zh_valuation_baidu` | Works, but "全部"/"近十年" are **downsampled** (~73 pts/yr, 15-day spacing). Not daily. |
| `ak.stock_zh_a_daily` | Works, 2011→, gives `outstanding_share` (流通股本). Sina-throttled. |
| `ak.stock_share_change_cninfo` | Works, 44 cols, `总股本`/`已流通股份` in 万股 + `变动日期`. |
| `ak.stock_profit_sheet_by_report_em` | Works, 1998→2026, 203 cols, has **NOTICE_DATE**, cumulative YTD amounts. ~4s/call (21 paged reqs). |
| `ak.stock_balance_sheet_by_report_em` | Works, has `TOTAL_PARENT_EQUITY` + NOTICE_DATE. |
| `ak.stock_financial_analysis_indicator` | Works, 2011→, has `主营业务利润率(%)` but only cumulative-YTD ratios and no announcement date. |

=> No vendor gives 15y daily PE/PB/PS/PEG. Ratios must be **derived** from
   PIT fundamentals + share capital + unadjusted close.

## Verified qlib facts
- `features/<inst>/<field>.day.bin` = `float32` LE, first value = 0-based index into `calendars/day.txt`, then values. No header/magic.
- `cn_data` calendar: 2000-01-04 → 2026-12-04 (6524 days); 6180 instruments.
- **`raw_close = $close / $factor`** verified exactly (SH600519 2011-01-04: 24.2368/0.130657 = 185.50; SZ000001 2000-01-04: 1.0/0.054675 = 18.29). So prices need no network.
- Adding new `.day.bin` files is picked up automatically by `$field`; no registration.
- `dump_bin.py dump_all` would **truncate calendars/day.txt and instruments/all.txt** → never point it at cn_data. Write bins directly instead.
- NaN must stay NaN (never 0); qlib operators propagate NaN.

## Design decisions
1. Universe + prices from the existing qlib dir (no price downloads).
2. Share capital from cninfo (`stock_share_change_cninfo`), 1 req/stock, step-function ffill+bfill.
3. Fundamentals from Eastmoney profit+balance sheet (2 req/stock), aligned by **NOTICE_DATE + lag** (PIT-safe), not report period.
4. Single-quarter = YTD differencing; TTM = rolling 4 quarters on a complete quarter grid.
5. `main_margin_q` = (营业收入 − 营业成本 − 税金及附加) / 营业收入, single quarter.
6. Dump as daily bins **in place** into `<qlib_dir>/features/` (additive only, atomic tmp+replace), so prices and factors live in one dataset.
7. Cache every stage to CSV (no pyarrow in the akshare env) for resumability.

## Execution
- Rewrite `qsc_predict/AkShareObtainFinacialData.py` as `fetch` / `dump` / `all` CLI.
- Smoke test 3 symbols → build bins in a scratch qlib dataset → read back through qlib expressions and compare to source values.
- Full run command + expected runtime documented for the user (5000 stocks ≈ hours, resumable).

## WeChat / web cross-check
Web subagents verified akshare docs + qlib storage source. WeChat article search was used as a
secondary check on Chinese-market conventions for 主营业务利润率 / PEG definitions
(PEG = PE ÷ 净利润增速%, 主营利润率 = 主营业务利润/主营业务收入).
