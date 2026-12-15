# TopkDropoutStrategy — Rebalance Logic Explained

> Session: 2026-12-14 | Author: AI Assistant (DeepSeek-V4.1-Flash)
> Source: `qlib/contrib/strategy/signal_strategy.py` (`TopkDropoutStrategy`, L74 - L294)
> Scope: code-reading conclusions only; no source file was modified.

---

## 0. TL;DR

`TopkDropoutStrategy` is **not a portfolio rebalance — it is an incremental name swap.** Each trade step only touches the edges of the portfolio: sell at most `n_drop` of the worst holdings, spend cash on candidates, and **leave retained positions completely untouched.** Weights therefore drift with prices and are never pulled back to equal weight. Turnover is decided by the score distribution, not by `n_drop`.

---

## 1. Overall Rebalance Flow

```mermaid
flowchart TD
    S1["1. Signal from the previous step<br/>get_signal(shift=1)"] --> S2["2. Rank holdings by today's score<br/>last = holdings sorted"]
    S2 --> S3["3. Pick unheld candidates<br/>count = n_drop + topk - len(last)"]
    S3 --> S4["4. Sell set: holdings ∩ bottom n_drop of union<br/>sell = last ∩ worst n_drop of (last ∪ today)"]
    S4 --> S5["5. Buy set: top n_buy candidates<br/>buy = today[:len(sell) + topk - len(last)]"]
    S5 --> S6["6. Place orders: sell first, then buy<br/>value = cash × risk_degree / len(buy)"]
```

| Step | Code | What it does |
|---|---|---|
| 1 | L139 - L142 | `get_step_time(trade_step, shift=1)` reads the previous step's prediction window (no look-ahead). Only column 0 of a multi-column prediction is used |
| 2 | L196 | `last`: current holdings sorted by **today's** score, descending |
| 3 | L198 - L212 | `today`: unheld names, score-descending, up to `n_drop + topk - len(last)` (an upper bound) |
| 4 | L215 - L227 | `sell`: holdings intersected with the union's worst `n_drop` |
| 5 | L230 | `buy`: prefix of `today`, length `len(sell) + topk - len(last)` |
| 6 | L231 - L293 | Execute sells and replay fills to update cash, then buy in equal cash slices |

### Key parameters

| Parameter | Default | Meaning |
|---|---|---|
| `topk` | - | Target number of holdings |
| `n_drop` | - | Maximum names replaced per rebalance (**a cap, not a target**) |
| `method_buy` | `"top"` | Candidate selection: `top` by score, `random` |
| `method_sell` | `"bottom"` | Sell rule: `bottom` = bottom of the union pool, `random` = random from holdings |
| `hold_thresh` | 1 | Minimum holding bars; sell is vetoed if `get_stock_count(code, bar=time_per_step) < hold_thresh` |
| `only_tradable` | False | Whether to filter untradable names at **selection** time instead of execution time |
| `forbid_all_trade_at_limit` | True | Forbid all trades at limit up/down; False allows selling at limit-up and buying at limit-down |
| `risk_degree` | 0.95 | Fraction of **cash** deployed (not a fraction of total portfolio value) |

---

## 2. Step 4 — How the `sell` Set Is Built

### 2.1 Line by line

```python
last  = pred_score.reindex(current_stock_list).sort_values(ascending=False).index      # L196
comb  = pred_score.reindex(last.union(pd.Index(today))).sort_values(ascending=False).index  # L215
sell  = last[last.isin(get_last_n(comb, self.n_drop))]                                # L219
```

- `last`: holdings, score-descending.
- `comb`: **holdings ∪ today's candidates** (deduplicated by `union`), re-sorted on one score board. It only contains these two groups — not the full market.
- `get_last_n(comb, n_drop)`: the tail of `comb`, i.e. the **`n_drop` lowest-scored names in the union** (in the non-tradable branch this is literally `list(li)[-n:]`).
- `sell`: an intersection. A name is sold only if it is **both** held **and** inside the union's worst `n_drop`. The result keeps `last`'s ordering (best → worst).

**Core idea: the `n_drop` elimination slots are contested inside the combined pool. Candidates are competitors, not just picks.**

### 2.2 Why not simply take the bottom `n_drop` of `last`

The source comment is explicit:

> `# In case of dropping higher score stock and buying lower score stock.`

With `sell = last[-n_drop:]` you drop the worst holdings, but you have no idea whether **the candidates you are about to buy are even worse**. The strategy would then execute a net-negative-alpha trade: sell a 0.40 stock, buy a 0.35 candidate, and pay round-trip costs on top.

And `n_drop` is a cap. `today` is drawn with `n_drop + topk - len(last)` names and `buy` takes a prefix — **the buy side buys up to its full quota by default.** Without a gate on the sell side, the buy side will stuff in inferior names.

### 2.3 What the combined pool actually means

Putting candidates on the same leaderboard asks a stricter question:

> Is this holding worse than **anything I could actually buy today**?

As long as a worse candidate exists, it occupies a bottom slot and the holding is spared. The sell trigger is raised from "you are last among holdings" to "you are last among holdings + candidates".

### 2.4 Numeric example

`topk = 5`, `n_drop = 2`, holdings A/B/C/D/E, candidates X/Y:

| Rank | Name | Score | Role | Bottom 2 of union | Bottom 2 of `last` |
|---|---|---|---|---|---|
| 1 | A | 0.90 | held | | |
| 2 | B | 0.80 | held | | |
| 3 | C | 0.50 | held | | |
| 4 | X | 0.45 | candidate | | |
| 5 | D | 0.40 | held | | **sell** |
| 6 | Y | 0.35 | candidate | occupies a slot | |
| 7 | E | 0.30 | held | **sell** | **sell** |

- Actual (union): `sell = {E}`, `buy = today[:1+5-5] = {X}` → a single **E → X** trade.
- Naive (`last` only): `sell = {D, E}`, `buy = {X, Y}` → swaps **D (0.40) for Y (0.35)**.

Note the realized turnover is **1, below `n_drop = 2`** — `len(sell)` feeds directly into the `buy` slice, so turnover shrinks passively. This is an implicit turnover throttle: when the candidate pool is not good enough, the strategy prefers to do nothing, which helps costs.

### 2.5 Edge cases and traps

1. **The guard breaks when the candidate pool is thin.** With only one candidate `b = 0.35`, the union's bottom 2 is `{j = 0.40 (held), b = 0.35}`, so `sell = {j}` and `buy = {b}` — still 0.40 for 0.35. The guard relies on candidates diluting the bottom slots; when there are fewer candidates than `n_drop`, there is no dilution.
2. **NaN scores always sink to the bottom.** A holding missing from `pred_score` (out of the universe, delisted, filtered by `circ_mv`) becomes NaN via `reindex`; `sort_values(ascending=False)` places NaN last (`na_position='last'`), so it always lands in the union's tail and **is always sold**, without guard protection.
3. **The `bottom` branch ignores tradability entirely.** `method_sell="random"` applies `filter_stock`, `bottom` does not. A suspended / limit-down holding can enter `sell`, be counted in `len(sell)`, and then be blocked at execution (L231) by `is_stock_tradable` or `hold_thresh` — the sell never happens, but the buy list was already sized as if it would.
4. **`sell` is ordered best → worst** (inherited from `last`). This only affects order-list ordering, not fills.

---

## 3. Step 5 — How the `buy` Set Is Built

### 3.1 A common misreading

`buy` is **not** taken from the combined pool `comb`; it is a prefix of `today`:

```python
buy = today[: len(sell) + self.topk - len(last)]   # L230
```

`today` is already "the top m unheld names by score" (L198 - L202), so `today[:n]` means "**the n highest-scored names I don't already hold**".

It is **equivalent** to "take the top n of the combined pool after removing holdings", just without an extra sort:

```
comb restricted to unheld names  ==  today     (today is the prefix of the unheld ranking)
∴ "top n of comb after exclusions" == today[:n]
```

**But never take `comb[:n]` directly** — the head of `comb` is almost certainly the holdings A, B, C you already own, which would mean "buying your own positions" and a completely wrong slot count.

### 3.2 What `len(sell) + topk - len(last)` computes

Let `target = topk` (target count), `cur = len(last)` (current count), `sold = len(sell)` (slots actually freed):

```
n_buy = sold + (topk - cur)
        ↑            ↑
  fill freed slots  fill slots that were already empty
```

Rearranged: `cur - sold + n_buy = topk`, i.e. **post-trade holdings = topk**. It is a gap-filling formula with two sources: slots freed by sells, plus the shortfall that already existed.

- **`len(sell)` instead of `n_drop`**: the step-4 guard shrinks `sell` (in the example above `n_drop=2` but only one name is sold). Using `n_drop` here would buy 2 while selling 1, pushing holdings to `topk+1`; from then on `topk - len(last)` turns negative and the `today` quota is also wrong.
- **`topk - len(last)` is the refill term**: covers an empty start, or a prior step where buys were blocked by limit-up / suspension. It can also go negative (see 3.4).

### 3.3 Why truncate again with `today[:n]`

`today` is drawn at the **upper bound** (`n_drop + topk - len(last)`, L201) — it is a candidate pool, not a shopping list. How much is actually bought is decided by `len(sell)`:

- `today` too long → the slice cuts off the tail (lowest-scored candidates)
- `today` too short (pool exhausted) → the slice is simply shorter and the portfolio stays under-filled

This is exactly where "**only fill the holes you actually opened — never trade for the sake of trading**" is implemented. Combined with the step-4 guard, the whole chain is self-constraining: **score not good enough → don't sell → don't buy → pay no cost.**

Because `today` is score-descending, a prefix means highest-scored candidates first — the strategy never skips a good name to fill with a worse one.

### 3.4 Edge cases and traps

1. **`n_buy` can be negative when `len(last) > topk`, and the slice changes meaning.** `list[:-k]` in Python means "drop the last k", not "empty". If a previous sell was blocked at limit-down while buys filled, `today[:-2]` returns a large list instead of zero names. This is a real unguarded defect.
2. **`len(buy)` is the denominator of the order size (L265)**:
   ```python
   value = cash * self.risk_degree / len(buy) if len(buy) > 0 else 0
   ```
   - The denominator is the **planned** buy count, while L270 - L278 may still skip names for limit-up / suspension → the skipped share stays as idle cash (cash drag).
   - The denominator contains **only new names**, not retained holdings → this is not portfolio equal-weighting, only "equal split of new capital".
   - `cash` is the cash **after simulated sells** (L257 - L261), so the buy size depends directly on realized sell prices and costs.
3. **`method_buy="random"` destroys the ordering.** `today` comes from `np.random.choice` (L208) and is no longer score-sorted, so `today[:n]` is a **random subset**, not the best-scored prefix.
4. **With `only_tradable=False` the candidate list contains untradable names.** `today` is unfiltered, so `buy` may include limit-up / suspended stocks that are skipped only at execution — the **denominator is overstated and the realized position is too small**. Setting `only_tradable=True` moves the filter up to selection time (L152 - L176).

### 3.5 Continuing the example from Section 2

`topk = 5, n_drop = 2`, holdings A/B/C/D/E, candidates X(0.45)/Y(0.35):

| Quantity | Value | Origin |
|---|---|---|
| `len(last)` | 5 | fully invested |
| `today` quota | 2 + 5 - 5 = 2 | [X, Y] |
| `sell` | {E} | union guard shrank it to one name |
| `n_buy` | 1 + 5 - 5 = **1** | `today[:1]` = [X] |
| `value` | `cash_sold × 0.95 / 1` | almost all of E's proceeds go into X |

Y is in the pool and scores 0.35, above some holdings, but since no second slot was freed, **it is not bought**. That is the essence of `n_buy`: **buy size is determined by the sell outcome, not by candidate quality** — quality only decides whether a name enters the pool and where it ranks.

---

## 4. Execution — Orders and Cash

| Stage | Code | Behavior |
|---|---|---|
| Sell filter | L231 - L238 | Skip untradable (incl. limit up/down, governed by `forbid_all_trade_at_limit`); skip names held fewer than `hold_thresh` bars |
| Sell fill | L245 - L261 | Sell the full amount; `deal_order` replays the fill on `current_temp` to update cash |
| Buy value | L265 | `value = cash × risk_degree / len(buy)`, `risk_degree` defaults to 0.95 |
| Buy amount | L280 - L285 | `buy_amount = value / deal_price`, then rounded to trade units via `round_amount_by_trade_unit` |
| Open cost | L267 - L269 | Commented out; the backtest reserves no open_cost |

---

## 5. Practical Implications

1. **Turnover is data-driven; `n_drop` is only a cap.** With a flat score distribution the strategy may replace one name or none, so realized turnover sits below the nominal parameter.
2. **Weights drift; this is not equal-weight.** Retained positions are never trimmed and new cash is split only across new names, so concentration builds up over time. Equal-weighting requires an additional rebalancing layer on top.
3. **`risk_degree` applies to cash only.** It is "fraction of cash deployed", not a target total exposure, so its meaning differs between an empty and a full portfolio.
4. **Rebalance frequency equals the backtest step, not `n_drop`.** In a daily backtest this loop runs every trading day; pairing a 5-day label with daily rebalancing creates a structural cost drag (measured ~4.8% per year in this project).
5. **Implicit sequencing cost:** sells run before buys. If all sells fail at limit-down, the day's buy budget is near zero and the strategy degenerates into "do nothing".

---

## 6. Known Defects

| # | Defect | Trigger | Consequence |
|---|---|---|---|
| 1 | Negative `n_buy` degenerates to `[:-k]` | `len(last) > topk` (sells blocked, buys filled) | Buy list explodes |
| 2 | Union guard fails | Fewer candidates than `n_drop` (thin universe / heavy filtering) | Still "sell high, buy low" |
| 3 | NaN-scored holdings are force-sold | Holding dropped out of the daily prediction universe | Passive liquidation without any score basis |
| 4 | `bottom` branch ignores tradability | `method_sell="bottom"` | Suspended names inflate `len(sell)`, so buy size and target position both drift |
| 5 | Cash drag | Some buys skipped at execution | Denominator overstated, per-name value too small, cash idles |
| 6 | Buy side never checks total cash | Adverse price moves | Can theoretically exceed available cash |

---

## 7. Source Index

| Fragment | Lines |
|---|---|
| Class definition and parameter docs | L74 - L135 |
| `generate_trade_decision` entry | L137 - L148 |
| Tradability helper functions | L149 - L186 |
| `last` (holdings ranked) | L193 - L196 |
| `today` (candidate selection) | L198 - L212 |
| `comb` (combined pool) | L215 |
| `sell` (sell set) | L218 - L227 |
| `buy` (buy set) | L230 |
| Sell execution | L231 - L261 |
| Buy execution | L262 - L294 |
