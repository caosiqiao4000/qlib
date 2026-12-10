# Alpha158 → Signal: How 158 Factors Become One Score

> Session: 2026-12-07 | Scope: `qlib/contrib/data`, `qlib/contrib/model/gbdt.py`, `qlib/workflow/record_temp.py`, `qlib/contrib/strategy/signal_strategy.py`

---

## 0. One-line answer

Alpha158 is **not** combined by a weighted sum. It is fed row-by-row into a trained tree ensemble: each tree routes one stock-day through threshold tests to a leaf and outputs a constant; the leaf values of all trees are added to produce **one score per stock per day**, which Qlib calls the signal.

中文速览：158 个因子不是加权求和。模型是树集成——每棵树让样本按阈值走到一个叶子并输出一个常数，上千棵树的叶子值相加得到"每只股票每天一个分数"，这个分数就是信号。

---

## 1. Pipeline at a glance

| Layer / 层 | Shape | Produced by |
|---|---|---|
| Raw expressions | dates × instruments × **158** | `Alpha158DL.get_feature_config` + Qlib expression engine |
| Training matrix | stock-days × 158 | `DatasetH.prepare(..., data_key=DK_L)` |
| Model output | one float per stock-day | `booster.predict` |
| Signal artifact | Series indexed `(datetime, instrument)` | `SignalRecord` |
| Daily cross-section | 1 × instruments_t | `Signal.get_signal` at each trade step |

---

## 2. Stage 1 — Building the 158 features

`Alpha158.get_feature_config()` in [handler.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/handler.py#L140-L149) passes this config:

```python
{
    "kbar": {},
    "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]},
    "rolling": {},
}
```

`Alpha158DL.get_feature_config` in [loader.py](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/loader.py#L73-L310) turns it into 158 `(expression, name)` pairs:

```text
9  kbar    : KMID, KLEN, KMID2, KUP, KUP2, KLOW, KLOW2, KSFT, KSFT2
4  price   : OPEN0, HIGH0, LOW0, VWAP0
145 rolling: 29 families × 5 windows (5, 10, 20, 30, 60)
             ROC / MA / STD / BETA / RSQR / RESI / MAX / MIN / QTLU / QTLD /
             RANK / RSV / IMAX / IMIN / IMXD / CORR / CORD / CNTP / CNTN /
             CNTD / SUMP / SUMN / SUMD / VMA / VSTD / WVMA / VSUMP / VSUMN / VSUMD
```

So `158 = 9 + 4 + 29 × 5`.

Examples of individual expressions:

```text
KMID   = ($close - $open) / $open
ROC5   = Ref($close, 5) / $close          # price ratio, around 1.0
MA20   = Mean($close, 20) / $close
STD20  = Std($close, 20) / $close         # roughly 1%–5%
CORR60 = Corr($close, Log($volume + 1), 60)
```

The handler evaluates all expressions once over the full calendar and instrument universe. At this point **nothing is combined** — it is a wide table with 158 separate columns.

The label is set in the same handler ([handler.py#L151-L152](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/handler.py#L151-L152)):

```python
Ref($close, -2) / Ref($close, -1) - 1     # return from t+1 close to t+2 close
```

The one-day buffer ensures a signal computed from data up to `t` is tradable at `t+1` without look-ahead.

---

## 3. Stage 2 — Fit and predict

`_exe_task` in [trainer.py](file:///f:/treaWorkSpace/Qlib/qlib/model/trainer.py#L51-L88) runs, in order:

```python
model   = init_instance_by_config(task["model"])    # untrained LGBModel
dataset = init_instance_by_config(task["dataset"])  # DatasetH(handler=Alpha158, segments)
model.fit(dataset, reweighter=None)                 # train + valid
R.save_objects(params.pkl=model)                    # trained booster
# then records: SignalRecord -> SigAnaRecord -> PortAnaRecord
```

Two different processed copies of the handler data are used:

| Purpose | `data_key` | Content |
|---|---|---|
| Training (`fit`) | `DK_L` (`"learn"`) | raw expressions + `DropnaLabel` + `CSZScoreNorm(label)` |
| Inference (`predict`) | `DK_I` (`"infer"`) | raw expressions only (Alpha158 default `infer_processors=[]`) |

Consequences:

- With the YAML config, features are **not** filled or normalized; NaNs go directly to LightGBM, which handles missing values natively.
- `DK_I` keeps rows whose label is NaN (e.g. the last two trading days), so predictions still cover the whole backtest window.
- The label is cross-sectionally z-scored **per date** in `DK_L` only.

`LGBModel.predict` in [gbdt.py#L93-L97](file:///f:/treaWorkSpace/Qlib/qlib/contrib/model/gbdt.py#L93-L97):

```python
x_test = dataset.prepare("test", col_set="feature", data_key=DataHandlerLP.DK_I)
return pd.Series(self.model.predict(x_test.values), index=x_test.index)
```

Output format:

```text
datetime    instrument   score
2017-01-03  SH600000     0.42
2017-01-03  SZ000001    -0.17
...
```

---

## 4. Stage 3 — How the model compresses 158 → 1

### 4.1 One tree: a chain of if-then questions

Each internal node tests **one** feature against **one** threshold. A sample walks from the root, one comparison per level (max `max_depth=8` levels), and lands in a leaf. The leaf stores a constant learned during training.

```text
sample x: STD20 = 0.018, ROC5 = 0.05, MA60 = 1.02 ...

root      STD20 <= 0.021 ?   yes -> left
left      ROC5  <= 0.03  ?   no  -> right
leaf                             -> +0.14
```

A single sample's path activates at most 8 of the 158 features. The other 150 do nothing for it in that tree.

### 4.2 Many trees: add the leaf values

The model is an additive ensemble (boosting). Conceptually:

```text
score(x) = initial_score + Σ_m contribution_m(x)
```

Worked toy example:

```text
tree 1  -> +0.14
tree 2  -> -0.05
tree 3  -> +0.09
tree 4  -> +0.01
tree 5  -> -0.03
...
score    = 0.16
```

Real configuration: up to 1000 trees, each with up to 210 leaves.

### 4.3 How the leaf values are learned

Boosting fits residuals, not the raw label:

```text
round m:
  residual r = y - current_prediction
  fit a new tree to r
  leaf value ≈ average residual inside that leaf (with L2 shrinkage)
  add only learning_rate × leaf value to the running score
```

For MSE the leaf value is effectively the mean residual in the leaf, adjusted by `lambda_l1` / `lambda_l2` and scaled by `learning_rate=0.2`.

Note the asymmetry with a linear model: there are **no per-factor coefficients**. Features only appear as split thresholds. Use `booster.feature_importance("gain")` for the global view and `booster.predict(x, pred_contrib=True)` (SHAP) to decompose one score into per-feature contributions.

### 4.4 Two properties worth remembering

- The transform is **pointwise**: the score of stock `i` on day `t` depends only on its own 158 numbers. The date is not an input, and no cross-sectional information enters the model. Cross-sectional comparison happens later, in the ranking step.
- The output lives in the **label's z-score space**, not return space. A score of `0.8` does not mean +0.8%; it means roughly 0.8 cross-sectional standard deviations above that day's average. Only the ordering matters downstream.

---

## 5. Stage 4 — Where a threshold like 0.021 comes from

Thresholds are **learned**, not configured. Nothing like `0.021` appears in any YAML file.

### 5.1 The procedure

LightGBM grows each tree node by node:

1. Take all training rows that reached this node.
2. Sort them by each candidate feature (e.g. `STD20`).
3. Consider the gaps between neighboring values as candidate cuts.
4. For each cut, split rows into left/right and compare the two groups' average label (precisely: measure the reduction in squared error).
5. Keep the cut with the largest separation.
6. Store that cut's position as the node threshold; recurse into the two sides.

In practice LightGBM buckets each feature into at most 255 histogram bins and scans bin edges, which is why thresholds look like arbitrary decimals rather than round numbers.

### 5.2 Worked example

Six illustrative training stocks, sorted by `STD20` (the return column stands for the z-scored forward label):

| stock | STD20 | future return |
|---|---|---|
| A | 0.012 | -3 |
| B | 0.016 | -2 |
| C | 0.020 | -1 |
| D | 0.023 | +2 |
| E | 0.028 | +3 |
| F | 0.031 | +4 |

Try every gap:

| candidate cut | left stocks | left avg | right stocks | right avg | difference |
|---|---|---|---|---|---|
| 0.014 | A | -3 / 1 = -3.0 | B,C,D,E,F | +6 / 5 = +1.2 | 4.2 |
| 0.018 | A,B | -5 / 2 = -2.5 | C,D,E,F | +8 / 4 = +2.0 | 4.5 |
| **0.0215** | A,B,C | -6 / 3 = -2.0 | D,E,F | +9 / 3 = +3.0 | **5.0 (winner)** |
| 0.0255 | A,B,C,D | -4 / 4 = -1.0 | E,F | +7 / 2 = +3.5 | 4.5 |
| 0.0295 | A,B,C,D,E | -1 / 5 = -0.2 | F | +4 / 1 = +4.0 | 4.2 |

A concrete cell: for the cut at `0.018`, the left group is `{-3, -2}` → `(-3 + -2) / 2 = -2.5`; the right group is `{-1, +2, +3, +4}` → `(-1 + 2 + 3 + 4) / 4 = +2.0`; the difference is `2.0 - (-2.5) = 4.5`.

The winning cut sits between `0.020` and `0.023`, so it is stored as something like **0.021**.

### 5.3 Why the exact digits do not matter

Any cut inside the gap `(0.020, 0.023)` produces exactly the same split: A, B, C left; D, E, F right. So `0.021`, `0.0215` and `0.022` are equivalent. The model records one representative bin edge. The **partition** is what was learned, not the decimal.

### 5.4 Why the magnitude is around 0.02

Because `STD20 = Std($close, 20) / $close` is a dimensionless volatility of roughly 1%–5% of price. Each factor has its own natural range, so thresholds must be read in that factor's units:

| factor | typical value | plausible threshold |
|---|---|---|
| `STD20` | 0.01 – 0.05 | `0.021` |
| `ROC5 = Ref($close,5)/$close` | ≈ 1.0 | `0.985` |
| `KLEN = ($high-$low)/$open` | 0.01 – 0.10 | `0.032` |

Tree models are scale-invariant, which is why raw Alpha158 expressions with wildly different scales need no global normalization.

### 5.5 How to inspect real thresholds

After a run, the booster is saved as `params.pkl`:

```python
booster = recorder.load_object("params.pkl").model

df = booster.trees_to_dataframe()
df.loc[df["split_feature"] == "STD20",
       ["tree_index", "node_depth", "threshold", "split_gain"]].head()

# raw nested JSON
booster.dump_model()["tree_info"][0]["tree_structure"]
```

Thresholds are stable for a fixed dataset/params/seed, but a rolling retrain produces a new set every fold.

---

## 6. Stage 5 — Materializing and delivering the signal

`SignalRecord.generate` in [record_temp.py#L197-L213](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py#L197-L213):

```python
pred = self.model.predict(self.dataset)
if isinstance(pred, pd.Series):
    pred = pred.to_frame("score")
self.save(**{"pred.pkl": pred})
self.save(**{"label.pkl": self.generate_label(self.dataset)})  # raw label, for IC
```

A "signal" in Qlib is exactly this: a time-indexed scalar per instrument. At this point the 158 columns are gone from the pipeline.

`PortAnaRecord` in [record_temp.py#L472-L497](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py#L472-L497) replaces the `<PRED>` placeholder with `pred.pkl`, and `create_signal_from` wraps it in `SignalWCache`, reordering the index to `(instrument, datetime)`.

At each trading step, `TopkDropoutStrategy.generate_trade_decision` in [signal_strategy.py#L137-L146](file:///f:/treaWorkSpace/Qlib/qlib/contrib/strategy/signal_strategy.py#L137-L146):

```python
pred_start, pred_end = self.trade_calendar.get_step_time(trade_step, shift=1)
pred_score = self.signal.get_signal(start_time=pred_start, end_time=pred_end)
if isinstance(pred_score, pd.DataFrame):
    pred_score = pred_score.iloc[:, 0]
```

- `shift=1` looks back one bar: the score built from data up to day `t` is used in the bar executed at `t+1` close. This matches the shifted label.
- `get_signal` returns a plain `Series` indexed by instrument for that single date.
- The strategy then sorts descending, filters non-tradable names, sells the bottom `n_drop=5` of current holdings, and buys the highest-scoring non-held names up to `topk=50`.

---

## 7. Common misconceptions

| Misconception | Reality |
|---|---|
| The 158 factors are multiplied by learned weights | No weights exist; splits are threshold rules, and features only matter when a path tests them |
| `0.021` is a hyperparameter in the YAML | It is learned from the training data at each node; retraining changes it |
| The score is a return forecast | It is in z-scored label space; only within-day ordering is used |
| The backtest sees the 158 factors | It sees one column, `pred.pkl`, sliced by date |
| Feature normalization is required | With Alpha158 defaults (`infer_processors=[]`), raw features go straight to LightGBM; trees are scale-invariant and NaN-aware |
| A multi-column prediction can drive the strategy | `TopkDropoutStrategy` takes `iloc[:, 0]`; train multiple models only if you ensemble them into one column first |

---

## 8. Code map

| Concern | Location |
|---|---|
| Alpha158 feature config | [handler.py#L140-L149](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/handler.py#L140-L149) |
| 158 expression definitions | [loader.py#L73-L310](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/loader.py#L73-L310) |
| Label definition | [handler.py#L151-L152](file:///f:/treaWorkSpace/Qlib/qlib/contrib/data/handler.py#L151-L152) |
| Learn vs infer data keys | [handler.py#L52-L54](file:///f:/treaWorkSpace/Qlib/qlib/data/dataset/handler.py#L52-L54), [#L552-L609](file:///f:/treaWorkSpace/Qlib/qlib/data/dataset/handler.py#L552-L609) |
| Dataset segment fetch | [dataset/__init__.py#L185-L247](file:///f:/treaWorkSpace/Qlib/qlib/data/dataset/__init__.py#L185-L247) |
| Training entry point | [trainer.py#L51-L88](file:///f:/treaWorkSpace/Qlib/qlib/model/trainer.py#L51-L88) |
| LightGBM fit / predict | [gbdt.py#L57-L97](file:///f:/treaWorkSpace/Qlib/qlib/contrib/model/gbdt.py#L57-L97) |
| Signal artifact | [record_temp.py#L197-L213](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py#L197-L213) |
| Signal injection | [record_temp.py#L472-L497](file:///f:/treaWorkSpace/Qlib/qlib/workflow/record_temp.py#L472-L497) |
| Daily ranking logic | [signal_strategy.py#L137-L230](file:///f:/treaWorkSpace/Qlib/qlib/contrib/strategy/signal_strategy.py#L137-L230) |
| Benchmark config | [workflow_config_lightgbm_Alpha158.yaml](file:///f:/treaWorkSpace/Qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml) |
