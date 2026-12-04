# Qlib Rolling 学习笔记：train/valid/test 窗口滑动图

## 1. 滑动规则（默认 `rtype = ROLL_EX`）

Qlib 的 rolling 由 `RollingGen` 生成，三种 segment 的滑动方式**不一样**，由
`TimeAdjuster.shift` 决定（`SHIFT_EX` 扩张 / `SHIFT_SD` 平移）。

| segment | 滑动方式 | 效果 |
|---------|---------|------|
| train | `SHIFT_EX`（expanding） | 起点固定，终点每轮向右扩 `step` |
| valid | `SHIFT_SD`（sliding） | 起点、终点都右移 `step`，宽度不变 |
| test | `SHIFT_SD`（sliding） | 起点、终点都右移 `step`，宽度 = `step` |

生成流程：

1. 首轮把 test 压成**一个 step** 长，并调用 `truncate` 把 train/valid 的尾部截掉
   `horizon + 1` 个交易日，防止标签泄漏。
2. 之后每轮循环：train 只扩右端；valid/test 整段右移；直到 test 起点超过原始
   test_end 停止。

## 2. 窗口滑动图（每个格子 = `step` 个交易日）

```
时间轴（每格 = step 个交易日，例如 step=20）
         ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
         │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │10 │
         └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘

Roll 0   [ T   T   T   T ][ V ][ t ]  ·   ·   ·   ·     ← 起始：train=[0,3] valid=[4] test=[5]
Roll 1   [ T   T   T   T   T   T ][ V ][ t ]  ·   ·     ← train 右扩1格，valid/test 右移1格
Roll 2   [ T   T   T   T   T   T   T   T ][ V ][ t ]     ← 继续扩 / 继续滑
Roll 3   [ T   T   T   T   T   T   T   T   T   T ][ V ][ t ]

图例： T = train（扩张）   V = valid（滑动，固定宽度）   t = test（滑动，固定=1个step）
```

要点：

- **train 像“滚雪球”**：左端钉死，右端不断吞进新的历史数据。
- **valid/test 像“推窗”**：整扇窗以 `step` 为步长向右平移，宽度始终不变。
- 最后所有 test 段的预测结果会被拼接起来，交给 `Rolling._ens_rolling` 做 ensemble
  和统一回测评估。

## 3. Rolling 与 DDG-DA 的关系

结论：**DDG-DA 建立在 `Rolling` 之上**，是子类关系（is-a）。`Rolling` 是通用的离线
rolling 框架，负责"把一个 task 切成一串滚动子任务并训练、集成"；DDG-DA 则是在
rolling 之前额外加了一层 **meta-controller**，用来预测概念漂移（concept drift），
并据此改写每个滚动子任务。

### 3.1 继承关系

```
Rolling                        # 通用：切分 → 滚动 → 训练 → 集成
   └── DDGDA                   # 在滚动前加入 meta-controller
          └── DDGDABench       # Fire/CLI 入口
```

- `DDGDA` 继承 `Rolling`（`qlib/contrib/rolling/ddgda.py`）。
- `DDGDABench` 继承 `DDGDA`（`examples/benchmarks_dynamic/DDG-DA/workflow.py`）。

### 3.2 分工

| 层级 | 职责 |
|------|------|
| `Rolling`（基类） | `RollingGen` 切分窗口（train 扩张、valid/test 滑动）；`_train_rolling_tasks` / `_ens_rolling` / `_update_rolling_rec` 负责训练、集成、评估 |
| `DDGDA`（子类） | 复用 `Rolling` 的切分与训练管线，但覆写 `get_task_list()` 和 `run()`，加入"预测未来数据分布"的 meta 步骤 |

### 3.3 DDG-DA 新增的四步（`run()` 在 `super().run()` 之前执行）

| 步骤 | 方法 | 作用 |
|------|------|------|
| 1 | `_dump_data_for_proxy_model()` | 构造轻量 proxy 预测模型数据集 |
| 2 | `_dump_meta_ipt()` | 用 `InternalData` 训练"相似度"模型，刻画每个滚动窗口的数据分布 |
| 3 | `_train_meta_model()` | 训练 `MetaModelDS`（meta 模型），预测分布如何演化 |
| 4 | `get_task_list()` 覆写 | 先 `super().get_task_list()` 得到基线滚动任务，再用 `meta_model.inference(mds)` 生成**带 reweighter 的新任务**（调整样本权重 / 生成训练样本，向预测的未来分布靠拢） |

### 3.4 一句话总结

- `Rolling` 回答"**怎么滚动窗口**"。
- DDG-DA 回答"**滚动 + 预测漂移并自适应**"，即在 `Rolling` 之上叠加 meta 学习，使每个子任务都朝即将到来的测试分布靠拢。