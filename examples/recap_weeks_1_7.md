# Qlib 前 7 周复盘笔记（recorder 结果整理）

> 生成时间：2026-11-29 | 对应 [LEARNING_PLAN.md](LEARNING_PLAN.md) 第 8 周「复盘前 7 周的 recorder 结果，整理笔记」
> 数据来源：`f:\treaWorkSpace\Qlib\mlruns\`（MLflowRecorder 落盘）与 `C:\Users\25441\mlruns\`
> 运行环境：`D:\ProgramData\miniconda3\envs\qlib\python.exe`（pyqlib 0.9.9.dev15，editable 安装）

---

## 0. 结论速览

| 周 | 主题 | 状态 | 核心产出 |
|----|------|------|---------|
| 1 | 跑通主干 | ✅ 完成 | LightGBM+Alpha158 跑通，IC≈0.047，模型诊断报告 |
| 2 | 特征体系 | ✅ 完成 | Alpha158/Alpha360 对比 + 表达式引擎/滚动算子笔记 |
| 3 | 模型巡礼 | ✅ 完成 | Linear/LightGBM/XGBoost/CatBoost 四模型 IC 对比表 |
| 4 | 序列模型 | ❌ 未跑 | 无 GRU/LSTM/Transformer recorder 结果 |
| 5 | 数据层深入 | ✅ 完成 | expression/dataset 缓存笔记 + data_mem_reuse 演示 |
| 6 | 滚动训练 | ✅ 完成 | rolling_benchmark + DDG-DA 跑通，滑动窗口图笔记 |
| 7 | 组合构建 | ⚠️ 部分 | 仅做了 risk_analysis 修复，portfolio/增强指数未跑 |

一句话：**树模型主线（1-3 周）与数据/滚动（5-6 周）已闭环，序列模型（4 周）与组合构建（7 周）是最大缺口。**

---

## 1. recorder 结果总览（mlruns 清点）

`f:\treaWorkSpace\Qlib\mlruns\` 下共有 12 个 experiment：

| experiment_id | 名称 | runs | 模型 | 对应学习内容 |
|---------------|------|-----:|------|------|
| 745563634060855266 | `workflow` | 34 | LGB / CatBoost / XGB / Linear | **第 1、3 周主线基准** |
| 294219567617890764 | `data_sim_s20` | 154 | LGBModel | DDG-DA proxy 模型训练（数据仿真） |
| 465376868184460964 | `DDG-DA` | 1 | — | DDG-DA meta-controller 主进程 |
| 560306213352892449 | `feature_importance` | 1 | — | DDG-DA 特征重要性 |
| 542922154253623151 | `data_mem_reuse_demo` | 13 | LGBModel | 第 5 周数据复用演示 |
| 565766640059335229 | `Experiment` | 8 | — | rolling_benchmark + `model_interpreter/feature.py` |
| 240962327916080868 等 6 个 | `rolling_models_*` | 44×6 | LinearModel(ridge) | 第 6 周滚动训练（每轮 44 个窗口） |

另有 `C:\Users\25441\mlruns\271163351542572292`（1 run，LightGBM+Alpha158，Rank IC 0.0517）——`workflow_by_code.ipynb` 的 notebook 侧运行。

> **说明**：`workflow`（34 runs）里多数是同一配置的重复运行（调试/复现），去重后的有效基准只有 4 个模型。

---

## 2. 各周复盘

### 第 1 周 · 跑通主干 ✅

- LightGBM + Alpha158 + CSI300，train 2008–2014 / valid 2015–2016 / test 2017-01–2020-08。
- recorder 产物齐全：`pred.pkl`、`label.pkl`、`sig_analysis/{ic,ric}.pkl`、`portfolio_analysis/report_normal_1day.pkl` 等。
- 代表 run `1e062c3f`：IC **0.0471**、ICIR **0.382**、Rank IC **0.0487**、Rank ICIR **0.4058**（见 [model_performance_report.md](qsc_explain/model_performance_report.md)）。
- 模型诊断结论（LightGBM 基线）：多头组累计 +138%、多空累计 **+214%**、mean IC 4.86%、日换手 ~50%，信号质量「可用但 ICIR 偏低」。
- 另见 [research_report_qlib_editable_install.md](../research_report_qlib_editable_install.md)（2026-11-28 完成 editable 安装，`qrun` 可用）。

### 第 2 周 · 特征体系 ✅

- 产出一份核心对比笔记 [alpha158_vs_alpha360.md](qsc_explain/alpha158_vs_alpha360.md)：树模型用 Alpha158（158 个横截面手工因子）、序列模型用 Alpha360（60 天 × 6 字段 = 360 维原始时序）。
- 表达式引擎 + 滚动算子全表在 [expression_engine_rolling_ops.md](qsc_explain/expression_engine_rolling_ops.md)：22 个单因子算子 + 2 个双因子算子，含 N 参数三态规则（0=expanding / 0~1=EWM / ≥1=rolling），并手写了 3 个自定义因子（布林 %B、ATR 比率、量价趋势比率）。
- ⚠️ 计划中「换 Alpha360 跑一遍对比输入形状」**未见对应 recorder 结果**，Alpha360 仅停留在笔记层面。

### 第 3 周 · 模型巡礼（CPU）✅

四模型 IC 对比（Alpha158，同 test 区间 2017-01–2020-08，来自 `workflow` experiment）：

| 模型 | IC | ICIR | Rank IC | Rank ICIR |
|------|-----:|-----:|--------:|----------:|
| LinearModel (ridge α=0.05) | 0.0393 | 0.299 | 0.0474 | 0.355 |
| LightGBM | 0.0471 | 0.382 | 0.0487 | 0.406 |
| LightGBM（最优变体 `d9ea3874`） | **0.0499** | 0.394 | **0.0529** | 0.427 |
| XGBoost | **0.0566** | **0.407** | 0.0508 | **0.400** |
| CatBoost | 0.0560 | 0.377 | 0.0471 | 0.332 |

- 结论：**树模型显著优于线性基线**；XGBoost 的 Pearson IC/ICIR 最高，LightGBM 的 Rank IC 更稳，CatBoost 的 Rank ICIR 偏低（0.33）。
- 计划中的「用 `model_interpreter/feature.py` 分析 LightGBM 因子依赖」**已运行**（见 `Experiment` experiment，`examples/model_interpreter/feature.py`，打印 `model.get_feature_importance()`），但因子重要性结果**未沉淀成笔记**——建议补一页 top-K 因子表。

### 第 4 周 · 序列模型 ❌ 未跑

- 全量 mlruns 中**无 GRU / LSTM / Transformer / TFT / TRA / HIST 的 recorder 结果**，也未加载 `model_gru_csi300.pkl`。
- 这是前 7 周最明确的空缺；若时间有限，可只读 [GRU README](../examples/benchmarks/GRU/README.md) 与 [alpha158_vs_alpha360.md](qsc_explain/alpha158_vs_alpha360.md) 中「序列模型 ↔ Alpha360」的对应章节补课。

### 第 5 周 · 数据层深入 ✅

- 笔记 [data_cache_explained.md](data_demo/data_cache_explained.md) 覆盖三级复用（handler 复用 → dataset 缓存 → expression 缓存）、`disk_cache` 三态、`to_pickle(dump_all=True)` 的保留/丢弃规则、风险/交易指标含义。
- `data_mem_reuse_demo` experiment（13 runs, LGBModel）为内存复用演示的 recorder 落盘。
- 计划中「写一个精简版自定义 handler（~20 因子）」**未见对应产物**，可列为待办。

### 第 6 周 · 滚动训练 ✅

- 窗口滑动图笔记在 [RollingExplain.md](qsc_explain/RollingExplain.md)：train 扩张（SHIFT_EX）、valid/test 平移（SHIFT_SD），以及 DDG-DA 是在 Rolling 之上叠加 meta-controller。
- `rolling_benchmark.py`（LinearModel ridge α=0.05）跑过 6 次，每次 44 个滚动窗口（2017-01 → 2020-08，step=20 交易日）。
- DDG-DA 主进程 run 关键超参：`step=20`、`trunc_days=21`、`hist_step_n=30`、`lr=0.001`、`max_epoch=30`、`criterion=ic_loss`。
- DDG-DA 最终结果（见 [research_report_torch_pin_ddg_da.md](../research_report_torch_pin_ddg_da.md)）：**Rank IC 0.1101、Rank ICIR 0.670**、无成本超额年化 0.1251、IR 1.8844——远好于离线单模型基线，验证了滚动 + meta 自适应带来的增益。

### 第 7 周 · 组合构建 ⚠️ 部分

- 完成了 [research_report_risk_analysis_keyerror.md](../research_report_risk_analysis_keyerror.md)：`risk_analysis_graph` 在 pandas 3.x 下的 `GroupBy.get_group` KeyError，已定位根因（list 键需转 tuple）并给出修复命令。
- 但计划中的 `portfolio/prepare_riskdata.py`（生成风险数据）与 `config_enhanced_indexing.yaml`（增强指数）**未跑**，`recorder` 无对应 portfolio 结果。

---

## 3. 环境与工程经验沉淀（跨周）

1. **必须 cd 出仓库或用 editable 安装**：仓库目录下 `import qlib` 会遮蔽已安装包（缺 `_libs`）；2026-11-28 已装 VS Build Tools 并 `pip install -e .[dev]`，`qrun` 现可全局使用。
2. **MLflow 3.17 需 `MLFLOW_ALLOW_FILE_STORE=true`**：否则文件存储 backend 报 maintenance mode；已设用户级环境变量。
3. **pandas 3.x 兼容坑**：`groupby(list).get_group(str)` 会 KeyError，需 groupby 字符串或传 tuple。
4. **DDG-DA 的 `torch==1.10.0` pin 失效**：Python 3.12 无对应 wheel，已放宽为 `torch>=2.2`。
5. **数据日历**：`~/.qlib/qlib_data/cn_data`，日历 2000-01-04 → 2026-10-23；跑配置前先确认日历覆盖时间段（沿用计划纪律）。

---

## 4. 待办 / 建议（进入第 8 周）

- [ ] 补第 4 周：跑一个序列模型（GRU + Alpha360），或至少读 README + 加载 `model_gru_csi300.pkl`。
- [ ] 补第 7 周：跑 `portfolio/prepare_riskdata.py` 与 `config_enhanced_indexing.yaml`。
- [ ] 把 LightGBM 因子重要性 top-K 沉淀为一页笔记。
- [ ] 补一个精简自定义 handler（~20 因子）跑通训练的示例。
- [ ] 可选：将本复盘结论回填到 `LEARNING_PLAN.md` 的 checkbox。

---

## 5. 笔记索引（散落文件的统一入口）

| 文件 | 内容 |
|------|------|
| [LEARNING_PLAN.md](LEARNING_PLAN.md) | 8 周学习计划（本文为其第 8 周产出） |
| [qsc_explain/alpha158_vs_alpha360.md](qsc_explain/alpha158_vs_alpha360.md) | 第 2 周：特征体系对比 |
| [qsc_explain/expression_engine_rolling_ops.md](qsc_explain/expression_engine_rolling_ops.md) | 第 2 周：表达式引擎/滚动算子全表 |
| [qsc_explain/model_performance_report.md](qsc_explain/model_performance_report.md) | 第 1 周：LightGBM 模型诊断 |
| [qsc_explain/RollingExplain.md](qsc_explain/RollingExplain.md) | 第 6 周：rolling 窗口滑动 + DDG-DA 关系 |
| [data_demo/data_cache_explained.md](data_demo/data_cache_explained.md) | 第 5 周：expression/dataset 缓存 |
| [../research_report_qlib_editable_install.md](../research_report_qlib_editable_install.md) | 环境：源码 editable 安装 |
| [../research_report_risk_analysis_keyerror.md](../research_report_risk_analysis_keyerror.md) | 第 7 周：pandas 3.x risk_analysis 修复 |
| [../research_report_torch_pin_ddg_da.md](../research_report_torch_pin_ddg_da.md) | 第 6 周：DDG-DA torch 依赖修复与结果 |

---

## 6. 第 8 周选题：四个方向的区别

> 对应计划第 8 周「从 highfreq / nested_decision_execution / rl_order_execution / online_srv 选一个方向深入」。
> 四个方向**不在同一层面**，分别对应量化流水线上的四个环节：数据信号 / 决策编排 / 执行算法 / 上线部署。

### 6.1 一句话定位

| 方向 | 一句话 | 处于流水线的哪一环 |
|------|--------|-------------------|
| highfreq | 高频数据 + 分钟级价格趋势预测（alpha 信号） | 数据层 + 信号层 |
| nested_decision_execution | 不同频率的策略嵌套做回测决策（低频选股 + 高频下单协同） | 决策/回测编排层 |
| rl_order_execution | 用强化学习优化订单怎么拆、怎么下（最小化冲击成本） | 执行层 |
| online_srv | 把滚动训练的模型部署上线、每日更新预测 | 部署/服务层 |

### 6.2 逐项拆解

**highfreq — 高频数据 + 高频预测**
- 核心是 `DatasetH` 高频数据集（RL 高频交易输入）+ LightGBM+Alpha158 的高频价格趋势预测基准。
- 目录结构：`workflow.py`（入口）+ `workflow_config_High_Freq_Tree_Alpha158.yaml`（qrun 配置）+ 三个自定义模块：
  - `highfreq_ops.py`：自定义算子 `DayLast / FFillNan / BFillNan / Date / Select / IsNull / Cut`（低频→高频对齐、缺失填充等）
  - `highfreq_processor.py`：`HighFreqNorm`（`infer_processors` 截面归一化，拟合统计量只来自 train 段，防泄漏）
  - `highfreq_handler.py`：`HighFreqHandler`（训练，带归一化）与 `HighFreqBacktestHandler`（回测）
- `DatasetH` 继承 `Serializable`，支持 dump / load / reinitialize（重置 instruments/时间/segments 后重新生成数据）。
- 官方基准：IC **0.0349**、Rank IC **0.0435**、Rank ICIR **0.4724**（比日频 IC ~0.047 低，但高频样本多、回测频率高）。
- 入口命令：`python workflow.py get_data`、`python workflow.py dump_and_load_dataset`；预测用 `workflow_config_High_Freq_Tree_Alpha158.yaml` 跑 qrun。
- 关键词：预测涨跌（信号），模型仍是树模型，只是把数据换成分钟级、并配套一套高频数据清洗/对齐的自定义算子。

**nested_decision_execution — 嵌套决策执行**
- 解决的核心矛盾：「多久调一次仓」和「多久下一次单」可以不一样。
- README 给出两个例子：①周频 `TopkDropoutStrategy`（日频 LightGBM）生成组合 → 日频 `SBBStrategyEMA` 执行；②日频生成组合 → 分钟频执行。
- `workflow.py` 实际是一个**三层嵌套**：日频选股 → 30min `SBBStrategyEMA` 择时 → 5min `TWAPStrategy` 拆单 → `SimulatorExecutor` 撮合（详见第 7 节）。
- 回测参数：区间 2020-09-20 ~ 2021-05-20、初始资金 1 亿、exchange `freq=1min`、涨跌停 ±9.5%、`deal_price=close`、`open_cost=0.0005`/`close_cost=0.0015`/`min_cost=5`。
- 指标：除收益率外还产出 `ffr`（成交率）/`pa`（价格优势）/`pos`（仓位）三个执行质量指标，以及 `1day`/`30minute`/`5minute` 多频率 portfolio 报告。
- 附带 `check_diff_freq`（校验不同频率累计值是否对齐）与 `backtest_only_daily`（单层日频对比）两个自检工具。

**rl_order_execution — 强化学习订单执行**
- 关注执行质量：把一个订单在一天内拆成多笔小单，最大化 **Price Advantage (PA)**。
- 数据管线（三步）：`gen_pickle_data.py`（hs300 5min → pickle）→ `gen_training_orders.py`（生成训练订单）→ `merge_orders.py`（合并），产出 `data/bin`、`data/orders`、`data/pickle`。
- 方法：PPO（IJCAI 2020）、OPDS（AAAI 2021，PA 0.4785 最优）、TWAP（规则弱基线 ≈ 0）；**PPO 与 OPDS 的主要差异在 reward 函数**。
- config 分层清晰（`exp_configs/train_opds.yml`）：`simulator`（`data_granularity=5`, `time_per_step=30`）→ `env`（并发 32）→ `action_interpreter`（`CategoricalActionInterpreter` values=4）→ `state_interpreter`（`FullHistoryStateInterpreter` data_dim=5, data_ticks=48）→ `reward`（`PAPenaltyReward` penalty=4）→ `network`（`Recurrent`）→ `policy`（PPO）→ `trainer`（max_epoch=500）。
- 训练命令 `python -m qlib.rl.contrib.train_onpolicy --config_path exp_configs/train_opds.yml --run_backtest`；回测 `python -m qlib.rl.contrib.backtest --config_path exp_configs/backtest_opds.yml`。
- 训练/回测模拟器不同：训练用 `SingleAssetOrderExecutionSimple`（无成交量约束），回测用 `SingleAssetOrderExecution`（受最小交易单位约束），故结果有 gap。
- benchmark PA：OPDS(PPO) 0.4785 / OPDS(DQN) -0.0114 / PPO -1.0935 / TWAP ≈0。

**online_srv — 在线服务 / 滚动模型上线**
- 工程化/部署层，不引入新模型，复用已训练模型跑成「每天自动更新」的在线系统。
- 三个示例文件，覆盖三种使用方式：
  - `online_management_simulate.py`：`OnlineManager.simulate()` 一键仿真到指定日期，自动取信号并回测。
  - `rolling_online_management.py`：拆成 `first_train`（首训并标记 online）→ `routine`（每日例行）→ `add_strategy`（中途加策略）→ 再 `routine`，用 pickle 持久化 `OnlineManager` 状态。
  - `update_online_pred.py`：`OnlineToolR` 只做「训练 + 更新在线预测」这一最小闭环。
- 组件：`OnlineManager` + `RollingStrategy` + `RollingGen(step, ROLL_SD)` + `TaskManager`(MongoDB 任务池)。
- Trainer 四种：`TrainerR`（recorder 存本地）/ `TrainerRM`（recorder + MongoDB）/ `DelayTrainerR` / `DelayTrainerRM`（支持延迟训练、多进程 worker）。
- 流程：`first_train`（首训并标记 online）→ `routine`（更新在线预测 → 准备新任务 → 训练新模型 → 生成信号）→ 每日循环；`get_signals()` 拿信号后可接 `TopkDropoutStrategy` 回测。
- 依赖 MongoDB（`mongodb://10.0.0.4:27017/` 默认），非 R 系 trainer 需要。

### 6.3 对比总表

| 维度 | highfreq | nested_decision_execution | rl_order_execution | online_srv |
|------|----------|--------------------------|-------------------|------------|
| 频率 | 分钟/tick | 周/日/分钟嵌套 | 5 分钟拆单 | 日频滚动 |
| 范式 | 树模型(GBDT) | 树模型 + 规则策略 | 强化学习(PPO/DQN/OPDS) | 复用已有模型 |
| 核心产出 | 高频 IC 信号 | 多频决策回测报告 | PA（价格优势） | 每日在线信号 |
| 主要难点 | 高频数据/因子 | 决策时序编排 | RL 训练 + 成本建模 | 任务调度/状态管理 |
| 依赖外部服务 | 无 | 无 | 无 | MongoDB |

### 6.4 选型建议

- 想延续前 7 周「树模型 + 因子」主线 → **highfreq**（把 Alpha158 搬到高频，最平滑）。
- 想理解「选股和执行分离」的框架设计 → **nested_decision_execution**（轻量，纯回测，无需训练）。
- 想新学强化学习并接触交易成本 → **rl_order_execution**（最重，需训练，有 GPU 更佳）。
- 想把第 6 周 rolling 结果推向生产化 → **online_srv**（与第 6 周衔接最紧，但需配 MongoDB）。

---

## 7. nested_decision_execution 学习路线

> 纯回测方向（无需训练模型），核心学「多层决策如何嵌套执行」，价值在于理解 Qlib 的**执行器嵌套机制**。

### 7.1 核心概念

日频选股和日内执行通常分开研究，但真实交易里必须联动。Qlib 的答案是：**外层策略产出粗粒度决策 → 内层策略把订单拆得更细 → 叶子执行器真正撮合**。

核心数据结构是 [NestedExecutor](file:///f:/treaWorkSpace/Qlib/qlib/backtest/executor.py#L310-L490)：它有 `inner_strategy` + `inner_executor` 两个字段，外层每次 `execute` 时**不直接成交**，而是把 `trade_decision` 交给内层策略/执行器，在更高的频率里拆单。

### 7.2 三层结构（workflow.py）

[workflow.py](file:///f:/treaWorkSpace/Qlib/examples/nested_decision_execution/workflow.py) 的 `port_analysis_config["executor"]` 是一个三层嵌套：

```
TopkDropoutStrategy (日频选股, top50/drop5, 基于 LightGBM 日频信号)
        │  产出日频目标仓位
        ▼
NestedExecutor time_per_step="day"        ← 第 1 层执行器
   inner_strategy = SBBStrategyEMA (freq="1min" EMA 择时)
        │  把日单拆成 30min 子单
        ▼
NestedExecutor time_per_step="30min"      ← 第 2 层执行器
   inner_strategy = TWAPStrategy
        │  把 30min 单拆成 5min 等份
        ▼
SimulatorExecutor time_per_step="5min"    ← 第 3 层（叶子），真正撮合
```

三个关键点：
- **频率逐层变细**：day → 30min → 5min，每层 `time_per_step` 递减。
- **策略职责分离**：日频只负责「买什么/卖什么」（选股），30min 的 SBB 负责「什么时候下」（择时），5min 的 TWAP 负责「怎么拆」（执行）。
- **SBBStrategyEMA 的 `freq="1min"` ≠ 执行频率**：EMA 信号频率（1min）比它的执行步长（30min）更细，用来在相邻两根 bar 里选更优的一根下单。

### 7.3 源码阅读顺序（按依赖从浅到深）

1. [workflow.py](file:///f:/treaWorkSpace/Qlib/examples/nested_decision_execution/workflow.py) — 先读懂 `backtest()` 和 `collect_data()` 两个入口，尤其 `executor` 的嵌套 config。
2. [NestedExecutor](file:///f:/treaWorkSpace/Qlib/qlib/backtest/executor.py#L310-L490) — 核心机制，重点看 `_init_sub_trading`、`_collect_data`、`_update_trade_decision`：如何把外层 decision 传给内层、如何对齐 `range_limit`、如何步进内层日历。
3. [SBBStrategyBase](file:///f:/treaWorkSpace/Qlib/qlib/contrib/strategy/rule_strategy.py#L122-L294) — 理解「在相邻两根 bar 里选更优的一根」的拆单逻辑（`trade_step % 2` 奇偶分支）。
4. [SBBStrategyEMA](file:///f:/treaWorkSpace/Qlib/qlib/contrib/strategy/rule_strategy.py#L297) + [TWAPStrategy](file:///f:/treaWorkSpace/Qlib/qlib/contrib/strategy/rule_strategy.py#L22) — 两个规则执行策略的具体实现。
5. 官方设计文档 [highfreq.rst](file:///f:/treaWorkSpace/Qlib/docs/component/highfreq.rst) — 设计动机：多层级策略相互影响、打破层级间优化壁垒。

### 7.4 跑起来

**数据前置**（`_init_qlib` 会自动下载，1min 数据数 GB）：
- 日频 `~/.qlib/qlib_data/cn_data`（v2）；分钟 `~/.qlib/qlib_data/cn_data_1min`（interval="1min"）。
- 用 `provider_uri_map={"1min":..., "day":...}` 注册两个频率，并 `dataset_cache=None, expression_cache=None` 关闭缓存。

**命令**（在 `examples/nested_decision_execution` 下）：
```powershell
python workflow.py backtest            # 完整三层嵌套回测
python workflow.py collect_data        # 逐步打印每个 trade_decision（先跑这个，看清逐层拆单）
python workflow.py backtest_only_daily # 单层日频回测，用于对比
python workflow.py check_diff_freq     # 校验不同频率累计值是否对齐（排查 bug 用）
```

`backtest` 的预期结果在文件顶部 docstring（超额年化 ~29.9%、IR ~2.56、无成本），跑完可对照。

### 7.5 动手实验（学透的关键）

- **改 `time_per_step`**：30min → 15min，观察拆单粒度对换手/成本的影响。
- **换叶子策略**：TWAP ↔ SBBStrategyEMA，对比执行质量（`indicator_analysis_*minute.pkl` 的 ffr/pa/pos）。
- **改选股参数**：调 `topk`/`n_drop`，验证「选股层与执行层的耦合」——高频执行变好时，更高换手的选股策略可能反超。
- **用 `collect_data` 单步跟踪**：打印每个 `trade_decision`，把三层拆单链路跑通。

### 7.6 学习清单

- [ ] 能画出三层 executor 的决策流转图（谁产单、谁拆单、谁成交）
- [ ] 能说清 `NestedExecutor` 里 `inner_strategy` / `inner_executor` 各自作用
- [ ] 能解释 SBB 策略「相邻两 bar 选更优」的奇偶拆单逻辑
- [ ] 跑通 `backtest` 并对上 docstring 的预期结果
- [ ] 改一个参数（频率/策略/topk）并观察结果变化