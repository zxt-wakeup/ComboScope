# ComboScope

ComboScope v0.2 是面向通用预测实验的归因与实验验证 Agent。

当前采用 A 方案：Two-Agent Product Runtime + LangGraph Orchestrator。Codex 只负责写代码，不作为业务 runtime。

## 两个 Agent

Agent1 是数据科学家角色，负责读取 forecast skills 产物，形成误差分析、badcase 摘要、问题上下文、特征假设和实验计划。真实业务模式下会额外产出 `artifact_manifest.json`、`column_mapping.json`、`candidate_experiments.yaml` 和 `agent1_program.md`。

Agent2 是算法工程师角色，负责应用实验计划、运行训练和评测、比较新旧指标，并通过固定规则判断 keep 或 rollback。真实业务模式下，Agent2 会把真实入口复制成每轮 `runs/<trial>/code/train.py`，只在 trial 副本上注入特征开关，不覆盖真实业务 `src/` 代码。

## Skills 与 Core 的边界

`skills/` 是评测 Agent 的事实来源。扫描、日志/代码分析、指标、场景拆解、badcase、优化建议和报告上下文都通过已有 forecast skills 的 scripts 执行。

LangGraph 不直接理解 Skills。ComboScope 通过 `SkillsManager` 做三层胶水：

- L1：扫描 `skills/*/SKILL.md` 的 name 和 description。
- L2：仅在节点需要时加载选中 Skill 的完整 `SKILL.md`。
- L3：通过 `SkillRunner` 调用该 Skill 下的 `scripts/*.py`，所有大产物只通过路径传递。

`core/` 不重写评测工具，只保留实验执行侧逻辑：

- schema 校验
- 应用实验计划
- 修改受控策略区
- 运行实验
- 指标对比
- rollback

真实业务输出通过 runtime adapter 转成标准评测 artifact。当前仓库保留了一个已接入业务仓库的 adapter 作为示例；它只存在于 `runtime/` 和实验执行适配层，不应反向污染通用 skills 或 Agent prompt：

- `standardized_prediction.csv`
- `standardized_actual.csv`
- `metrics.json`
- `scene_metrics.csv`
- `badcases.csv`

## LangGraph 的角色

LangGraph 只负责编排节点和管理轻量 state。State 中只保存路径、小型 dict 和状态标记，不保存 DataFrame、大 CSV、完整 badcase 明细或完整 prompt。

真实业务模式仍走同一条主图：

```text
ForecastEvaluationSubgraph
  -> GenerateExperimentPlan
  -> RunExperiment
  -> ReviewResult
  -> WriteFinalReport
```

## LLM 配置

ComboScope 通过 OpenAI-compatible Chat Completions 接口调用 LLM。缺少对应 API key、base URL 或 model 时，系统自动使用 fallback plan，确保测试和 demo 可运行。

配置不要写进代码。豆包可以继续使用旧环境变量：

```bash
export DOUBAO_API_KEY="你的豆包 API Key"
export DOUBAO_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
export DOUBAO_MODEL="你的 Ark endpoint id"
```

DeepSeek 使用：

```bash
export DEEPSEEK_API_KEY="你的 DeepSeek API Key"
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export DEEPSEEK_MODEL="deepseek-v4-pro"
export DEEPSEEK_THINKING="enabled"
export DEEPSEEK_REASONING_EFFORT="high"
```

LLM 请求默认会对临时网络/代理/网关错误进行重试，避免 Agent2 代码生成因瞬时 `ProxyError` 或 `503` 直接失败。可按需调整：

```bash
export COMBOSCOPE_LLM_RETRIES=3
export COMBOSCOPE_LLM_RETRY_BACKOFF_SECONDS=5
export COMBOSCOPE_LLM_RETRY_MAX_BACKOFF_SECONDS=60
```

`COMBOSCOPE_LLM_RETRIES=0` 可关闭重试。重试仅覆盖连接、代理、超时和 `429/500/502/503/504`，不会重试 `401/403` 等鉴权错误。

运行时可以显式切换：

```bash
python main.py run \
  --ask "分析预测误差并提出实验" \
  --experiment /path/to/experiment \
  --llm-provider deepseek \
  --model deepseek-v4-pro
```

如果 `--model` 以 `deepseek-` 开头，也会自动选择 DeepSeek provider，例如 `--model deepseek-v4-pro`。`deepseek-v4-pro` 默认开启思考模式；可用 `DEEPSEEK_THINKING=disabled` 关闭，或用 `DEEPSEEK_REASONING_EFFORT=high|max` 调整思考强度。

其他 OpenAI-compatible 模型可设置 `COMBOSCOPE_LLM_PROVIDER=openai-compatible`、`LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。也可以参考 `.env.example`，在本地创建未提交的 `.env` 文件；项目启动时会自动读取 `.env`，无需手动 `source .env`。

## 可编辑边界

toy fixture 允许修改：

- `benchmark/feature_config.yaml`
- `benchmark/feature_policy.py`
- `benchmark/train.py` 中 `COMBOSCOPE_POLICY_START` 和 `COMBOSCOPE_POLICY_END` 之间的策略区

真实业务实验允许生成：

- `runs/<trial>/code/train.py`
- `runs/<trial>/code/*.py` 形式的源码依赖副本
- `runs/<trial>/data/input_manifest.json`
- `runs/<trial>/outputs/real_outputs/*`
- `runs/<trial>/logs/train.log`
- `runs/<trial>/logs/eval.log`
- `runs/<trial>/standardized/prediction.csv`
- `runs/<trial>/standardized/actual.csv`

禁止修改：

- 真实业务实验目录下的原始 `src/*` 或训练入口源码
- `benchmark/evaluate.py`
- 指标定义
- actual 数据
- 数据切分逻辑
- `train.py` 策略区以外的代码

## Keep / Rollback 规则

仅当以下条件全部满足时 keep：

- WAPE 至少改善 `0.005`
- `abs(Bias)` 恶化不超过 `0.02`
- 训练成功
- 评测成功

否则 rollback。

## 运行单轮

```bash
python main.py run \
  --experiment tests/fixtures/combo_forecast_exp \
  --ask "分析预测误差，提出一个特征实验并验证效果" \
  --model doubao \
  --orchestrator langgraph \
  --output runs/trial_001
```

真实业务预测实验单轮：

```bash
python main.py run \
  --experiment /path/to/forecast_experiment \
  --ask "项目地址 /path/to/forecast_experiment，分析预测误差，提出n个有效特征实验并验证结果" \
  --model doubao \
  --orchestrator langgraph \
  --output runs/trial_001
```

单轮所有产物写入 `--output` 指定目录。终端会打印 decision、WAPE/Bias 前后对比和关键报告路径。
如果 `ask` 中已经包含项目目录，`main.py run` 可以不传 `--experiment`：

```bash
python main.py run \
  --ask "项目地址 /path/to/forecast_exp，分析预测误差，提出一个特征实验并验证效果" \
  --model doubao \
  --orchestrator langgraph \
  --output runs/trial_001
```


## 运行多轮

```bash
python loop.py \
  --experiment tests/fixtures/combo_forecast_exp \
  --ask "基于当前评测结果自动尝试特征构建优化并输出最终效果" \
  --max-trials 3 \
  --model doubao \
  --orchestrator langgraph \
  --output runs/
```

`loop.py` 只负责 trial 目录管理、调用 `run_once` 和汇总 `run_history.csv`，不重复实现业务节点逻辑。

真实业务多轮时，Agent1 会基于扫描证据给出 1-N 个候选实验，实际执行数量受 `--max-trials` 限制：

```bash
python loop.py \
  --experiment /path/to/forecast_experiment \
  --ask "项目地址 /path/to/forecast_experiment，分析预测误差，提出n个有效特征实验并验证结果" \
  --max-trials 3 \
  --model doubao \
  --orchestrator langgraph \
  --output runs/
```

每轮都会生成独立目录：

```text
runs/trial_001/
  artifact_manifest.json
  column_mapping.json
  problem_context.json
  feature_hypothesis.yaml
  candidate_experiments.yaml
  experiment_plan.yaml
  agent1_program.md
  code/
    train.py
  data/
    input_manifest.json
  outputs/
    real_outputs/
  logs/
    train.log
    eval.log
  standardized/
    prediction.csv
    actual.csv
  review_result.json
  final_report_context.json
  final_report.md
```

`final_report.md` 是“实验验证结论报告”，不是完整评测过程报告。它只回答：

- 本轮新实验方案是否有效；
- 当前最佳方案是 `baseline` 还是 `modified`；
- 本轮改了什么、哪些指标改善或为什么失败；
- baseline 还暴露出哪些可优化方向；
- 下一轮应该怎么做。

完整扫描、评测明细、badcase、细粒度指标和 trace 保存在 `forecast_report.md`、`badcases.csv`、`scene_metrics.csv`、`trace.jsonl` 和 `artifact_index.md` 中，不会完整展开到最终报告。

## MVP 不做什么

- 不在 skills 或 agent 逻辑中写死具体业务线
- 不做多模型
- 不做长期 memory
- 不做人工审批节点
- 不做并行实验
- 不做自动上线
- 不接数据库
- 不做前端
- 不让 LLM 绕过 schema 校验、文件边界和指标证据
- 不做正式 baseline 对比结论；允许说明当前最佳方案仍然是 baseline 或切换为 modified
- 不修改真实业务源码
- 不主动修改模型类型或损失函数，除非用户明确批准
