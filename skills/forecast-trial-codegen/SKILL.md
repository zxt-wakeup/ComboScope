---
name: forecast-trial-codegen
description: 当 Agent2 需要在 runs/<trial>/code/ 中修改预测实验 trial 副本、生成可执行特征代码、修复代码生成审计失败或提升 trial 代码生成成功率时使用。不用于评测指标计算、badcase 分析、业务源码直接修改或业务特化特征硬编码。
---

# 目的

指导 Agent2 生成可编译、可审计、只作用于 trial 副本的预测实验代码修改。该技能只约束代码生成方式，不替代评测 skills，不写死业务场景、字段或模型。

# 输入

可接受输入：
- `experiment_plan.yaml` 中的 feature changes
- trial `code/` 目录下已复制的 Python 文件
- `agent2_source_locator.yaml`
- 上一轮 `agent2_feature_application_audit.yaml` 或 rejected files

# 工作流

1. 只修改 `runs/<trial>/code/*.py` 中已复制的文件。
2. 优先复用已有特征入口、已有 `build_features`、rolling/lag/lifecycle/calibration 函数和 `feature_cols` 返回路径。
3. 使用 `replace_function` 时，完整保留原函数名、所有原参数、默认值兼容性、返回结构和所有已有调用方式。
4. 新增 helper 时，必须让已有训练或特征路径调用它；不能只追加未调用函数。
5. 新增特征列时，列名或 helper 名必须包含 `feature_name` 或清晰的 feature token，并确保进入模型训练用的 feature list。
6. 如果源码已有 CLI 参数能实现实验，优先调整 execution plan/train command 的参数值，不替换函数。
7. 如果计划有 CLI 参数，必须同时完成 argparse 解析和非 `parse_args` 逻辑消费；没有 CLI 参数时，不要伪造空开关。
8. 保持无泄漏：滚动、滞后、目标编码等历史目标特征必须使用 shift、expanding 或历史窗口，不能读取预测日真实值。
9. 生成后必须能通过编译、特征应用审计和训练入口调用链检查。

# 规则

- 不修改原实验目录源码。
- 返回 YAML 时，`path` 必须是 trial `code/` 内文件 basename，例如 `train.py` 或 `util.py`；不要返回 `runs/<trial>/code/util.py`、绝对路径或其他目录路径。
- 不修改 actual、指标定义、数据切分、模型族或损失函数，除非计划明确允许。
- 不删除原有数据清洗、缺失值处理、category maps、输出写入或日志逻辑。
- 不把 `COMBOSCOPE_FEATURE_CHANGES`、notes、注释或 metadata 当作特征实现证据。
- 不新增只有名字、没有进入训练特征矩阵的列。
- 不把事后误差标签、underestimate/overestimate、test split 信息作为在线特征。
- 若被拒绝原因为 `signature incompatible`，修复时第一优先级是恢复缺失参数和已有调用方 keyword。
- 若被拒绝原因为 `no executable evidence`，修复时第一优先级是让 feature token 出现在真实构造列名、helper 调用或 CLI 消费路径中。

# replace_function 示例

如果原函数是：

```python
def build_features(df, label_col, date_col, id_cols, lag_days, rolling_windows):
    ...
```

替换函数必须继续以完全兼容的签名开头：

```python
def build_features(df, label_col, date_col, id_cols, lag_days, rolling_windows):
    # 只在函数体内部新增特征列、helper 调用或 feature_cols 消费逻辑
    ...
```

不要删除 `label_col`、`date_col`、`id_cols` 等原参数，也不要新增没有默认值的必填参数。

# 质量检查

最终 code package 前确认：
- 所有 `replace_function` 替换函数都能接受原函数参数和现有 keyword 调用。
- 每个 requested feature 至少有一个非 metadata 的可执行证据。
- 新特征列在训练前存在，并被 `feature_cols` 或等价特征列表消费。
- 修改路径都是 trial code 的 basename，例如 `train.py` 或 `util.py`。
