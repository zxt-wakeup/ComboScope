# ComboScope Program

## Objective

Build a minimal two-agent autoresearch loop for generic forecasting experiments.

Agent1 acts like a data scientist:
- analyze forecast errors through the forecast skills under `skills/`
- summarize badcase patterns
- diagnose possible causes without claiming deterministic root cause
- generate verifiable feature hypotheses
- produce `experiment_plan.yaml`

Agent2 acts like an algorithm engineer:
- read `experiment_plan.yaml`
- apply allowed feature changes
- run toy fixture training/evaluation or generate a trial-level `train.py` wrapper for real forecasting experiments
- compare metrics
- keep or rollback using deterministic rules

## Scenario

Support generic forecasting experiments in v0.2. The current runtime may include concrete adapters for known business repositories, but Agent1, Agent2, and `skills/` must stay business-agnostic.

For real experiments, model family and objective are discovered from code, documentation, config, or scan artifacts when possible. If they cannot be identified, use `unknown` rather than inventing values.

MVP experiment direction is fixed:
- feature add/remove or feature switch experiments
- no model-family changes unless the user explicitly approves
- no loss-function changes unless the user explicitly approves
- no label, metric, or split changes

Do not support:
- business-specific hardcoding in skills or agents
- baseline comparison

## Evaluation Boundary

Evaluation Agent capabilities come from the local `skills/` directory.

Do not duplicate forecast evaluation tools under `core/`.

The following tasks must use skill scripts or skill artifacts:
- artifact scanning
- code and log analysis
- metric calculation
- scene metrics
- badcase mining
- forecast report context

## Editable Boundary

Allowed for toy fixtures:
- `benchmark/feature_config.yaml`
- `benchmark/feature_policy.py`
- the marked policy block in `benchmark/train.py`
- `runs/*/experiment_notes.md`

Allowed for real forecasting experiments:
- generated `runs/*/code/train.py`, copied from the real entrypoint and patched only inside the trial directory
- copied Python dependencies from the real `src/` directory into `runs/*/code/`
- generated input manifests under `runs/*/data/`
- generated real outputs under `runs/*/outputs/real_outputs/`
- generated logs under `runs/*/logs/`
- generated standardized artifacts under `runs/*/standardized/`

Forbidden:
- real business source files under `src/`
- `benchmark/evaluate.py`
- metric definitions
- actual data
- data split logic
- code outside the marked policy block in `benchmark/train.py`

## Primary Metric

WAPE

## Secondary Metrics

- Bias
- MAE
- RMSE
- high_target_wape
- low_target_wape
- underestimation_ratio
- overestimation_ratio

## Keep / Rollback Rule

Keep only if:
- WAPE improves by at least `0.005`
- `abs(Bias)` does not regress by more than `0.02`
- training succeeds
- evaluation succeeds

Otherwise rollback.

## Guardrails

- Do not perform baseline comparison.
- Do not modify actual data.
- Do not modify metric definitions.
- Do not overwrite real business source code.
- Do not claim root cause without evidence.
- Do not run unlimited experiments.
- Keep LangGraph state small: paths, small dicts, and status flags only.
