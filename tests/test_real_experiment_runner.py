from __future__ import annotations

import json
import yaml
from pathlib import Path

from comboscope.core.real_experiment_runner import generate_trial_train_wrapper, run_real_experiment
from comboscope.runtime.doubao_client import LLMCallResult


class FakeAgent2Client:
    def __init__(self, contents: list[str]):
        self.contents = list(contents)
        self.last_call = None
        self.calls = []

    def available(self) -> bool:
        return True

    def complete_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        agent: str,
        step: str,
        timeout=None,
        stream: bool = False,
    ) -> LLMCallResult:
        self.calls.append({"agent": agent, "step": step, "stream": stream, "user_prompt": user_prompt})
        content = self.contents.pop(0) if self.contents else ""
        self.last_call = LLMCallResult(
            content=content,
            model="fake",
            agent=agent,
            step=step,
            duration_seconds=0.01,
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            success=bool(content),
            error=None if content else "empty response",
            timeout_seconds=timeout,
            streaming_used=stream,
        )
        return self.last_call


class UnavailableAgent2Client(FakeAgent2Client):
    def __init__(self) -> None:
        super().__init__([])

    def available(self) -> bool:
        return False


def _generic_experiment(root: Path) -> Path:
    experiment = root / "generic_forecast_exp"
    src = experiment / "src"
    src.mkdir(parents=True)
    (src / "features.py").write_text(
        "def recent_trend_ratio(enabled: bool) -> float:\n"
        "    return 0.95 if enabled else 0.5\n",
        encoding="utf-8",
    )
    (src / "unused.py").write_text("UNUSED = True\n", encoding="utf-8")
    (src / "train_forecast.py").write_text(
        """
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from features import recent_trend_ratio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", required=True)
    parser.add_argument("--enable-recent-trend-ratio", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ratio = recent_trend_ratio(args.enable_recent_trend_ratio)
    with (output_dir / "generic_output.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "entity_id", "actual_value", "forecast_value", "segment"])
        writer.writeheader()
        writer.writerow({
            "date": "2026-05-01",
            "entity_id": "E001",
            "actual_value": 100,
            "forecast_value": 95 if ratio > 0.9 else 50,
            "segment": "high_target",
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
""",
        encoding="utf-8",
    )
    return experiment


def _plan(trial_dir: Path) -> dict:
    return {
        "trial_id": trial_dir.name,
        "scenario": "generic_forecast",
        "model_family": "unknown",
        "objective": "unknown",
        "target_problem": "segment_underestimate",
        "hypothesis": {"description": "recent trend can reduce underestimation", "evidence": ["badcase evidence"]},
        "editable_files": [
            (trial_dir / "code" / "train.py").as_posix(),
            (trial_dir / "code" / "features.py").as_posix(),
        ],
        "changes": [
            {
                "action": "add_feature",
                "feature_name": "recent_trend_ratio",
                "feature_type": "trend_ratio",
                "cli_args": ["--enable-recent-trend-ratio"],
                "code_locations": ["src/train_forecast.py", "src/features.py"],
            }
        ],
        "expected_effect": "reduce underestimation",
        "risk": "may overfit recent history",
        "source_entrypoint": "src/train_forecast.py",
        "generated_train_path": (trial_dir / "code" / "train.py").as_posix(),
        "output_contract": "forecast_outputs_to_standard_metrics",
        "candidate_experiments": [],
    }


def _execution_plan() -> dict:
    return {
        "agent": "Agent2",
        "trial_id": "trial_001",
        "source_entrypoint": "src/train_forecast.py",
        "python_dependencies": ["src/features.py"],
        "required_data_files": [],
        "train_command": ["{python}", "{train_py}", "--output_dir", "{real_output_dir}", "--enable-recent-trend-ratio"],
        "output_contract": {
            "prediction_path": "generic_output.csv",
            "actual_path": "generic_output.csv",
            "prediction_column": "forecast_value",
            "actual_column": "actual_value",
            "date_column": "date",
            "id_columns": ["entity_id"],
            "passthrough_columns": ["segment"],
        },
    }


def _file_package(files: dict[str, str], notes: list[str] | None = None) -> str:
    return yaml.safe_dump(
        {"files": [{"path": path, "content": content} for path, content in files.items()], "notes": notes or []},
        sort_keys=False,
    )


def _valid_train_py() -> str:
    return """
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from features import recent_trend_ratio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", required=True)
    parser.add_argument("--enable-recent-trend-ratio", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recent_trend_ratio_value = recent_trend_ratio(args.enable_recent_trend_ratio)
    with (output_dir / "generic_output.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "entity_id", "actual_value", "forecast_value", "segment"])
        writer.writeheader()
        writer.writerow({
            "date": "2026-05-01",
            "entity_id": "E001",
            "actual_value": 100,
            "forecast_value": 95 if recent_trend_ratio_value > 0.9 else 50,
            "segment": "high_target",
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def test_real_runner_copies_only_llm_declared_python_dependencies(tmp_path: Path) -> None:
    experiment = _generic_experiment(tmp_path)
    trial_dir = tmp_path / "trial_001"

    wrapper = generate_trial_train_wrapper(
        _plan(trial_dir),
        experiment,
        trial_dir,
        llm_client=UnavailableAgent2Client(),
        execution_plan=_execution_plan(),
    )

    assert wrapper == trial_dir / "code" / "train.py"
    assert (trial_dir / "code" / "features.py").exists()
    assert not (trial_dir / "code" / "unused.py").exists()
    assert not (trial_dir / "src").exists()
    assert "source: llm_required" in (trial_dir / "code" / "agent2_code_modification.yaml").read_text(encoding="utf-8")


def test_real_runner_fails_fast_when_agent2_llm_is_unavailable(tmp_path: Path) -> None:
    experiment = _generic_experiment(tmp_path)
    trial_dir = tmp_path / "trial_001"

    status = run_real_experiment(
        experiment,
        trial_dir,
        _plan(trial_dir),
        llm_client=UnavailableAgent2Client(),
        execution_plan=_execution_plan(),
    )

    assert status["train_success"] is False
    assert status["train_returncode"] == "agent2_code_generation_failed"
    assert status["failure_stage"] == "agent2_code_generation"
    assert status["agent2_code_generation_success"] is False
    assert status["agent2_fallback_used"] is False
    assert (trial_dir / "output_contract.json").exists()
    assert "Agent2 code generation failed" in (trial_dir / "logs" / "train.log").read_text(encoding="utf-8")


def test_real_runner_standardizes_generic_output_contract(tmp_path: Path) -> None:
    experiment = _generic_experiment(tmp_path)
    trial_dir = tmp_path / "trial_001"
    client = FakeAgent2Client(["change_plan:\n- path: train.py\n  function: main\n", _file_package({"train.py": _valid_train_py()})])

    status = run_real_experiment(
        experiment,
        trial_dir,
        _plan(trial_dir),
        llm_client=client,
        execution_plan=_execution_plan(),
    )

    assert status["train_success"] is True
    assert status["eval_success"] is True
    assert status["feature_application_success"] is True
    assert Path(status["raw_prediction_output_path"]).name == "generic_output.csv"
    assert Path(status["prediction_path"]).name == "prediction.csv"
    assert Path(status["actual_path"]).name == "actual.csv"
    assert (trial_dir / "standardized" / "prediction.csv").exists()
    assert (trial_dir / "standardized" / "actual.csv").exists()
    contract_text = (trial_dir / "output_contract.json").read_text(encoding="utf-8")
    assert "package" not in contract_text.lower()
    standardized = (trial_dir / "standardized" / "prediction.csv").read_text(encoding="utf-8")
    assert "prediction" in standardized
    record = yaml.safe_load((trial_dir / "code" / "agent2_code_modification.yaml").read_text(encoding="utf-8"))
    assert record["source"] == "llm_multi_file"
    assert record["fallback_used"] is False
    assert [call["step"] for call in client.calls] == ["LocateCodeChangePlan", "GenerateCodeEdits"]


def test_real_runner_invalid_llm_code_package_does_not_train(tmp_path: Path) -> None:
    experiment = _generic_experiment(tmp_path)
    trial_dir = tmp_path / "trial_001"
    client = FakeAgent2Client(["change_plan: []\n", "not: a valid edits package"])

    status = run_real_experiment(
        experiment,
        trial_dir,
        _plan(trial_dir),
        llm_client=client,
        execution_plan=_execution_plan(),
    )

    assert status["train_success"] is False
    assert status["train_returncode"] == "agent2_code_generation_failed"
    assert status["failure_stage"] == "agent2_code_generation"
    assert not (trial_dir / "outputs" / "real_outputs" / "generic_output.csv").exists()
    record = yaml.safe_load((trial_dir / "code" / "agent2_code_modification.yaml").read_text(encoding="utf-8"))
    assert record["code_generation_success"] is False
    assert record["fallback_used"] is False


def test_no_runtime_import_references_package_predict_adapter(repo_root: Path) -> None:
    runtime_files = [*repo_root.glob("comboscope/**/*.py")]
    references = [
        path.as_posix()
        for path in runtime_files
        if "package_predict_adapter" in path.read_text(encoding="utf-8", errors="ignore")
    ]
    assert references == []
