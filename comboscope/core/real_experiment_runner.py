from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from comboscope.runtime.artifact_contract import standardize_from_contract, write_artifact_contract


AGENT2_CODEGEN_TIMEOUT = (30, 900)
AGENT2_CODEGEN_MAX_ATTEMPTS = 2
AGENT2_CONTEXT_CHAR_LIMIT = 70_000
AGENT2_COMPACT_CONTEXT_CHAR_LIMIT = 35_000


def generate_trial_train_wrapper(
    plan: dict[str, Any],
    experiment_dir: str | Path,
    trial_dir: str | Path,
    llm_client: Any | None = None,
    execution_plan: dict[str, Any] | None = None,
) -> Path:
    experiment = Path(experiment_dir).resolve()
    trial = Path(trial_dir).resolve()
    dirs = _trial_dirs(trial)
    source_entrypoint = execution_plan.get("source_entrypoint") if execution_plan else plan.get("source_entrypoint")
    if not source_entrypoint:
        raise ValueError("source_entrypoint is required from Agent1/Agent2 LLM output")
    arg_overrides = _feature_arg_overrides(plan)
    source_path = experiment / source_entrypoint
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    _copy_declared_python_dependencies(experiment, dirs["code"], source_path, execution_plan or {})

    wrapper = dirs["code"] / "train.py"
    source_text = source_path.read_text(encoding="utf-8")
    resource_context = _prepare_trial_data_resources(experiment, dirs["data"], source_text, plan, source_path, execution_plan or {})
    fallback_source = _patch_trial_train_source(source_text, arg_overrides, plan, experiment, resource_context)
    wrapper.write_text(fallback_source, encoding="utf-8")
    modification = _modify_trial_code_with_agent2(
        code_dir=dirs["code"],
        wrapper=wrapper,
        fallback_source=fallback_source,
        plan=plan,
        execution_plan=execution_plan or {},
        resource_context=resource_context,
        llm_client=llm_client,
    )
    _write_code_modification_record(dirs["code"], llm_client, resource_context, modification)
    return wrapper


def run_real_experiment(
    experiment_dir: str | Path,
    trial_dir: str | Path,
    plan: dict[str, Any],
    llm_client: Any | None = None,
    execution_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trial = Path(trial_dir).resolve()
    dirs = _trial_dirs(trial)
    wrapper = generate_trial_train_wrapper(plan, experiment_dir, trial, llm_client=llm_client, execution_plan=execution_plan)
    real_outputs = dirs["real_outputs"]
    execution_plan = execution_plan or {}
    output_contract = _output_contract_from_execution_plan(execution_plan)
    output_contract_path = trial / "output_contract.json"
    write_artifact_contract(output_contract_path, output_contract)
    train_command = _trial_command(plan, experiment_dir, trial, wrapper, execution_plan)
    manifest = _read_input_manifest(dirs["data"] / "input_manifest.json")
    feature_audit = _audit_feature_application(plan, dirs["code"], wrapper)
    modification_status = _code_modification_status_fields(dirs["code"])
    if modification_status.get("agent2_code_generation_success") is not True:
        feature_audit["success"] = False
    if not feature_audit.get("success", False):
        codegen_failed = modification_status.get("agent2_code_generation_success") is not True
        train_returncode = "agent2_code_generation_failed" if codegen_failed else "feature_application_failed"
        failure_stage = "agent2_code_generation" if codegen_failed else "feature_application_audit"
        error = "agent2 code generation failed" if codegen_failed else "feature change was not applied"
        status = {
            "train_success": False,
            "eval_success": False,
            "train_returncode": train_returncode,
            "eval_returncode": None,
            "generated_train_path": wrapper.as_posix(),
            "real_output_dir": real_outputs.as_posix(),
            "data_manifest_path": (dirs["data"] / "input_manifest.json").as_posix(),
            "train_log_path": (dirs["logs"] / "train.log").as_posix(),
            "eval_log_path": (dirs["logs"] / "eval.log").as_posix(),
            "train_command": train_command,
            "output_contract_path": output_contract_path.as_posix(),
            "input_files": manifest.get("copied_files", {}),
            "missing_input_files": manifest.get("missing_input_files", []),
            "failure_stage": failure_stage,
            "error": error,
            "feature_application_success": False,
            "feature_application_audit_path": feature_audit.get("audit_path"),
            **modification_status,
        }
        message = (
            _agent2_code_generation_failure_message(modification_status, feature_audit)
            if codegen_failed
            else _feature_application_failure_message(feature_audit)
        )
        skip_line = (
            "train skipped because Agent2 did not produce verified executable feature code"
            if codegen_failed
            else "train skipped because requested feature changes were not applied to executable code"
        )
        (dirs["logs"] / "train.log").write_text(
            _train_log_header(train_command, manifest, real_outputs) + message + f"\n{skip_line}\n",
            encoding="utf-8",
        )
        (dirs["logs"] / "eval.log").write_text(
            (
                "train skipped because Agent2 code generation failed\n"
                if codegen_failed
                else "train skipped because requested feature changes were not applied to executable code\n"
            )
            + message,
            encoding="utf-8",
        )
        shutil.copy2(dirs["logs"] / "train.log", trial / "train.log")
        shutil.copy2(dirs["logs"] / "eval.log", trial / "eval.log")
        (trial / "run_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    missing_input_files = manifest.get("missing_input_files", [])
    if missing_input_files:
        status = {
            "train_success": False,
            "eval_success": False,
            "train_returncode": "missing_input_files",
            "eval_returncode": None,
            "generated_train_path": wrapper.as_posix(),
            "real_output_dir": real_outputs.as_posix(),
            "data_manifest_path": (dirs["data"] / "input_manifest.json").as_posix(),
            "train_log_path": (dirs["logs"] / "train.log").as_posix(),
            "train_command": train_command,
            "output_contract_path": output_contract_path.as_posix(),
            "input_files": manifest.get("copied_files", {}),
            "missing_input_files": missing_input_files,
            "failure_stage": "prepare_inputs",
            "error": "missing input files for trial training",
            "feature_application_success": True,
            "feature_application_audit_path": feature_audit.get("audit_path"),
            **modification_status,
        }
        (dirs["logs"] / "train.log").write_text(
            _train_log_header(train_command, manifest, real_outputs)
            + "missing input files:\n"
            + "\n".join(str(item) for item in missing_input_files)
            + "\n",
            encoding="utf-8",
        )
        (dirs["logs"] / "eval.log").write_text("train skipped because required input files are missing\n", encoding="utf-8")
        (trial / "run_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        return status
    train_log_path = dirs["logs"] / "train.log"
    with train_log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(_train_log_header(train_command, manifest, real_outputs))
        log_handle.flush()
        train = subprocess.run(
            train_command,
            cwd=dirs["code"].as_posix(),
            text=True,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )

    status: dict[str, Any] = {
        "train_success": train.returncode == 0,
        "eval_success": False,
        "train_returncode": train.returncode,
        "eval_returncode": None,
        "generated_train_path": wrapper.as_posix(),
        "real_output_dir": real_outputs.as_posix(),
        "data_manifest_path": (dirs["data"] / "input_manifest.json").as_posix(),
        "train_log_path": (dirs["logs"] / "train.log").as_posix(),
        "train_command": train_command,
        "output_contract_path": output_contract_path.as_posix(),
        "input_files": manifest.get("copied_files", {}),
        "missing_input_files": [],
        "failure_stage": None if train.returncode == 0 else "train_process",
        "feature_application_success": True,
        "feature_application_audit_path": feature_audit.get("audit_path"),
        **modification_status,
    }
    eval_log_lines: list[str] = []
    if train.returncode == 0:
        try:
            standardization = standardize_from_contract(
                output_contract,
                dirs["standardized"] / "prediction.csv",
                dirs["standardized"] / "actual.csv",
                base_dirs=[real_outputs, trial, dirs["code"]],
            )
            (trial / "column_mapping.json").write_text(json.dumps(standardization, ensure_ascii=False, indent=2), encoding="utf-8")
            status.update(
                {
                    "eval_success": True,
                    "eval_returncode": 0,
                    "failure_stage": None,
                    "raw_prediction_output_path": standardization["prediction_path"],
                    "raw_actual_output_path": standardization["actual_path"],
                    "prediction_path": (dirs["standardized"] / "prediction.csv").as_posix(),
                    "actual_path": (dirs["standardized"] / "actual.csv").as_posix(),
                    "standardization_status": standardization,
                }
            )
            eval_log_lines.append(f"standardized output contract: {output_contract_path.as_posix()}")
        except Exception as exc:  # noqa: BLE001 - write readable status instead of crashing the graph.
            status["eval_returncode"] = 1
            status["failure_stage"] = "standardize_outputs" if "column" in str(exc).lower() else "find_outputs"
            status["error"] = str(exc)
            eval_log_lines.append(str(exc))
    else:
        eval_log_lines.append("train wrapper failed; skip standardization")
    (dirs["logs"] / "eval.log").write_text("\n".join(eval_log_lines) + "\n", encoding="utf-8")
    shutil.copy2(dirs["logs"] / "train.log", trial / "train.log")
    shutil.copy2(dirs["logs"] / "eval.log", trial / "eval.log")
    if status.get("prediction_path"):
        shutil.copy2(status["prediction_path"], trial / "standardized_prediction.csv")
    if status.get("actual_path"):
        shutil.copy2(status["actual_path"], trial / "standardized_actual.csv")
    (trial / "run_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


def _train_log_header(command: list[str], manifest: dict[str, Any], real_outputs: Path) -> str:
    return "\n".join(
        [
            "ComboScope Agent2 train context",
            f"train_command: {command}",
            f"input_files: {manifest.get('copied_files', {})}",
            f"missing_input_files: {manifest.get('missing_input_files', [])}",
            f"real_output_dir: {real_outputs.as_posix()}",
            "",
        ]
    )


def _feature_cli_args(plan: dict[str, Any]) -> list[str]:
    args: list[str] = []
    for change in plan.get("changes", []):
        if change.get("cli_args"):
            args.extend(str(item) for item in change["cli_args"])
        elif change.get("cli_flag"):
            flag = str(change["cli_flag"])
            enabled = change.get("enabled", not str(change.get("action", "")).startswith("remove"))
            if enabled:
                args.append(flag)
            elif flag.startswith("--enable-"):
                args.append("--no-enable-" + flag[len("--enable-") :])
            else:
                args.append(flag)
    return args


def _feature_arg_overrides(plan: dict[str, Any]) -> dict[str, bool]:
    overrides: dict[str, bool] = {}
    for arg in _feature_cli_args(plan):
        if not arg.startswith("--"):
            continue
        if not (arg.startswith("--enable-") or arg.startswith("--no-enable-")):
            continue
        enabled = not arg.startswith("--no-")
        name = arg[5:] if arg.startswith("--no-") else arg[2:]
        name = name.replace("-", "_")
        overrides[name] = enabled
    return overrides


def _trial_command(plan: dict[str, Any], experiment_dir: str | Path, trial: Path, wrapper: Path, execution_plan: dict[str, Any]) -> list[str]:
    experiment = Path(experiment_dir).resolve()
    python_bin = experiment / ".venv" / "bin" / "python"
    python_executable = python_bin.as_posix() if python_bin.exists() else sys.executable
    raw_command = execution_plan.get("train_command")
    if not isinstance(raw_command, list) or not raw_command:
        raise ValueError("Agent2 execution_plan.train_command must be a non-empty list")
    placeholders = {
        "{python}": python_executable,
        "{train_py}": wrapper.as_posix(),
        "{trial_id}": str(plan["trial_id"]),
        "{trial_dir}": trial.as_posix(),
        "{real_output_dir}": _trial_dirs(trial)["real_outputs"].as_posix(),
        "{output_dir}": _trial_dirs(trial)["real_outputs"].as_posix(),
    }
    command = []
    for item in raw_command:
        text = str(item)
        for key, value in placeholders.items():
            text = text.replace(key, value)
        if text in {"python", "python3"}:
            text = python_executable
        elif text in {"train.py", "./train.py"}:
            text = wrapper.as_posix()
        command.append(text)
    if Path(command[0]).name.startswith("python") and len(command) > 1 and command[1] in {"train.py", "./train.py"}:
        command[1] = wrapper.as_posix()
    return command


def _supported_flag_values(source_text: str, pairs: list[tuple[str, str]], *, required: bool = False) -> list[str]:
    args: list[str] = []
    for flag, value in pairs:
        supported_flag = _supported_arg_spelling(source_text, flag)
        if required or supported_flag is not None:
            args.extend([supported_flag or flag, value])
    return args


def _filter_supported_args(source_text: str, args: list[str]) -> list[str]:
    filtered: list[str] = []
    index = 0
    while index < len(args):
        item = args[index]
        if not item.startswith("--"):
            index += 1
            continue
        supported_item = _supported_arg_spelling(source_text, item)
        if supported_item is None:
            index += 2 if index + 1 < len(args) and not args[index + 1].startswith("--") else 1
            continue
        filtered.append(supported_item)
        index += 1
        while index < len(args) and not args[index].startswith("--"):
            filtered.append(args[index])
            index += 1
    return filtered


def _arg_supported(source_text: str, flag: str) -> bool:
    return _supported_arg_spelling(source_text, flag) is not None


def _supported_arg_spelling(source_text: str, flag: str) -> str | None:
    if flag.startswith("--no-"):
        for variant in _flag_variants("--" + flag[len("--no-") :]):
            if _add_argument_supports(source_text, variant, require_boolean_optional=True):
                return "--no-" + variant[2:]
        return None
    for variant in _flag_variants(flag):
        if _add_argument_supports(source_text, variant):
            return variant
    return None


def _flag_variants(flag: str) -> list[str]:
    if not flag.startswith("--"):
        return [flag]
    body = flag[2:]
    variants = [
        flag,
        "--" + body.replace("-", "_"),
        "--" + body.replace("_", "-"),
    ]
    return list(dict.fromkeys(variants))


def _add_argument_supports(source_text: str, flag: str, *, require_boolean_optional: bool = False) -> bool:
    pattern = re.compile(r"add_argument\((?P<body>.*?)\)", re.DOTALL)
    quoted = {f'"{flag}"', f"'{flag}'"}
    for match in pattern.finditer(_strip_comment_lines(source_text)):
        body = match.group("body")
        if not any(item in body for item in quoted):
            continue
        if require_boolean_optional and "BooleanOptionalAction" not in body:
            continue
        return True
    return False


def _read_input_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_data_file(source: Path, data_dir: Path) -> Path:
    target = data_dir / source.name
    if source.exists() and source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return target


def _prepare_trial_data_resources(
    experiment: Path,
    data_dir: Path,
    source_text: str,
    plan: dict[str, Any],
    source_path: Path,
    execution_plan: dict[str, Any],
) -> dict[str, Any]:
    copied_files: dict[str, str] = {}
    cli_resource_args: dict[str, str] = {}
    path_rewrites: dict[str, str] = {}
    missing_input_files: list[str] = []
    for item in execution_plan.get("required_data_files", []) or []:
        if isinstance(item, str):
            raw_path = item
            cli_arg = None
        elif isinstance(item, dict):
            raw_path = str(item.get("path") or "")
            cli_arg = item.get("cli_arg")
        else:
            continue
        if not raw_path:
            continue
        source = Path(raw_path)
        if not source.is_absolute():
            source = experiment / source
        if not source.exists() or not source.is_file():
            missing_input_files.append(f"{cli_arg or 'data'}: {source.as_posix()}")
            continue
        target = _copy_data_file(source, data_dir)
        copied_files[source.as_posix()] = target.as_posix()
        if cli_arg:
            cli_resource_args[str(cli_arg)] = target.as_posix()
        path_rewrites[source.as_posix()] = target.as_posix()
    for old, new in (execution_plan.get("path_rewrites") or {}).items():
        if old and new:
            path_rewrites[str(old)] = str(new)
    manifest = {
        "original_experiment_dir": experiment.as_posix(),
        "source_entrypoint": source_path.as_posix(),
        "trial_data_dir": data_dir.as_posix(),
        "copied_files": copied_files,
        "cli_resource_args": cli_resource_args,
        "path_rewrites": path_rewrites,
        "missing_input_files": missing_input_files,
        "feature_changes": plan.get("changes", []),
        "note": "Agent2 LLM declares training resources copied to trial/data; original experiment directory is read-only.",
    }
    (data_dir / "input_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _strip_comment_lines(source_text: str) -> str:
    return "\n".join(line for line in source_text.splitlines() if not line.lstrip().startswith("#"))


def _copy_declared_python_dependencies(experiment: Path, trial: Path, source_path: Path, execution_plan: dict[str, Any]) -> None:
    dependency_files = execution_plan.get("python_dependencies") or execution_plan.get("dependency_files") or []
    for raw in dependency_files:
        dep = Path(str(raw))
        if not dep.is_absolute():
            dep = experiment / dep
        dep = dep.resolve()
        if dep == source_path.resolve():
            continue
        if dep.suffix != ".py" or not dep.exists() or not dep.is_file():
            raise FileNotFoundError(f"declared Python dependency not found: {dep}")
        shutil.copy2(dep, trial / dep.name)


def _trial_dirs(trial: Path) -> dict[str, Path]:
    dirs = {
        "trial": trial,
        "code": trial / "code",
        "data": trial / "data",
        "outputs": trial / "outputs",
        "real_outputs": trial / "outputs" / "real_outputs",
        "logs": trial / "logs",
        "standardized": trial / "standardized",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _audit_feature_application(plan: dict[str, Any], code_dir: Path, wrapper: Path) -> dict[str, Any]:
    audit_path = code_dir / "agent2_feature_application_audit.yaml"
    changes = [change for change in plan.get("changes", []) if isinstance(change, dict)]
    code_files = sorted(path for path in code_dir.glob("*.py") if path.is_file())
    modification = _read_agent2_code_modification(code_dir)
    if wrapper.exists() and wrapper not in code_files:
        code_files.insert(0, wrapper)
    if not changes:
        audit = {
            "success": True,
            "reason": "no feature changes requested",
            "features": [],
            "modified_files": modification.get("modified_files", []),
            "feature_evidence_files": [],
            "audit_path": audit_path.as_posix(),
        }
        audit_path.write_text(yaml.safe_dump(audit, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return audit

    features = [_audit_single_feature_application(change, code_files, wrapper) for change in changes]
    success = all(bool(item.get("applied")) for item in features)
    evidence_files = sorted(
        {
            str(evidence.get("path"))
            for feature in features
            for evidence in feature.get("evidence", [])
            if evidence.get("path")
        }
    )
    audit = {
        "success": success,
        "reason": "all requested feature changes have executable evidence"
        if success
        else "one or more requested feature changes have no executable evidence",
        "features": features,
        "modified_files": modification.get("modified_files", []),
        "feature_evidence_files": evidence_files,
        "audit_path": audit_path.as_posix(),
    }
    audit_path.write_text(yaml.safe_dump(audit, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return audit


def _read_agent2_code_modification(code_dir: Path) -> dict[str, Any]:
    path = code_dir / "agent2_code_modification.yaml"
    if not path.exists():
        return {}
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _code_modification_status_fields(code_dir: Path) -> dict[str, Any]:
    modification = _read_agent2_code_modification(code_dir)
    return {
        "agent2_code_modification_path": (code_dir / "agent2_code_modification.yaml").as_posix(),
        "agent2_modified_files": modification.get("modified_files", []),
        "agent2_rejected_files": modification.get("rejected_files", []),
        "agent2_fallback_used": modification.get("fallback_used"),
        "agent2_code_generation_success": modification.get("code_generation_success"),
        "agent2_code_generation_failure_reason": modification.get("code_generation_failure_reason"),
        "agent2_source_locator_path": (code_dir / "agent2_source_locator.yaml").as_posix(),
    }


def _audit_single_feature_application(change: dict[str, Any], code_files: list[Path], wrapper: Path) -> dict[str, Any]:
    feature_name = str(change.get("feature_name") or "").strip()
    cli_args = [str(item) for item in change.get("cli_args", []) if str(item).startswith("--")]
    if change.get("cli_flag"):
        cli_args.append(str(change["cli_flag"]))
    cli_args = list(dict.fromkeys(cli_args))
    cli_dests = _feature_cli_dest_names(cli_args)
    wrapper_text = wrapper.read_text(encoding="utf-8", errors="ignore") if wrapper.exists() else ""
    parsed_flags = [flag for flag in (_supported_arg_spelling(wrapper_text, arg) for arg in cli_args) if flag]
    evidence: list[dict[str, Any]] = []

    if parsed_flags and cli_dests:
        for path in code_files:
            for item in _arg_usage_evidence(path, cli_dests):
                item["kind"] = "cli_arg_consumed"
                item["parsed_flags"] = parsed_flags
                evidence.append(item)

    tokens = _feature_code_tokens(feature_name)
    for path in code_files:
        evidence.extend(_feature_token_evidence(path, tokens))

    evidence = _dedupe_evidence(evidence)
    applied = bool(evidence)
    failure_reason = ""
    if not applied:
        if cli_args and not parsed_flags:
            failure_reason = "feature CLI args are not parsed by the generated train.py"
        elif parsed_flags:
            failure_reason = "feature CLI args are parsed but not consumed outside argument parsing"
        else:
            failure_reason = "no non-metadata code path constructs or consumes this feature"

    return {
        "feature_name": feature_name,
        "action": change.get("action"),
        "cli_args": cli_args,
        "cli_dest_names": cli_dests,
        "parsed_flags": parsed_flags,
        "applied": applied,
        "evidence": evidence,
        "failure_reason": failure_reason,
    }


def _feature_cli_dest_names(cli_args: list[str]) -> list[str]:
    dests: list[str] = []
    for arg in cli_args:
        if not arg.startswith("--"):
            continue
        body = arg[5:] if arg.startswith("--no-") else arg[2:]
        if not body:
            continue
        dests.append(body.replace("-", "_"))
    return list(dict.fromkeys(dests))


def _feature_code_tokens(feature_name: str) -> list[str]:
    if not feature_name:
        return []
    snake = re.sub(r"[^0-9A-Za-z_]+", "_", feature_name).strip("_")
    hyphen = snake.replace("_", "-")
    return [token for token in dict.fromkeys([feature_name, snake, hyphen]) if token]


def _arg_usage_evidence(path: Path, cli_dests: list[str]) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_stack: list[str] = []
            self.evidence: list[dict[str, Any]] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802 - ast visitor API
            self.function_stack.append(node.name)
            self.generic_visit(node)
            self.function_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802 - ast visitor API
            self.function_stack.append(node.name)
            self.generic_visit(node)
            self.function_stack.pop()

        def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802 - ast visitor API
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "args"
                and node.attr in cli_dests
                and not self._inside_parse_args()
            ):
                self.evidence.append(_evidence(path, node.lineno, f"args.{node.attr}"))
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:  # noqa: N802 - ast visitor API
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "args"
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in cli_dests
                and not self._inside_parse_args()
            ):
                self.evidence.append(_evidence(path, node.lineno, f"getattr(args, {node.args[1].value!r})"))
            self.generic_visit(node)

        def _inside_parse_args(self) -> bool:
            return "parse_args" in self.function_stack

    visitor = Visitor()
    visitor.visit(tree)
    return visitor.evidence


def _feature_token_evidence(path: Path, tokens: list[str]) -> list[dict[str, Any]]:
    if not tokens:
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return []
    lowered_tokens = [token.lower() for token in tokens]

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_stack: list[str] = []
            self.feature_function_names: set[str] = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _contains_any_token(node.name, lowered_tokens)
            }
            self.evidence: list[dict[str, Any]] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802 - ast visitor API
            self.function_stack.append(node.name)
            self.generic_visit(node)
            self.function_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802 - ast visitor API
            self.function_stack.append(node.name)
            self.generic_visit(node)
            self.function_stack.pop()

        def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802 - ast visitor API
            if self._inside_feature_build_path():
                for target in node.targets:
                    if _node_constructs_feature_column(target, lowered_tokens):
                        item = _evidence(path, node.lineno, _node_snippet(target))
                        item["kind"] = "feature_column_constructed"
                        self.evidence.append(item)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802 - ast visitor API
            if self._inside_feature_build_path() and _node_constructs_feature_column(node.target, lowered_tokens):
                item = _evidence(path, node.lineno, _node_snippet(node.target))
                item["kind"] = "feature_column_constructed"
                self.evidence.append(item)
            self.generic_visit(node)

        def visit_AugAssign(self, node: ast.AugAssign) -> None:  # noqa: N802 - ast visitor API
            if self._inside_feature_build_path() and _node_constructs_feature_column(node.target, lowered_tokens):
                item = _evidence(path, node.lineno, _node_snippet(node.target))
                item["kind"] = "feature_column_constructed"
                self.evidence.append(item)
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:  # noqa: N802 - ast visitor API
            call_name = _call_name(node.func)
            if call_name and (call_name in self.feature_function_names or _contains_any_token(call_name, lowered_tokens)):
                item = _evidence(path, node.lineno, call_name)
                item["kind"] = "feature_helper_called"
                self.evidence.append(item)
            self.generic_visit(node)

        def _inside_feature_build_path(self) -> bool:
            if not self.function_stack:
                return True
            current = self.function_stack[-1]
            return current in {
                "build_features",
                "run_online_pipeline",
                "train_backtest_and_refit_model",
                "main",
            }

    visitor = Visitor()
    visitor.visit(tree)
    return visitor.evidence


def _contains_any_token(value: str, lowered_tokens: list[str]) -> bool:
    lowered = value.lower()
    return any(token and token in lowered for token in lowered_tokens)


def _node_constructs_feature_column(node: ast.AST, lowered_tokens: list[str]) -> bool:
    if isinstance(node, ast.Subscript):
        return _subscript_uses_feature_name(node, lowered_tokens)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_node_constructs_feature_column(item, lowered_tokens) for item in node.elts)
    return False


def _subscript_uses_feature_name(node: ast.Subscript, lowered_tokens: list[str]) -> bool:
    slice_node = node.slice
    if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
        return _contains_any_token(slice_node.value, lowered_tokens)
    if isinstance(slice_node, ast.JoinedStr):
        return any(
            isinstance(value, ast.Constant)
            and isinstance(value.value, str)
            and _contains_any_token(value.value, lowered_tokens)
            for value in slice_node.values
        )
    return False


def _node_snippet(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return node.__class__.__name__


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _metadata_or_argparse_line(line: str) -> bool:
    if not line or line.startswith("#"):
        return True
    metadata_markers = [
        "COMBOSCOPE_ARG_OVERRIDES",
        "COMBOSCOPE_FEATURE_CHANGES",
        "COMBOSCOPE_ORIGINAL_EXPERIMENT_DIR",
        "COMBOSCOPE_ORIGINAL_PYTHON_PACKAGE_DIR",
        "_comboscope",
        "setattr(args, key, value)",
        "args.",
        "add_argument(",
    ]
    return any(marker in line for marker in metadata_markers)


def _evidence(path: Path, lineno: int, snippet: str) -> dict[str, Any]:
    return {"path": path.as_posix(), "line": int(lineno), "snippet": snippet}


def _dedupe_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in evidence:
        key = (
            str(item.get("kind", "")),
            int(item.get("line", 0)),
            str(item.get("path", "")),
            str(item.get("snippet", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _feature_application_failure_message(audit: dict[str, Any]) -> str:
    lines = [
        "feature application audit failed",
        f"audit_path: {audit.get('audit_path')}",
        f"reason: {audit.get('reason')}",
    ]
    for feature in audit.get("features", []):
        if feature.get("applied"):
            continue
        lines.append(
            "- "
            + str(feature.get("feature_name"))
            + ": "
            + str(feature.get("failure_reason") or "no executable evidence")
        )
    return "\n".join(lines) + "\n"


def _agent2_code_generation_failure_message(modification_status: dict[str, Any], audit: dict[str, Any]) -> str:
    lines = [
        "Agent2 code generation failed",
        f"reason: {modification_status.get('agent2_code_generation_failure_reason') or 'no verified code edits were produced'}",
        f"code_modification_path: {modification_status.get('agent2_code_modification_path')}",
        f"source_locator_path: {modification_status.get('agent2_source_locator_path')}",
        f"audit_path: {audit.get('audit_path')}",
    ]
    for feature in audit.get("features", []):
        if feature.get("applied"):
            continue
        lines.append(
            "- "
            + str(feature.get("feature_name"))
            + ": "
            + str(feature.get("failure_reason") or "no executable evidence")
        )
    return "\n".join(lines) + "\n"


def _modify_trial_code_with_agent2(
    *,
    code_dir: Path,
    wrapper: Path,
    fallback_source: str,
    plan: dict[str, Any],
    execution_plan: dict[str, Any],
    resource_context: dict[str, Any],
    llm_client: Any | None,
) -> dict[str, Any]:
    editable_files = _editable_code_files(code_dir, wrapper)
    locator = _build_agent2_source_locator(code_dir, plan, execution_plan, wrapper)
    (code_dir / "agent2_source_locator.yaml").write_text(
        yaml.safe_dump(locator, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    base_record = {
        "source": "llm_required",
        "modified_files": [],
        "rejected_files": [],
        "fallback_used": False,
        "editable_files": sorted(editable_files),
        "notes": [],
        "source_locator_path": (code_dir / "agent2_source_locator.yaml").as_posix(),
        "attempts": [],
        "code_generation_success": False,
        "code_generation_failure_reason": "",
    }
    if llm_client is None:
        return {**base_record, "code_generation_failure_reason": "Agent2 LLM client is required"}
    if callable(getattr(llm_client, "available", None)) and not llm_client.available():
        return {**base_record, "code_generation_failure_reason": "Agent2 LLM client is unavailable"}

    attempts: list[dict[str, Any]] = []
    planning_context = _build_agent2_context_pack(code_dir, locator, plan, compact=True)
    planning_prompt = _agent2_planning_prompt(plan, execution_plan, locator, planning_context)
    plan_call = _call_agent2_llm(
        llm_client,
        "你是 ComboScope Agent2。请只返回 YAML，不要 Markdown。",
        planning_prompt,
        step="LocateCodeChangePlan",
        attempt_index=1,
        stream=False,
    )
    attempts.append(plan_call)
    llm_change_plan = _truncate(plan_call.get("content", ""), 4000)

    last_failure = "LLM did not produce verified code edits."
    rejected_files: list[dict[str, str]] = []
    notes: list[str] = []
    for attempt_index in range(1, AGENT2_CODEGEN_MAX_ATTEMPTS + 1):
        compact = attempt_index > 1
        context_pack = _build_agent2_context_pack(code_dir, locator, plan, compact=compact)
        prompt = _agent2_codegen_prompt(plan, execution_plan, locator, context_pack, llm_change_plan, compact=compact)
        result_info = _call_agent2_llm(
            llm_client,
            "你是 ComboScope Agent2。请只返回 YAML edits 或 files 包，不要 Markdown，不要解释。",
            prompt,
            step="GenerateCodeEdits",
            attempt_index=attempt_index,
            stream=True,
        )
        attempts.append(result_info)
        package = _parse_agent2_code_package(result_info.get("content", ""))
        if not package:
            last_failure = result_info.get("error") or "LLM did not return a valid YAML edits/files package."
            continue
        stage_result = _stage_agent2_code_package(
            code_dir=code_dir,
            wrapper=wrapper,
            plan=plan,
            resource_context=resource_context,
            editable_files=editable_files,
            package=package,
        )
        rejected_files.extend(stage_result.get("rejected_files", []))
        notes.extend(_package_notes(package))
        if stage_result.get("success"):
            _copy_staged_modified_files(stage_result["staging_dir"], code_dir, stage_result["modified_files"])
            _cleanup_staging_dir(stage_result["staging_dir"])
            return {
                "source": "llm_edits" if package.get("edits") else "llm_multi_file",
                "modified_files": sorted(stage_result["modified_files"]),
                "rejected_files": rejected_files,
                "fallback_used": False,
                "editable_files": sorted(editable_files),
                "notes": notes,
                "source_locator_path": (code_dir / "agent2_source_locator.yaml").as_posix(),
                "attempts": attempts,
                "accepted_schema": "edits" if package.get("edits") else "files",
                "code_generation_success": True,
                "code_generation_failure_reason": "",
            }
        last_failure = stage_result.get("failure_reason") or last_failure
        if attempt_index < AGENT2_CODEGEN_MAX_ATTEMPTS:
            repair_prompt = _agent2_repair_prompt(plan, locator, context_pack, stage_result)
            repair_info = _call_agent2_llm(
                llm_client,
                "你是 ComboScope Agent2。请只返回修复后的 YAML edits 或 files 包。",
                repair_prompt,
                step="RepairCodeEdits",
                attempt_index=attempt_index,
                stream=True,
            )
            attempts.append(repair_info)
            repair_package = _parse_agent2_code_package(repair_info.get("content", ""))
            if repair_package:
                repair_stage = _stage_agent2_code_package(
                    code_dir=code_dir,
                    wrapper=wrapper,
                    plan=plan,
                    resource_context=resource_context,
                    editable_files=editable_files,
                    package=repair_package,
                )
                rejected_files.extend(repair_stage.get("rejected_files", []))
                notes.extend(_package_notes(repair_package))
                if repair_stage.get("success"):
                    _copy_staged_modified_files(repair_stage["staging_dir"], code_dir, repair_stage["modified_files"])
                    _cleanup_staging_dir(repair_stage["staging_dir"])
                    return {
                        "source": "llm_edits" if repair_package.get("edits") else "llm_multi_file",
                        "modified_files": sorted(repair_stage["modified_files"]),
                        "rejected_files": rejected_files,
                        "fallback_used": False,
                        "editable_files": sorted(editable_files),
                        "notes": notes,
                        "source_locator_path": (code_dir / "agent2_source_locator.yaml").as_posix(),
                        "attempts": attempts,
                        "accepted_schema": "edits" if repair_package.get("edits") else "files",
                        "code_generation_success": True,
                        "code_generation_failure_reason": "",
                    }
                last_failure = repair_stage.get("failure_reason") or last_failure

    return {
        **base_record,
        "rejected_files": rejected_files,
        "notes": notes or [last_failure],
        "attempts": attempts,
        "code_generation_success": False,
        "code_generation_failure_reason": last_failure,
    }


def _build_agent2_source_locator(code_dir: Path, plan: dict[str, Any], execution_plan: dict[str, Any], wrapper: Path) -> dict[str, Any]:
    feature_changes = [change for change in plan.get("changes", []) if isinstance(change, dict)]
    feature_tokens = {
        token.lower()
        for change in feature_changes
        for token in _feature_code_tokens(str(change.get("feature_name") or ""))
    }
    field_tokens = {
        str(field).lower()
        for change in feature_changes
        for field in change.get("field_sources", []) or []
    }
    cli_dests = {
        dest.lower()
        for change in feature_changes
        for dest in _feature_cli_dest_names([str(item) for item in change.get("cli_args", []) or []])
    }
    plan_locations = {
        Path(str(location)).name
        for change in feature_changes
        for location in change.get("code_locations", []) or []
        if str(location).endswith(".py")
    }
    preferred_functions = {
        "parse_args",
        "build_features",
        "run_online_pipeline",
        "train_backtest_and_refit_model",
        "main",
    }
    files: list[dict[str, Any]] = []
    for path in sorted(code_dir.glob("*.py")):
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        functions = _python_function_index(path, source)
        candidate_functions: list[dict[str, Any]] = []
        for info in functions:
            lowered_name = info["name"].lower()
            snippet = _slice_lines(source, int(info["line"]), int(info["end_line"]))
            lowered_snippet = snippet.lower()
            reasons: list[str] = []
            if info["name"] in preferred_functions:
                reasons.append("known_feature_or_training_path")
            if any(token and token in lowered_name for token in feature_tokens):
                reasons.append("function_name_matches_feature")
            if any(token and token in lowered_snippet for token in feature_tokens):
                reasons.append("function_body_mentions_feature")
            if any(token and token in lowered_snippet for token in field_tokens):
                reasons.append("function_body_mentions_plan_fields")
            if any(token and token in lowered_snippet for token in cli_dests):
                reasons.append("function_body_mentions_cli_dest")
            if "build_features" in lowered_snippet and info["name"] not in {"build_features"}:
                reasons.append("calls_build_features")
            if "feature_cols" in lowered_snippet:
                reasons.append("feature_cols_path")
            if reasons:
                candidate_functions.append({**info, "reasons": list(dict.fromkeys(reasons))})
        insert_points = _infer_insert_points(path, source)
        files.append(
            {
                "path": path.name,
                "is_plan_location": path.name in plan_locations or path.name == wrapper.name,
                "function_count": len(functions),
                "candidate_functions": candidate_functions[:12],
                "insert_points": insert_points,
                "outline": [{"name": item["name"], "line": item["line"], "end_line": item["end_line"]} for item in functions[:80]],
            }
        )
    return {
        "trial_code_dir": code_dir.as_posix(),
        "feature_changes": feature_changes,
        "agent2_execution_plan_mode": execution_plan.get("mode"),
        "candidate_files": files,
        "notes": [
            "Locator is deterministic and only points at copied trial code files.",
            "Agent2 must modify trial code, not original experiment source.",
        ],
    }


def _python_function_index(path: Path, source: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    functions: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start_line = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
        functions.append(
            {
                "name": node.name,
                "line": int(start_line),
                "end_line": int(getattr(node, "end_lineno", node.lineno)),
                "calls": sorted({_call_name(child.func) for child in ast.walk(node) if isinstance(child, ast.Call) and _call_name(child.func)})[:30],
            }
        )
    return sorted(functions, key=lambda item: (item["line"], item["name"]))


def _infer_insert_points(path: Path, source: str) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for index, line in enumerate(source.splitlines(), start=1):
        stripped = line.strip()
        if "add_argument(" in stripped:
            points.append({"line": index, "kind": "argparse_argument", "purpose": "add or confirm feature CLI flag"})
        if "feature_cols" in stripped and ("=" in stripped or "return" in stripped):
            points.append({"line": index, "kind": "feature_cols", "purpose": "ensure constructed feature reaches model feature columns"})
        if "build_features(" in stripped:
            points.append({"line": index, "kind": "build_features_call", "purpose": "ensure train path uses modified feature builder"})
        if "train" in stripped.lower() and "(" in stripped:
            points.append({"line": index, "kind": "training_entrypoint", "purpose": "ensure the training path uses the feature"})
    return points[:40]


def _build_agent2_context_pack(code_dir: Path, locator: dict[str, Any], plan: dict[str, Any], *, compact: bool) -> dict[str, Any]:
    snippet_limit = 1200 if compact else 3200
    max_snippets = 4 if compact else 8
    files: list[dict[str, Any]] = []
    for file_info in locator.get("candidate_files", []):
        path = code_dir / str(file_info.get("path", ""))
        if not path.exists() or not path.is_file():
            continue
        source = path.read_text(encoding="utf-8", errors="ignore")
        snippets: list[dict[str, Any]] = []
        for func in file_info.get("candidate_functions", [])[:max_snippets]:
            snippet = _slice_lines(source, int(func["line"]), int(func["end_line"]))
            snippets.append(
                {
                    "function": func["name"],
                    "line": func["line"],
                    "end_line": func["end_line"],
                    "reasons": func.get("reasons", []),
                    "source": _truncate(snippet, snippet_limit),
                }
            )
        files.append(
            {
                "path": path.name,
                "outline": file_info.get("outline", [])[:40 if compact else 80],
                "insert_points": file_info.get("insert_points", [])[:12 if compact else 30],
                "snippets": snippets,
            }
        )
    return {
        "prompt_policy": {
            "compact": compact,
            "max_chars": AGENT2_COMPACT_CONTEXT_CHAR_LIMIT if compact else AGENT2_CONTEXT_CHAR_LIMIT,
            "do_not_request_full_files_unless_necessary": True,
        },
        "feature_changes": plan.get("changes", []),
        "files": files,
    }


def _agent2_planning_prompt(
    plan: dict[str, Any],
    execution_plan: dict[str, Any],
    locator: dict[str, Any],
    context_pack: dict[str, Any],
) -> str:
    payload = {
        "task": "基于静态 locator 和代码片段，输出本轮 trial 副本需要修改哪些文件/函数。不要写代码。",
        "required_yaml_schema": {
            "change_plan": [
                {"path": "util.py", "function": "build_features", "reason": "construct feature column"},
                {"path": "train.py", "function": "parse_args", "reason": "parse CLI flag if needed"},
            ],
            "notes": ["short rationale"],
        },
        "experiment_plan": _compact_experiment_plan(plan),
        "agent2_execution_plan": execution_plan,
        "source_locator": locator,
        "context_pack": context_pack,
    }
    return _bounded_yaml_dump(payload, AGENT2_COMPACT_CONTEXT_CHAR_LIMIT)


def _agent2_codegen_prompt(
    plan: dict[str, Any],
    execution_plan: dict[str, Any],
    locator: dict[str, Any],
    context_pack: dict[str, Any],
    llm_change_plan: str,
    *,
    compact: bool,
) -> str:
    payload = {
        "task": "修改 trial 代码副本以真实实现 experiment_plan 中的特征。优先返回 YAML edits 包。",
        "required_yaml_schema": {
            "edits": [
                {"path": "util.py", "type": "append_module_code", "content": "<helper function source>"},
                {"path": "util.py", "type": "replace_function", "function": "build_features", "content": "<complete function source>"},
            ],
            "notes": ["what changed"],
        },
        "accepted_edit_types": ["replace_function", "append_module_code"],
        "guardrails": [
            "path must be basename under trial code/ only.",
            "Do not modify original experiment source.",
            "The requested feature must be visible in executable code, not only COMBOSCOPE metadata.",
            "If adding a helper, ensure an existing training/feature path calls it.",
            "If adding a feature column, ensure it exists before feature_cols is returned or used by model training.",
        ],
        "experiment_plan": _compact_experiment_plan(plan),
        "agent2_execution_plan": execution_plan,
        "llm_change_plan": llm_change_plan,
        "source_locator": locator if not compact else {"candidate_files": locator.get("candidate_files", [])},
        "context_pack": context_pack,
    }
    return _bounded_yaml_dump(payload, AGENT2_COMPACT_CONTEXT_CHAR_LIMIT if compact else AGENT2_CONTEXT_CHAR_LIMIT)


def _agent2_repair_prompt(
    plan: dict[str, Any],
    locator: dict[str, Any],
    context_pack: dict[str, Any],
    stage_result: dict[str, Any],
) -> str:
    payload = {
        "task": "上一版 edits 未通过编译或特征应用审计。只返回修复后的 YAML edits/files 包。",
        "experiment_plan": _compact_experiment_plan(plan),
        "source_locator": {"candidate_files": locator.get("candidate_files", [])},
        "context_pack": context_pack,
        "failure": {
            "failure_reason": stage_result.get("failure_reason"),
            "compile_errors": stage_result.get("compile_errors", []),
            "audit": stage_result.get("audit", {}),
            "rejected_files": stage_result.get("rejected_files", []),
        },
    }
    return _bounded_yaml_dump(payload, AGENT2_COMPACT_CONTEXT_CHAR_LIMIT)


def _compact_experiment_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "trial_id": plan.get("trial_id"),
        "scenario": plan.get("scenario"),
        "model_family": plan.get("model_family"),
        "objective": plan.get("objective"),
        "source_entrypoint": plan.get("source_entrypoint"),
        "changes": plan.get("changes", []),
        "editable_files": plan.get("editable_files", []),
        "expected_effect": plan.get("expected_effect"),
        "risk": plan.get("risk"),
    }


def _call_agent2_llm(
    llm_client: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    step: str,
    attempt_index: int,
    stream: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = llm_client.complete_with_usage(
            system_prompt,
            user_prompt,
            agent="Agent2",
            step=step,
            timeout=AGENT2_CODEGEN_TIMEOUT,
            stream=stream,
        )
    except TypeError:
        result = llm_client.complete_with_usage(system_prompt, user_prompt, agent="Agent2", step=step)
    duration = getattr(result, "duration_seconds", time.perf_counter() - started)
    return {
        "step": step,
        "attempt_index": attempt_index,
        "prompt_chars": len(user_prompt),
        "timeout_seconds": getattr(result, "timeout_seconds", AGENT2_CODEGEN_TIMEOUT),
        "streaming_used": bool(getattr(result, "streaming_used", stream)),
        "duration_seconds": duration,
        "success": bool(getattr(result, "success", False)) and bool(getattr(result, "content", "")),
        "error": getattr(result, "error", None),
        "content": getattr(result, "content", ""),
        "output_chars": len(getattr(result, "content", "") or ""),
    }


def _parse_agent2_code_package(content: str) -> dict[str, Any] | None:
    text = _strip_code_fence(content)
    if not text:
        return None
    try:
        parsed = yaml.safe_load(text) or {}
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    if isinstance(parsed.get("edits"), list) or isinstance(parsed.get("files"), list):
        return parsed
    return None


def _stage_agent2_code_package(
    *,
    code_dir: Path,
    wrapper: Path,
    plan: dict[str, Any],
    resource_context: dict[str, Any],
    editable_files: set[str],
    package: dict[str, Any],
) -> dict[str, Any]:
    staging_dir = code_dir / "_agent2_staging"
    _cleanup_staging_dir(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    for path in code_dir.glob("*.py"):
        shutil.copy2(path, staging_dir / path.name)

    rejected: list[dict[str, str]] = []
    modified_files: set[str] = set()
    accepted_files, file_rejections = _validate_agent2_file_package(package, editable_files)
    rejected.extend(file_rejections)
    for rel_path, content in accepted_files.items():
        (staging_dir / rel_path).write_text(_rewrite_data_paths(content, resource_context), encoding="utf-8")
        modified_files.add(rel_path)

    edits, edit_rejections = _validate_agent2_edits_package(package, editable_files)
    rejected.extend(edit_rejections)
    for edit in edits:
        path = staging_dir / edit["path"]
        if edit["type"] == "append_module_code":
            current = path.read_text(encoding="utf-8", errors="ignore")
            path.write_text(current.rstrip() + "\n\n" + _rewrite_data_paths(edit["content"], resource_context).strip() + "\n", encoding="utf-8")
            modified_files.add(edit["path"])
        elif edit["type"] == "replace_function":
            ok, reason = _replace_function_source(
                path,
                edit["function"],
                _rewrite_data_paths(edit["content"], resource_context),
                staging_dir,
            )
            if not ok:
                rejected.append({"path": edit["path"], "reason": reason})
            else:
                modified_files.add(edit["path"])

    if not modified_files:
        return {
            "success": False,
            "staging_dir": staging_dir,
            "modified_files": [],
            "rejected_files": rejected,
            "failure_reason": "no accepted files or edits were produced",
        }

    compile_errors = _compile_code_dir(staging_dir)
    if compile_errors:
        return {
            "success": False,
            "staging_dir": staging_dir,
            "modified_files": sorted(modified_files),
            "rejected_files": rejected,
            "compile_errors": compile_errors,
            "failure_reason": "generated code did not compile",
        }

    (staging_dir / "agent2_code_modification.yaml").write_text(
        yaml.safe_dump({"modified_files": sorted(modified_files)}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    audit = _audit_feature_application(plan, staging_dir, staging_dir / wrapper.name)
    if not audit.get("success", False):
        return {
            "success": False,
            "staging_dir": staging_dir,
            "modified_files": sorted(modified_files),
            "rejected_files": rejected,
            "audit": audit,
            "failure_reason": "generated code did not pass feature application audit",
        }
    return {
        "success": True,
        "staging_dir": staging_dir,
        "modified_files": sorted(modified_files),
        "rejected_files": rejected,
        "audit": audit,
    }


def _validate_agent2_edits_package(package: dict[str, Any], editable_files: set[str]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    edits: list[dict[str, str]] = []
    rejected: list[dict[str, str]] = []
    for item in package.get("edits", []) or []:
        if not isinstance(item, dict):
            rejected.append({"path": "", "reason": "edit item is not a mapping"})
            continue
        raw_path = str(item.get("path") or "")
        reason = _reject_agent2_file_path_reason(raw_path, editable_files)
        if reason:
            rejected.append({"path": raw_path, "reason": reason})
            continue
        edit_type = str(item.get("type") or "")
        content = item.get("content")
        if edit_type not in {"replace_function", "append_module_code"}:
            rejected.append({"path": raw_path, "reason": f"unsupported edit type: {edit_type}"})
            continue
        if not isinstance(content, str) or not content.strip():
            rejected.append({"path": raw_path, "reason": "content is empty or not a string"})
            continue
        edit = {"path": Path(raw_path).name, "type": edit_type, "content": content}
        if edit_type == "replace_function":
            function_name = str(item.get("function") or "")
            if not function_name:
                rejected.append({"path": raw_path, "reason": "replace_function requires function"})
                continue
            edit["function"] = function_name
        edits.append(edit)
    return edits, rejected


def _replace_function_source(path: Path, function_name: str, replacement: str, code_dir: Path | None = None) -> tuple[bool, str]:
    source = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"existing file has syntax error: {exc.msg}"
    target = _find_function_node(tree, function_name)
    if target is None:
        return False, f"function not found: {function_name}"
    try:
        replacement_tree = ast.parse(replacement.strip() + "\n")
    except SyntaxError as exc:
        return False, f"replacement function has syntax error: {exc.msg}"
    replacement_target = _find_function_node(replacement_tree, function_name)
    if replacement_target is None:
        return False, f"replacement function not found: {function_name}"
    ok, reason = _validate_replacement_function_compatibility(target, replacement_target, function_name, code_dir)
    if not ok:
        return False, reason
    start_line = min([target.lineno] + [decorator.lineno for decorator in target.decorator_list])
    end_line = int(getattr(target, "end_lineno", target.lineno))
    lines = source.splitlines()
    replacement_lines = replacement.strip("\n").splitlines()
    lines[start_line - 1 : end_line] = replacement_lines
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True, ""


def _find_function_node(tree: ast.AST, function_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return node
    return None


def _validate_replacement_function_compatibility(
    original: ast.FunctionDef | ast.AsyncFunctionDef,
    replacement: ast.FunctionDef | ast.AsyncFunctionDef,
    function_name: str,
    code_dir: Path | None,
) -> tuple[bool, str]:
    original_params = _accepted_keyword_params(original)
    replacement_params = _accepted_keyword_params(replacement)
    missing_params = [name for name in original_params if name not in replacement_params]
    if missing_params:
        return False, f"signature incompatible: missing accepted keyword: {missing_params[0]}"

    original_all_params = set(_all_param_names(original))
    added_required = [name for name in _required_param_names(replacement) if name not in original_all_params]
    if added_required:
        return False, f"signature incompatible: added required parameter: {added_required[0]}"

    replacement_accepts_kwargs = replacement.args.kwarg is not None
    replacement_keywords = set(replacement_params)
    for keyword in _call_keywords_for_function(code_dir, function_name):
        if keyword not in replacement_keywords and not replacement_accepts_kwargs:
            return False, f"signature incompatible: missing accepted keyword: {keyword}"

    original_arities = _tuple_return_arities(original)
    replacement_arities = _tuple_return_arities(replacement)
    if original_arities and replacement_arities and max(replacement_arities) < max(original_arities):
        return False, f"return arity incompatible: expected tuple arity {max(original_arities)}"
    return True, ""


def _accepted_keyword_params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in [*node.args.args, *node.args.kwonlyargs]]


def _all_param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [arg.arg for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]]


def _required_param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    positional = [*node.args.posonlyargs, *node.args.args]
    defaults = list(node.args.defaults)
    required_positional_count = max(len(positional) - len(defaults), 0)
    required = [arg.arg for arg in positional[:required_positional_count]]
    required.extend(arg.arg for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults) if default is None)
    return required


def _call_keywords_for_function(code_dir: Path | None, function_name: str) -> list[str]:
    if code_dir is None:
        return []
    keywords: list[str] = []
    for path in sorted(code_dir.glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name):
                called_name = func.id
            elif isinstance(func, ast.Attribute):
                called_name = func.attr
            else:
                continue
            if called_name != function_name:
                continue
            keywords.extend(keyword.arg for keyword in node.keywords if keyword.arg)
    return list(dict.fromkeys(keywords))


def _tuple_return_arities(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    arities: set[int] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Return) and isinstance(child.value, ast.Tuple):
            arities.add(len(child.value.elts))
    return arities


def _compile_code_dir(code_dir: Path) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for path in sorted(code_dir.glob("*.py")):
        try:
            compile(path.read_text(encoding="utf-8", errors="ignore"), path.name, "exec")
        except SyntaxError as exc:
            errors.append({"path": path.name, "reason": f"syntax error line {exc.lineno}: {exc.msg}"})
    return errors


def _copy_staged_modified_files(staging_dir: Path, code_dir: Path, modified_files: list[str]) -> None:
    for name in modified_files:
        shutil.copy2(staging_dir / name, code_dir / name)


def _cleanup_staging_dir(staging_dir: str | Path) -> None:
    path = Path(staging_dir)
    if path.exists():
        shutil.rmtree(path)


def _package_notes(package: dict[str, Any]) -> list[str]:
    notes = package.get("notes", [])
    return [str(item) for item in notes] if isinstance(notes, list) else []


def _slice_lines(source: str, start_line: int, end_line: int) -> str:
    lines = source.splitlines()
    return "\n".join(lines[max(start_line - 1, 0) : max(end_line, start_line)])


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 80, 0)] + f"\n# ... truncated {len(text) - limit} chars ..."


def _bounded_yaml_dump(payload: dict[str, Any], limit: int) -> str:
    text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    if len(text) <= limit:
        return text
    compact_payload = dict(payload)
    if isinstance(compact_payload.get("context_pack"), dict):
        compact_payload["context_pack"] = _compact_context_for_limit(compact_payload["context_pack"])
    text = yaml.safe_dump(compact_payload, allow_unicode=True, sort_keys=False)
    return _truncate(text, limit)


def _compact_context_for_limit(context_pack: dict[str, Any]) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for file_info in context_pack.get("files", []) or []:
        compact_snippets = []
        for snippet in file_info.get("snippets", [])[:2]:
            compact_snippets.append({**snippet, "source": _truncate(str(snippet.get("source", "")), 800)})
        files.append(
            {
                "path": file_info.get("path"),
                "outline": file_info.get("outline", [])[:25],
                "insert_points": file_info.get("insert_points", [])[:8],
                "snippets": compact_snippets,
            }
        )
    return {**context_pack, "files": files}


def _editable_code_files(code_dir: Path, wrapper: Path) -> set[str]:
    names = {path.name for path in code_dir.glob("*.py") if path.is_file()}
    names.add(wrapper.name)
    return names


def _read_editable_code_files(code_dir: Path, editable_files: set[str]) -> list[dict[str, str]]:
    files: list[dict[str, str]] = []
    for name in sorted(editable_files):
        path = code_dir / name
        if path.exists():
            files.append({"path": name, "content": path.read_text(encoding="utf-8", errors="ignore")})
    return files


def _parse_agent2_file_package(content: str) -> dict[str, Any] | None:
    text = _strip_code_fence(content)
    if not text:
        return None
    try:
        parsed = yaml.safe_load(text) or {}
    except Exception:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("files"), list):
        return None
    return parsed


def _validate_agent2_file_package(package: dict[str, Any], editable_files: set[str]) -> tuple[dict[str, str], list[dict[str, str]]]:
    accepted: dict[str, str] = {}
    rejected: list[dict[str, str]] = []
    for item in package.get("files", []):
        if not isinstance(item, dict):
            rejected.append({"path": "", "reason": "file item is not a mapping"})
            continue
        raw_path = str(item.get("path") or "")
        content = item.get("content")
        reason = _reject_agent2_file_path_reason(raw_path, editable_files)
        if reason:
            rejected.append({"path": raw_path, "reason": reason})
            continue
        if not isinstance(content, str) or not content.strip():
            rejected.append({"path": raw_path, "reason": "content is empty or not a string"})
            continue
        accepted[Path(raw_path).name] = content
    return accepted, rejected


def _reject_agent2_file_path_reason(raw_path: str, editable_files: set[str]) -> str:
    if not raw_path:
        return "path is empty"
    path = Path(raw_path)
    if path.is_absolute():
        return "absolute paths are not allowed"
    if path.name != raw_path:
        return "only basename paths in code/ are allowed"
    if raw_path in {".", ".."} or ".." in path.parts:
        return "directory traversal is not allowed"
    if path.suffix != ".py":
        return "only .py files are editable"
    if raw_path not in editable_files:
        return "file is not an existing copied trial code file"
    return ""


def _write_code_modification_record(
    code_dir: Path,
    llm_client: Any | None,
    resource_context: dict[str, Any],
    modification: dict[str, Any],
) -> None:
    last_call = getattr(llm_client, "last_call", None)
    record = {
        "agent": "Agent2",
        "step": "ModifyTrialTrainPy",
        "source": modification.get("source", "llm_required"),
        "llm_available": bool(last_call.available) if last_call else False,
        "llm_success": bool(last_call.success) if last_call else False,
        "modified_files": modification.get("modified_files", []),
        "rejected_files": modification.get("rejected_files", []),
        "fallback_used": bool(modification.get("fallback_used", False)),
        "editable_files": modification.get("editable_files", []),
        "notes": modification.get("notes", []),
        "source_locator_path": modification.get("source_locator_path"),
        "attempts": [_sanitize_attempt_record(item) for item in modification.get("attempts", [])],
        "accepted_schema": modification.get("accepted_schema"),
        "code_generation_success": modification.get("code_generation_success"),
        "code_generation_failure_reason": modification.get("code_generation_failure_reason", ""),
        "copied_data_files": resource_context.get("copied_files", {}),
        "note": "这些文件都是 trial/code 中的训练副本；原实验代码未被覆盖。",
    }
    (code_dir / "agent2_code_modification.yaml").write_text(yaml.safe_dump(record, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _sanitize_attempt_record(attempt: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in attempt.items() if key != "content"}


def _strip_code_fence(content: str) -> str:
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _patch_trial_train_source(
    source_text: str,
    arg_overrides: dict[str, bool],
    plan: dict[str, Any],
    experiment: Path,
    resource_context: dict[str, Any] | None = None,
) -> str:
    header = _trial_header(arg_overrides, plan, experiment)
    patched = _insert_trial_header(source_text, header)
    patched = _rewrite_data_paths(patched, resource_context or {})
    patched = _insert_output_override_hook(patched)
    old_main = "if __name__ == \"__main__\":\n    setup_logger()\n    run_online_pipeline(parse_args())"
    new_main = "\n".join(
        [
            "if __name__ == \"__main__\":",
            "    setup_logger()",
            "    args = parse_args()",
            "    for key, value in COMBOSCOPE_ARG_OVERRIDES.items():",
            "        if hasattr(args, key):",
            "            setattr(args, key, value)",
            "    _comboscope_apply_cli_output_overrides(args)",
            "    run_online_pipeline(args)",
        ]
    )
    if old_main in patched:
        patched = patched.replace(old_main, new_main)
    return patched


def _trial_header(arg_overrides: dict[str, bool], plan: dict[str, Any], experiment: Path) -> str:
    return "\n".join(
        [
            "# Generated by ComboScope Agent2 from the original experiment entrypoint.",
            "# This trial copy is safe to edit; the original experiment source is not modified.",
            "import sys as _comboscope_sys",
            "from pathlib import Path as _ComboScopePath",
            f"COMBOSCOPE_ORIGINAL_EXPERIMENT_DIR = _ComboScopePath({experiment.as_posix()!r})",
            "COMBOSCOPE_ORIGINAL_PYTHON_PACKAGE_DIR = COMBOSCOPE_ORIGINAL_EXPERIMENT_DIR / '.python_packages'",
            "for _comboscope_path in [COMBOSCOPE_ORIGINAL_PYTHON_PACKAGE_DIR, COMBOSCOPE_ORIGINAL_EXPERIMENT_DIR]:",
            "    if _comboscope_path.exists() and _comboscope_path.as_posix() not in _comboscope_sys.path:",
            "        _comboscope_sys.path.insert(0, _comboscope_path.as_posix())",
            f"COMBOSCOPE_ARG_OVERRIDES = {arg_overrides!r}",
            f"COMBOSCOPE_FEATURE_CHANGES = {plan.get('changes', [])!r}",
            "def _comboscope_cli_value(*flags):",
            "    for _index, _item in enumerate(_comboscope_sys.argv):",
            "        if _item in flags and _index + 1 < len(_comboscope_sys.argv):",
            "            return _comboscope_sys.argv[_index + 1]",
            "    return None",
            "def _comboscope_apply_cli_output_overrides(args):",
            "    _output_dir = _comboscope_cli_value('--output_dir', '--output-dir')",
            "    _prefix = _comboscope_cli_value('--backtest_output_prefix', '--backtest-output-prefix')",
            "    if _output_dir is not None and hasattr(args, 'output_dir'):",
            "        args.output_dir = _output_dir",
            "    if _prefix is not None:",
            "        if hasattr(args, 'backtest_output_prefix'):",
            "            args.backtest_output_prefix = _prefix",
            "        if hasattr(args, 'prefix'):",
            "            args.prefix = _prefix",
            "    return args",
            "",
        ]
    )


def _rewrite_data_paths(source_text: str, resource_context: dict[str, Any]) -> str:
    rewritten = source_text
    for old, new in resource_context.get("path_rewrites", {}).items():
        rewritten = rewritten.replace(str(old), str(new))
    return rewritten


def _insert_trial_header(source_text: str, header: str) -> str:
    lines = source_text.splitlines()
    insert_at = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if line.startswith("from __future__ import "):
            insert_at = index + 1
            continue
        if not stripped or stripped.startswith("#"):
            continue
        if insert_at:
            break
        break
    lines.insert(insert_at, header.rstrip("\n"))
    return "\n".join(lines) + "\n"


def _insert_output_override_hook(source_text: str) -> str:
    marker = "    output_dir = Path(args.output_dir)"
    hook = "    _comboscope_apply_cli_output_overrides(args)\n" + marker
    if marker in source_text and hook not in source_text:
        return source_text.replace(marker, hook, 1)
    return source_text


def _output_contract_from_execution_plan(execution_plan: dict[str, Any]) -> dict[str, Any]:
    contract = execution_plan.get("output_contract")
    if not isinstance(contract, dict):
        raise ValueError("Agent2 execution_plan.output_contract must be a mapping")
    for key in ("prediction_path", "actual_path", "prediction_column", "actual_column"):
        if not isinstance(contract.get(key), str) or not str(contract[key]).strip():
            raise ValueError(f"Agent2 output_contract missing required field: {key}")
    contract.setdefault("id_columns", [])
    contract.setdefault("passthrough_columns", [])
    return contract


def load_plan(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
