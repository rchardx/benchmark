"""Declarative YAML/TOML preset loaders and CLI dot-notation override merger."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from bench.config.schemas import (
    BenchmarkConfig,
    ModelSpec,
    ReferenceCardSpec,
    SuitePreset,
)

SUITE_ALIASES: dict[str, str] = {
    "quick-health": "quick",
    "standard-acceptance": "standard",
    "micro-full": "micro-only",
    "full-acceptance": "burn-in",
}


def get_configs_dir() -> Path:
    """Locate shipped `configs/` directory in editable repo or installed wheel."""
    pkg_dir = Path(__file__).resolve().parent.parent
    bundled = pkg_dir / "_configs"
    if bundled.is_dir():
        return bundled
    repo_configs = pkg_dir.parent.parent / "configs"
    if repo_configs.is_dir():
        return repo_configs
    raise FileNotFoundError(f"Could not locate benchmark configs directory near {pkg_dir}")


def load_structured_file(path: Path) -> dict[str, Any]:
    """Load a YAML or TOML file into a plain dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".toml":
        with path.open("rb") as f:
            data = tomllib.load(f)
    elif suffix in {".yaml", ".yml"}:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        raise ValueError(
            f"Unsupported config file extension '{suffix}' (expected .yaml, .yml, or .toml)"
        )
    if not isinstance(data, dict):
        raise TypeError(f"Expected top-level mapping in {path}, got {type(data).__name__}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` onto `base` without mutating either mapping."""
    result: dict[str, Any] = dict(base)
    for key, val in override.items():
        existing = result.get(key)
        if isinstance(existing, Mapping) and isinstance(val, Mapping):
            result[key] = deep_merge(existing, val)
        else:
            result[key] = val
    return result


def parse_dot_overrides(overrides: Sequence[str]) -> dict[str, Any]:
    """Parse CLI `-o key.subkey=value` strings into a nested dictionary using YAML value typing.

    Examples:
        `["workload.dtypes=[bf16,fp8_e4m3]", "workload.stats.target_cv_pct=0.5"]`
    """
    merged: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}': expected 'dotted.key=value'")
        raw_key, raw_val = item.split("=", 1)
        parts = [p.strip() for p in raw_key.strip().split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid empty key in override '{item}'")
        parsed_val = yaml.safe_load(raw_val)
        cursor: dict[str, Any] = merged
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = parsed_val
    return merged


def _extract_bench_env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Parse `BENCH_<FIELD>` / `BENCH_<NESTED>__<FIELD>` environment variables via YAML typing."""
    env_map = environ if environ is not None else os.environ
    prefix = "BENCH_"
    # Ignore unrelated internal runtime env vars that are not BenchmarkConfig fields:
    ignored = {"BENCH_OFFLINE", "BENCH_BUILD_NATIVE"}
    out: dict[str, Any] = {}
    top_fields = set(BenchmarkConfig.model_fields.keys())
    for raw_k, raw_v in env_map.items():
        if not raw_k.startswith(prefix) or raw_k in ignored:
            continue
        stripped = raw_k[len(prefix) :].lower()
        parts = [p for p in stripped.split("__") if p]
        if not parts or parts[0] not in top_fields:
            continue
        parsed_val = yaml.safe_load(raw_v)
        cursor = out
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = parsed_val
    return out


def _resolve_preset_file(subdir: str, id_or_path: str | Path) -> Path:
    candidate = Path(id_or_path)
    if candidate.is_file():
        return candidate
    cfg_dir = get_configs_dir() / subdir
    stem = str(id_or_path)
    if stem.endswith((".yaml", ".yml", ".toml")):
        direct = cfg_dir / stem
        if direct.is_file():
            return direct
    for ext in (".yaml", ".yml", ".toml"):
        p = cfg_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Preset '{id_or_path}' not found under {cfg_dir}")


def load_model_spec(model_id_or_path: str | Path = "qwen3_1_7b") -> ModelSpec:
    """Load canonical `Qwen3-1.7B` or a custom HuggingFace YAML `ModelSpec`."""
    path = _resolve_preset_file("models", model_id_or_path)
    return ModelSpec.model_validate(load_structured_file(path))


def load_suite_preset(suite_id_or_path: str | Path = "standard") -> SuitePreset:
    """Load a benchmark suite preset (`quick`, `standard`, `micro-only`, `burn-in`, or alias/file)."""
    key = str(suite_id_or_path)
    resolved_key: str | Path = SUITE_ALIASES.get(key, suite_id_or_path)
    path = _resolve_preset_file("suites", resolved_key)
    return SuitePreset.model_validate(load_structured_file(path))


def load_reference_card(ref_id_or_path: str | Path) -> ReferenceCardSpec:
    """Load an optional reference hardware comparison card from `configs/reference_catalog/`."""
    path = _resolve_preset_file("reference_catalog", ref_id_or_path)
    return ReferenceCardSpec.model_validate(load_structured_file(path))


def list_suites() -> list[str]:
    """Return sorted list of built-in suite IDs."""
    suites_dir = get_configs_dir() / "suites"
    return sorted(p.stem for p in suites_dir.glob("*.yaml"))


def list_reference_cards() -> list[str]:
    """Return sorted list of optional reference catalog IDs."""
    ref_dir = get_configs_dir() / "reference_catalog"
    return sorted(p.stem for p in ref_dir.glob("*.yaml"))


def load_benchmark_config(
    *,
    suite: str = "standard",
    config_path: Path | str | None = None,
    dot_overrides: Sequence[str] = (),
    fs_mounts: Sequence[str] | Literal["auto"] | None = None,
    reference_card: str | None = None,
    output_dir: Path | str | None = None,
    run_name: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> BenchmarkConfig:
    """Resolve `BenchmarkConfig` across 5 deterministic precedence layers (no Hydra cwd side-effects):

    1. Schema defaults
    2. Suite preset (`configs/suites/<suite>.yaml`)
    3. Optional user YAML/TOML file (`config_path`)
    4. `BENCH__*` environment variables
    5. Explicit CLI flags & `-o dotted.key=val` overrides
    """
    effective_suite = suite
    user_file_data: dict[str, Any] = {}
    if config_path is not None:
        user_file_data = load_structured_file(Path(config_path))
        if suite == "standard" and "suite" in user_file_data:
            effective_suite = str(user_file_data["suite"])

    suite_preset = load_suite_preset(effective_suite)
    merged: dict[str, Any] = {
        "suite": suite_preset.suite_id,
        "stages": suite_preset.stages.model_dump(mode="python"),
    }
    if suite_preset.stats_overrides:
        merged["workload"] = {"stats": dict(suite_preset.stats_overrides)}

    if user_file_data:
        merged = deep_merge(merged, user_file_data)

    env_data = _extract_bench_env_overrides(environ)
    if env_data:
        merged = deep_merge(merged, env_data)

    if fs_mounts is not None:
        mounts_val: Any = "auto" if fs_mounts == "auto" else tuple(fs_mounts)
        merged = deep_merge(
            merged,
            {"stages": {"l1_micro": {"filesystem": {"mounts": mounts_val}}}},
        )
    if reference_card is not None:
        merged["reference_card"] = reference_card
    if output_dir is not None:
        merged["output_dir"] = Path(output_dir)
    if run_name is not None:
        merged["run_name"] = run_name

    if dot_overrides:
        merged = deep_merge(merged, parse_dot_overrides(dot_overrides))

    cfg = BenchmarkConfig.model_validate(merged)
    cfg.enforce_offline_env()
    return cfg
