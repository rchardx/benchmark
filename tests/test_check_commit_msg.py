"""Tests for the repository commit and PR message validator (`scripts/check_commit_msg.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_commit_msg.py"


def _load_validator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_commit_msg", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_validator()
validate_commit_message = _MOD.validate_commit_message
main = _MOD.main


def test_valid_standard_and_scoped_messages() -> None:
    msg = (
        "feat(probe): add hardware-agnostic L0 discovery and telemetry\n"
        "\n"
        "Implement dynamic CPU, GPU, mount, and RDMA NIC discovery without hardcoded YAML "
        "profiles. Validated with pytest (12/12 passing) on RTX 5080 · 8× mock B300 → 0 errors.\n"
        "\n"
        "Key changes:\n"
        "- Add NVML, AMDSMI, and Linux sysfs hardware discovery in src/bench/probe.\n"
        "- Add 20 Hz background telemetry sampler with graceful WSL2 sensor handling.\n"
    )
    assert validate_commit_message(msg) == []


def test_valid_breaking_change_with_rebuild_and_git_scissors() -> None:
    msg = (
        "refactor(config)!: drop local safetensors weight loading mode\n"
        "\n"
        "Use 100% offline synthetic Qwen3-1.7B weights across all benchmark suites.\n"
        "\n"
        "Key changes:\n"
        "- Remove weights_mode and checkpoint_path from WorkloadConfig.\n"
        "\n"
        "Rebuild:\n"
        "- Remove workload.weights_mode overrides from custom CLI invocations.\n"
        "# Please enter the commit message for your changes.\n"
        "# ------------------------ >8 ------------------------\n"
        "diff --git a/foo b/foo\n"
        "中文内容 inside git verbose diff below scissors is ignored\n"
    )
    assert validate_commit_message(msg) == []


def test_pr_template_combined_with_title_is_valid() -> None:
    pr_template = (_REPO_ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    combined = f"chore(ci): align workflow checks with repository ruleset\n\n{pr_template}"
    assert validate_commit_message(combined) == []


@pytest.mark.parametrize(
    ("bad_msg", "expected_substr"),
    [
        ("", "commit message is empty"),
        (
            "perf(gpu): speed up triad kernel\n\nSummary.\n\nKey changes:\n- Fast.\n",
            "allowed types: chore, docs, feat, fix, test, refactor",
        ),
        (
            f"feat(probe): {'x' * 59}\n\nSummary.\n\nKey changes:\n- Detail.\n",
            "subject must be under 72 characters",
        ),
        (
            "feat: 新增硬件探测\n\nSummary.\n\nKey changes:\n- Detail.\n",
            "must be written in English",
        ),
        (
            "feat: add probe\n\nSummary with 日本語 text.\n\nKey changes:\n- Detail.\n",
            "must be written in English",
        ),
        (
            "feat: add probe\n\nKey changes:\n- Missing summary paragraph.\n",
            "summary paragraph before 'Key changes:'",
        ),
        (
            "feat: add probe\n\nParagraph one.\n\nParagraph two.\n\nKey changes:\n- Bullet.\n",
            "single paragraph",
        ),
        (
            "feat: add probe\n\nSingle summary paragraph.\n\nKey changes:\n\n- Blank after header.\n",
            "do not leave a blank line after 'Key changes:'",
        ),
        (
            "feat: add probe\n\nSingle summary paragraph.\n\nKey changes:\n- First.\n\n- Second.\n",
            "do not leave blank lines between 'Key changes:' bullets",
        ),
        (
            "feat(api)!: break schema\n\nSingle summary paragraph.\n\nKey changes:\n- Change.\n",
            "must include a 'Rebuild:' section",
        ),
    ],
)
def test_invalid_messages_report_expected_errors(bad_msg: str, expected_substr: str) -> None:
    errors = validate_commit_message(bad_msg)
    assert any(expected_substr in err for err in errors), errors


def test_subject_length_boundary_71_passes(tmp_path: Path) -> None:
    prefix = "feat(probe): "
    subject = prefix + ("a" * (71 - len(prefix)))
    assert len(subject) == 71
    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_text(
        f"{subject}\n\nValid 71-char subject boundary check.\n\nKey changes:\n- Pass.\n",
        encoding="utf-8",
    )
    assert main(["check_commit_msg.py", str(msg_file)]) == 0

    bad_file = tmp_path / "BAD_MSG"
    bad_file.write_text("bad subject\n", encoding="utf-8")
    assert main(["check_commit_msg.py", str(bad_file)]) == 1
    assert main(["check_commit_msg.py"]) == 2
