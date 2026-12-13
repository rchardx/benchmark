# Contributing

This guide owns feature-scoping rules, validation gates, and commit/PR
conventions. [AGENTS.md](AGENTS.md) defines design philosophy and execution
constraints. Use English across code, comments, docs, issues, commits, and PRs.

## Feature proposal principles

1. **Start from concrete benchmarking friction, not checklist parity.** Every
   metric or probe must explain a measurable `L0 -> L4` LLM training or
   inference bottleneck.
2. **Verify upstream PyTorch, Triton, and OS coverage first** before writing
   custom C++, CUDA, HIP, or wrapper code.
3. **Target the 80% workflow with clear, hardware-agnostic defaults** rather
   than mandatory per-machine YAML files or speculative knobs.
4. **Cut surface area, never physical rigor or safety** (preserve cold-LLC
   eviction, adaptive `CV` bounds, offline air-gapped execution, and guaranteed
   scratch file cleanup on interruption).
5. **Prefer extending an existing stage module or report view** over adding a
   new subsystem.
6. **Measure cost by maintenance surface, not line count** (custom native build
   chains, daemon processes, and vendor-divergent code paths cost far more than
   pure typed helpers).
7. **State explicit non-goals and observable acceptance criteria.**

## Setup and validation

Install Git, [`uv`](https://docs.astral.sh/uv/), and the Python runtime pinned
in [`.python-version`](.python-version), sync one mutually exclusive compute
backend extra (`cpu`, `cuda`, or `rocm`) alongside `dev`, and configure local
Git hooks (inspect any existing custom `core.hooksPath` first):

```bash
uv python pin 3.12
uv sync --extra cpu --extra dev    # or --extra cuda / --extra rocm
git config --local core.hooksPath .githooks
```

`main` requires verified Git commit signatures and green `check` and
`pr-message` status checks.

For code, dependency, CI, or tooling changes, run separately:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests scripts
uv run pytest
git diff --check
```

For Markdown documentation changes, keep files compliant with
[`.markdownlint-cli2.yaml`](.markdownlint-cli2.yaml) and run `git diff --check`.

## Commit and PR conventions

Use this structure for both signed commits and the PR title + body (enforced by
[`scripts/check_commit_msg.py`](scripts/check_commit_msg.py)):

```text
<type>[(scope)][!]: <imperative subject>

<single-paragraph purpose, context, validation actually run, and known limitations>

Key changes:
- <concrete change>
```

- Allowed types: `chore`, `docs`, `feat`, `fix`, `test`, `refactor`. The
  complete first line (including the `<type>...:` prefix) must be under 72
  characters (at most 71).
- Leave one blank line between sections and no blank lines between
  `Key changes:` and its bullets.
- Breaking changes (`!` or `BREAKING CHANGE:`) must include a `Rebuild:`
  section.
- Validate with `python3 scripts/check_commit_msg.py <file>` and
  `git diff --cached --check`; keep each PR focused (typically one squashed
  signed commit) and never merge without authorization.

## License

Contributions are licensed under the [MIT License](LICENSE).
