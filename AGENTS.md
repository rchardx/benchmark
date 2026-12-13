# AGENTS.md — benchmark

Read [CONTRIBUTING.md](CONTRIBUTING.md) for workflow, validation gates, and
commit/PR conventions.

## Philosophy

- **Simplify first.** Fix defects and changes by removing the state, cache,
  indirection, or fallback that makes failure possible rather than adding guards.
- **One authority per fact.** Keep a single source of truth across hardware
  discovery (`L0`), empirical ceilings (`L1`), operator/roofline models
  (`L2`/`L3`), end-to-end LLM execution (`L4`), reports, and docs; derive views
  from typed `bench.core.models` results rather than parallel projections.
- **Trust internal contracts.** Trust Pydantic schemas, PyTorch/Triton runtime
  contracts, and committed YAML presets; validate external hardware, OS, and CLI
  inputs at system boundaries instead of wrapping internal calls defensively.
- **Refactor tests as a whole.** Consolidate affected test suites around current
  contracts and physical invariants instead of appending isolated regression
  patches.

## Constraints

- Ask before adding major runtime dependencies, subsystems, or backend changes.
- Do not add provenance, hashes, or identity tracking (including `Co-Authored-By`
  trailers) unless requested.
- Never commit secrets, personal settings, or machine-specific paths.
- Never send telemetry or download model weights/tokenizers over the network by
  default; preserve 100% offline synthetic execution (`HF_HUB_OFFLINE=1`) and
  zero-residual scratch cleanup (`ScratchManager`).
- Do not commit, rewrite history, push, merge, publish, or post to GitHub unless
  requested.
- Keep permanent docs about current contracts only; omit plans, task logs, and
  speculative features.
