# Phase 0 validation record

Validated on 2026-12-03 in `/home/dev/personal-dir/pt-marl-p2p` on
`192.168.48.80`, branch `feat/pt-marl-mvp`. Phase 0 only; no auction, learning or
comparative experiment was executed. Source input: `plans/mvp-implementation-plan.md`.

## Environment

- Linux x86_64, isolated managed Python 3.11.18; system Python 3.14 remains intact.
- uv 0.13.12, repository-local tool; pinned wheel SHA256:
  `b474962e22ab0a1ee00921698763df427e944c166e27b0699c7f87db4dc80f7a`.
- NumPy 2.4.6, Torch 2.15.0+cpu (`torch.version.cuda is None`), PyYAML 6.0.4,
  Matplotlib 3.11.2, pytest 9.2.0. Direct pins plus `uv.lock` cover dependencies.
- Reference execution: one Torch CPU thread and deterministic algorithms enabled.

## Commands and results

```bash
python3 scripts/bootstrap.py
.venv/bin/python -m pt_marl.scenarios --config configs/mvp.yaml --output data/scenarios
.venv/bin/python -m pt_marl.scenarios --check --run-manifest runs/phase0/contract-manifest.json
.venv/bin/python -m pytest -q
```

Result: 23 tests passed. The contract prints RN/HOM/HET profiles, matched mean 2,
two seller/four buyer periods per base agent, and split dimensions
`64/16/16 x 6 x 3`, plus the single noise-free walkthrough. Config SHA256:
`228c06c390af176c260d4b8a42fa1b07c0a9da9c58bdd0d4c548d4a1b65a5b73`.

A separate empty virtual environment verified clean installation and package
discovery without `PYTHONPATH` or source-directory imports:

```bash
UV_PROJECT_ENVIRONMENT=.venv-verify python3 scripts/bootstrap.py
.venv-verify/bin/python -I -m pt_marl.scenarios --check
.venv-verify/bin/python -I -m pytest -q
```

Result: 23 tests passed; all committed artifacts reproduced byte-for-byte. A
fresh environment uses the same lock/cache; initial dependency downloads require
network access, while artifact verification/tests use local inputs.

## Checks covered

- Strict schema and immutable dataclasses; missing/unknown/duplicate keys,
  booleans-as-integers, strings-as-numbers, non-finite values and invalid economic
  or physical settings fail before artifact generation.
- Exact RN/HOM/HET resolved-config controls; HOM `[2,2,2]` matches HET `[1,2,3]`.
- Independent fixed-seed splits and unique IDs; correct shapes, demand/PV bounds,
  zero PV preservation, rotation and role counts; every tie row is a permutation.
- Separate named seed streams; physical draw count cannot shift tie ordering;
  Python/NumPy/Torch resets reproduce reference draws.
- Serialized file hashes, repeat generation, separate-process regeneration,
  corruption detection, missing-file detection and refusal to overwrite changed inputs.
- CLI error exit on invalid configuration; CPU/runtime/config/scenario/seed/Git
  provenance recorded in an ignored run manifest.

Phase 0's implementation and gate checkboxes are complete. All later phase
checkboxes remain open; their code, tests and experiments are outside this commit.
