# Phase 3 validation: fixed matched-mean PT rewards

Validated on 2026-12-04 in `/home/dev/personal-dir/pt-marl-p2p` on
`192.168.48.80`, branch `feat/pt-marl-mvp`. Only Phase 3 is included; Phase 4's
multi-seed held-out experiment and Phase 5's report remain unstarted.

## Automated gates

```bash
.venv/bin/python -m pytest -q
.venv-verify/bin/python -m pytest -q
.venv/bin/python -m pt_marl.scenarios --check
git diff --check
```

Both pinned Python 3.11.18 CPU environments passed **88 tests**. Frozen config and
scenario hashes are unchanged; config SHA256 is
`228c06c390af176c260d4b8a42fa1b07c0a9da9c58bdd0d4c548d4a1b65a5b73`.
No dependency changes were needed.

| Gate | Evidence |
|---|---|
| Value/reference arithmetic | Scalar/vector gain, loss, zero, continuity, finite inputs, `v(-1)=-lambda`, `v(1)=1`, and action-independent `R=-0.20*q`. |
| RN identity | Zero-reference PT, unit curvatures/lambdas/scale reproduces RN rewards, physical replay, all live/target network tensors, episode history and RNG states over 45 episodes/270 steps including 15 learning updates. The reference metadata intentionally differs. |
| Matched-profile equivalence | HET `[2,2,2]` and HOM `[2,2,2]` reproduce replay, all model tensors, history and RNG states over the same post-warmup training budget. |
| Market isolation | Identical executed bids produce identical six-period physical/cash traces in all modes; only learning rewards differ. A mismatched reward/profile is rejected before insertion. |
| PT continuation | Both HOM and HET split at episode 43 resume exactly to the uninterrupted 45-episode result. Conflicting settings/references are rejected. |
| Frozen evaluation | All three settings preserve complete saved learner/RNG state; identical policies receive identical monetary outcomes and common-preference scores. |
| Audit coverage | Default pilots retain every training step. A forced ring-buffer fixture reports the actual retained window in chronological order rather than claiming full history. |
| Legacy RN compatibility | The actual Phase 2 schema 1 checkpoint loads; the fresh Phase 3 RN result reproduces its numerical learning state. |

## Equal-budget seed-0 pilots

```bash
for setting in rn hom het; do
  .venv/bin/python -m pt_marl.train --setting "$setting" --seed 0 --episodes 2000 \
    --output "runs/phase3/$setting-seed0"
done
.venv/bin/python scripts/plot_pt_values.py
.venv/bin/python scripts/validate_pt_pilots.py
```

Each setting starts fresh, trains 2,000 episodes/12,000 joint steps with 11,745
update rounds, and evaluates the same 16 validation scenarios before/after
training. Each update round updates all three agents. No test-policy evaluation,
seed selection or tuning based on pilot outcomes is performed.

The paired audit verifies identical initial model tensors, scenario sequence,
physical quantities/ties, exploration/replay RNG states, first 256 warmup actions,
initial validation outcomes and source/data identity. It checks all replay
rewards/references, changed finite actor parameters, reloadable checkpoints and
`community bill savings = 0.20 * P2P kWh` on every validation episode. The new RN
also exactly matches Phase 2's networks, optimizers, replay and RNG states.

Final validation means per six-period scenario (16 scenarios; one training seed):

| Setting | Total net cash | P2P kWh | Community bill savings | Common HOM utility | Common HET utility | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| RN | -0.215889 | 11.008246 | 2.201649 | -0.869715 | -0.828350 | 118.43 |
| HOM | -0.215889 | 11.008246 | 2.201649 | -0.747316 | -0.763287 | 118.16 |
| HET | -0.215889 | 11.008246 | 2.201649 | -0.743953 | -0.734691 | 117.01 |

| Setting | A cash | B cash | C cash |
|---|---:|---:|---:|
| RN | -0.092050 | -0.062308 | -0.061531 |
| HOM | -0.050165 | -0.106521 | -0.059203 |
| HET | -0.042006 | -0.106090 | -0.067792 |

The pilot shows a working behavioral reward pathway and different allocations of
cash/utility. It shows **no aggregate volume or bill-savings improvement** from
HET. HET's common-profile utility totals are higher here, but C's net cash is lower
than under HOM. Utility columns use fixed evaluation preferences across policies;
native HOM and HET utilities must not be ranked against each other. These are
single-seed validation observations, not causal population findings, equilibrium
evidence or a substitute for the Phase 4 paired test experiment.

## Gain/loss exposure

Training counts below include exploration; every agent has 12,000 period outcomes:

| Setting | A gains/losses/zero | B gains/losses/zero | C gains/losses/zero |
|---|---:|---:|---:|
| RN | 3264 / 8735 / 1 | 3172 / 8792 / 36 | 2974 / 9001 / 25 |
| HOM | 3623 / 8373 / 4 | 2702 / 9285 / 13 | 3413 / 8566 / 21 |
| HET | 4979 / 7018 / 3 | 2267 / 9724 / 9 | 3277 / 8704 / 19 |

Frozen final validation has 96 period outcomes per agent:

| Setting | A gains/losses/zero | B gains/losses/zero | C gains/losses/zero |
|---|---:|---:|---:|
| RN | 27 / 69 / 0 | 24 / 72 / 0 | 30 / 66 / 0 |
| HOM | 26 / 70 / 0 | 21 / 75 / 0 | 29 / 67 / 0 |
| HET | 27 / 69 / 0 | 18 / 78 / 0 | 25 / 71 / 0 |

**Affected agents with absent losses: none**, in either split for any setting.
The fixed midpoint reference preserves both sides of PT; it was not changed after
observing results. `pilot-audit.json` additionally records each agent's min/max
deviation and exact common/native scores. Loss exposure confirms that loss
penalties are exercised; it does not demonstrate that they improve welfare.

## Artifacts and scope

Ignored `runs/phase3/` contains all three initial/final checkpoints, resolved
manifests, training logs, update traces, full reward audits, initial/final validation
ledgers, `pilot-audit.json`, and `value-functions/{pt-values.png,worked-examples.json}`.
Source provenance includes the common pre-commit Git diff and untracked source
hashes. Documentation/checklist updates and a strengthened assertion for common
score arithmetic were finalized after pilots; numerical training code is unchanged.

The inspected value figure shows the common gain curve and loss multipliers
1/2/3. Worked examples include a buyer with `pi=-0.18,R=-0.20,x=0.02` (PT value
0.031982 for all lambdas), and `pi=-0.24,R=-0.20,x=-0.04` (values
`[-0.058859,-0.117718,-0.176577]`). Seller gain/loss and exact-zero examples are
also saved. These are labeled arithmetic illustrations, not observed outcomes.

Reproduce the commands using fresh output directories and pass their parent to
`validate_pt_pilots.py --runs`. Generated binary checkpoints stay outside Git;
retain `runs/phase3/` on the execution host. See `docs/pt-learning.md` for artifact
schemas, scoring conventions, continuation and replay-window limitations.
