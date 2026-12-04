# Phase 3: fixed PT preferences in the learning loop

## One market step

1. Three local actors produce quote fractions using the unchanged observations.
2. The unchanged double auction clears and settles physical float64 net cash `pi`.
3. `RewardSpec.evaluate()` computes `R=-0.20*q` and `x=(pi-R)/1`. RN retains
   raw cash; HOM applies `v(x)` with `[2,2,2]`; HET applies it with `[1,2,3]`.
   Both PT settings use curvature 0.88 on gains/losses and `v(0)=0`.
4. `transition_from_step()` stores cash/reference separately and casts the chosen
   learning reward once to float32. `observe()` verifies consistency with the run's
   fixed profile before replay insertion. The verification recomputes from cash;
   it never applies PT to an already transformed reward.
5. The existing Bellman target uses the stored reward. All networks, books,
   optimizers, exploration, target updates and replay sampling retain Phase 2 rules.

Preferences do not enter observations, auction settlement, order quantities or
network initialization. PT acts on each realized period cash deviation, never an
episode sum, nonnegative grid savings, Q estimate or TD error. No probability
weighting, reward normalization or reward clipping is implemented. Lambda 1 with
curvature 0.88 and a nonzero reference does **not** reproduce RN.

`RewardSpec` is frozen and exposed through a read-only learner property. Production
CLI settings come from the frozen configuration; explicit API overrides exist for
the identity/matched-profile tests and are serialized as the effective profile.
They do not change the root config or physical scenario hashes.

## Commands

From the repository root, use new output directories:

```bash
for setting in rn hom het; do
  .venv/bin/python -m pt_marl.train --setting "$setting" --seed 0 --episodes 2000 \
    --output "runs/phase3/$setting-seed0"
done
.venv/bin/python scripts/plot_pt_values.py
.venv/bin/python scripts/validate_pt_pilots.py
```

The audit checks all three declared budgets/profiles, identical initial weights,
scenario sequences, physical contexts, warmup actions and final RNG states;
validates replay rewards, finite learned parameters, checkpoint reload and
`benefit=0.20*volume`; and reports per-agent gain/loss exposure. When the saved
Phase 2 RN checkpoint exists, it also requires bitwise equality of the new RN's
networks, optimizers, replay and RNG states. Omission of that historical file is
reported as a missing optional check rather than a pass.

```bash
# Interrupted HOM run: total exploration schedule remains 2000 episodes.
.venv/bin/python -m pt_marl.train --setting hom --episodes 2000 --stop-after 1000 \
  --output runs/phase3/hom-partial
# Setting and budget are inferred; a conflicting --setting is rejected.
.venv/bin/python -m pt_marl.train --resume runs/phase3/hom-partial/checkpoint.pt \
  --output runs/phase3/hom-continued
```

Resume preserves the exact serialized profile as well as the existing data,
runtime, seed and budget contract. Schema 2 checkpoints retain profiles; schema 1
Phase 2 RN checkpoints remain loadable. Cross-setting continuation is prohibited.
Checkpoint inputs must be trusted local files because they contain pickled state.

## Artifacts and interpretation

| Artifact | Contents |
|---|---|
| `<setting>-seed0/run-manifest.json` | Standard resolved config plus effective reward profile, seed, source/data hashes, package versions and status. |
| `initial.pt`, `checkpoint.pt` | Fresh initial and final full learner/trainer state; latest state also supports exact episode-boundary continuation. |
| `learning.jsonl` | Monetary profit/volume/benefit, separately labeled native learning returns and numerical update diagnostics. |
| `update-trace.json` | Actual sampled observation, executed bid/book, cash, reference, deviation, lambda, learning reward, target Q, Bellman target and actor/critic update. |
| `reward-audit.csv` | Chronological per-agent `pi,R,x,lambda,native_pt_value,r_learning`, with scenario, period, episode and joint step. RN PT/lambda fields are blank. |
| `summary.json` | Budget/counters, runtime, initial/final validation and training exposure/coverage. |
| `initial-validation/`, `final-validation/` | Unchanged physical market ledgers for each of the 16 validation scenarios and separately scored summary. |
| `value-functions/pt-values.png`, `worked-examples.json` | Illustrative value curves and explicit buyer/seller gain/loss/zero arithmetic; not market observations. |
| `pilot-audit.json` | Control checks, raw outcomes, common/native utilities and per-agent exposure for all pilots. |

The reward audit is reconstructed from retained joint replay, without consuming
RNGs or changing the learner. The 12,000-step pilot fits within its 20,000-step
capacity, so every training step is covered. For longer runs it explicitly reports
the retained window and `complete_training_history=false`; it is not a streaming
archive beyond replay capacity. Exposure uses a `1e-12` tolerance only for labels;
values/rewards are not clipped or rounded by this diagnostic.

Frozen evaluation sums per-period PT values for each agent/scenario, then averages
scenario totals. It rescores **each policy** with common HOM and common HET
preferences using float64 monetary outcomes, regardless of training setting.
Native learning returns are float32 replay rewards accumulated in float64;
native PT utility is separately calculated in float64. Never rank HOM's native
utility against HET's native utility. Comparisons must hold evaluation preferences
fixed. RN has no native PT utility, but receives both common scores.

Training exposure includes exploratory actions; validation exposure comes from
frozen, noise-free actors on noisy saved physical scenarios. Identify missing
loss exposure by agent/setting/split rather than changing the reference or choosing
favorable scenarios. An agent with no validation losses has no realized validation
loss penalty even though it may have learned from losses during training.

Phase 3 supplies seed-0 pilots, not evidence of population effects or convergence.
The architecture is deliberately finite-horizon, synthetic and price-only.
Phase 4's implemented paired seeds/test evaluation, assignment checks and full
price, participation and distribution metrics are documented in
`docs/controlled-comparison.md`. Phase 5 packages the meeting report.
