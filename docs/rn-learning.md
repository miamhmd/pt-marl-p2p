# Phase 2 risk-neutral learning loop

This describes the Phase 2 RN implementation and its historical pilot. The current
trainer also supports the Phase 3 fixed PT adapters, schema 2 profiles and reward
audits; RN's numerical learning behavior is preserved. See `docs/pt-learning.md`
for the current multi-setting CLI and checkpoint compatibility.

Phase 2 connects the verified market to one CPU DA-MADDPG-style learner. Each
prosumer has its own 5 -> 32 -> 32 -> 1 sigmoid actor and 18 -> 32 -> 32 -> 1
critic. Actors receive only their own observation. Critics see that observation,
the agent's quote fraction and a 12-feature representation of other submitted
orders: two buy rows followed by two sell rows, each `[price/0.30,abs(kWh)/3,mask]`.
Empty rows are zeros. The market, configuration and frozen inputs are unchanged.

## One interaction and update

1. Select a training scenario with the named scenario-order RNG. Collect all
   local observations; generate simultaneous quote fractions with the exploration
   RNG. Use uniform quotes for 256 collected steps, then actor quotes plus Gaussian
   noise decaying 0.15 -> 0.03 over 80% of the declared budget. Clip and cast to
   float32 **before** execution so replay stores precisely the executed actions.
2. Step the market and retain physical float64 cash separately from float32 RN
   rewards. References are stored for later inspection but do not affect RN rewards.
   Joint replay also stores observations, quantities, actions, current submitted
   books, saved tie ranks, next observations/quantities/ties and terminal flags.
3. Sample 128 aligned joint transitions without replacement using the replay RNG.
   Run **all three next target actors**, reconstruct next submitted orders with the
   next physical quantities/ties, and encode other-order books per agent. Never
   reuse sampled current books or an old next book as the target-policy book.
4. With `gamma=1`, calculate `y_i = cash_i + (1-done)*Q_target_i(next_obs_i,
   next_target_action_i,next_target_book_-i)`. Terminal cash is retained; terminal
   bootstrapping is zero. Regress each critic to its detached target with MSE.
5. Update each actor to maximize its critic at its new own quote, holding opponents'
   sampled orders fixed. Freeze critic parameters during this actor backward pass;
   gradients still flow through the critic to the quote. No gradient passes through
   sorting, settlement or another actor. Clip parameter gradient norms at 10.
6. After the three live updates, interpolate all target parameters toward live
   parameters with rate 0.005. Record per-agent losses/gradient norms and episode
   cash/volume. The first update occurs after collecting transition 256.

Defaults are the shared YAML values: Adam actor/critic LR `3e-4/1e-3`, 20,000-step
joint replay, one update per agent/market step and 2,000 six-period episodes. There
is no reward normalization, team-reward substitution, PT transformation, shared
actor or extra training algorithm.

## Run and inspect

From the repository root, choose a fresh output directory for every invocation:

```bash
# Controlled algorithmic gates, not a behavioral baseline.
.venv/bin/python -m pt_marl.validate_pricing --steps 2000 --seed 0
# Short CLI smoke run; its 50-episode budget is not the full pilot.
.venv/bin/python -m pt_marl.train --seed 0 --episodes 50 --output runs/phase2/smoke-new
# Full seed-0 RN pilot.
.venv/bin/python -m pt_marl.train --seed 0 --episodes 2000 --output runs/phase2/rn-seed0-new
.venv/bin/python scripts/plot_rn_pilot.py runs/phase2/rn-seed0-new
```

Artifacts under the chosen output:

| File | Meaning |
|---|---|
| `run-manifest.json` | RN-only resolved configuration, seed, total budget, source/data identity, package versions and completion status. |
| `initial.pt`, `checkpoint.pt` | Initial and latest episode-boundary state, including all networks/optimizers, replay, explicit RNGs and Python/NumPy/Torch states, budget/step/update counters and trainer history. |
| `learning.jsonl` | Per-episode cash by agent, P2P volume, grid-relative benefit, exploration SD and average per-agent update statistics. Warmup-only rows have no losses. |
| `update-trace.json` | First sampled update: physical cash, unused reference, learning reward, current/target books, target actions/Q, Bellman target, batch losses, actor gradients and quote change. |
| `initial-validation/`, `final-validation/` | All 16 validation-scenario ledgers and summaries from frozen deterministic policies, before/after training. |
| `summary.json`, `learning-curve.png` | Pilot counters/runtime/evaluation summaries and optional plot of saved training cash/volume. |

The update trace's losses and gradient norms describe the whole minibatch;
`dq_da_after_critic_update` describes its first sampled transition. Its executed
quote can differ from the current policy quote because replay includes exploration.
Its target value is a learned estimate, not a known optimal return.

## Resume and frozen evaluation

```bash
# Stop at episode 1000 while retaining a 2000-episode exploration schedule.
.venv/bin/python -m pt_marl.train --seed 0 --episodes 2000 --stop-after 1000 --output runs/phase2/partial
# Continue in a NEW output directory; infer the original budget from the checkpoint.
.venv/bin/python -m pt_marl.train --seed 0 --resume runs/phase2/partial/checkpoint.pt --output runs/phase2/continued
```

Checkpoints are supported at **episode boundaries only**; no market state is lost
mid-episode. They restore the next scenario/exploration/replay draws, optimizer
moments and target networks. Resume must preserve the seed, declared total budget,
config, frozen-data hash and pinned Python/NumPy/Torch versions. Histories are
carried forward. Load only the locally generated checkpoints: they serialize
NumPy replay/RNG objects as well as tensor weights.

`evaluate_policy()` uses only local actors, inference mode and the supplied split;
it restores actor modes and touches no replay, optimizer, target or RNG state.
The Phase 2 runner uses **validation only**. Held-out test-policy comparisons are
reserved for Phase 4. The observed seed-0 change is a pipeline diagnostic, not
evidence about PT, heterogeneity, equilibrium or population-level performance.

See `docs/phase2-validation.md` for the actual gate results and pilot measurements.
