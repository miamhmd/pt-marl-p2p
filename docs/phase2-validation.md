# Phase 2 validation record

Validated on 2026-12-03 at `192.168.48.80:~/personal-dir/pt-marl-p2p`, branch
`feat/pt-marl-mvp`. Phase 2 implements risk-neutral learning only. No PT utility
adapter, treatment comparison or final test-policy experiment was run.

## Reproduction and checks

```bash
.venv/bin/python -m pytest -q
.venv-verify/bin/python -I -m pytest -q
.venv/bin/python -m pt_marl.validate_pricing --steps 2000 --seed 0
.venv/bin/python -m pt_marl.train --seed 0 --episodes 50 --output runs/phase2/smoke-new
.venv/bin/python -m pt_marl.train --seed 0 --episodes 2000 --output runs/phase2/rn-seed0-new
.venv/bin/python scripts/plot_rn_pilot.py runs/phase2/rn-seed0-new
.venv/bin/python -m pt_marl.scenarios --check
.tools/uv lock --check
git diff --check
```

Use new output directories; completed local runs are `runs/phase2/smoke/`,
`runs/phase2/rn-seed0/`, and `runs/phase2/pricing-check.json`. Generated logs,
ledgers, figures and checkpoints remain excluded from Git. Environment: pinned
Python 3.11.18, Torch 2.15.0+cpu, NumPy 2.4.6, Linux x86_64, one Torch CPU thread.
The source config, physical scenarios and dependency lock are unchanged.

**67 tests pass in each environment**, including the prior 53 regression tests.
Coverage includes:

- Book encodings checked against actual market submitted books, with own orders
  excluded, saved tie priority and zero padding. Changing an agent's quote cannot
  alter that agent's other-order input.
- Analytic Bellman targets/terminal masks, hard target initialization and Polyak
  interpolation. Distinct next target actions reconstruct actual next books;
  stale replay books do not enter target computation. Targets carry no gradients.
- Intended actor/critic parameters and gradients change; unrelated actor/critic
  parameters remain unchanged, and targets/opponents receive no actor gradients.
- Joint replay ring alignment and serialization; exact cash versus float32 reward
  storage; next saved ties agree with the following actual market step.
- Frozen evaluation leaves networks, targets, optimizers, replay, counters and all
  RNG state unchanged. Another agent's observation cannot alter a local actor's quote.
- A checkpoint restores the next exploration draw, replay sample/update and global
  RNG draws exactly. A split 43+2-episode continuation matches an uninterrupted
  45-episode run bit-for-bit in model/target/replay state, update trace and history.

## Fixed-counterparty pricing gates

Separate fresh seed-0 learners train only A in each one-step case. Buyer A requests
1 kWh against seller B's 2 kWh at 0.10; seller A offers 1 kWh against buyer B's
2 kWh at 0.30. C is inactive. A 1,001-point quote grid supplies each exact best
response and attainable cash range. Both use 2,000 interactions and 1,745 updates,
the default optimizer/exploration settings, actual auction/settlement and no PT.

| Case | Learned fraction | Actual cash | Grid-best cash | Cash gap | Allowed gap |
|---|---:|---:|---:|---:|---:|
| Buyer | 0.000171894 | -0.100017189 | -0.100000000 | 0.000017189 | 0.005 |
| Seller | 0.999446571 | 0.299944657 | 0.300000000 | 0.000055343 | 0.005 |

Both pass the gate: gap <= 5% of the attainable cash range (0.10). These smooth,
fixed-counterparty cases validate learning direction; they do not establish a
best response to learned opponents or optimal self-play.

## Completed RN pilot

- Smoke: 50 episodes, 300 joint market steps and 45 joint update rounds.
- Full seed 0: **2,000 episodes, 12,000 joint market steps, 11,745 joint update
  rounds** (one critic/actor update per agent in each round), all finite.
- Observed full-run wall time: approximately 115.2 seconds on this host; this is
  a measurement, not a performance guarantee.
- All three actor parameter vectors changed (L2 changes approximately
  A=2.7485, B=2.9162, C=3.2030).
- Reloading the final checkpoint reproduces the complete final validation report
  exactly. The saved pilot source hashes match the learner/trainer/evaluator used.

On the **same 16 validation scenarios**, deterministic untrained/final policies give:

| Mean per episode | Initial | Final |
|---|---:|---:|
| Community net cash | -1.440671 | -0.215889 |
| P2P volume (kWh) | 4.884336 | 11.008246 |
| Grid-relative community saving | 0.976867 | 2.201649 |

These are one seed's preliminary RN pipeline diagnostics, not PT/heterogeneity
findings or convergence/significance evidence. Savings equal `0.20*volume` in this
model, so the last two rows are mechanically linked. All held-out test-policy
comparisons remain deferred to Phase 4; validation did not trigger tuning.

## Inspectable update

The first update is at joint step 256, replay index 229, `train-012`, period 2,
nonterminal. Agent A's stored cash is approximately -0.239122323, learning reward
-0.239122316 (float32), and Bellman target -0.312540650. Its batch critic loss is
0.072112590 and actor gradient norm 0.002404250. `update-trace.json` records the
executed/current/next-target quotes, books, learned values and all three agents'
corresponding arithmetic. References are informational only in RN.

Only Phase 2's tasks/gates are newly completed. Phases 3-5 remain open.
