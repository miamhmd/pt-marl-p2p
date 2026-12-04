# Phase 4 validation: controlled MVP comparisons

Completed 2026-12-04 on `192.168.48.80` in
`/home/dev/personal-dir/pt-marl-p2p`, branch `feat/pt-marl-mvp`.
Phase 5 remains unstarted. All findings below are descriptive MVP observations.

## Gates and reproducibility

```bash
.venv/bin/python -m pytest -q
.venv-verify/bin/python -m pytest -q
.venv/bin/python -m pt_marl.compare --stage evaluate --output runs/phase4 --reuse-phase3 runs/phase3
.venv-verify/bin/python -m pt_marl.compare --stage summarize --output runs/phase4 --reuse-phase3 runs/phase3
git diff --check
```

**99 tests pass in both locked Python 3.11.18 CPU environments.** Added tests
cover hand-calculated price/volume/participation, pairwise price dispersion,
no-trade/zero denominators, corrupted cash/overfills, cyclic profile mapping,
actual RNG draws, pre-test blocking, immutable input hashes, frozen evaluation,
scenario-then-seed aggregation and deterministic CSV column ordering.

| Gate | Observed result |
|---|---|
| Complete matrix | 9 main runs (RN/HOM/HET x seeds 0/1/2), plus 2 seed-0 cyclic HET checks. No failed/omitted runs. |
| Honest reuse | The 3 Phase 3 seed-0 checkpoints were reused; 8 new policies were trained. Reuse adds no replications. |
| Equal budget | Every policy originates from fresh models/targets, empty replay/optimizer state and trains 2,000 episodes/12,000 joint steps/11,745 update rounds. All intended networks changed and remained finite. |
| Paired controls | Initial models/global RNGs match by seed. Reconstructed scenario, exploration and replay-index draws match saved RNG states. Full replay quantities/ties match frozen inputs; warmup actions and contexts match within seed, including cyclic checks. |
| Reward correctness | All saved float32 rewards equal the declared profile applied to raw float64 cash/reference. Fixed reference/curvature and root config are unchanged. |
| Test protection | All 11 policies passed the pre-test gate before evaluation. Input/checkpoint hashes were locked; only final-budget checkpoints were evaluated. No budget or hyperparameter changes were made after observing tests. |
| Frozen execution | Complete model/target/optimizer/replay/RNG fingerprints stayed equal before/after all 11 test evaluations. No exploration, updates or fitted evaluation statistics. |
| Metric audit | All 176 test episode ledgers passed independent CSV recomputation of all 29 comparable scalar metrics, period prices/dispersion/fractions and `sum(S_i)=0.20*volume` within `1e-8`. |
| Rebuild | All five generated comparison tables/JSON outputs reproduce byte-for-byte in the separate environment. Every saved test summary and ledger is hash-verified before rebuilding. |
| Exposure | Every agent has training gains and losses; no agent lacks loss exposure in training, validation or test in any of the 11 runs. Per-agent counts/min/max are saved in training and evaluation summaries. |

Frozen config SHA256 remains
`228c06c390af176c260d4b8a42fa1b07c0a9da9c58bdd0d4c548d4a1b65a5b73`.
The immutable pre-test audit SHA256 is
`5b977c8aa7a4545378370e0d13b1fc4495a058394f445daaa6063370cc635d79`.
Numerical training/market code and dependencies are unchanged from Phase 3;
evaluation metrics and comparison orchestration are added. Current learning-file
hashes and each run's original source/data/runtime provenance are retained.

The first cross-environment rebuild exposed CSV **column-order** drift after JSON
key sorting; all numeric values and canonical JSON already matched. The writer now
uses fixed metadata columns followed by sorted metrics, with a regression test.
No models, rewards or numerical outcomes changed for this serialization repair.

Eight new runs took 120.56-126.02 seconds each while three independent processes
ran disjoint subsets on the 8-vCPU host, one Torch CPU thread per process. The
reused Phase 3 pilots took 117.01-118.43 seconds in their earlier run. These are
execution records, not algorithm-runtime comparisons.

## Main test outcomes

Each row first averages the same 16 test scenarios within a training seed.
For **all** settings/seeds/checks: mean P2P volume is 11.234488 kWh, community
bill savings 2.246898 currency units, normalized feasible volume 1.0, and realized
participation 1.0. Community net cash is -0.111382 (rounding at `1e-8`). No
aggregate volume/welfare/participation improvement is demonstrated by PT or HET.

| Seed | Setting | Episode VWAP | Common HOM utility | Common HET utility | Minimum benefit | Benefit range |
|---:|---|---:|---:|---:|---:|---:|
| 0 | RN | 0.222384 | -0.837019 | -0.832156 | 0.718170 | 0.064823 |
| 0 | HOM | 0.213130 | -0.732003 | -0.770787 | 0.711893 | 0.077928 |
| 0 | HET | 0.212860 | -0.735516 | -0.774425 | 0.697241 | 0.113077 |
| 1 | RN | 0.229838 | -0.924257 | -0.896728 | 0.708027 | 0.083011 |
| 1 | HOM | 0.212938 | -0.726766 | -0.766635 | 0.711405 | 0.076695 |
| 1 | HET | 0.211387 | -0.702020 | -0.753040 | 0.696275 | 0.102420 |
| 2 | RN | 0.219110 | -0.798140 | -0.778042 | 0.718119 | 0.063313 |
| 2 | HOM | 0.212480 | -0.724564 | -0.730680 | 0.720881 | 0.058106 |
| 2 | HET | 0.215456 | -0.751017 | -0.802749 | 0.691430 | 0.111276 |

Minimum/range are computed within each episode then averaged; the range is not
the range of scenario-averaged agent benefits. Prices are currency/kWh; benefits
are currency; utilities use fixed evaluation profiles, not unlike native scales.
Full individual cash/benefit/cleared fractions and every period's pairwise prices
are retained in `individual-benefits.csv`, `per-run.csv` and test summaries.

## Paired effects and assignment sensitivity

Mean paired difference over seeds, with min/max seed differences in brackets:

| Contrast | Common HOM utility | Common HET utility | Minimum benefit | Benefit range |
|---|---:|---:|---:|---:|
| HET-HOM | -0.001740 [-0.026453, 0.024747] | -0.020705 [-0.072069, 0.013595] | -0.019744 [-0.029451, -0.014652] | 0.038015 [0.025725, 0.053170] |
| HOM-RN | 0.125361 [0.073576, 0.197491] | 0.079608 [0.047362, 0.130093] | -0.000046 [-0.006277, 0.003378] | 0.000527 [-0.006316, 0.013105] |

HOM improves both common utility totals relative to RN in these three seeds.
HET does not consistently improve common utility relative to HOM: only seed 1
improves both scores, and the mean differences are negative. HET also has lower
minimum benefit and greater benefit dispersion in every paired seed. Its mean
price change versus HOM is +0.000385 with mixed direction across seeds; this is
not a welfare gain. Mean within-period price SD is RN 0.001483, HOM 0.000980,
HET 0.001035. No significance, equilibrium or convergence claim follows.

Cyclic checks remain single-seed sensitivity analyses, with the same base
evaluation profiles A/B/C for all policies:

| Training lambdas | A benefit | B benefit | C benefit | Minimum benefit | Benefit range | Common HOM utility | Common HET utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[1,2,3]` (base seed 0) | 0.804067 | 0.707878 | 0.734952 | 0.697241 | 0.113077 | -0.735516 | -0.774425 |
| `[3,1,2]` | 0.779402 | 0.744587 | 0.722908 | 0.710217 | 0.080485 | -0.726481 | -0.773830 |
| `[2,3,1]` | 0.751929 | 0.737674 | 0.757294 | 0.719963 | 0.055005 | -0.770146 | -0.752797 |

Assignments alter individual allocation and utility tradeoffs while preserving
aggregate volume/savings. This exposes sensitivity to pairing loss profiles with
physical profiles and initialized agents; it does not isolate a universal causal
effect of loss aversion. The synthetic price-only market and finite budgets limit
generalization. Null/worse HET findings are retained, not used to redesign tests.

## Artifacts and next phase

All generated checkpoints, locked inputs, actual test JSON/CSV ledgers, complete
11-run manifest, paired summaries and assignment results remain in ignored
`runs/phase4/`; reused checkpoints remain in `runs/phase3/`. Retain both directories
on the execution host. See `docs/controlled-comparison.md` for exact definitions,
commands, missing-value conventions and artifact schemas.

Phase 4 gates are complete. Phase 5 may package these results, including unfavorable
and assignment-sensitive outcomes, into the portable meeting report and walkthrough.
