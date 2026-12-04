# Phase 4: controlled MVP comparison

## Fixed experiment

| Group | Runs | Preferences A/B/C | Independent training seeds |
|---|---:|---|---|
| RN | 3 | Raw cash reward | 0, 1, 2 |
| HOM | 3 | PT `[2,2,2]` | 0, 1, 2 |
| HET | 3 | PT `[1,2,3]` | 0, 1, 2 |
| Cyclic HET checks | 2 | PT `[3,1,2]`, `[2,3,1]` | 0 only |

Every run trains from fresh learning state for 2,000 episodes/12,000 market steps,
with 11,745 joint update rounds. Each round updates all three agents. The frozen
configuration, scenarios, architecture, reference, curvature, optimizers and
exploration schedule remain unchanged. The final-budget checkpoint is evaluated;
no best-checkpoint or best-seed selection is allowed.

The three validated Phase 3 seed-0 pilots may be explicitly reused. Reuse does
not create additional replications: the main comparison still has three seeds per
setting, and the cyclic checks still have one seed each. Every checkpoint's
training source path and hash are recorded, including reused paths.

## Run

From the repository root:

```bash
# Train pending runs, audit all checkpoints, then evaluate the locked matrix.
.venv/bin/python -m pt_marl.compare --output runs/phase4 --reuse-phase3 runs/phase3

# Or separate training from test evaluation.
.venv/bin/python -m pt_marl.compare --stage train --output runs/phase4 --reuse-phase3 runs/phase3
.venv/bin/python -m pt_marl.compare --stage evaluate --output runs/phase4 --reuse-phase3 runs/phase3

# Recompute tables and recheck saved metrics without training/policy evaluation.
.venv/bin/python -m pt_marl.compare --stage summarize --output runs/phase4 --reuse-phase3 runs/phase3
```

Omit `--reuse-phase3` to train all 11 runs from scratch in a fresh comparison
directory. A complete existing training run is validated and reused; incomplete
or inconsistent directories fail rather than being overwritten. Use the existing
trainer's explicit resume interface or a fresh destination to recover interrupted
training. Keep the same reuse option/output root across stages.

`--stage train --train-ids rn-seed1 hom-seed1 het-seed1` allows a training-only
subset. Disjoint subsets may run in separate OS processes; each process has its
own global and named RNGs and output directories. Do not use shared-process
threads for learners. Never start overlapping subsets against the same directory.
Final evaluation always requires the complete 11-run matrix; subset results cannot
silently become the final comparison. Evaluation/report rebuilding is single-process.

## Pre-test and evaluation gates

1. Verify frozen data/config identity and all run budgets/profiles. Require initial
   empty replay/optimizer state and targets equal to live networks; learned
   parameters/replay must be finite and intended networks must change.
2. Verify saved period rewards against raw cash/reference/profile and all training
   contexts against saved physical scenarios/tie orders. Check validation diagnostics
   and per-agent training gain/loss exposure before viewing test outcomes.
3. Pair initialization, scenario sequence, physical quantities/ties, warmup actions
   and all final RNG states by seed, including cyclic seed-0 runs. Reconstruct the
   complete exploration and replay-index streams from named seeds and the fixed
   budget; save their hashes and verify the resulting RNG states. Actions after
   warmup may differ because policies differ.
4. Save `pretest-audit.json` with hashes of initial/final checkpoints, training
   manifests, logs and summaries. No test-policy evaluation occurs before all runs
   pass. A changed artifact invalidates the lock; do not revise budgets after tests.
5. Load only final checkpoints. Evaluate all 16 saved test scenarios with local
   deterministic actors, no exploration, no updates and no fitted evaluation
   statistics. Fingerprint complete learner/replay/optimizer/RNG state before and
   after every evaluation; require equality.
6. Reconstruct settlement and metrics from JSON decisions/fills, then independently
   recompute prices, volume, cash, benefits, participation and common utilities from
   CSV. Require conservation and `sum(S_i)=0.20*volume` within `1e-8` currency/kWh.

Pre-test failures identify affected run IDs and prohibit testing. Evaluation
failures leave a manifest with the planned matrix, completed count and error;
missing/failed runs are not dropped to improve averages. A null or worse HET
outcome is valid. Fix broken learning using training/validation diagnostics before
testing; any budget extension must apply equally to all paired runs.

## Metrics and aggregation

Each episode retains individual cash `pi_i`, benefit `S_i=pi_i-pi_grid_i`, native
learning/utility totals, and both common utility scores. PT is scored per period,
then summed; never transform an episode cash total. Common evaluation preferences
remain `[2,2,2]` and `[1,2,3]` for **every** policy, including cyclic training
assignments. Native cyclic utilities describe different objectives and are not
used for cross-setting rankings or paired differences.

| Metric | Exact convention |
|---|---|
| Price | Save every pairwise price. Period VWAP and weighted population SD use fill kWh weights. Episode VWAP pools all fills; episode within-period dispersion averages defined period SDs. No-trade price/SD is missing. |
| Volume | Sum fill kWh once. Normalize each period by `min(total_buy,total_sell)`; average defined period fractions within the episode. Zero feasible volume is undefined, not zero. |
| Welfare | Community bill savings `sum(S_i)`, mechanically `0.20*P2P kWh`; not total social welfare. |
| Participation | Positive-fill eligible agent-periods / all eligible agent-periods. Eligibility requires nonzero quantity and physical opposite-side availability. Zero eligible denominator is missing. |
| Individual cleared fraction | Total bought+sold energy / total absolute physical quantity in eligible periods. Include offered eligible kWh and counts in scenario detail. |
| Distribution | Episode minimum agent benefit and max-minus-min agent benefit, then average over scenarios. Also retain each agent's cash/benefit; negative buyer cash alone is not harm from trading. |
| Utility | Individual and total common-HOM/common-HET scores. Keep native scores separately in each evaluation summary. |

Average each scalar across test scenarios within a training seed, then average
the three seed means equally. Report min/max seed means and the number of defined
observations; agents, periods and scenarios are not training replications. Means
of price/ratio metrics exclude undefined observations and disclose their counts;
JSON uses `null`, CSV uses blank, and no value is imputed as zero.

Compute HET-HOM and HOM-RN differences **within the same seed**, then report
their mean and min/max over seeds. Cyclic checks show individual outcomes and
differences from base seed-0 HET; do not pool them into the main HET seed summary.
Show all directions/tradeoffs. Price changes alone do not benefit both sides;
full clearing can preserve aggregate welfare while redistributing cash/utility.
Use descriptive evidence without p-values, equilibrium or convergence claims.

## Saved artifacts

All generated artifacts are ignored under `runs/phase4/`:

- `training/<run-id>/`: new complete training logs, validation ledgers, checkpoints,
  profile/config/source manifests and reward audits. Reused runs retain Phase 3 paths.
- `pretest-audit.json`: full matrix, frozen input/training hashes and paired-stream audit.
- `test/<run-id>/<scenario-id>/`: actual final-policy `trace.json`, agents/fills/orders CSV.
- `test/<run-id>/summary.json`: scenario/period metrics, native/common utilities,
  evaluation-state check, independent CSV audit and hashes of every JSON/CSV ledger.
- `per-run.csv`: all 11 outcome rows; `individual-benefits.csv`: 33 agent rows.
- `paired-differences.csv`: both contrasts for each of the three paired seeds.
- `comparison.json`: seed means/ranges, paired summaries, missing counts and limitations.
- `assignment-checks.json`: two seed-0 sensitivity checks, kept separate from replications.
- `comparison-manifest.json`: every planned run, completion/failure status and artifact hashes.

Rebuilding verifies the original evaluation-summary and ledger hashes before
recomputing tables. The manifest retains evaluation source provenance and adds
rebuild provenance; it does not silently relabel old policy outcomes as new runs.

This phase produces audited experiment data and tables. The portable HTML,
figures, presentation walkthrough and one-command meeting pipeline remain Phase 5.
