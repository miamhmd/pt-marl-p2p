# MVP demo contract (phases 0-4)

## Implementation status

| Implemented through Phase 4 | Deferred to Phase 5 |
|---|---|
| Frozen config/scenarios, paired RNGs, auction and grid settlement | Portable HTML report and figures |
| Local actors, order-book critics, RN/HOM/HET rewards and checkpoints | Presentation walkthrough |
| Three-seed test comparison, cyclic checks, full metrics and audits | One-command meeting pipeline |

The fixed-quote market examples and all three seed-0 pilots are executable. Pilot
results remain preliminary; the controlled multi-seed test comparison is also saved.
The model remains a synthetic six-period, price-only demonstration without storage
or realistic solar geography.

## Frozen comparison

- Three prosumers A/B/C; six one-hour periods; quantities measured in kWh.
- RN learns monetary profit; HOM uses lambdas `[2,2,2]`; HET uses `[1,2,3]`.
  These are illustrative loss profiles, not calibrated customer populations.
- All settings inherit the exact same config. `MVPConfig.resolve_setting()` adds
  only setting name, reward mode and lambdas (plus a shared training seed).
- PT curvature is 0.88 on each side, common reference price 0.20, money scale 1.
  The reward adapter uses relative cash `x=(pi-(-0.20*q))/1`, not
  nonnegative grid-relative savings or TD errors. Lambda 1 under PT is not RN.
- Grid buy/sell are 0.30/0.10. Observations and quote bounds are fixed in the plan;
  `gamma=1`, true terminal after period 6. Optimizer/network/budget defaults are
  encoded in YAML and shared by all three learner settings.
- All conditions train from scratch with identical paired initialization,
  training-scenario sequence, exploration and replay-index streams. Seed-0 pilots
  verify these controls. Phase 4 uses training seeds `[0,1,2]`; two seed-0 cyclic
  lambda checks give 11 runs. Reused pilots are not additional replications.

## Physical inputs and tie orders

Demand is 1 kWh per agent/period. PV is 3 kWh in the two assigned periods:

| Period | A net energy | B net energy | C net energy |
|---|---:|---:|---:|
| 1 | -2 | 1 | 1 |
| 2 | 1 | -2 | 1 |
| 3 | 1 | 1 | -2 |
| 4 | -2 | 1 | 1 |
| 5 | 1 | -2 | 1 |
| 6 | 1 | 1 | -2 |

Positive means buy; negative means sell. Each base agent buys four times and
sells twice; base demand and generation both total 6 kWh per agent.

Noisy scenarios independently multiply every demand and nonzero PV by
`Uniform(0.8,1.2)`. Zero PV remains zero; these bounds preserve all intended roles.
Each agent observes its own quantity only. Other agents' quantities remain private,
leaving uncertainty in later auctions even with deterministic frozen actors.

| File | Episodes | Physical/tie root seed | Purpose |
|---|---:|---:|---|
| `data/scenarios/train.json` | 64 | 100 | Reusable training inputs |
| `data/scenarios/validation.json` | 16 | 200 | Diagnostics; never tune on test outcomes |
| `data/scenarios/test.json` | 16 | 300 | Held-out final evaluation inputs |
| `data/scenarios/walkthrough.json` | 1, no noise | 400 | Hand explanation/fixtures |

Each JSON contains schema, units, agent ordering, one-based period labels, unique
split-prefixed scenario IDs, demand/PV arrays shaped `[episodes,6,3]`, and tie-order
arrays with zero-based A/B/C indices. Each tie row is a permutation `[0,1,2]`.
Tie draws use a separate RNG stream, not the physical generator or future actions.
Scenario files never include behavioral labels or preferences.

`settings.json` holds the three resolved configurations at paired training seed 0.
`manifest.json` records every payload's SHA256, shapes, config hash, generator/
NumPy version and seed derivations. Source data have no timestamps or machine
paths so locked-environment regeneration is byte-identical. Treat these files as
immutable; revise the versioned contract deliberately rather than silently replacing
inputs. The test suite checks split identity separation, bounds, hashes and bytes.

## RNG and provenance contract

Stable stream IDs are defined in `seeds.py`: physical values 11, ties 12, network
initialization 21, training-scenario order 22, exploration 23, replay sampling 24,
Python 25 and NumPy-global 26. Derive a uint32 seed with
`SeedSequence([root_seed, stream_id])`, then create explicit PCG64 Generators.
Behavioral setting is never part of the seed input. Changing another stream's
draw count must not shift ties or exploration. Do not add a shared global RNG to
the later market or learner.

`seed_everything()` resets Python/NumPy/Torch CPU reference seeds, enables Torch
deterministic algorithms and sets one CPU thread. A requested run manifest records
the resolved config/settings, input hashes, seed mapping, Python/package/platform/
thread details, CPU build, Git commit, dirty tracked diff hash and untracked-file
hashes. Manifests live in ignored `runs/`; they are provenance, not experiment results.
Phase 2 checkpoints additionally retain all live/target networks, optimizer states,
joint replay, episode position/history, exploration budget and explicit/global RNG
states. Continuation is supported at episode boundaries, not mid-episode.

## Architecture walkthrough (controlled comparison executable; report remains planned)

1. Print the contract and inspect the six-period table: each prosumer switches
   roles and has equal base endowment. Show identical physical hashes for all modes.
2. Run the **Phase 1 acceptance fixture** for period 1: A offers 2 kWh at 0.16,
   B bids 1 at 0.24, C bids 1 at 0.12. Expected fill: 1 kWh A->B at 0.20; A exports
   1 to the grid and C imports 1. Expected cash is `[0.30,-0.20,-0.30]`; grid-only
   cash `[0.20,-0.30,-0.30]`; savings `[0.10,0.10,0]`. These are hand calculations,
   independently checked against the implemented clearing/settlement functions.
3. Inspect the actual observation -> quote -> midpoint fill -> cash -> replay ->
   critic/actor update trace. RN uses cash directly; HOM/HET use individual period
   PT values. The physical settlement is identical when bids are held fixed.
4. Show the PT value curves and worked buyer/seller examples, then the three
   validation summaries with per-agent loss exposure, then the three-seed test
   comparison and its paired HET-HOM/HOM-RN differences. Explain HOM's mean match,
   assignment sensitivity and unchanged-welfare cases. Three seeds provide
   descriptive evidence without significance or population-effect claims.

## Phase 0 acceptance

- [x] Load a strict, immutable config; reject unknown/missing/duplicate keys,
  non-finite/mistyped values, invalid tariffs, role-destroying noise and unmatched means.
- [x] Reproduce frozen arrays, tie orders and hashes across separate processes.
- [x] Verify disjoint split IDs, six-period role counts and exact HOM/HET mean 2.
- [x] Install an isolated Python 3.11 CPU environment from direct pins and `uv.lock`.
- [x] Print the three-agent/three-setting contract and write local provenance.

Validation commands and observed results are recorded in `docs/phase0-validation.md`.
That historical record covers Phase 0. Phase 1's completed auction/environment
checks are recorded in `docs/phase1-validation.md`; the executable six-period trace
and ledger fields are documented in `docs/market-walkthrough.md` and
`docs/market-ledger-schema.md`. Phase 2's learner and validation are documented in
`docs/rn-learning.md` and `docs/phase2-validation.md`. Phase 3's reward integration
and pilot gates are documented in `docs/pt-learning.md` and
`docs/phase3-validation.md`. Phase 4's protocol and validation are documented in
`docs/controlled-comparison.md` and `docs/phase4-validation.md`. Phase 5 remains unstarted.
