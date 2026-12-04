# MVP implementation plan: three-prosumer PT-MARL demo

**Goal:** demonstrate the complete learning-and-trading loop and compare three behavioral settings under identical market conditions. A correct, explainable demo is the target; findings remain preliminary.

**Status:** Phases 0-4 are implemented and validated: frozen inputs, auditable market, DA-MADDPG with RN/HOM/HET rewards, resumable checkpoints, common-preference scoring, three-seed test comparisons and two cyclic assignment checks. Phase 5's meeting report remains planned. See `docs/demo-contract.md` and `docs/phase4-validation.md`. Research sources remain in `docs/`.

**Scope:** three synthetic prosumers, six hourly periods, price-only bidding, midpoint double auction, grid fallback, one DA-MADDPG-style learner, and an offline report. Defer storage, flexible demand, networks, fees/losses, real data, heterogeneous references, empirical calibration, external baselines, algorithm swaps and paper-scale experiments.

## 1. Shared technical requirements

### Behavioral comparison

| Setting | Loss multipliers A/B/C | Learning reward |
|---|---|---|
| Risk-neutral (RN) | Unused | Net monetary profit `pi` |
| Homogeneous PT (HOM) | `[2,2,2]` | Common PT value |
| Heterogeneous PT (HET) | `[1,2,3]` | Individual PT value |

HOM matches HET's exact mean of 2. Hold references, curvature, scenarios, information, architecture, optimizer, budget and evaluation inputs constant. Train from scratch with paired random streams. Lambdas are fixed, illustrative parameters; lambda 1 is loss-neutral within PT, not equivalent to RN.

Use **HET-HOM** to examine heterogeneity and **HOM-RN** to examine PT inclusion. Qiu's supplied paper informs the auction/learner; Timilsina informs reference-dependent utility. Its TD-error-sensitive PQR is deferred. Prior work already includes heterogeneous preferences; make no novelty claim for heterogeneity alone. The MVP narrows the proposal to loss-aversion heterogeneity without changing its eventual paper objectives.

### Environment

| Component | Specification |
|---|---|
| Base profiles | Demand: 1 kWh per agent/period. PV: 3 kWh for A in periods 1/4, B in 2/5, C in 3/6; otherwise zero. Each agent sells twice and buys four times with equal total base demand/generation. Rotating generation is a teaching scenario, not realistic solar production. |
| Scenarios | Independently multiply demand and nonzero PV by `Uniform(0.8,1.2)`; zero PV stays zero. Pre-generate 64 train, 16 validation, 16 test episodes with seeds `100/200/300`; save arrays, IDs and hashes. Retain a noise-free walkthrough fixture. |
| Observations | `[q/3, sin(2*pi*t/6), cos(2*pi*t/6), grid_buy/0.30, grid_sell/0.30]`, `t=0..5`; `q=demand-PV` in kWh. Other agents' quantities/preferences and future scenarios are private. |
| Actions/prices | Quote fraction `a in [0,1]`; `p=0.10+0.20*a`. Fixed physical quantity: `q>0` buys, `q<0` sells. Grid import/export prices: `0.30/0.10` currency/kWh. |
| Clearing | Simultaneous orders; omit zero quantities; sort bids descending/asks ascending. While bid >= ask, fill the smaller residual at the pairwise midpoint. Stop at no crossing/empty book. Pre-generate an action-independent ID permutation per scenario/period for price ties, shared across settings. Settle residuals with the grid; log every order/fill/residual. Multiple prices may clear within a period. |
| Horizon | Six one-hour periods, `gamma=1`; period 6 terminates with zero bootstrap. Actions do not change future physical availability; no intertemporal scheduling claim. |

### Cash and reward equations

```text
pi      = P2P receipts - P2P payments + 0.10*exports - 0.30*imports
pi_grid = 0.10*max(-q,0) - 0.30*max(q,0)
S_i     = pi_i - pi_grid_i              # individual P2P benefit
R       = -0.20*q                       # exogenous common reference cash
x       = (pi-R)/(1 currency unit)
v(x)    = x^0.88                       if x >= 0
          -lambda*(-x)^0.88            otherwise; v(0)=0
```

RN learns `pi`; HOM/HET learn `v(x)`. Apply PT once to realized period cash before replay insertion, without reward clipping/standardization. Do not transform TD errors or episode totals. Keep settlement independent of preferences and references/lambdas fixed by these rules. This implements the PT value function without probability weighting. Do not replace `x` with nonnegative grid-relative benefits `S_i`, which could eliminate loss exposure.

### Architecture and learning

```mermaid
flowchart LR
    S[Saved scenario] --> O[Local observations]
    O --> A[Three local actors]
    A --> M[Auction and grid settlement]
    M --> L[Energy and cash ledger]
    L --> R[RN or PT reward]
    R --> B[Replay and critic/actor updates]
    B --> A
    L --> E[Frozen-policy evaluation and report]
```

- Separate actors/critics per agent; centralized training and local-only execution. No parameter sharing or preference-prediction network.
- Actor: two 32-unit ReLU layers, sigmoid quote output. Critic: two 32-unit ReLU layers, scalar Q; inputs are own observation/action and other agents' submitted orders, excluding own order. Sort into two buy/two sell padded rows `[price/0.30, abs(q)/3, valid_mask]`; use full submitted orders, not residuals/averages.
- Joint replay: observations/actions, physical quantities/books, individual cash/references/rewards, next observations/quantities and terminal flags.
- Bellman target: `y_i=r_i+(1-done)*Q_target_i(next_obs_i,next_action_i,next_other_books)`. Rebuild next books from all target actors and next quantities. For actor updates, differentiate only its own quote through the critic while holding other sampled orders fixed; do not differentiate sorting.
- Defaults: Adam actor/critic LR `3e-4/1e-3`, batch `128`, replay `20,000` joint steps, random-quote warmup `256` steps, one update per agent/step afterward, target rate `0.005`, gradient cap `10`. Initialize targets from live networks.
- Train 2,000 episodes = 12,000 joint steps/run. Gaussian quote exploration SD decreases `0.15 -> 0.03` over the first 80%, then stays fixed; clip actions to `[0,1]`. These are engineering defaults, not guaranteed convergence/reproduction settings.

## 2. Implementation phases

**Single implementation branch:** use `feat/pt-marl-mvp` for all six phases, starting from the agreed plan and current base. If implementation has already started, continue that branch. Keep the plan and all MVP code, tests, configurations and documentation on this branch throughout development; do not create or merge per-phase branches.

**Commit discipline:** make a separate, clearly scoped commit for each phase using the commit subjects below. Additional commits are allowed when needed, scoped to one concern (for example, `fix(market): correct partial-fill settlement` or `test(pt): verify matched-mean equivalence`). Include the relevant tests and documentation with each implementation change; exclude unrelated edits and generated runs/checkpoints. Record validation commands/results in the commit body or phase checklist. Preserve fixtures and pass each phase gate before starting its successor. Commits remain incremental; do not squash distinct phase commits together.

**Final integration:** after all six gates pass, merge `feat/pt-marl-mvp` into `main` once using `--no-ff`, preserving the scoped commit history. No intermediate merges into `main` or per-phase tags are required.

### Phase 0: freeze configuration and scenarios

**Commit:** `chore(mvp): define configuration and reproducible scenarios` · **Depends on:** agreed plan

**To do**

- [x] Create the package/config loader and isolated Python 3.11 CPU environment; pin NumPy, PyTorch, PyYAML, Matplotlib and pytest.
- [x] Encode the shared specification, three settings, named RNG streams and run manifest.
- [x] Generate/save scenario splits, tie permutations and noise-free fixture; document the walkthrough and implementation status.

**Deliverables:** `configs/mvp.yaml`, dependency lock, `config.py`, `seeds.py`, `scenarios.py`, scenario files and `docs/demo-contract.md`.

**Validate / completion gate**

- [x] Clean installation loads the configuration and regenerates identical scenarios; split IDs do not overlap.
- [x] Settings differ only in reward mode/lambdas; mean lambda equals 2; each base agent sells twice and buys four times.

### Phase 1: implement the auction and environment

**Commit:** `feat(market): implement double auction and settlement` · **Depends on:** Phase 0

**To do**

- [x] Implement pure order construction, clearing and settlement functions.
- [x] Add `reset(scenario_id)` / `step(action_dict)` returning local observations, individual cash and terminal flags.
- [x] Log orders/fills/residuals; create fixed-quote fixtures and an annotated six-period trace.

**Deliverables:** `market.py`, ledger schema, fixtures and walkthrough trace. Fixed quotes are test tools, not additional experimental baselines.

**Validate / completion gate**

- [x] Fixture: A sells 2 kWh at 0.16; B/C buy 1 kWh at 0.24/0.12. Require `1 kWh @ 0.20`, A export 1 kWh, C import 1 kWh; profits `[0.30,-0.20,-0.30]`, grid-only profits `[0.20,-0.30,-0.30]`, benefits `[0.10,0.10,0]`.
- [x] Test equal quotes/ties, partial/multiple fills, empty/one-sided books and no crossing.
- [x] Across 1,000 seeded random clearings, verify conservation, no overfills, bounded prices, P2P cash cancellation and `S_i>=-1e-8`.
- [x] Hand arithmetic agrees within `1e-8`; repeated inputs/ties reproduce ledgers; six steps terminate correctly.

### Phase 2: connect risk-neutral MARL

**Commit:** `feat(marl): implement risk-neutral training loop` · **Depends on:** Phase 1

**To do**

- [x] Implement the specified networks, replay, targets and updates; connect RN monetary rewards.
- [x] Add CPU checkpoint save/load and a sampled-transition trace: quote -> cash -> target -> critic loss/actor gradient.
- [x] Run a smoke test and full seed-0 RN training/evaluation.

**Deliverables:** `marl.py`, trainer, checkpoint, learning logs and update trace.

**Validate / completion gate**

- [x] Check Bellman targets, terminal masks, rebuilt next books, target initialization and soft updates.
- [x] Intended networks receive gradients; unrelated actors do not. Intended parameters change; losses/actions remain finite.
- [x] With fixed opposing quotes and sufficient supply, an active pricing learner achieves cash within 5% of the attainable cash range of a dense quote-grid best response.
- [x] Reloaded actors reproduce quotes; evaluation changes no learner state. Report self-play performance without requiring equilibrium or a favorable outcome.

### Phase 3: integrate homogeneous and heterogeneous PT

**Commit:** `feat(pt): add matched-mean behavioral reward settings` · **Depends on:** Phase 2

**To do**

- [x] Implement reference/PT functions and RN/HOM/HET adapters in the same trainer.
- [x] Log `pi,R,x,lambda,r_learning` separately; add common-preference offline scoring.
- [x] Run seed-0 pilots for all settings; produce PT curves and worked gain/loss examples.

**Deliverables:** `preferences.py`, resolved configs, pilot checkpoints, utility figure and examples.

**Validate / completion gate**

- [x] Check zero/positive/negative utility and continuity; require `v(-1)=-lambda`, `v(1)=1`.
- [x] Zero-reference fixture with curvature/lambda all 1 reproduces RN rewards/training. HET `[2,2,2]` reproduces HOM with identical RNG streams.
- [x] Fixed actions produce identical market ledgers across modes; only the reward adapter changes.
- [x] Report per-agent gain/loss exposure. Diagnose absent losses on training/validation data before proceeding and identify affected agents explicitly.

Validation commands, pilot outcomes and exposure diagnostics: `docs/phase3-validation.md`.

### Phase 4: run the controlled comparison

**Commit:** `feat(evaluation): add controlled MVP comparisons` · **Depends on:** Phase 3

**To do**

- [x] Train RN/HOM/HET for seeds `0,1,2` (nine runs); evaluate final-budget checkpoints on the same 16 test scenarios.
- [x] Add two seed-0 HET checks with assignments `[3,1,2]` and `[2,3,1]` (11 runs total).
- [x] Compute Section 3 metrics/paired differences; disclose failures, assignment sensitivity and limitations.

**Deliverables:** run manifest, per-seed outcome table, individual benefits, common-utility scores and assignment-check results. Reused RN/HOM checkpoints are not new replications.

**Validate / completion gate**

- [x] Pair initial weights, training-scenario order, exploration draws, replay-index RNG and tie orders across settings. Independent named streams prevent reward branches from consuming environment randomness.
- [x] Start from fresh weights/replay; disable exploration and freeze learning/statistics during evaluation.
- [x] Independently recompute metrics; require `sum(S_i)=0.20*P2P_volume` within `1e-8`.
- [x] Account for every run, equal budgets/scenarios and all seeds. Resolve broken learning/material drift using validation data; extend budgets equally before testing. Do not select favorable seeds or redesign test scenarios. Null/worse HET results are valid.

Protocol and observed results: `docs/controlled-comparison.md`, `docs/phase4-validation.md`.

### Phase 5: package and rehearse the demo

**Commit:** `feat(demo): package comparison report and walkthrough` · **Depends on:** Phase 4

**To do**

- [ ] Generate standalone `report/index.html` with embedded data/figures and scenario/period selector using lightweight HTML/JavaScript and Matplotlib.
- [ ] Show architecture, physical/lambda profile cards, the hand auction and an actual update trace; distinguish fixed fixtures from learned trajectories.
- [ ] Add RN/HOM/HET columns for seed 0 and the first test scenario, preselected rather than selected for favorable results.
- [ ] Include monetary learning curves (native rewards separately labeled), price/volume trajectories, individual benefit/common-utility bars and all seed/assignment summaries.
- [ ] Document commands, measure CPU runtime and rehearse a 5-7 minute walkthrough ending with tradeoffs, implemented features, simplifications and deferred work.

**Deliverables:** portable HTML, PNG exports, `report/summary.csv` and `docs/demo-walkthrough.md`; no server, framework or cloud tracker.

**Validate / completion gate**

- [ ] Every displayed result maps to a saved run/ledger; illustrative examples are labeled.
- [ ] Round-trip a checkpoint, reproduce the full seed-0 three-setting comparison in a clean environment and regenerate the report from saved results.
- [ ] One documented command runs the pipeline; saved results open offline without retraining. The presenter can trace observation -> quote -> fill -> cash -> PT reward -> update. Clearly label findings preliminary; never prefill favorable results.

## 3. Evaluation requirements

| Metric | Definition |
|---|---|
| Perceived utility | Rescore every policy under common evaluation lambdas `[1,2,3]` and separately `[2,2,2]`, with common reference/curvature; show individual/episode totals. Retain native rewards without ranking unlike utility scales. |
| Clearing prices | Pairwise prices, period volume-weighted mean and within-period dispersion. No trade gives missing price, not zero. |
| Trading volume | Filled P2P kWh counted once; also `V/min(total_buy,total_sell)` per period; zero denominator is undefined. |
| Individual profit | Net cash `pi_i` and benefit `S_i`. Negative buyer cash flow does not imply harm from P2P trading. |
| Social welfare proxy | Community bill savings `W=sum(S_i)=0.20*V`. Welfare/volume are mechanically linked; this is not total societal welfare. |
| Participation | Eligible agent-periods with positive fills divided by eligible agent-periods; per-agent cleared-energy fraction. Eligibility requires nonzero quantity and opposite-side availability. Measures realized trading, not human willingness/retention. |
| Welfare distribution | Individual benefit bars, minimum benefit and max-minus-min benefit. Use cyclic checks to assess physical-profile confounding; make no population inequality claim. |

Average test scenarios within each training seed; show paired seed differences, mean and range over three seeds. Agents/periods/scenarios are not independent training replications. Use no confirmatory p-values/significance claims. Finite-budget learning dynamics and preference objectives can both affect results; stable curves do not establish equilibrium.

Show all metrics/tradeoffs. Candidate improvements are higher common-profile utility, volume/welfare, minimum benefit or participation, and lower dispersion. Higher/lower mean prices alone do not benefit both sides; full clearing may leave welfare unchanged while redistributing benefits.

## 4. Project and reproducibility requirements

```text
src/pt_marl/{config,seeds,scenarios,market,preferences,marl,metrics,evaluate,compare,report,run_demo}.py
configs/mvp.yaml
tests/                       # arithmetic and integration fixtures
data/scenarios/              # immutable arrays, IDs, tie orders and hashes
runs/<setting>/<seed>/       # config, logs, checkpoint, ledger and status
report/                      # generated HTML, figures and summary
docs/demo-{contract,walkthrough}.md
```

- Use validated YAML, CSV ledgers and JSON/JSONL manifests/logs. Record package/Python versions, CPU/thread count, Git commit/dirty diff, configuration/scenario hashes, reward profiles, seeds and runtime.
- Seed Python, NumPy and Torch; use deterministic CPU execution. Checkpoints retain actors/critics/targets, optimizers, replay, episode position, exploration schedule and RNG states.
- Commit code/configs/small fixtures; exclude generated runs/checkpoints from Git and record archive locations.

Implement these command interfaces:

```bash
# Smoke test only; short-training outputs are not meeting results.
python -m pt_marl.run_demo --config configs/mvp.yaml --seeds 0 --episodes 50 --output runs/smoke
# Full comparison and cyclic checks.
python -m pt_marl.run_demo --config configs/mvp.yaml --seeds 0 1 2 --episodes 2000 --assignment-checks --output runs/mvp
# Rebuild offline report without training.
python -m pt_marl.report --runs runs/mvp --output report
```

**Final acceptance:** all six phase gates pass; the complete loop is visible; comparisons are controlled; results/limitations are reproducible and honestly reported. Deferred research features are not MVP gates.
