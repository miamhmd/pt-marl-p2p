# Phase 1 validation record

Validated on 2026-12-03 in `/home/dev/personal-dir/pt-marl-p2p` on
`192.168.48.80`, branch `feat/pt-marl-mvp`. Phase 1 adds physical auction and
cash-accounting functionality only; no learner, PT reward adapter or behavioral
experiment is implemented.

## Commands

```bash
.venv/bin/python -m pt_marl.scenarios --check
.venv/bin/python -m pt_marl.market --output runs/phase1/walkthrough
.venv/bin/python -m pytest -q
.venv-verify/bin/python -I -m pytest -q
.tools/uv lock --check
git diff --check
```

The second virtual environment was independently provisioned from the lock during
Phase 0; isolated imports confirm it also finds the Phase 1 module and fixtures.
Dependencies and all frozen Phase 0 scenario files remain unchanged.

## Results and gates

- **53 tests pass in each environment**, including all 23 Phase 0 tests.
- The independent three-agent hand fixture clears exactly `1 kWh @ 0.20`;
  profits `[0.30,-0.20,-0.30]`, grid-only profits `[0.20,-0.30,-0.30]`, and
  benefits `[0.10,0.10,0]` agree within `1e-8` currency.
- Edge cases cover zero/empty/one-sided books, no crossing, equal quotes and both
  buyer/seller tie priority, partial/multiple fills with different pairwise prices,
  and tiny nonzero quantities. Invalid actions, quantities, tariffs, tie orders and
  inconsistent settlement data fail explicitly.
- **1,000 seed-314159 randomized markets** per suite execution verify energy
  conservation, no overfills, tariff/quote price bounds, midpoint prices, balanced
  P2P cash, nonnegative individual grid-relative benefits, and
  `sum(benefit)=0.20*P2P_kWh`. Input-order reversal preserves saved-tie outcomes.
- **All 97 frozen scenarios** run six steps with seeded random valid quotes:
  64 train, 16 validation, 16 test and one noise-free walkthrough. This is an
  invariant check, not tuning or policy-performance evaluation. Terminal cash is
  retained, terminal observations/next quantities are zero, and an explicit reset
  is required before stepping again. Market operations leave global NumPy RNG
  state unchanged.
- The six-period fixed-quote walkthrough has period volumes `[1,0,2,1,0,2]`;
  total volume 6 kWh, profits `[-0.28,-0.36,-0.56]`, benefits `[0.52,0.44,0.24]`.
  The independent hand-calculated cash table, JSON/CSV fixtures, repeat reset,
  reversed action-map order and a separate-process CLI run agree. Exports contain
  18 agent rows, 6 fills and 28 book rows; different existing files are protected
  from overwrite.
- Local observations follow the five-feature contract; diagnostic information is
  explicitly privileged. Returned observations/audit dictionaries do not alias
  stored state; invalid steps leave the period/ledger unchanged.
- `uv lock --check` and Git whitespace checks pass. Only Phase 1 checkboxes are
  newly completed; Phases 2-5 remain open.

The tests use held-out scenarios only to validate physical/accounting invariants.
No bids or hyperparameters were selected using their economic outcomes. Generated
runtime traces stay under ignored `runs/`; the small, labeled acceptance fixtures
under `tests/fixtures/phase1/` are versioned for regression testing.
