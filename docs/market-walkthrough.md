# Phase 1: annotated fixed-quote walkthrough

This is an executed deterministic acceptance example, **not a learned policy or a
behavioral experiment**. It uses Phase 0's noise-free `walkthrough-000` scenario.
Demand is 1 kWh per agent/period; 3 kWh PV rotates A, B, C, then repeats.

Run from the repository root:

```bash
.venv/bin/python -m pt_marl.market --output runs/phase1/walkthrough
```

Fixed quote fractions A/B/C are `[0.3,0.7,0.1]`, giving prices
`[0.16,0.24,0.12]`. The same prosumer's quote becomes a bid or ask according to its
physical role. Grid import/export prices are 0.30/0.10 currency/kWh.

## Period 1: hand-worked acceptance fixture

1. Local observations expose net energy A=-2, B=1, C=1 kWh, scaled by 3, plus
   period and tariff features. They do not expose another agent's quantity.
2. Orders are A asks 2 at 0.16, B bids 1 at 0.24, C bids 1 at 0.12. Sorted bid
   priority is B then C. The saved tie permutation is unused because prices differ.
3. B crosses A: fill 1 kWh at `(0.24+0.16)/2=0.20`. B is exhausted; A has 1 left.
4. C's bid 0.12 is below A's ask 0.16: stop. A exports 1 kWh at 0.10; C imports
   1 at 0.30. Both residual books are logged.
5. Cash is A=`0.20+0.10=0.30`, B=`-0.20`, C=`-0.30`. Grid-only cash is
   `[0.20,-0.30,-0.30]`; individual benefits are `[0.10,0.10,0]`.
6. The environment returns those cash values, next observations, `terminated=False`,
   and an audit record. No utility transform, replay buffer or network update runs.

## Complete six-period trace

Cash and benefits below are rounded to two decimals for explanation; ledger files
retain full floating-point precision.

| Period | Seller | Fills (kWh @ price) | Residual grid imports / exports | Cash A | Cash B | Cash C | Volume | Total benefit |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | A | B<-A: 1 @ 0.20 | C buys 1 / A sells 1 | 0.30 | -0.20 | -0.30 | 1 | 0.20 |
| 2 | B | None: highest bid A=0.16 < B ask=0.24 | A and C buy 1 each / B sells 2 | -0.30 | 0.20 | -0.30 | 0 | 0 |
| 3 | C | B<-C: 1 @ 0.18; A<-C: 1 @ 0.14 | None | -0.14 | -0.18 | 0.32 | 2 | 0.40 |
| 4 | A | Same as 1 | Same as 1 | 0.30 | -0.20 | -0.30 | 1 | 0.20 |
| 5 | B | Same as 2 | Same as 2 | -0.30 | 0.20 | -0.30 | 0 | 0 |
| 6 | C | Same as 3 | None | -0.14 | -0.18 | 0.32 | 2 | 0.40 |
| Total | | Six fills | | **-0.28** | **-0.36** | **-0.56** | **6** | **1.20** |

Grid-only episode cash is -0.80 per agent. Benefits are A=0.52, B=0.44, C=0.24.
The 1.20 community saving is exactly `(0.30-0.10)*6`, not independent evidence of
economic welfare improvement. Periods 2/5 have no clearing price; periods 3/6 have
two different pairwise prices. The terminal flag becomes true only after period 6;
terminal observations are zeros, and the caller must explicitly reset.

## Inspect the outputs

- `trace.json`: scenario/config identity, decisions, full submitted/residual books,
  pairwise fills, and per-agent settlement for all six periods.
- `agents.csv`: 18 rows; `fills.csv`: 6 rows; `orders.csv`: 28 rows. See
  [market-ledger-schema.md](market-ledger-schema.md) for field definitions.
- Versioned acceptance copies live under `tests/fixtures/phase1/walkthrough/`;
  tests also check the independent hand-calculated cash table above. These small
  fixtures are not stored experiment runs or training checkpoints.

Phase 2 will replace fixed quotes with local actors and connect cash to updates.
PT rewards and behavioral comparisons remain Phases 3/4.
