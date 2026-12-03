# Phase 1 market API and ledger schema

This is a physical and monetary market, independent of reward preferences and
policies. Phase 1 provides fixed-quote validation examples; Phase 2 adds RN learning
as documented in `rn-learning.md`. PT rewards remain deferred. Inputs use kWh, quotes use currency/kWh, and all cash
fields use the configured currency. Do not multiply scenario energy by the
one-hour period again.

## API

```python
from pt_marl.config import load_config
from pt_marl.market import MarketEnv, export_ledger

env = MarketEnv(load_config("configs/mvp.yaml"), "data/scenarios")
observations = env.reset("walkthrough-000")
done = False
while not done:
    observations, cash, done, info = env.step({"A": 0.3, "B": 0.7, "C": 0.1})
export_ledger(env, "runs/phase1/walkthrough")
```

- `build_orders(quantities, actions, grid_buy=0.30, grid_sell=0.10)` returns immutable
  `Order` records in stable agent-ID order. Quantity signs determine roles; zero
  quantities are omitted. Every agent, including an inactive one, supplies exactly
  one finite quote fraction in `[0,1]`. Invalid actions fail rather than being
  silently clipped; a future trainer must clip exploration before calling `step`.
- `clear_orders(orders, tie_order)` is a pure function returning `Clearing`.
  Submitted books sort by price first and saved tie rank second. At most one order
  per agent is allowed. Partial fills retain original quotes; each pair trades at
  its own midpoint. There is no RNG, tariff settlement, behavioral input or mutation
  inside clearing. Exact zero quantities are omitted; tiny positive fills remain.
- `settle(quantities, clearing, grid_buy=0.30, grid_sell=0.10)` returns per-agent
  `Settlement` records, including inactive agents. It validates physical order
  quantities, tariff bounds, fills, residuals and conservation before computing
  cash. It does not calculate subjective utility.
- `MarketEnv` verifies the frozen Phase 0 artifacts once at construction and loads
  them without changing files. `scenario_ids(split)` lists IDs for the selected
  split. `reset(id)` returns local observations and clears the current ledger.
- `step(action_dict)` returns `(next_observations, individual_cash, terminated,
  audit_info)`. Observations are separate float32 vectors ordered
  `[own_q/3, sin(2*pi*t/6), cos(2*pi*t/6), grid_buy/0.30, grid_sell/0.30]`.
  Quote price is `grid_sell + a*(grid_buy-grid_sell)`, bounded to tariffs for
  floating-point rounding. There is no independent energy-quantity action.
- Termination is synchronized after the sixth step. Terminal observations and
  `audit_info['next_quantities_kwh']` are zero. Stepping before reset or after
  termination fails; call reset explicitly for a new episode. Invalid actions
  leave period and ledger unchanged. Returned observations/audit dictionaries do
  not alias internal state.
- `audit_info['ledger']` contains the just-cleared period;
  `audit_info['next_quantities_kwh']` and `audit_info['next_tie_order']` expose exact
  next quantities and the saved next-period priority for Phase 2 target-book
  reconstruction. Terminal next quantities are zero with a dummy A/B/C ordering.
  These additions do not change clearing or serialized ledgers. This is **privileged training/debug data**;
  local actor execution must consume only that agent's observation.
- `env.ledger` is a tuple of immutable `PeriodLedger` records. `env.trace()` returns
  a fresh serialization of the current episode, including partial episodes.
  `export_ledger()` writes deterministic JSON/CSV; identical exports are
  idempotent, and differing existing output files are never overwritten.

## JSON: `trace.json`, schema version 1

Top-level fields:

| Field | Meaning |
|---|---|
| `schema_version`, `classification` | Version and physical/monetary ledger label; policy provenance belongs in a separate run manifest. |
| `scenario_id`, `config_sha256`, `scenario_manifest_sha256` | Exact episode and frozen-input identity. |
| `tariffs` | Configured `grid_buy` and `grid_sell`. |
| `terminated` | Whether all six decisions have completed. |
| `periods` | Ordered `PeriodLedger` objects for completed decisions. |

Each period contains:

- `scenario_id`, `split`, one-based `period`, and the saved agent-ID `tie_order`.
- `decisions`: three agent records containing `agent_id`, `demand_kwh`, `pv_kwh`,
  signed `net_quantity_kwh`, `quote_fraction`, and `quote_price`.
- `clearing`: four ordered books (`submitted_buys`, `submitted_sells`,
  `residual_buys`, `residual_sells`) and `fills`. An order contains `agent_id`,
  `price`, signed `quantity_kwh`. A fill contains one-based `fill_id`, `buyer_id`,
  `seller_id`, positive `quantity_kwh`, and pairwise `price`.
- `settlements`: three agent records with all cash/flow fields listed below.
- `p2p_kwh`: sum of fill quantities **once per trade**; `total_profit` and
  `total_benefit`: sums over agents. Empty fill lists mean no transaction price;
  a submitted quote is not a clearing price.

## CSV files

All tables include `scenario_id`, `split`, and one-based `period`; column order is
defined by `AGENT_COLUMNS`, `FILL_COLUMNS`, and `ORDER_COLUMNS` in `market.py`.
JSON booleans serialize as booleans; CSV flags serialize as `True`/`False`.

| File | Additional columns / key |
|---|---|
| `agents.csv` | One row per agent-period: `agent_id`, `demand_kwh`, `pv_kwh`, `net_quantity_kwh`, `quote_fraction`, `quote_price`, followed by the settlement fields below. Key: scenario/period/agent. |
| `fills.csv` | One row per trade: `fill_id`, `buyer_id`, `seller_id`, positive `quantity_kwh`, `price`. Key: scenario/period/fill. No rows for a no-trade period. |
| `orders.csv` | `book`, one-based `rank`, `agent_id`, `price`, signed `quantity_kwh`. Includes submitted and residual books. Key: scenario/period/book/rank. Zero-quantity orders are absent. |

Settlement fields:

| Field | Definition |
|---|---|
| `p2p_bought_kwh`, `p2p_sold_kwh` | Actual cleared energy; do not sum both sides to measure market volume. |
| `p2p_payments`, `p2p_receipts` | Sum of quantity times actual pairwise price. |
| `grid_import_kwh`, `grid_export_kwh` | Nonnegative unmatched physical energy. |
| `profit` | `receipts - payments + grid_sell*exports - grid_buy*imports`; also the environment's cash output. |
| `grid_only_profit` | `grid_sell*max(-q,0) - grid_buy*max(q,0)` for the same exogenous quantity. |
| `benefit` | `profit - grid_only_profit`. Negative buyer cash does not mean harm relative to grid-only supply. |
| `eligible` | Nonzero quantity with at least one physical opposite-side counterparty, regardless of quote crossing. |
| `participated` | Any positive P2P fill. This measures realized trading, not voluntary human engagement. |

Checks use an absolute `1e-8` kWh/currency tolerance: per-agent physical balance,
no overfills, P2P receipt/payment cancellation, nonnegative grid-relative benefits,
and `sum(benefit)=(grid_buy-grid_sell)*p2p_kwh`. Welfare savings and volume are
mechanically linked in this fixed-quantity model. The greedy auction is the
specified mechanism; no globally optimal dispatch or welfare claim is made.
