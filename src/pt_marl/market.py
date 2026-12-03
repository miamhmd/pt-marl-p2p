"""Phase 1: pure double-auction accounting and a six-period market environment."""

import argparse
from collections.abc import Mapping
import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from pt_marl.config import canonical_json, load_config, validate
from pt_marl.scenarios import materialize


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _tariffs(grid_buy, grid_sell):
    buy, sell = _number(grid_buy, "grid_buy"), _number(grid_sell, "grid_sell")
    if not 0 <= sell < buy:
        raise ValueError("Require 0 <= grid_sell < grid_buy")
    return buy, sell


def _quantities(values):
    if not isinstance(values, Mapping):
        raise ValueError("Quantities must be an agent-to-kWh mapping")
    if any(not isinstance(key, str) or not key for key in values):
        raise ValueError("Agent IDs must be nonempty strings")
    return {key: _number(values[key], f"quantity[{key}]") for key in sorted(values)}


@dataclass(frozen=True)
class Order:
    agent_id: str
    price: float
    quantity_kwh: float  # positive buy, negative sell

    def __post_init__(self):
        if not isinstance(self.agent_id, str) or not self.agent_id:
            raise ValueError("agent_id must be a nonempty string")
        price = _number(self.price, "price")
        if price < 0:
            raise ValueError("Price must be nonnegative")
        object.__setattr__(self, "price", price)
        object.__setattr__(self, "quantity_kwh", _number(self.quantity_kwh, "quantity_kwh"))


@dataclass(frozen=True)
class Fill:
    fill_id: int  # one-based within a period
    buyer_id: str
    seller_id: str
    quantity_kwh: float  # strictly positive
    price: float


@dataclass(frozen=True)
class Clearing:
    submitted_buys: tuple[Order, ...]
    submitted_sells: tuple[Order, ...]
    fills: tuple[Fill, ...]
    residual_buys: tuple[Order, ...]
    residual_sells: tuple[Order, ...]


@dataclass(frozen=True)
class Settlement:
    agent_id: str
    net_quantity_kwh: float
    p2p_bought_kwh: float
    p2p_sold_kwh: float
    p2p_payments: float
    p2p_receipts: float
    grid_import_kwh: float
    grid_export_kwh: float
    profit: float
    grid_only_profit: float
    benefit: float
    eligible: bool
    participated: bool


def build_orders(quantities, actions, grid_buy=0.30, grid_sell=0.10):
    """Validate every agent's quote fraction and omit zero-quantity orders."""
    quantities = _quantities(quantities)
    buy, sell = _tariffs(grid_buy, grid_sell)
    if not isinstance(actions, Mapping) or actions.keys() != quantities.keys():
        raise ValueError("Actions must contain exactly the quantity mapping's agent IDs")
    orders = []
    for agent, quantity in quantities.items():
        action = _number(actions[agent], f"action[{agent}]")
        if not 0 <= action <= 1:
            raise ValueError("Quote fractions must be in [0,1]; clip exploration before step()")
        price = min(buy, max(sell, sell + action*(buy-sell)))
        if quantity != 0:
            orders.append(Order(agent, price, quantity))
    return tuple(orders)


def clear_orders(orders, tie_order):
    """Price-priority matching; supplied tie ranks replace arrival order.

    Uses no RNG, tariffs, preferences or mutable caller state. Each positive
    fill exhausts at least one residual order, including for tiny quantities.
    """
    orders = tuple(orders)
    if any(not isinstance(order, Order) for order in orders):
        raise ValueError("Expected Order objects")
    ids = [order.agent_id for order in orders]
    if len(set(ids)) != len(ids):
        raise ValueError("At most one order per agent is allowed")
    if isinstance(tie_order, (str, bytes)):
        raise ValueError("tie_order must be a sequence of unique agent IDs")
    ties = tuple(tie_order)
    if any(not isinstance(agent, str) or not agent for agent in ties) or len(set(ties)) != len(ties):
        raise ValueError("tie_order must contain unique nonempty agent IDs")
    if not set(ids).issubset(ties):
        raise ValueError("tie_order must include every submitted agent")
    rank = {agent: index for index, agent in enumerate(ties)}
    buys = tuple(sorted((o for o in orders if o.quantity_kwh > 0), key=lambda o: (-o.price, rank[o.agent_id])))
    sells = tuple(sorted((o for o in orders if o.quantity_kwh < 0), key=lambda o: (o.price, rank[o.agent_id])))
    buy_left = [o.quantity_kwh for o in buys]
    sell_left = [-o.quantity_kwh for o in sells]
    fills = []
    i = j = 0
    while i < len(buys) and j < len(sells) and buys[i].price >= sells[j].price:
        quantity = min(buy_left[i], sell_left[j])
        price = sells[j].price + (buys[i].price-sells[j].price)/2
        fills.append(Fill(len(fills)+1, buys[i].agent_id, sells[j].agent_id, quantity, price))
        buy_left[i] -= quantity
        sell_left[j] -= quantity
        if buy_left[i] == 0:
            i += 1
        if sell_left[j] == 0:
            j += 1
    return Clearing(buys, sells, tuple(fills),
                    tuple(replace(o, quantity_kwh=q) for o, q in zip(buys, buy_left) if q > 0),
                    tuple(replace(o, quantity_kwh=-q) for o, q in zip(sells, sell_left) if q > 0))


def settle(quantities, clearing, grid_buy=0.30, grid_sell=0.10):
    """Settle fills and physical residuals; cash is never a PT utility."""
    quantities = _quantities(quantities)
    buy, sell = _tariffs(grid_buy, grid_sell)
    submitted_orders = clearing.submitted_buys + clearing.submitted_sells
    submitted = {o.agent_id: o for o in submitted_orders}
    expected = {agent: q for agent, q in quantities.items() if q != 0}
    if (len(submitted) != len(submitted_orders)
            or {agent: order.quantity_kwh for agent, order in submitted.items()} != expected):
        raise ValueError("Submitted orders must match the physical quantities")
    if (any(o.quantity_kwh <= 0 for o in clearing.submitted_buys)
            or any(o.quantity_kwh >= 0 for o in clearing.submitted_sells)):
        raise ValueError("Submitted orders are on the wrong side")
    if any(not sell <= order.price <= buy for order in submitted.values()):
        raise ValueError("Submitted prices must be within the grid tariff spread")
    residual_orders = clearing.residual_buys + clearing.residual_sells
    residuals = {o.agent_id: o.quantity_kwh for o in residual_orders}
    if (len(residuals) != len(residual_orders)
            or any(o.quantity_kwh <= 0 for o in clearing.residual_buys)
            or any(o.quantity_kwh >= 0 for o in clearing.residual_sells)):
        raise ValueError("Invalid residual books")
    for order in residual_orders:
        original = submitted.get(order.agent_id)
        if (original is None or order.price != original.price
                or (order.quantity_kwh > 0) != (original.quantity_kwh > 0)
                or abs(order.quantity_kwh) > abs(original.quantity_kwh)):
            raise ValueError("Residual order differs from its submission")
    for index, fill in enumerate(clearing.fills, start=1):
        buyer, seller = submitted.get(fill.buyer_id), submitted.get(fill.seller_id)
        quantity = _number(fill.quantity_kwh, "fill quantity")
        price = _number(fill.price, "fill price")
        if (type(fill.fill_id) is not int or fill.fill_id != index or quantity <= 0
                or buyer is None or seller is None or buyer.quantity_kwh <= 0 or seller.quantity_kwh >= 0):
            raise ValueError("Invalid fill IDs, parties or quantity")
        midpoint = seller.price + (buyer.price-seller.price)/2
        if not seller.price <= price <= buyer.price or not math.isclose(price, midpoint, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Fill must cross and use the matched pair's midpoint")
    if (clearing.residual_buys and clearing.residual_sells
            and max(o.price for o in clearing.residual_buys) >= min(o.price for o in clearing.residual_sells)):
        raise ValueError("Unexhausted residual books still cross")
    result = []
    for agent, quantity in quantities.items():
        bought = [fill for fill in clearing.fills if fill.buyer_id == agent]
        sold = [fill for fill in clearing.fills if fill.seller_id == agent]
        bought_kwh = math.fsum(fill.quantity_kwh for fill in bought)
        sold_kwh = math.fsum(fill.quantity_kwh for fill in sold)
        payments = math.fsum(fill.price*fill.quantity_kwh for fill in bought)
        receipts = math.fsum(fill.price*fill.quantity_kwh for fill in sold)
        residual = residuals.get(agent, 0.0)
        imports = residual if residual > 0 else 0.0
        exports = -residual if residual < 0 else 0.0
        if not math.isclose(quantity, bought_kwh-sold_kwh+imports-exports, rel_tol=0, abs_tol=1e-8):
            raise ValueError("Clearing does not conserve physical energy")
        profit = receipts-payments + sell*exports-buy*imports
        grid_only = sell*max(-quantity, 0)-buy*max(quantity, 0)
        opposite_side = any((quantity > 0 and q < 0) or (quantity < 0 and q > 0) for q in quantities.values())
        result.append(Settlement(agent, quantity, bought_kwh, sold_kwh, payments, receipts,
                                 imports, exports, profit, grid_only, profit-grid_only,
                                 quantity != 0 and opposite_side, bought_kwh+sold_kwh > 0))
    return tuple(result)


@dataclass(frozen=True)
class Decision:
    agent_id: str
    demand_kwh: float
    pv_kwh: float
    net_quantity_kwh: float
    quote_fraction: float
    quote_price: float


@dataclass(frozen=True)
class PeriodLedger:
    scenario_id: str
    split: str
    period: int  # one-based, matching scenario files
    tie_order: tuple[str, ...]
    decisions: tuple[Decision, ...]
    clearing: Clearing
    settlements: tuple[Settlement, ...]

    @property
    def p2p_kwh(self):
        return math.fsum(fill.quantity_kwh for fill in self.clearing.fills)

    def to_dict(self):
        payload = asdict(self)
        payload["p2p_kwh"] = self.p2p_kwh
        payload["total_profit"] = math.fsum(row.profit for row in self.settlements)
        payload["total_benefit"] = math.fsum(row.benefit for row in self.settlements)
        return payload


class MarketEnv:
    """Deterministic physical/cash environment over verified Phase 0 scenarios.

    reset(id) -> private observations.
    step(actions) -> (next_observations, individual_cash, terminated, audit_info).
    audit_info is privileged training/debug data; never feed it to local actors.
    """

    def __init__(self, config, scenario_dir="data/scenarios"):
        self.config = validate(config)
        self._scenario_dir = Path(scenario_dir)
        materialize(config, self._scenario_dir, check=True)
        self._source_hash = hashlib.sha256((self._scenario_dir/"manifest.json").read_bytes()).hexdigest()
        self._episodes = {}
        for split in ("train", "validation", "test", "walkthrough"):
            payload = json.loads((self._scenario_dir/f"{split}.json").read_bytes())
            for index, scenario_id in enumerate(payload["scenario_ids"]):
                arrays = [np.array(payload[key][index], dtype=dtype)
                          for key, dtype in (("demand_kwh", np.float64), ("pv_kwh", np.float64), ("tie_order", np.int64))]
                for array in arrays:
                    array.setflags(write=False)
                self._episodes[scenario_id] = (split, *arrays)
        self._scenario_id = None
        self._period = 0
        self._ledger = []

    def scenario_ids(self, split="train"):
        if split not in ("train", "validation", "test", "walkthrough"):
            raise ValueError(f"Unknown split: {split}")
        return tuple(key for key, value in self._episodes.items() if value[0] == split)

    @property
    def ledger(self):
        return tuple(self._ledger)

    def _quantities(self):
        if self._period == self.config.periods:
            return {agent: 0.0 for agent in self.config.agent_ids}
        _, demand, pv, _ = self._episodes[self._scenario_id]
        return {agent: float(demand[self._period, i]-pv[self._period, i])
                for i, agent in enumerate(self.config.agent_ids)}

    def _observations(self):
        if self._period == self.config.periods:
            return {agent: np.zeros(5, dtype=np.float32) for agent in self.config.agent_ids}
        angle = 2*math.pi*self._period/self.config.periods
        return {agent: np.array([q/3, math.sin(angle), math.cos(angle), self.config.market.grid_buy/.30,
                                 self.config.market.grid_sell/.30], dtype=np.float32)
                for agent, q in self._quantities().items()}

    def reset(self, scenario_id):
        if not isinstance(scenario_id, str) or scenario_id not in self._episodes:
            raise ValueError(f"Unknown scenario: {scenario_id}")
        self._scenario_id, self._period, self._ledger = scenario_id, 0, []
        return self._observations()

    def step(self, actions):
        if self._scenario_id is None or self._period >= self.config.periods:
            raise RuntimeError("Call reset(scenario_id) before stepping a new episode")
        quantities = self._quantities()
        buy, sell = self.config.market.grid_buy, self.config.market.grid_sell
        orders = build_orders(quantities, actions, buy, sell)
        split, demand, pv, ties = self._episodes[self._scenario_id]
        tie_order = tuple(self.config.agent_ids[index] for index in ties[self._period])
        clearing = clear_orders(orders, tie_order)
        settlements = settle(quantities, clearing, buy, sell)
        # All inputs and results are validated before changing episode state.
        decisions = tuple(Decision(agent, float(demand[self._period, i]), float(pv[self._period, i]),
                                   quantities[agent], float(actions[agent]),
                                   min(buy, max(sell, sell+float(actions[agent])*(buy-sell))))
                          for i, agent in enumerate(self.config.agent_ids))
        record = PeriodLedger(self._scenario_id, split, self._period+1, tie_order, decisions, clearing, settlements)
        self._ledger.append(record)
        self._period += 1
        terminated = self._period == self.config.periods
        next_ties = (tuple(self.config.agent_ids[index] for index in ties[self._period])
                     if not terminated else self.config.agent_ids)
        info = {"ledger": record.to_dict(), "next_quantities_kwh": self._quantities(),
                "next_tie_order": next_ties}
        return self._observations(), {row.agent_id: row.profit for row in settlements}, terminated, info

    def trace(self):
        if self._scenario_id is None:
            raise RuntimeError("No episode has been reset")
        return {"schema_version": 1, "classification": "physical and monetary market ledger",
                "scenario_id": self._scenario_id, "config_sha256": self.config.sha256,
                "scenario_manifest_sha256": self._source_hash,
                "tariffs": asdict(self.config.market), "terminated": self._period == self.config.periods,
                "periods": [row.to_dict() for row in self._ledger]}


AGENT_COLUMNS = ("scenario_id", "split", "period", "agent_id", "demand_kwh", "pv_kwh", "net_quantity_kwh",
                 "quote_fraction", "quote_price", "p2p_bought_kwh", "p2p_sold_kwh", "p2p_payments",
                 "p2p_receipts", "grid_import_kwh", "grid_export_kwh", "profit", "grid_only_profit",
                 "benefit", "eligible", "participated")
FILL_COLUMNS = ("scenario_id", "split", "period", "fill_id", "buyer_id", "seller_id", "quantity_kwh", "price")
ORDER_COLUMNS = ("scenario_id", "split", "period", "book", "rank", "agent_id", "price", "quantity_kwh")


def _csv(columns, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def export_ledger(env, destination):
    """Export deterministic JSON/CSV; refuse to replace a different trace."""
    agents, fills, orders = [], [], []
    for record in env.ledger:
        common = {key: getattr(record, key) for key in ("scenario_id", "split", "period")}
        settlements = {row.agent_id: asdict(row) for row in record.settlements}
        for decision in record.decisions:
            agents.append({**common, **asdict(decision), **settlements[decision.agent_id]})
        fills.extend({**common, **asdict(fill)} for fill in record.clearing.fills)
        for book in ("submitted_buys", "submitted_sells", "residual_buys", "residual_sells"):
            orders.extend({**common, "book": book, "rank": rank, **asdict(order)}
                          for rank, order in enumerate(getattr(record.clearing, book), start=1))
    artifacts = {"trace.json": canonical_json(env.trace()), "agents.csv": _csv(AGENT_COLUMNS, agents),
                 "fills.csv": _csv(FILL_COLUMNS, fills), "orders.csv": _csv(ORDER_COLUMNS, orders)}
    destination = Path(destination)
    for name, data in artifacts.items():
        path = destination/name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Different ledger exists at {path}; use a new output directory")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        if not (destination/name).exists():
            with (destination/name).open("xb") as stream:
                stream.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase 1 fixed-quote trace; no training or PT")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--scenarios", default="data/scenarios")
    parser.add_argument("--scenario", default="walkthrough-000")
    parser.add_argument("--actions", nargs=3, type=float, default=[.3, .7, .1], metavar="FRACTION")
    parser.add_argument("--output", default="runs/phase1/walkthrough")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        env = MarketEnv(config, args.scenarios)
        env.reset(args.scenario)
        actions = dict(zip(config.agent_ids, args.actions))
        done = False
        while not done:
            _, _, done, _ = env.step(actions)
        export_ledger(env, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"phase": 1, "classification": "fixed-quote validation example; no learning",
                      "scenario_id": args.scenario, "periods": len(env.ledger),
                      "p2p_kwh": math.fsum(row.p2p_kwh for row in env.ledger),
                      "profit": {agent: math.fsum(s.profit for row in env.ledger for s in row.settlements
                                                  if s.agent_id == agent) for agent in config.agent_ids},
                      "benefit": {agent: math.fsum(s.benefit for row in env.ledger for s in row.settlements
                                                   if s.agent_id == agent) for agent in config.agent_ids},
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
