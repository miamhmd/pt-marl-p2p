"""Two one-step, fixed-counterparty best-response gates for the RN learner."""

import argparse
import json
from pathlib import Path

import numpy as np

from pt_marl.config import canonical_json, load_config
from pt_marl.market import build_orders, clear_orders, settle
from pt_marl.marl import DAMADDPG, encode_books


def pricing_transition(config, role, action):
    q = np.array([1., -2., 0.]) if role == "buyer" else np.array([-1., 2., 0.])
    counterparty = 0. if role == "buyer" else 1.
    actions = np.array([action, counterparty, .5], dtype=np.float32)
    quantities = dict(zip(config.agent_ids, q))
    orders = build_orders(quantities, dict(zip(config.agent_ids, map(float, actions))),
                          config.market.grid_buy, config.market.grid_sell)
    rows = settle(quantities, clear_orders(orders, config.agent_ids), config.market.grid_buy, config.market.grid_sell)
    obs = np.array([[quantity/3, 0, 1, 1, 1/3] for quantity in q], dtype=np.float32)
    cash = np.array([row.profit for row in rows])
    ties = np.array([0, 1, 2])
    return {"scenario_id": f"fixed-{role}", "period": 1, "obs": obs, "actions": actions,
            "quantities": q, "ties": ties, "books": encode_books(actions[None], q[None], ties[None], config)[0],
            "cash": cash, "references": -config.behavior.reference_price*q, "rewards": cash.astype(np.float32),
            "next_obs": np.zeros((3, 5), dtype=np.float32), "next_quantities": np.zeros(3), "next_ties": ties, "done": True}


def validate_pricing(config, steps=2000, seed=0):
    results = []
    for role in ("buyer", "seller"):
        learner = DAMADDPG(config, seed, training_steps=steps)
        obs = pricing_transition(config, role, .5)["obs"]
        observations = dict(zip(config.agent_ids, obs))
        for _ in range(steps):
            action = learner.exploratory_actions(observations)["A"]
            learner.observe(pricing_transition(config, role, action))
            learner.update(active_agents=(0,))
        action = learner.act(observations)["A"]
        actual = float(pricing_transition(config, role, action)["cash"][0])
        grid = np.linspace(0, 1, 1001)
        values = np.array([pricing_transition(config, role, quote)["cash"][0] for quote in grid])
        best, worst = float(values.max()), float(values.min())
        gap = best-actual
        results.append({"role": role, "steps": steps, "seed": seed, "learned_action": action,
                        "actual_cash": actual, "grid_best_cash": best, "grid_worst_cash": worst,
                        "grid_best_action": float(grid[values.argmax()]), "cash_gap": gap,
                        "allowed_gap": .05*(best-worst), "passed": gap <= .05*(best-worst)+1e-8})
    return {"classification": "algorithmic one-step pricing checks; not self-play results",
            "cases": results, "passed": all(row["passed"] for row in results)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="runs/phase2/pricing-check.json")
    args = parser.parse_args(argv)
    result = validate_pricing(load_config(args.config), args.steps, args.seed)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(result))
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
