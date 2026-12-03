"""Frozen risk-neutral pilot evaluation; no parameter, replay or RNG updates."""

import math
from pathlib import Path

import torch

from pt_marl.config import canonical_json
from pt_marl.market import MarketEnv, export_ledger


def evaluate_policy(learner, scenario_dir="data/scenarios", split="validation", output=None):
    env = MarketEnv(learner.config, scenario_dir)
    modes = [actor.training for actor in learner.actors]
    results = []
    try:
        for actor in learner.actors:
            actor.eval()
        with torch.inference_mode():
            for scenario in env.scenario_ids(split):
                observations = env.reset(scenario)
                done = False
                while not done:
                    observations, _, done, _ = env.step(learner.act(observations))
                results.append({"scenario_id": scenario,
                    "profit": {agent: math.fsum(s.profit for p in env.ledger for s in p.settlements if s.agent_id == agent)
                               for agent in learner.config.agent_ids},
                    "p2p_kwh": math.fsum(p.p2p_kwh for p in env.ledger),
                    "benefit": math.fsum(s.benefit for p in env.ledger for s in p.settlements)})
                if output is not None:
                    export_ledger(env, Path(output)/scenario)
    finally:
        for actor, mode in zip(learner.actors, modes):
            actor.train(mode)
    report = {"classification": "RN pilot; no PT treatment comparison", "split": split,
              "scenario_count": len(results), "scenarios": results,
              "mean_profit": {agent: math.fsum(row["profit"][agent] for row in results)/len(results)
                              for agent in learner.config.agent_ids},
              "mean_p2p_kwh": math.fsum(row["p2p_kwh"] for row in results)/len(results),
              "mean_benefit": math.fsum(row["benefit"] for row in results)/len(results)}
    report["mean_total_profit"] = math.fsum(report["mean_profit"].values())
    if output is not None:
        (Path(output)/"summary.json").write_bytes(canonical_json(report))
    return report
