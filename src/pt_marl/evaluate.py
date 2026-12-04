"""Frozen-policy evaluation and common-preference offline utility scoring."""

import math
from pathlib import Path

import torch
import numpy as np

from pt_marl.config import canonical_json
from pt_marl.market import MarketEnv, export_ledger
from pt_marl.preferences import score_outcomes, exposure
from pt_marl.metrics import scenario_metrics, aggregate_scenarios


def evaluate_policy(learner, scenario_dir="data/scenarios", split="validation", output=None):
    env = MarketEnv(learner.config, scenario_dir)
    modes = [actor.training for actor in learner.actors]
    results, deviations = [], []
    try:
        for actor in learner.actors:
            actor.eval()
        with torch.inference_mode():
            for scenario in env.scenario_ids(split):
                observations = env.reset(scenario)
                done = False
                while not done:
                    observations, _, done, _ = env.step(learner.act(observations))
                cash = np.array([[next(s.profit for s in p.settlements if s.agent_id == agent)
                                  for agent in learner.config.agent_ids] for p in env.ledger])
                quantities = np.array([[next(d.net_quantity_kwh for d in p.decisions if d.agent_id == agent)
                                       for agent in learner.config.agent_ids] for p in env.ledger])
                deviations.append(learner.reward_spec.evaluate(cash, quantities)["x"])
                results.append({"scenario_id": scenario,
                    "profit": {agent: math.fsum(s.profit for p in env.ledger for s in p.settlements if s.agent_id == agent)
                               for agent in learner.config.agent_ids},
                    "p2p_kwh": math.fsum(p.p2p_kwh for p in env.ledger),
                    "benefit": math.fsum(s.benefit for p in env.ledger for s in p.settlements),
                    **score_outcomes(learner.config, cash, quantities, learner.reward_spec),
                    "market_metrics": scenario_metrics(env.trace(), learner.config, learner.reward_spec)})
                if output is not None:
                    export_ledger(env, Path(output)/scenario)
    finally:
        for actor, mode in zip(learner.actors, modes):
            actor.train(mode)
    report = {"classification": "frozen-policy descriptive evaluation; preliminary outcomes", "split": split,
              "setting": learner.setting, "reward_spec": learner.reward_spec.to_dict(),
              "scenario_count": len(results), "scenarios": results,
              "mean_profit": {agent: math.fsum(row["profit"][agent] for row in results)/len(results)
                              for agent in learner.config.agent_ids},
              "mean_p2p_kwh": math.fsum(row["p2p_kwh"] for row in results)/len(results),
              "mean_benefit": math.fsum(row["benefit"] for row in results)/len(results)}
    report["mean_total_profit"] = math.fsum(report["mean_profit"].values())
    report["mean_learning_return"] = {agent: math.fsum(row["learning_return"][agent] for row in results)/len(results)
                                      for agent in learner.config.agent_ids}
    report["mean_native_pt_utility"] = None if learner.setting == "rn" else {
        agent: math.fsum(row["native_pt_utility"][agent] for row in results)/len(results)
        for agent in learner.config.agent_ids}
    report["common_pt_utility"] = {setting: {
        "by_agent": {agent: math.fsum(row["common_pt_utility"][setting]["by_agent"][agent] for row in results)/len(results)
                     for agent in learner.config.agent_ids},
        "total": math.fsum(row["common_pt_utility"][setting]["total"] for row in results)/len(results)}
        for setting in ("hom", "het")}
    report["exposure"] = exposure(np.concatenate(deviations), learner.config.agent_ids)
    report["market_metrics"] = aggregate_scenarios([row["market_metrics"] for row in results])
    if output is not None:
        (Path(output)/"summary.json").write_bytes(canonical_json(report))
    return report
