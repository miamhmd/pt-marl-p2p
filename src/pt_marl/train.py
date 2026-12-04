"""RN/HOM/HET training with fixed reward profiles and exact checkpoint/resume."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np

from pt_marl.config import canonical_json, load_config
from pt_marl.evaluate import evaluate_policy
from pt_marl.market import MarketEnv
from pt_marl.marl import DAMADDPG, transition_from_step
from pt_marl.scenarios import _git_state
from pt_marl.preferences import export_reward_audit


def train(config, scenario_dir, output, seed=0, episodes=None, stop_after=None, resume=None,
          evaluate=True, progress_every=100, setting=None, reward_spec=None):
    output, scenario_dir = Path(output), Path(scenario_dir)
    source_hash = hashlib.sha256((scenario_dir/"manifest.json").read_bytes()).hexdigest()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory; resume may write to a new directory")
    env = MarketEnv(config, scenario_dir)
    if resume is None:
        budget = config.learner.training_episodes if episodes is None else episodes
        if type(budget) is not int or budget <= 0:
            raise ValueError("episodes must be a positive integer")
        learner = DAMADDPG(config, seed, budget*config.periods, setting, reward_spec)
        state = {"episodes_completed": 0, "history": [], "first_update_trace": None, "initial_evaluation": None}
    else:
        learner, state = DAMADDPG.load(resume, config, source_hash, setting, reward_spec)
        budget = learner.training_steps//config.periods
        if (episodes is not None and episodes != budget) or seed != learner.seed:
            raise ValueError("Resume must preserve the checkpoint's seed and total training budget")
    limit = budget if stop_after is None else stop_after
    if type(limit) is not int or not state["episodes_completed"] <= limit <= budget:
        raise ValueError("stop_after must be an absolute episode boundary within the declared budget")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if resume is None:
        learner.save(output/"initial.pt", state, source_hash)
        if evaluate:
            state["initial_evaluation"] = evaluate_policy(learner, scenario_dir, output=output/"initial-validation")
    manifest = {"phase": 3, "setting": learner.setting, "reward_spec": learner.reward_spec.to_dict(),
                "seed": learner.seed, "config_sha256": config.sha256,
                "status": "running",
                "resolved_config": {**config.resolve_setting(learner.setting, learner.seed),
                                    "effective_reward_spec": learner.reward_spec.to_dict()}, "training_episodes": budget,
                "checkpoint_boundaries": "end of episode; no mid-episode continuation", "resume_from": str(resume) if resume else None,
                "scenario_manifest_sha256": source_hash, "git": _git_state(Path.cwd()),
                "packages": {name: version(name) for name in ("numpy", "torch", "PyYAML", "matplotlib")}}
    (output/"run-manifest.json").write_bytes(canonical_json(manifest))
    training_ids = env.scenario_ids("train")
    with (output/"learning.jsonl").open("w", encoding="utf-8") as log:
        for row in state["history"]:
            log.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
        for episode in range(state["episodes_completed"], limit):
            scenario = training_ids[int(learner.rngs["training_scenario_order"].integers(len(training_ids)))]
            observations = env.reset(scenario)
            done, update_metrics, learning_returns = False, [], np.zeros(3, dtype=np.float64)
            while not done:
                actions = learner.exploratory_actions(observations)
                next_obs, cash, done, info = env.step(actions)
                transition = transition_from_step(config, observations, actions, next_obs, cash, done, info, learner.reward_spec)
                learner.observe(transition)
                learning_returns += transition["rewards"]
                update = learner.update(capture_trace=state["first_update_trace"] is None)
                if update is not None:
                    update_metrics.append(update["metrics"])
                    if update["trace"] is not None:
                        state["first_update_trace"] = update["trace"]
                observations = next_obs
            row = {"episode": episode+1, "scenario_id": scenario, "joint_steps": learner.joint_steps,
                   "updates": learner.updates, "exploration_std": learner.exploration_std(),
                   "learning_return": dict(zip(config.agent_ids, map(float, learning_returns))),
                   "profit": {agent: math.fsum(s.profit for p in env.ledger for s in p.settlements if s.agent_id == agent)
                              for agent in config.agent_ids}, "p2p_kwh": math.fsum(p.p2p_kwh for p in env.ledger),
                   "benefit": math.fsum(s.benefit for p in env.ledger for s in p.settlements),
                   "updates_this_episode": len(update_metrics),
                   "mean_update": {agent: {key: float(np.mean([item[i][key] for item in update_metrics]))
                                           for key in update_metrics[0][i]} for i, agent in enumerate(config.agent_ids)}
                                  if update_metrics else None}
            state["history"].append(row)
            state["episodes_completed"] = episode+1
            log.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
            log.flush()
            if progress_every and (episode+1) % progress_every == 0:
                learner.save(output/"checkpoint.pt", state, source_hash)
                print(f"{learner.setting.upper()} episode {episode+1}/{budget}: updates={learner.updates}, cash={sum(row['profit'].values()):.4f}", flush=True)
    learner.save(output/"checkpoint.pt", state, source_hash)
    if state["first_update_trace"] is not None:
        (output/"update-trace.json").write_bytes(canonical_json(state["first_update_trace"]))
    final_evaluation = evaluate_policy(learner, scenario_dir, output=output/"final-validation") if evaluate else None
    audit = export_reward_audit(learner, output/"reward-audit.csv")
    summary = {"phase": 3, "setting": learner.setting, "reward_spec": learner.reward_spec.to_dict(),
               "classification": "single-seed pilot; preliminary validation outcomes only", "reward_audit": audit,
               "episodes_completed": state["episodes_completed"], "training_budget": budget,
               "joint_steps": learner.joint_steps, "updates": learner.updates,
               "complete_budget": state["episodes_completed"] == budget,
               "initial_validation": state["initial_evaluation"], "final_validation": final_evaluation,
               "elapsed_seconds": time.perf_counter()-started}
    (output/"summary.json").write_bytes(canonical_json(summary))
    manifest["status"] = "completed" if summary["complete_budget"] else "paused_at_episode_boundary"
    (output/"run-manifest.json").write_bytes(canonical_json(manifest))
    return learner, state, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--scenarios", default="data/scenarios")
    parser.add_argument("--output", default="runs/phase3/rn-seed0")
    parser.add_argument("--setting", choices=("rn", "hom", "het"), default=None,
                        help="Fresh run defaults to RN; resume infers the saved fixed profile")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    try:
        _, _, summary = train(load_config(args.config), args.scenarios, args.output, args.seed,
                               args.episodes, args.stop_after, args.resume, setting=args.setting)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("initial_validation", "final_validation")}, indent=2))


if __name__ == "__main__":
    main()
