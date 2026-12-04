"""Audit paired Phase 3 seed-0 pilots, without training or evaluating test policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pt_marl.config import canonical_json, load_config
from pt_marl.marl import DAMADDPG
from pt_marl.preferences import RewardSpec


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs/phase3")
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--legacy-rn", default="runs/phase2/rn-seed0/checkpoint.pt")
    args = parser.parse_args()
    root, config = Path(args.runs), load_config(args.config)
    initial, final, summaries, manifests = {}, {}, {}, {}
    for mode in ("rn", "hom", "het"):
        path = root/f"{mode}-seed0"
        initial[mode] = torch.load(path/"initial.pt", weights_only=False)
        final[mode] = torch.load(path/"checkpoint.pt", weights_only=False)
        summaries[mode] = json.loads((path/"summary.json").read_text())
        manifests[mode] = json.loads((path/"run-manifest.json").read_text())
        state, summary = final[mode], summaries[mode]
        assert state["setting"] == mode and state["seed"] == 0
        assert state["reward_spec"] == RewardSpec.from_config(config, mode).to_dict()
        assert summary["complete_budget"] and summary["episodes_completed"] == 2000
        assert summary["joint_steps"] == 12000 and summary["updates"] == 11745
        assert summary["reward_audit"]["complete_training_history"]
        assert summary["final_validation"]["split"] == "validation"
        assert summary["final_validation"]["scenario_count"] == 16
        assert all(row["gains"] > 0 and row["losses"] > 0 for row in summary["reward_audit"]["exposure"].values())
        replay = state["replay"]
        n = replay["size"]
        reward = RewardSpec.from_config(config, mode).evaluate(replay["arrays"]["cash"][:n], replay["arrays"]["quantities"][:n])
        assert np.array_equal(reward["learning_reward"], replay["arrays"]["rewards"][:n])
        assert np.array_equal(reward["reference"], replay["arrays"]["references"][:n])
        assert all(torch.isfinite(t).all() for group in state["models"].values() for t in group.values())
        # All actor modules must have learned; favorable market outcomes are not a gate.
        for i in range(3):
            assert any(not torch.equal(v, initial[mode]["models"]["actors"][key])
                       for key, v in state["models"]["actors"].items() if key.startswith(f"{i}."))
        for stage in ("initial_validation", "final_validation"):
            for row in summary[stage]["scenarios"]:
                assert abs(row["benefit"]-.20*row["p2p_kwh"]) < 1e-8
        restored, _ = DAMADDPG.load(path/"checkpoint.pt", config, state["scenario_manifest_sha256"], setting=mode)
        assert same(restored.actors.state_dict(), state["models"]["actors"])
    for mode in ("hom", "het"):
        assert same(initial["rn"]["models"], initial[mode]["models"])
        for key in ("config", "training_steps", "scenario_manifest_sha256", "rngs", "python_rng", "numpy_rng", "torch_rng"):
            assert same(final["rn"][key], final[mode][key]), key
        assert manifests["rn"]["git"] == manifests[mode]["git"]
        assert [r["scenario_id"] for r in final["rn"]["trainer"]["history"]] == [r["scenario_id"] for r in final[mode]["trainer"]["history"]]
        for key in ("quantities", "ties", "next_quantities", "next_ties", "period", "done"):
            assert same(final["rn"]["replay"]["arrays"][key], final[mode]["replay"]["arrays"][key])
        assert same(final["rn"]["replay"]["arrays"]["actions"][:256], final[mode]["replay"]["arrays"]["actions"][:256])
        assert same(summaries["rn"]["initial_validation"]["mean_profit"], summaries[mode]["initial_validation"]["mean_profit"])
        assert same(summaries["rn"]["initial_validation"]["common_pt_utility"], summaries[mode]["initial_validation"]["common_pt_utility"])
    legacy_match = None
    if Path(args.legacy_rn).exists():
        old = torch.load(args.legacy_rn, weights_only=False)
        legacy_match = all(same(old[key], final["rn"][key]) for key in
                           ("models", "actor_optimizers", "critic_optimizers", "replay", "rngs", "python_rng", "numpy_rng", "torch_rng"))
        assert legacy_match, "RN numerical behavior changed from Phase 2"
        restored, _ = DAMADDPG.load(args.legacy_rn, config, old["scenario_manifest_sha256"])
        assert same(restored.actors.state_dict(), final["rn"]["models"]["actors"])
    report = {"classification": "seed-0 validation pilot audit; not the Phase 4 controlled experiment",
              "paired_controls_passed": True, "legacy_rn_bitwise_match": legacy_match, "settings": {}}
    for mode, summary in summaries.items():
        validation = summary["final_validation"]
        report["settings"][mode] = {
            "mean_total_cash": validation["mean_total_profit"], "mean_p2p_kwh": validation["mean_p2p_kwh"],
            "mean_community_bill_savings": validation["mean_benefit"],
            "mean_individual_cash": validation["mean_profit"], "common_pt_utility": validation["common_pt_utility"],
            "native_pt_utility": validation["mean_native_pt_utility"],
            "training_exposure": summary["reward_audit"]["exposure"], "validation_exposure": validation["exposure"],
            "validation_agents_without_losses": [a for a, v in validation["exposure"].items() if v["losses"] == 0],
            "elapsed_seconds": summary["elapsed_seconds"]}
    (root/"pilot-audit.json").write_bytes(canonical_json(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
