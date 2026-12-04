"""Phase 4: fixed 3-seed comparison, two cyclic checks, and audited test metrics."""

import argparse
from copy import deepcopy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from pt_marl.config import canonical_json, load_config
from pt_marl.evaluate import evaluate_policy
from pt_marl.marl import DAMADDPG
from pt_marl.metrics import aggregate_scenarios, audit_csv, mean_defined
from pt_marl.preferences import RewardSpec
from pt_marl.scenarios import _git_state, materialize
from pt_marl.seeds import make_rng
from pt_marl.train import train


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_digest(value):
    """Stable content fingerprint, including tensors/arrays and all RNG state."""
    digest = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            visit(v.detach().cpu().numpy())
        elif isinstance(v, np.ndarray):
            digest.update(f"array:{v.dtype}:{v.shape}:".encode()); digest.update(v.tobytes())
        elif isinstance(v, dict):
            digest.update(b"dict:")
            for k in sorted(v, key=str):
                visit(k); visit(v[k])
        elif isinstance(v, (list, tuple)):
            digest.update(f"sequence:{len(v)}:".encode())
            for item in v:
                visit(item)
        else:
            digest.update(f"{type(v).__name__}:{v!r};".encode())
    visit(value)
    return digest.hexdigest()


def run_matrix(config, output, reuse_phase3=None):
    """Exactly nine main runs and two assignment checks; reuse never adds a seed."""
    root = Path(output)
    records = []
    for seed in config.evaluation.training_seeds:
        for setting in ("rn", "hom", "het"):
            name = f"{setting}-seed{seed}"
            reused = reuse_phase3 is not None and seed == config.evaluation.assignment_check_seed
            directory = Path(reuse_phase3)/name if reused else root/"training"/name
            records.append({"run_id": name, "kind": "main", "seed": seed, "setting": setting,
                            "reward_spec": RewardSpec.from_config(config, setting).to_dict(),
                            "training_dir": str(directory.resolve()), "reused": reused})
    for assignment in config.evaluation.cyclic_assignments:
        name = f"het-{''.join(str(int(x)) for x in assignment)}-seed{config.evaluation.assignment_check_seed}"
        spec = replace(RewardSpec.from_config(config, "het"), loss_aversion=assignment)
        records.append({"run_id": name, "kind": "assignment", "seed": config.evaluation.assignment_check_seed,
                        "setting": "het", "reward_spec": spec.to_dict(), "reused": False,
                        "training_dir": str((root/"training"/name).resolve())})
    return records


def train_records(records, config, scenarios, only=None):
    if only is not None and not set(only) <= {r["run_id"] for r in records}:
        raise ValueError("Unknown requested training run")
    for record in records:
        if only is not None and record["run_id"] not in only:
            continue
        directory = Path(record["training_dir"])
        if record["reused"] or (directory/"checkpoint.pt").exists():
            # Completeness/profile checks occur again for every record before ANY test use.
            validate_training(record, config, sha(Path(scenarios)/"manifest.json"))
            print(f"Reused {record['run_id']}: {directory}", flush=True)
            continue
        print(f"Training {record['run_id']}", flush=True)
        train(config, scenarios, directory, seed=record["seed"], reward_spec=RewardSpec.from_dict(record["reward_spec"]))


def validate_training(record, config, data_hash, episodes=None):
    path = Path(record["training_dir"])
    initial = torch.load(path/"initial.pt", map_location="cpu", weights_only=False)
    final = torch.load(path/"checkpoint.pt", map_location="cpu", weights_only=False)
    summary = json.loads((path/"summary.json").read_text())
    budget = config.learner.training_episodes if episodes is None else episodes
    steps = budget*config.periods
    expected_updates = max(0, steps-max(config.learner.warmup_steps, config.learner.batch_size)+1)
    spec = RewardSpec.from_dict(record["reward_spec"])
    for saved in (initial, final):
        if (saved["config"] != config.to_dict() or saved["scenario_manifest_sha256"] != data_hash
                or saved["seed"] != record["seed"] or saved["training_steps"] != steps
                or saved["reward_spec"] != spec.to_dict() or saved["setting"] != spec.setting):
            raise ValueError(f"Training contract mismatch: {record['run_id']}")
    if (initial["joint_steps"] or initial["updates"] or initial["replay"]["size"]
            or any(o["state"] for o in initial["actor_optimizers"]+initial["critic_optimizers"])):
        raise ValueError("Run did not start with fresh empty learning state")
    for live, target in (("actors", "target_actors"), ("critics", "target_critics")):
        if state_digest(initial["models"][live]) != state_digest(initial["models"][target]):
            raise ValueError("Initial targets differ from live models")
    if (final["joint_steps"] != steps or final["updates"] != expected_updates
            or final["trainer"]["episodes_completed"] != budget or not summary["complete_budget"]
            or summary["episodes_completed"] != budget or summary["joint_steps"] != steps
            or summary["updates"] != expected_updates or len(final["trainer"]["history"]) != budget):
        raise ValueError("Incomplete or unequal training budget")
    if (final["replay"]["size"] != steps or steps > config.learner.replay_capacity
            or not summary["reward_audit"]["complete_training_history"]):
        raise ValueError("Controlled audit requires the complete MVP replay history")
    arrays = final["replay"]["arrays"]
    expected = spec.evaluate(arrays["cash"], arrays["quantities"])
    if not np.array_equal(expected["learning_reward"], arrays["rewards"]) or not np.array_equal(expected["reference"], arrays["references"]):
        raise ValueError("Saved replay rewards differ from the declared profile")
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite replay")
    if not np.array_equal(arrays["period"], np.tile(np.arange(1, config.periods+1), budget)):
        raise ValueError("Invalid replay period sequence")
    if not np.array_equal(arrays["done"], arrays["period"] == config.periods):
        raise ValueError("Invalid terminal mask")
    for name, weights in final["models"].items():
        if not all(torch.isfinite(v).all() for v in weights.values()):
            raise ValueError("Non-finite learned parameters")
        if budget*config.periods >= config.learner.warmup_steps:
            for i in range(3):
                if all(torch.equal(v, initial["models"][name][k]) for k, v in weights.items() if k.startswith(f"{i}.")):
                    raise ValueError("An intended network did not learn")
    validation = summary["final_validation"]
    if validation["split"] != "validation" or validation["scenario_count"] != config.scenarios.validation_episodes:
        raise ValueError("Missing validation diagnostics")
    if any(v["gains"] == 0 or v["losses"] == 0 for v in summary["reward_audit"]["exposure"].values()):
        raise ValueError("Diagnose absent training gain/loss exposure before testing")
    # This also checks the pinned runtime and exact effective profile.
    DAMADDPG.load(path/"checkpoint.pt", config, data_hash, reward_spec=spec)
    return initial, final, summary


def expected_streams(config, seed, steps):
    """Reconstruct all pre-clipping exploration draws and all replay index draws."""
    exploration, replay = make_rng(seed, "exploration"), make_rng(seed, "replay_sampling")
    ehash, rhash = hashlib.sha256(), hashlib.sha256()
    for step in range(steps):
        if step < config.learner.warmup_steps:
            draw = exploration.uniform(0, 1, 3)
        else:
            f = min(1, step/(steps*config.learner.exploration_decay_fraction))
            sd = config.learner.exploration_start+f*(config.learner.exploration_end-config.learner.exploration_start)
            draw = exploration.normal(0, sd, 3)
        ehash.update(draw.tobytes())
        if step+1 >= max(config.learner.warmup_steps, config.learner.batch_size):
            indices = replay.choice(min(step+1, config.learner.replay_capacity), size=config.learner.batch_size, replace=False)
            rhash.update(indices.tobytes())
    return {"exploration_draw_sha256": ehash.hexdigest(), "replay_index_sha256": rhash.hexdigest(),
            "final_exploration_state": exploration.bit_generator.state, "final_replay_state": replay.bit_generator.state}


def pretest_audit(records, config, scenarios, episodes=None):
    materialize(config, scenarios, check=True)
    data_hash = sha(Path(scenarios)/"manifest.json")
    saved, errors = {}, {}
    for record in records:
        try:
            saved[record["run_id"]] = validate_training(record, config, data_hash, episodes)
        except (ValueError, OSError, KeyError) as exc:
            errors[record["run_id"]] = f"{type(exc).__name__}: {exc}"
    if errors:
        raise ValueError(f"Pre-test gate failed; no test evaluation allowed. Run failures: {json.dumps(errors, sort_keys=True)}")
    seeds = {}
    for seed in sorted({r["seed"] for r in records}):
        group = [r for r in records if r["seed"] == seed]
        ref_initial, ref_final, _ = saved[group[0]["run_id"]]
        streams = expected_streams(config, seed, ref_final["joint_steps"])
        history = ref_final["trainer"]["history"]
        physical = json.loads((Path(scenarios)/"train.json").read_text())
        train_ids = physical["scenario_ids"]
        scenario_rng = make_rng(seed, "training_scenario_order")
        expected_ids = [train_ids[int(scenario_rng.integers(len(train_ids)))] for _ in history]
        if [r["scenario_id"] for r in history] != expected_ids:
            raise ValueError("Training-scenario draws differ from declared seed")
        selection = [train_ids.index(s) for s in expected_ids]
        q = (np.asarray(physical["demand_kwh"])-np.asarray(physical["pv_kwh"]))[selection]
        ties = np.asarray(physical["tie_order"])[selection]
        next_q = np.concatenate((q[:, 1:], np.zeros((len(q), 1, 3))), axis=1)
        next_ties = np.concatenate((ties[:, 1:], np.tile([[[0, 1, 2]]], (len(q), 1, 1))), axis=1)
        for field, expected in (("quantities", q), ("ties", ties), ("next_quantities", next_q), ("next_ties", next_ties)):
            if not np.array_equal(ref_final["replay"]["arrays"][field], expected.reshape(-1, 3)):
                raise ValueError(f"Training replay differs from saved physical scenarios: {field}")
        for record in group:
            initial, final, summary = saved[record["run_id"]]
            for key in ("models", "rngs", "python_rng", "numpy_rng", "torch_rng"):
                if state_digest(initial[key]) != state_digest(ref_initial[key]):
                    raise ValueError(f"Unpaired initialization: {key}")
            for key in ("rngs", "python_rng", "numpy_rng", "torch_rng"):
                if state_digest(final[key]) != state_digest(ref_final[key]):
                    raise ValueError(f"Unpaired final RNG: {key}")
            for name, expected in (("exploration", streams["final_exploration_state"]), ("replay_sampling", streams["final_replay_state"]),
                                   ("training_scenario_order", scenario_rng.bit_generator.state)):
                if state_digest(final["rngs"][name]) != state_digest(expected):
                    raise ValueError("RNG draw count differs from the declared fixed algorithm")
            arrays, ref = final["replay"]["arrays"], ref_final["replay"]["arrays"]
            for field in ("quantities", "ties", "next_quantities", "next_ties", "period", "done"):
                if not np.array_equal(arrays[field], ref[field]):
                    raise ValueError(f"Unpaired physical replay: {field}")
            if (final["replay"]["scenario_ids"] != [s for s in expected_ids for _ in range(config.periods)]
                    or not np.array_equal(arrays["actions"][:config.learner.warmup_steps], ref["actions"][:config.learner.warmup_steps])):
                raise ValueError("Unpaired scenarios/warmup actions")
            if summary["initial_validation"]["mean_profit"] != saved[group[0]["run_id"]][2]["initial_validation"]["mean_profit"]:
                raise ValueError("Initial policies have unequal validation outcomes")
        seeds[str(seed)] = {k: v for k, v in streams.items() if not k.startswith("final_")}
    artifacts = {}
    for record in records:
        path = Path(record["training_dir"])
        artifacts[record["run_id"]] = {"training_dir": str(path), "reused": record["reused"],
            "files": {name: sha(path/name) for name in ("initial.pt", "checkpoint.pt", "run-manifest.json", "summary.json", "learning.jsonl")}}
    return {"classification": "pre-test control gate; no test-policy outcomes inspected", "passed": True,
            "config_sha256": config.sha256, "scenario_manifest_sha256": data_hash,
            "records": records, "artifacts": artifacts, "paired_streams": seeds}


def require_locked_inputs(lock):
    for record in lock["artifacts"].values():
        for name, expected in record["files"].items():
            if sha(Path(record["training_dir"])/name) != expected:
                raise ValueError("A training artifact changed after the pre-test gate")


def frozen_evaluate(record, config, scenarios, output, data_hash):
    learner, _ = DAMADDPG.load(Path(record["training_dir"])/"checkpoint.pt", config, data_hash,
                               reward_spec=RewardSpec.from_dict(record["reward_spec"]))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="state-check-", dir=output) as temp:
        checkpoint = Path(temp)/"state.pt"
        learner.save(checkpoint, {}, data_hash)
        before = state_digest(torch.load(checkpoint, weights_only=False))
        report = evaluate_policy(learner, scenarios, split="test", output=output)
        learner.save(checkpoint, {}, data_hash)
        after = state_digest(torch.load(checkpoint, weights_only=False))
    if before != after:
        raise ValueError("Test evaluation changed learner or RNG state")
    report["evaluation_state_unchanged"] = True
    report["checkpoint_sha256"] = sha(Path(record["training_dir"])/"checkpoint.pt")
    for row in report["scenarios"]:
        audit_csv(output/row["scenario_id"], row["market_metrics"], config)
    report["ledger_sha256"] = {row["scenario_id"]: {
        name: sha(output/row["scenario_id"]/name) for name in ("trace.json", "agents.csv", "fills.csv", "orders.csv")}
        for row in report["scenarios"]}
    report["independent_csv_audit_passed"] = True
    (output/"summary.json").write_bytes(canonical_json(report))
    return report


def write_csv(path, rows):
    rows = list(rows)
    front = [key for key in ("run_id", "comparison", "kind", "seed", "setting", "reused", "agent_id") if key in rows[0]]
    columns = front+sorted(set(rows[0])-set(front))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def summarize(records, reports):
    rows = [{"run_id": r["run_id"], "kind": r["kind"], "seed": r["seed"], "setting": r["setting"],
             "reused": r["reused"], **reports[r["run_id"]]["market_metrics"]["means"]} for r in records]
    metrics = list(reports[records[0]["run_id"]]["market_metrics"]["means"])
    def stats(values):
        defined = [v for v in values if v is not None]
        return {"mean": mean_defined(defined), "min": min(defined) if defined else None,
                "max": max(defined) if defined else None, "defined_seeds": len(defined)}
    main = [r for r in rows if r["kind"] == "main"]
    seeds = sorted({r["seed"] for r in main})
    aggregates = {mode: {key: stats([r[key] for r in main if r["setting"] == mode]) for key in metrics}
                  for mode in ("rn", "hom", "het")}
    differences = []
    for label, left, right in (("het_minus_hom", "het", "hom"), ("hom_minus_rn", "hom", "rn")):
        for seed in seeds:
            a = next(r for r in main if r["seed"] == seed and r["setting"] == left)
            b = next(r for r in main if r["seed"] == seed and r["setting"] == right)
            differences.append({"comparison": label, "seed": seed,
                                **{k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in metrics}})
    paired = {label: {key: stats([r[key] for r in differences if r["comparison"] == label]) for key in metrics}
              for label in ("het_minus_hom", "hom_minus_rn")}
    base = next(r for r in main if r["setting"] == "het" and r["seed"] == records[-1]["seed"])
    assignments = [{"run_id": r["run_id"], "loss_aversion": next(x["reward_spec"]["loss_aversion"] for x in records if x["run_id"] == r["run_id"]),
                    "seed": r["seed"], "replication_count": 1,
                    "delta_from_base_het": {k: r[k]-base[k] if r[k] is not None and base[k] is not None else None for k in metrics}}
                   for r in rows if r["kind"] == "assignment"]
    return rows, differences, {"classification": "descriptive MVP; three paired training seeds, no confirmatory inference",
        "aggregation": "equal scenario means within seed, then equal training-seed means; ranges are min/max seed means",
        "training_seed_count": len(seeds), "setting_statistics": aggregates, "paired_statistics": paired,
        "assignment_checks": assignments, "missing_values": "JSON null / blank CSV; never zero-imputed",
        "limitations": ["Three seeds do not establish population effects, significance, convergence or equilibrium.",
                        "Welfare is bill savings and mechanically equals tariff spread times P2P volume.",
                        "Cyclic assignments are sensitivity checks, not independent replications.",
                        "Compare utilities only under fixed common preferences; native scales differ."]}


def run_comparison(config, scenarios, output, reuse_phase3=None, stage="all", train_ids=None):
    output, scenarios = Path(output), Path(scenarios)
    output.mkdir(parents=True, exist_ok=True)
    records = run_matrix(config, output, reuse_phase3)
    if train_ids and stage != "train":
        raise ValueError("Subsets are allowed only for training; final comparisons require the full matrix")
    if stage in ("train", "all"):
        train_records(records, config, scenarios, train_ids)
    if stage == "train":
        return {"status": "training stage finished; all 11 records must pass pre-test audit before evaluation"}
    lock_path = output/"pretest-audit.json"
    manifest_path = output/"comparison-manifest.json"
    if stage != "summarize":
        try:
            candidate = pretest_audit(records, config, scenarios)
        except Exception as exc:
            manifest_path.write_bytes(canonical_json({"phase": 4, "status": "failed_pretest",
                "error": f"{type(exc).__name__}: {exc}", "planned_run_count": len(records),
                "completed_run_count": 0, "runs": [{**r, "status": "not_tested"} for r in records]}))
            raise
        if lock_path.exists() and json.loads(lock_path.read_text()) != candidate:
            raise ValueError("Existing pre-test lock differs; use a new comparison directory")
        lock_path.write_bytes(canonical_json(candidate))
    if not lock_path.exists():
        raise ValueError("A complete pre-test audit is required")
    lock = json.loads(lock_path.read_text())
    if lock["records"] != records or lock["config_sha256"] != config.sha256 or lock["scenario_manifest_sha256"] != sha(scenarios/"manifest.json"):
        raise ValueError("Comparison/data contract differs from the pre-test lock")
    require_locked_inputs(lock)
    previous = json.loads(manifest_path.read_text()) if stage == "summarize" else None
    manifest = {"phase": 4, "status": "evaluating", "config_sha256": config.sha256,
                "scenario_manifest_sha256": lock["scenario_manifest_sha256"], "pretest_audit_sha256": sha(lock_path),
                "git": _git_state(Path.cwd()), "planned_run_count": len(records), "training_replications_per_setting": 3,
                "current_training_kernel_sha256": {name: sha(Path(__file__).parent/name) for name in
                    ("config.py", "seeds.py", "scenarios.py", "market.py", "preferences.py", "marl.py", "train.py")},
                "reused_run_count": sum(r["reused"] for r in records), "runs": deepcopy(records)}
    if previous is not None:
        if previous["status"] != "completed" or previous["pretest_audit_sha256"] != sha(lock_path):
            raise ValueError("Rebuilding requires an unchanged completed comparison")
        manifest["git"] = previous["git"]
        manifest["last_rebuild_git"] = _git_state(Path.cwd())
    reports = {}
    try:
        for record, entry in zip(records, manifest["runs"]):
            name = record["run_id"]
            directory = output/"test"/name
            if stage == "summarize":
                original = next(r for r in previous["runs"] if r["run_id"] == name)
                if sha(directory/"summary.json") != original["summary_sha256"]:
                    raise ValueError("A saved test summary changed after evaluation")
                report = json.loads((directory/"summary.json").read_text())
            else:
                manifest_path.write_bytes(canonical_json(manifest))
                report = frozen_evaluate(record, config, scenarios, directory, lock["scenario_manifest_sha256"])
            if (report["checkpoint_sha256"] != lock["artifacts"][name]["files"]["checkpoint.pt"]
                    or not report["evaluation_state_unchanged"] or not report["independent_csv_audit_passed"]
                    or report["scenario_count"] != config.scenarios.test_episodes or report["split"] != "test"
                    or report["reward_spec"] != record["reward_spec"]):
                raise ValueError("Test evaluation provenance mismatch")
            for row in report["scenarios"]:
                for filename, expected_hash in report["ledger_sha256"][row["scenario_id"]].items():
                    if sha(directory/row["scenario_id"]/filename) != expected_hash:
                        raise ValueError("A saved test ledger changed after evaluation")
                audit_csv(directory/row["scenario_id"], row["market_metrics"], config)
            recomputed = aggregate_scenarios([r["market_metrics"] for r in report["scenarios"]])
            if recomputed != report["market_metrics"]:
                raise ValueError("Saved aggregate differs from per-scenario metrics")
            expected_ids = json.loads((scenarios/"test.json").read_text())["scenario_ids"]
            if [r["scenario_id"] for r in report["scenarios"]] != expected_ids:
                raise ValueError("Test scenarios were omitted, duplicated or selected")
            reports[name] = report
            entry.update(status="completed", summary_sha256=sha(directory/"summary.json"),
                         checkpoint_sha256=report["checkpoint_sha256"])
        rows, differences, aggregate = summarize(records, reports)
        write_csv(output/"per-run.csv", rows)
        write_csv(output/"paired-differences.csv", differences)
        write_csv(output/"individual-benefits.csv", ({"run_id": r["run_id"], "seed": r["seed"], "kind": r["kind"],
                  "agent_id": a, "profit": r[f"profit_{a}"], "benefit": r[f"benefit_{a}"],
                  "participation_rate": r[f"participation_rate_{a}"], "cleared_energy_fraction": r[f"cleared_energy_fraction_{a}"],
                  "utility_hom": r[f"utility_hom_{a}"], "utility_het": r[f"utility_het_{a}"]} for r in rows for a in config.agent_ids))
        (output/"comparison.json").write_bytes(canonical_json(aggregate))
        (output/"assignment-checks.json").write_bytes(canonical_json(aggregate["assignment_checks"]))
        manifest["status"] = "completed"
        manifest["completed_run_count"] = len(reports)
        manifest["outputs"] = {p.name: sha(p) for p in (output/"per-run.csv", output/"paired-differences.csv",
            output/"individual-benefits.csv", output/"comparison.json", output/"assignment-checks.json")}
        manifest_path.write_bytes(canonical_json(manifest))
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", completed_run_count=len(reports))
        manifest_path.write_bytes(canonical_json(manifest))
        raise
    return aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--scenarios", default="data/scenarios")
    parser.add_argument("--output", default="runs/phase4")
    parser.add_argument("--reuse-phase3", help="Explicitly reuse the three validated seed-0 pilots, never count them twice")
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "summarize"), default="all")
    parser.add_argument("--train-ids", nargs="+", help="Training-only subset; final evaluation always requires all 11 runs")
    args = parser.parse_args(argv)
    try:
        report = run_comparison(load_config(args.config), args.scenarios, args.output, args.reuse_phase3, args.stage, args.train_ids)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in report.items() if k not in ("setting_statistics", "paired_statistics", "assignment_checks")}, indent=2))


if __name__ == "__main__":
    main()
