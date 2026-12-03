"""Generate or verify frozen Phase 0 inputs, without an auction or learning."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from pt_marl.config import canonical_json, load_config
from pt_marl.seeds import make_rng, seed_everything, seed_manifest


def base_profiles(config):
    """Rows are periods; columns follow the configured A/B/C ordering."""
    demand = np.full((config.periods, 3), config.profiles.demand_kwh)
    pv = np.zeros_like(demand)
    for agent, periods in enumerate(config.profiles.pv_periods):
        pv[np.array(periods)-1, agent] = config.profiles.pv_kwh
    return demand, pv


def generate_split(config, split, episodes, seed, noisy=True):
    demand, pv = base_profiles(config)
    demand = np.broadcast_to(demand, (episodes, *demand.shape)).copy()
    pv = np.broadcast_to(pv, demand.shape).copy()
    values_rng = make_rng(seed, "scenario_values")
    if noisy:
        lo, hi = config.scenarios.noise_low, config.scenarios.noise_high
        demand *= values_rng.uniform(lo, hi, size=demand.shape)
        active = pv != 0
        pv[active] *= values_rng.uniform(lo, hi, size=int(active.sum()))
    # Ties have a separate stream, so changes in physical draws cannot shift them.
    ties_rng = make_rng(seed, "tie_orders")
    ties = [[ties_rng.permutation(3).tolist() for _ in range(config.periods)]
            for _ in range(episodes)]
    return {"schema_version": 1, "split": split, "agent_ids": list(config.agent_ids),
            "units": "kWh", "period_labels": list(range(1, config.periods+1)),
            "scenario_ids": [f"{split}-{i:03d}" for i in range(episodes)],
            "seed": seed, "noisy": noisy, "demand_kwh": demand.tolist(),
            "pv_kwh": pv.tolist(), "tie_order": ties}


def generate_artifacts(config):
    s = config.scenarios
    specs = [("train", s.train_episodes, s.train_seed, True),
             ("validation", s.validation_episodes, s.validation_seed, True),
             ("test", s.test_episodes, s.test_seed, True),
             ("walkthrough", 1, s.fixture_seed, False)]
    result = {f"{name}.json": canonical_json(generate_split(config, name, count, seed, noisy))
              for name, count, seed, noisy in specs}
    result["settings.json"] = canonical_json({name: config.resolve_setting(name)
                                              for name in ("rn", "hom", "het")})
    metadata = {"schema_version": 1, "generator_version": 1, "numpy": np.__version__,
                "config_sha256": config.sha256,
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in result.items()},
                "scenario_streams": {name: seed_manifest(seed) for name, _, seed, _ in specs},
                "shapes": {name: [count, config.periods, 3] for name, count, _, _ in specs}}
    result["manifest.json"] = canonical_json(metadata)
    return result


def materialize(config, output, check=False):
    """Verify bytes before writing; never silently overwrite frozen inputs."""
    output = Path(output)
    expected = generate_artifacts(config)
    for name, content in expected.items():
        path = output/name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs: {path}; use a new output directory for a revised contract")
        if check and not path.is_file():
            raise ValueError(f"Missing artifact: {path}")
    if not check:
        output.mkdir(parents=True, exist_ok=True)
        for name, content in expected.items():
            if not (output/name).exists():
                with (output/name).open("xb") as stream:
                    stream.write(content)
    return json.loads(expected["manifest.json"])


def _git_state(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)
    try:
        status = git("status", "--porcelain").decode().strip()
        untracked = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
        return {"commit": git("rev-parse", "HEAD").decode().strip(), "dirty": bool(status),
                "tracked_diff_sha256": hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest(),
                "untracked_sha256": {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                                      for name in untracked if name and (root/name).is_file()}}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "reason": "not a Git checkout"}


def write_run_manifest(config, config_path, scenario_manifest, destination, training_seed):
    import torch
    streams = seed_everything(training_seed, config.reproducibility.threads)
    root = Path(config_path).resolve().parent.parent
    payload = {"phase": 0, "implementation_status": "inputs-only; no auction or learner",
               "config_sha256": config.sha256, "resolved_config": config.to_dict(),
               "scenario_manifest": scenario_manifest,
               "settings": {name: config.resolve_setting(name, training_seed) for name in ("rn", "hom", "het")},
               "rng": streams, "git": _git_state(root),
               "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                           "machine": platform.machine(), "torch_device": "cpu", "torch_cuda_build": torch.version.cuda,
                           "threads": torch.get_num_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
                           "packages": {name: version(name) for name in ("numpy", "torch", "PyYAML", "matplotlib", "pytest")}}}
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(payload))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--output", default="data/scenarios")
    parser.add_argument("--check", action="store_true", help="Verify existing artifacts without rewriting")
    parser.add_argument("--run-manifest", help="Optional provenance output (use ignored runs/)")
    parser.add_argument("--training-seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        config.resolve_setting("rn", args.training_seed)  # validate even without provenance output
        manifest = materialize(config, args.output, args.check)
        if args.run_manifest:
            write_run_manifest(config, args.config, manifest, args.run_manifest, args.training_seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"phase": 0, "status": "verified" if args.check else "generated",
                      "training_seed": args.training_seed,
                      "config_sha256": config.sha256, "shapes": manifest["shapes"],
                      "settings": {name: config.resolve_setting(name)["loss_aversion"] for name in ("rn", "hom", "het")},
                      "mean_loss_aversion": {"hom": sum(config.behavior.homogeneous_lambdas)/3,
                                             "het": sum(config.behavior.heterogeneous_lambdas)/3},
                      "base_roles_per_agent": {"seller_periods": 2, "buyer_periods": 4},
                      "implemented": ["configuration", "RNG streams", "frozen scenarios", "provenance"]}, indent=2))


if __name__ == "__main__":
    main()
