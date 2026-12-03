import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pt_marl.config import load_config
from pt_marl.scenarios import base_profiles, generate_artifacts, generate_split, materialize

ROOT = Path(__file__).resolve().parents[1]


def test_walkthrough_is_balanced_and_rotates_roles():
    demand, pv = base_profiles(load_config(ROOT/"configs/mvp.yaml"))
    q = demand-pv
    np.testing.assert_array_equal(q, [[-2, 1, 1], [1, -2, 1], [1, 1, -2]]*2)
    np.testing.assert_array_equal(q.sum(axis=0), [0, 0, 0])
    assert np.all((q < 0).sum(axis=0) == 2)
    assert np.all((q > 0).sum(axis=0) == 4)
    assert np.all((q < 0).sum(axis=1) == 1)


def test_splits_shapes_bounds_ties_and_hashes():
    config = load_config(ROOT/"configs/mvp.yaml")
    files = generate_artifacts(config)
    all_ids = set()
    manifest = json.loads(files["manifest.json"])
    for split, size in [("train", 64), ("validation", 16), ("test", 16), ("walkthrough", 1)]:
        doc = json.loads(files[f"{split}.json"])
        assert not all_ids.intersection(doc["scenario_ids"])
        all_ids.update(doc["scenario_ids"])
        d, pv, ties = map(np.array, (doc["demand_kwh"], doc["pv_kwh"], doc["tie_order"]))
        assert d.shape == pv.shape == ties.shape == (size, 6, 3)
        assert np.all(np.sort(ties, axis=-1) == [0, 1, 2])
        assert np.all((d >= .8) & (d <= 1.2))
        assert np.all((pv == 0) | ((pv >= 2.4-1e-12) & (pv <= 3.6+1e-12)))
        q = d-pv
        assert np.all((q < 0).sum(axis=1) == 2)
        assert np.all((q > 0).sum(axis=1) == 4)
        if split == "walkthrough":
            expected_d, expected_pv = base_profiles(config)
            np.testing.assert_array_equal(d[0], expected_d)
            np.testing.assert_array_equal(pv[0], expected_pv)
    for name, digest in manifest["files"].items():
        assert hashlib.sha256(files[name]).hexdigest() == digest


def test_frozen_artifacts_and_cross_process_reproduction(tmp_path):
    config_path = ROOT/"configs/mvp.yaml"
    config = load_config(config_path)
    output = tmp_path/"fresh"
    materialize(config, output)
    materialize(config, output, check=True)
    # A different interpreter process must reproduce the committed bytes too.
    result = subprocess.run([sys.executable, "-m", "pt_marl.scenarios", "--config", str(config_path),
                             "--output", str(ROOT/"data/scenarios"), "--check"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for name, data in generate_artifacts(config).items():
        assert (output/name).read_bytes() == data == (ROOT/"data/scenarios"/name).read_bytes()
    (output/"train.json").write_text("corrupted")
    with pytest.raises(ValueError, match="Frozen artifact differs"):
        materialize(config, output)
    assert (output/"train.json").read_text() == "corrupted"
    with pytest.raises(ValueError, match="Missing artifact"):
        materialize(config, tmp_path/"missing", check=True)


def test_physical_draw_count_cannot_shift_ties():
    config = load_config(ROOT/"configs/mvp.yaml")
    small = generate_split(config, "train", 2, 100)
    large = generate_split(config, "train", 64, 100)
    # PV draws start after all demand draws, so changing episode count alters
    # the number of physical draws before ties would be generated in a shared RNG.
    assert small["tie_order"] == large["tie_order"][:2]


def test_cli_manifest_and_invalid_config(tmp_path):
    manifest_path = tmp_path/"run.json"
    result = subprocess.run([sys.executable, "-m", "pt_marl.scenarios", "--config", str(ROOT/"configs/mvp.yaml"),
                             "--output", str(ROOT/"data/scenarios"), "--check", "--run-manifest", str(manifest_path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["mean_loss_aversion"] == {"hom": 2, "het": 2}
    provenance = json.loads(manifest_path.read_text())
    assert provenance["phase"] == 0
    assert provenance["runtime"]["python"].startswith("3.11.")
    assert provenance["runtime"]["torch_cuda_build"] is None
    assert provenance["runtime"]["threads"] == 1
    assert provenance["runtime"]["deterministic"]
    assert set(provenance["settings"]) == {"rn", "hom", "het"}
    bad_config = tmp_path/"bad.yaml"
    bad_config.write_text("unknown: 1\n")
    result = subprocess.run([sys.executable, "-m", "pt_marl.scenarios", "--config", str(bad_config)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "unknown" in result.stderr
