from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from pt_marl.config import ConfigError, load_config

CONFIG = Path(__file__).resolve().parents[1]/"configs/mvp.yaml"


def test_exact_plan_and_shared_controls():
    c = load_config(CONFIG)
    assert c.agent_ids == ("A", "B", "C") and c.periods == 6
    assert (c.scenarios.train_episodes, c.scenarios.validation_episodes, c.scenarios.test_episodes) == (64, 16, 16)
    assert c.behavior.heterogeneous_lambdas == (1, 2, 3)
    assert c.behavior.homogeneous_lambdas == (2, 2, 2)
    assert sum(c.behavior.heterogeneous_lambdas)/3 == 2
    resolved = [c.resolve_setting(name) for name in ("rn", "hom", "het")]
    for item in resolved:
        for key in ("setting", "reward_mode", "loss_aversion"):
            item.pop(key)
    assert resolved[0] == resolved[1] == resolved[2]
    with pytest.raises(FrozenInstanceError):
        c.market.grid_buy = 0.4
    with pytest.raises(ConfigError):
        c.resolve_setting("unknown")


@pytest.mark.parametrize("path,value", [
    (("market", "grid_buy"), .05),
    (("behavior", "homogeneous_lambdas"), [1, 2, 3]),
    (("behavior", "money_scale"), 0),
    (("behavior", "loss_curvature"), float("nan")),
    (("behavior", "heterogeneous_lambdas"), [1, 2]),
    (("scenarios", "test_seed"), 100),
    (("scenarios", "train_episodes"), True),
    (("scenarios", "noise_low"), -1),
    (("profiles", "pv_kwh"), 1),
    (("learner", "batch_size"), "128"),
    (("reproducibility", "device"), "cuda"),
    (("evaluation", "cyclic_assignments"), [[1, 2, 9], [2, 3, 1]]),
])
def test_invalid_configuration_fails(tmp_path, path, value):
    data = deepcopy(yaml.safe_load(CONFIG.read_text()))
    data[path[0]][path[1]] = value
    target = tmp_path/"bad.yaml"
    target.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError):
        load_config(target)


@pytest.mark.parametrize("change", ["missing", "unknown", "duplicate"])
def test_schema_errors(tmp_path, change):
    data = yaml.safe_load(CONFIG.read_text())
    if change == "missing":
        data.pop("market")
    elif change == "unknown":
        data["new_reward"] = 12
    text = yaml.safe_dump(data)
    if change == "duplicate":
        text += "schema_version: 1\n"
    target = tmp_path/"bad.yaml"
    target.write_text(text)
    with pytest.raises(ConfigError):
        load_config(target)
