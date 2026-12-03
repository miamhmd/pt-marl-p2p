import csv
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pt_marl.config import canonical_json, load_config
from pt_marl.market import AGENT_COLUMNS, FILL_COLUMNS, ORDER_COLUMNS, MarketEnv, export_ledger

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT/"tests/fixtures/phase1/walkthrough"
ACTIONS = {"A": .3, "B": .7, "C": .1}


@pytest.fixture
def env():
    return MarketEnv(load_config(ROOT/"configs/mvp.yaml"), ROOT/"data/scenarios")


def _run(env, scenario="walkthrough-000", actions=None):
    env.reset(scenario)
    done = False
    while not done:
        _, _, done, _ = env.step(ACTIONS if actions is None else actions)
    return env


def test_private_observations_cash_and_six_step_terminal(env):
    obs = env.reset("walkthrough-000")
    for agent, quantity in {"A": -2, "B": 1, "C": 1}.items():
        assert obs[agent].dtype == np.float32 and obs[agent].shape == (5,)
        np.testing.assert_allclose(obs[agent], [quantity/3, 0, 1, 1, 1/3], atol=1e-7)
    # Returned arrays are snapshots, not aliases to physical state.
    obs["A"][:] = 999
    next_obs, cash, done, info = env.step(ACTIONS)
    assert not done and cash == pytest.approx({"A": .3, "B": -.2, "C": -.3})
    assert info["next_quantities_kwh"] == {"A": 1, "B": -2, "C": 1}
    np.testing.assert_allclose(next_obs["A"], [1/3, np.sin(np.pi/3), .5, 1, 1/3], atol=1e-7)
    for period in range(2, 7):
        next_obs, cash, done, info = env.step(ACTIONS)
        assert done == (period == 6)
        assert info["ledger"]["period"] == period
        assert cash == {row.agent_id: row.profit for row in env.ledger[-1].settlements}
    assert len(env.ledger) == 6
    assert all(np.array_equal(o, np.zeros(5)) for o in next_obs.values())
    assert info["next_quantities_kwh"] == {"A": 0, "B": 0, "C": 0}
    assert env.trace()["terminated"]
    with pytest.raises(RuntimeError):
        env.step(ACTIONS)
    assert len(env.reset("walkthrough-000")) == 3 and not env.ledger


def test_invalid_calls_are_transactional_and_audit_payload_is_a_copy(env):
    with pytest.raises(RuntimeError):
        env.step(ACTIONS)
    with pytest.raises(RuntimeError):
        env.trace()
    with pytest.raises(ValueError):
        env.reset("unknown")
    env.reset("walkthrough-000")
    before = canonical_json(env.trace())
    for actions in ({"A": .3}, {**ACTIONS, "C": float("nan")}, {**ACTIONS, "D": .1}):
        with pytest.raises(ValueError):
            env.step(actions)
        assert canonical_json(env.trace()) == before
    _, _, _, info = env.step(ACTIONS)
    info["ledger"]["settlements"][0]["profit"] = 999
    assert env.ledger[0].settlements[0].profit == pytest.approx(.3)
    with pytest.raises(FrozenInstanceError):
        env.ledger[0].period = 42


def test_walkthrough_matches_independent_six_period_cash_table(env, tmp_path):
    _run(env)
    # Hand calculations: one fill, no fill, two midpoint fills; then repeat.
    expected_cash = [[.3, -.2, -.3], [-.3, .2, -.3], [-.14, -.18, .32]]*2
    for record, expected in zip(env.ledger, expected_cash):
        assert [row.profit for row in record.settlements] == pytest.approx(expected, abs=1e-8)
    assert [record.p2p_kwh for record in env.ledger] == [1, 0, 2, 1, 0, 2]
    assert [fill.price for fill in env.ledger[2].clearing.fills] == pytest.approx([.18, .14])
    export_ledger(env, tmp_path)
    for name in ("trace.json", "agents.csv", "fills.csv", "orders.csv"):
        assert (tmp_path/name).read_bytes() == (FIXTURES/name).read_bytes()
    agent_rows = list(csv.DictReader((tmp_path/"agents.csv").open()))
    fill_rows = list(csv.DictReader((tmp_path/"fills.csv").open()))
    order_rows = list(csv.DictReader((tmp_path/"orders.csv").open()))
    assert tuple(agent_rows[0]) == AGENT_COLUMNS
    assert tuple(fill_rows[0]) == FILL_COLUMNS
    assert tuple(order_rows[0]) == ORDER_COLUMNS
    assert (len(agent_rows), len(fill_rows), len(order_rows)) == (18, 6, 28)
    volume = sum(float(row["quantity_kwh"]) for row in fill_rows)
    assert volume == 6 and sum(float(row["benefit"]) for row in agent_rows) == pytest.approx(1.2)
    export_ledger(env, tmp_path)  # identical re-export is idempotent
    (tmp_path/"agents.csv").write_text("corrupted")
    with pytest.raises(ValueError, match="Different ledger"):
        export_ledger(env, tmp_path)
    assert (tmp_path/"agents.csv").read_text() == "corrupted"


def test_repeated_inputs_and_mapping_order_reproduce_every_byte(env):
    _run(env)
    first = canonical_json(env.trace())
    _run(env, actions=dict(reversed(list(ACTIONS.items()))))
    assert first == canonical_json(env.trace())


def test_all_97_frozen_scenarios_are_feasible_and_global_rng_is_untouched(env):
    rng = np.random.default_rng(10101)
    np.random.seed(99)
    expected_global = np.random.random(5)
    np.random.seed(99)
    count = 0
    for split, size in [("train", 64), ("validation", 16), ("test", 16), ("walkthrough", 1)]:
        ids = env.scenario_ids(split)
        assert len(ids) == size
        for scenario_id in ids:
            env.reset(scenario_id)
            for period in range(6):
                _, cash, done, info = env.step({agent: float(rng.random()) for agent in ACTIONS})
                assert len(cash) == 3 and done == (period == 5)
                record = env.ledger[-1]
                assert all(row.benefit >= -1e-8 for row in record.settlements)
                assert sum(row.benefit for row in record.settlements) == pytest.approx(.2*record.p2p_kwh, abs=1e-8)
            count += 1
    assert count == 97
    np.testing.assert_array_equal(expected_global, np.random.random(5))
    with pytest.raises(ValueError):
        env.scenario_ids("unknown")


def test_changed_source_data_is_rejected(tmp_path):
    source = tmp_path/"scenarios"
    shutil.copytree(ROOT/"data/scenarios", source)
    (source/"train.json").write_text("corrupted")
    with pytest.raises(ValueError, match="Frozen artifact differs"):
        MarketEnv(load_config(ROOT/"configs/mvp.yaml"), source)


def test_cli_reproduces_fixture_in_a_separate_process(tmp_path):
    result = subprocess.run([sys.executable, "-m", "pt_marl.market", "--config", str(ROOT/"configs/mvp.yaml"),
                             "--scenarios", str(ROOT/"data/scenarios"), "--output", str(tmp_path)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["phase"] == 1 and summary["p2p_kwh"] == 6
    assert summary["profit"] == pytest.approx({"A": -.28, "B": -.36, "C": -.56})
    assert summary["benefit"] == pytest.approx({"A": .52, "B": .44, "C": .24})
    for file in FIXTURES.iterdir():
        assert hashlib.sha256((tmp_path/file.name).read_bytes()).digest() == hashlib.sha256(file.read_bytes()).digest()
