from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pt_marl.compare import (expected_streams, frozen_evaluate, pretest_audit, require_locked_inputs,
                            run_comparison, run_matrix, sha, state_digest, summarize, validate_training, write_csv)
from pt_marl.config import load_config
from pt_marl.market import MarketEnv, export_ledger
from pt_marl.metrics import aggregate_scenarios, audit_csv, metric_vector, scenario_metrics
from pt_marl.preferences import RewardSpec
from pt_marl.train import train

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/scenarios"


@pytest.fixture
def config():
    return load_config(ROOT/"configs/mvp.yaml")


def episode(config, actions, destination=None):
    env = MarketEnv(config, DATA)
    env.reset("walkthrough-000")
    for _ in range(config.periods):
        env.step(actions)
    if destination:
        export_ledger(env, destination)
    return env.trace()


def test_hand_market_metrics_and_independent_csv(config, tmp_path):
    trace = episode(config, {"A": .3, "B": .7, "C": .1}, tmp_path)
    metrics = scenario_metrics(trace, config, RewardSpec.from_config(config))
    assert metrics["p2p_kwh"] == pytest.approx(6)
    assert metrics["benefit"] == pytest.approx(1.2)
    # Each three-period cycle has 1 kWh @ .20, no trade, then 1 @ .18 + 1 @ .14.
    assert metrics["price_vwap"] == pytest.approx((.20+.18+.14)/3)
    assert metrics["mean_period_cleared_fraction"] == pytest.approx(.5)
    assert metrics["participation_rate"] == pytest.approx(5/9)
    assert metrics["individual"]["A"]["participation_rate"] == pytest.approx(2/3)
    assert metrics["individual"]["B"]["participation_rate"] == pytest.approx(2/3)
    assert metrics["individual"]["C"]["participation_rate"] == pytest.approx(1/3)
    assert metrics["individual"]["A"]["cleared_energy_fraction"] == pytest.approx(.5)
    assert audit_csv(tmp_path, metrics, config)
    changed = deepcopy(metrics)
    changed["individual"]["C"]["benefit"] += .01
    with pytest.raises(ValueError, match="inconsistency"):
        audit_csv(tmp_path, changed, config)


def test_multiple_pairwise_prices_and_volume_weighted_dispersion(config, tmp_path):
    trace = episode(config, {"A": 0., "B": .8, "C": 1.}, tmp_path)
    metrics = scenario_metrics(trace, config, RewardSpec.from_config(config, "het"))
    first = metrics["periods"][0]
    assert first["pairwise_prices"] == pytest.approx([.20, .18])
    assert first["price_vwap"] == pytest.approx(.19)
    assert first["price_sd"] == pytest.approx(.01)
    assert first["p2p_kwh"] == 2
    assert audit_csv(tmp_path, metrics, config)


def test_no_trade_and_no_eligible_denominators_are_missing(config, tmp_path):
    # Build legitimate no-crossing ledgers for each changing physical seller.
    env = MarketEnv(config, DATA)
    obs = env.reset("walkthrough-000")
    for _ in range(6):
        actions = {a: 1. if obs[a][0] < 0 else 0. for a in config.agent_ids}
        obs, _, _, _ = env.step(actions)
    export_ledger(env, tmp_path)
    metrics = scenario_metrics(env.trace(), config, RewardSpec.from_config(config))
    assert metrics["p2p_kwh"] == 0 and metrics["benefit"] == 0
    assert metrics["price_vwap"] is None and metrics["mean_within_period_price_sd"] is None
    assert metrics["participation_rate"] == 0 and metrics["mean_period_cleared_fraction"] == 0
    assert aggregate_scenarios([metrics])["defined_scenarios"]["price_vwap"] == 0
    assert audit_csv(tmp_path, metrics, config)
    # A separate valid zero-quantity fixture: no physical counterparty or price.
    empty = deepcopy(env.trace())
    for p in empty["periods"]:
        p["p2p_kwh"] = p["total_profit"] = p["total_benefit"] = 0.
        for book in p["clearing"]:
            p["clearing"][book] = []
        for d in p["decisions"]:
            d["demand_kwh"] = d["pv_kwh"] = d["net_quantity_kwh"] = 0.
        for s in p["settlements"]:
            for k in s:
                if k != "agent_id":
                    s[k] = False if k in ("eligible", "participated") else 0.
    zero = scenario_metrics(empty, config, RewardSpec.from_config(config))
    assert zero["participation_rate"] is None and zero["mean_period_cleared_fraction"] is None
    assert all(r["cleared_energy_fraction"] is None for r in zero["individual"].values())


def test_wrong_cash_overfills_and_partial_episodes_rejected(config):
    trace = episode(config, {"A": .3, "B": .7, "C": .1})
    for kind in ("cash", "volume", "partial"):
        changed = deepcopy(trace)
        if kind == "cash":
            changed["periods"][0]["settlements"][0]["profit"] += .01
        elif kind == "volume":
            changed["periods"][0]["clearing"]["fills"][0]["quantity_kwh"] = 100
        else:
            changed["terminated"] = False
        with pytest.raises(ValueError):
            scenario_metrics(changed, config, RewardSpec.from_config(config))


def test_matrix_exactly_nine_main_two_assignment_and_reuse_not_replication(config, tmp_path):
    records = run_matrix(config, tmp_path, tmp_path/"phase3")
    assert len(records) == 11 and len({r["run_id"] for r in records}) == 11
    assert sum(r["kind"] == "main" for r in records) == 9 and sum(r["reused"] for r in records) == 3
    assert [r["reward_spec"]["loss_aversion"] for r in records if r["kind"] == "assignment"] == [[3, 1, 2], [2, 3, 1]]
    assert all(sum(r["reward_spec"]["loss_aversion"])/3 == 2 for r in records if r["setting"] != "rn")


def test_missing_runs_block_test_evaluation_and_are_accounted_for(config, tmp_path):
    with pytest.raises(ValueError, match="Pre-test gate failed"):
        run_comparison(config, DATA, tmp_path, stage="evaluate")
    manifest = json.loads((tmp_path/"comparison-manifest.json").read_text())
    assert manifest["status"] == "failed_pretest" and manifest["planned_run_count"] == 11
    assert manifest["completed_run_count"] == 0
    assert all(r["status"] == "not_tested" for r in manifest["runs"])
    assert not (tmp_path/"test").exists()


def test_csv_columns_independent_of_json_dictionary_order(tmp_path):
    row = {"run_id": "rn-seed0", "seed": 0, "price_vwap": None, "benefit": 1., "utility_het": -.5}
    write_csv(tmp_path/"original.csv", [row])
    write_csv(tmp_path/"rebuilt.csv", [json.loads(json.dumps(row, sort_keys=True))])
    assert (tmp_path/"original.csv").read_bytes() == (tmp_path/"rebuilt.csv").read_bytes()


@pytest.fixture
def trained(config, tmp_path):
    records = [r for r in run_matrix(config, tmp_path) if r["seed"] == 0]
    for record in records:
        train(config, DATA, record["training_dir"], episodes=45, evaluate=True, progress_every=0,
              reward_spec=RewardSpec.from_dict(record["reward_spec"]))
    return records


def test_pretest_pairing_actual_draws_and_locked_inputs(config, trained):
    lock = pretest_audit(trained, config, DATA, episodes=45)
    assert lock["passed"] and len(lock["artifacts"]) == 5
    require_locked_inputs(lock)
    record = trained[0]
    path = Path(record["training_dir"])/"learning.jsonl"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="changed after"):
        require_locked_inputs(lock)
    path = Path(trained[-1]["training_dir"])/"checkpoint.pt"
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["rngs"]["exploration"]["state"]["state"] += 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="RNG"):
        pretest_audit(trained, config, DATA, episodes=45)


def test_frozen_test_evaluation_and_csv_audit(config, trained, tmp_path):
    record = trained[-1]
    report = frozen_evaluate(record, config, DATA, tmp_path/"test", sha(DATA/"manifest.json"))
    assert report["evaluation_state_unchanged"] and report["independent_csv_audit_passed"]
    assert report["scenario_count"] == 16 and report["split"] == "test"
    assert len(report["ledger_sha256"]) == 16
    assert len(report["market_metrics"]["means"]) == 29
    # The native cyclic profile differs, but common scoring stays fixed A/B/C.
    assert report["reward_spec"]["loss_aversion"] == [2, 3, 1]
    assert report["common_pt_utility"]["het"]["by_agent"] != report["mean_native_pt_utility"]


def test_wrong_budget_or_declared_assignment_rejected_before_test(config, trained):
    record = trained[-1]
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_training(record, config, sha(DATA/"manifest.json"))
    wrong = {**record, "reward_spec": RewardSpec.from_config(config, "het").to_dict()}
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_training(wrong, config, sha(DATA/"manifest.json"), episodes=45)


def test_scenario_then_seed_aggregation_and_paired_differences(config, tmp_path):
    records = run_matrix(config, tmp_path)
    # Artificial values intentionally separate training seeds from scenario counts.
    reports = {}
    for record in records:
        value = record["seed"]*10+{"rn": 0, "hom": 1, "het": 3}[record["setting"]]
        reports[record["run_id"]] = {"market_metrics": {"means": {"benefit": value, "price_vwap": None}}}
    rows, differences, summary = summarize(records, reports)
    assert len(rows) == 11 and len(differences) == 6
    assert summary["training_seed_count"] == 3
    assert summary["setting_statistics"]["het"]["benefit"] == {"mean": 13., "min": 3, "max": 23, "defined_seeds": 3}
    assert summary["paired_statistics"]["het_minus_hom"]["benefit"]["mean"] == 2
    assert summary["paired_statistics"]["hom_minus_rn"]["benefit"]["mean"] == 1
    assert summary["paired_statistics"]["het_minus_hom"]["price_vwap"]["defined_seeds"] == 0
    assert len(summary["assignment_checks"]) == 2
    assert all(r["replication_count"] == 1 for r in summary["assignment_checks"])
