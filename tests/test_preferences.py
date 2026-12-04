from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pt_marl.config import load_config
from pt_marl.evaluate import evaluate_policy
from pt_marl.market import MarketEnv
from pt_marl.marl import DAMADDPG, transition_from_step
from pt_marl.preferences import RewardSpec, export_reward_audit, pt_value, reference_cash, score_outcomes
from pt_marl.train import train
from test_marl import _equal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/scenarios"


@pytest.fixture
def config():
    return load_config(ROOT/"configs/mvp.yaml")


def test_value_reference_sign_curvature_continuity_and_no_mutation():
    x = np.array([[-1., 0., 1.], [-.25, .25, -1.]])
    before = x.copy()
    expected = [[-1., 0., 1.], [-.25**.88, .25**.88, -3.]]
    np.testing.assert_array_equal(pt_value(x, [1, 2, 3]), expected)
    assert pt_value(-1., 2.) == -2 and pt_value(1., 3.) == 1 and pt_value(0., 3.) == 0
    assert abs(pt_value(-1e-12, 3.)) < 1e-9 and abs(pt_value(1e-12, 3.)) < 1e-9
    np.testing.assert_array_equal(reference_cash([1, -2, 0]), [-.2, .4, 0])
    np.testing.assert_array_equal(x, before)
    assert pt_value(-.1, 3.) == 3*pt_value(-.1, 1.)


@pytest.mark.parametrize("args", [(True, 2), ("1", 2), (float("nan"), 2), (1, 0), (1, -1),
                                   (1, float("inf")), (1, 2, 0), (1, 2, 1.1), (1, 2, .88, -1)])
def test_invalid_values_rejected(args):
    with pytest.raises(ValueError):
        pt_value(*args)


def test_profile_immutable_roundtrip_and_rn_is_raw_cash(config):
    rn = RewardSpec.from_config(config)
    cash, q = np.array([-.18, .36, -.24]), np.array([1., -2., 1.])
    result = rn.evaluate(cash, q)
    np.testing.assert_array_equal(result["learning_reward"], cash.astype(np.float32))
    np.testing.assert_allclose(result["x"], [.02, -.04, -.04])
    assert result["native_pt_value"] is None
    for mode in ("rn", "hom", "het"):
        spec = RewardSpec.from_config(config, mode)
        assert spec == RewardSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
        with pytest.raises(FrozenInstanceError):
            spec.reference_price = 0
    with pytest.raises(ValueError):
        RewardSpec("hom", [1, 2, 3])
    with pytest.raises(ValueError):
        RewardSpec("het", [1, 2])
    with pytest.raises(ValueError):
        RewardSpec("rn", [1, 1, 1])
    assert not np.array_equal(RewardSpec("hom", (1, 1, 1)).evaluate(cash, q)["learning_reward"], result["learning_reward"])


def test_fixed_actions_identical_ledgers_only_learning_rewards_change(config):
    traces, transitions = [], []
    for mode in ("rn", "hom", "het"):
        spec = RewardSpec.from_config(config, mode)
        env, steps = MarketEnv(config, DATA), []
        obs = env.reset("walkthrough-000")
        done = False
        while not done:
            actions = dict(zip(config.agent_ids, map(float, np.array([.3, .7, .1], dtype=np.float32))))
            next_obs, cash, done, info = env.step(actions)
            steps.append(transition_from_step(config, obs, actions, next_obs, cash, done, info, spec))
            obs = next_obs
        traces.append(json.dumps(env.trace(), sort_keys=True))
        transitions.append(steps)
    assert len(set(traces)) == 1
    for a, b, c in zip(*transitions):
        for field in a:
            if field != "rewards":
                _equal(a[field], b[field]); _equal(a[field], c[field])
    assert any(not np.array_equal(a["rewards"], b["rewards"]) for a, b in zip(transitions[0], transitions[1]))
    assert any(not np.array_equal(a["rewards"], b["rewards"]) for a, b in zip(transitions[1], transitions[2]))
    learner = DAMADDPG(config, setting="hom")
    with pytest.raises(ValueError, match="profile mismatch"):
        learner.observe(transitions[0][0])
    with pytest.raises(AttributeError):
        learner.reward_spec = RewardSpec.from_config(config, "rn")


@pytest.mark.parametrize("comparison", ["identity", "matched"])
def test_equivalent_profiles_reproduce_training_and_all_rng_streams(config, tmp_path, comparison):
    left = RewardSpec.from_config(config, "rn" if comparison == "identity" else "hom")
    right = (RewardSpec("hom", (1, 1, 1), reference_price=0, gain_curvature=1, loss_curvature=1)
             if comparison == "identity" else replace(left, setting="het"))
    # 270 real market steps include 15 post-warmup updates, not just initialization.
    a, sa, _ = train(config, DATA, tmp_path/"a", episodes=45, evaluate=False, progress_every=0, reward_spec=left)
    b, sb, _ = train(config, DATA, tmp_path/"b", episodes=45, evaluate=False, progress_every=0, reward_spec=right)
    for name in ("actors", "critics", "target_actors", "target_critics"):
        _equal(getattr(a, name).state_dict(), getattr(b, name).state_dict())
    for name in a.rngs:
        _equal(a.rngs[name].bit_generator.state, b.rngs[name].bit_generator.state)
    # Identity's zero reference intentionally differs; all physical fields/rewards match.
    for key in a.replay.arrays:
        if comparison != "identity" or key != "references":
            np.testing.assert_array_equal(a.replay.arrays[key], b.replay.arrays[key])
    _equal(sa["history"], sb["history"])
    assert a.updates == b.updates == 15


@pytest.mark.parametrize("mode", ["hom", "het"])
def test_pt_resume_exact_and_cross_profile_resume_rejected(config, tmp_path, mode):
    full, state, _ = train(config, DATA, tmp_path/"full", episodes=45, setting=mode, evaluate=False, progress_every=0)
    train(config, DATA, tmp_path/"partial", episodes=45, stop_after=43, setting=mode, evaluate=False, progress_every=0)
    path = tmp_path/"partial/checkpoint.pt"
    resumed, continued, summary = train(config, DATA, tmp_path/"continued", resume=path, evaluate=False, progress_every=0)
    _equal(state, continued)
    _equal(full.actors.state_dict(), resumed.actors.state_dict())
    _equal(full.critics.state_dict(), resumed.critics.state_dict())
    _equal(full.replay.state_dict(), resumed.replay.state_dict())
    source_hash = hashlib.sha256((DATA/"manifest.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="profile mismatch"):
        DAMADDPG.load(path, config, source_hash, setting="rn")
    with pytest.raises(ValueError, match="profile mismatch"):
        DAMADDPG.load(path, config, source_hash, reward_spec=replace(full.reward_spec, reference_price=.21))
    assert summary["reward_audit"]["complete_training_history"]
    assert len((tmp_path/"continued/reward-audit.csv").read_text().splitlines()) == 811


@pytest.mark.parametrize("mode", ["rn", "hom", "het"])
def test_evaluation_pure_and_common_scoring_identical_for_identical_policies(config, tmp_path, mode):
    learner = DAMADDPG(config, setting=mode)
    learner.save(tmp_path/"before.pt", {}, "hash")
    report = evaluate_policy(learner, DATA)
    learner.save(tmp_path/"after.pt", {}, "hash")
    _equal(torch.load(tmp_path/"before.pt", weights_only=False), torch.load(tmp_path/"after.pt", weights_only=False))
    rn = evaluate_policy(DAMADDPG(config), DATA)
    _equal(report["mean_profit"], rn["mean_profit"])
    _equal(report["common_pt_utility"], rn["common_pt_utility"])
    assert all(v["count"] == 96 for v in report["exposure"].values())
    if mode == "rn":
        assert report["mean_native_pt_utility"] is None


def test_common_rescoring_known_ledger_and_legacy_checkpoint(config, tmp_path):
    cash = np.array([[.8, -1.2, -.2]])
    q = np.array([[1., 1., 1.]])  # x=[1,-1,0]
    report = score_outcomes(config, cash, q, RewardSpec.from_config(config, "het"))
    assert report["common_pt_utility"]["hom"]["by_agent"] == {"A": 1., "B": -2., "C": 0.}
    assert report["common_pt_utility"]["het"]["by_agent"] == {"A": 1., "B": -2., "C": 0.}
    losses = score_outcomes(config, np.full((1, 3), -1.2), q, RewardSpec.from_config(config, "rn"))
    assert losses["common_pt_utility"]["hom"]["by_agent"] == {"A": -2., "B": -2., "C": -2.}
    assert losses["common_pt_utility"]["het"]["by_agent"] == {"A": -1., "B": -2., "C": -3.}
    learner = DAMADDPG(config)
    learner.save(tmp_path/"modern.pt", {}, "hash")
    legacy = torch.load(tmp_path/"modern.pt", weights_only=False)
    legacy["schema_version"] = 1
    del legacy["reward_spec"]
    torch.save(legacy, tmp_path/"legacy.pt")
    restored, _ = DAMADDPG.load(tmp_path/"legacy.pt", config, "hash")
    _equal(learner.actors.state_dict(), restored.actors.state_dict())
    assert restored.setting == "rn"


def test_audit_reports_ring_coverage_in_chronological_order(config, tmp_path):
    from pt_marl.marl import JointReplay
    from pt_marl.validate_pricing import pricing_transition
    learner = DAMADDPG(config)
    learner.replay = JointReplay(3)
    for i in range(5):
        learner.observe(pricing_transition(config, "buyer", i/10))
    audit = export_reward_audit(learner, tmp_path/"audit.csv")
    assert not audit["complete_training_history"] and audit["first_joint_step"] == 3
    assert audit["last_joint_step"] == 5 and audit["retained_joint_steps"] == 3
    assert [line.split(",")[0] for line in (tmp_path/"audit.csv").read_text().splitlines()[1:]][::3] == ["3", "4", "5"]
