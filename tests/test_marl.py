import hashlib
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch import nn

from pt_marl.config import load_config
from pt_marl.evaluate import evaluate_policy
from pt_marl.market import MarketEnv, build_orders, clear_orders
from pt_marl.marl import DAMADDPG, JointReplay, bellman_targets, encode_books, soft_update, transition_from_step
from pt_marl.train import train
from pt_marl.validate_pricing import pricing_transition

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data/scenarios"


@pytest.fixture
def config():
    return load_config(ROOT/"configs/mvp.yaml")


def _fill(learner, count=None):
    for index in range(count or learner.config.learner.warmup_steps):
        learner.observe(pricing_transition(learner.config, "buyer", (index % 21)/20))


def _model_copy(module):
    return {name: value.clone() for name, value in module.state_dict().items()}


def _equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _equal(a, b)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    else:
        assert left == right


def test_book_encoder_matches_actual_submitted_market_books(config):
    actions = np.array([[.3, .7, .1], [.5, .5, .5], [0, 1, .5]], dtype=np.float32)
    quantities = np.array([[-2, 1, 1], [1, 1, -1], [0, -2, 1]], dtype=np.float64)
    ties = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    encoded = encode_books(actions, quantities, ties, config)
    assert encoded.shape == (3, 3, 12)
    for batch in range(3):
        orders = build_orders(dict(zip(config.agent_ids, quantities[batch])),
                              dict(zip(config.agent_ids, actions[batch])))
        clearing = clear_orders(orders, tuple(config.agent_ids[i] for i in ties[batch]))
        for own, name in enumerate(config.agent_ids):
            expected = []
            for book in (clearing.submitted_buys, clearing.submitted_sells):
                rows = [[o.price/.30, abs(o.quantity_kwh)/3, 1] for o in book if o.agent_id != name]
                expected.extend(rows + [[0, 0, 0]]*(2-len(rows)))
            np.testing.assert_allclose(encoded[batch, own].reshape(4, 3), expected, atol=1e-7)
    changed_own = actions.copy()
    changed_own[:, 0] = 1
    np.testing.assert_array_equal(encode_books(changed_own, quantities, ties, config)[:, 0], encoded[:, 0])


def test_known_bellman_targets_and_terminal_masks():
    r = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    result = bellman_targets(r, torch.full_like(r, 10), torch.tensor([False, True]), gamma=.5)
    assert torch.equal(result, torch.tensor([[6., 7., 8.], [4., 5., 6.]]))


@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_invalid_training_budget_is_rejected(config, budget):
    with pytest.raises(ValueError, match="budget"):
        DAMADDPG(config, training_steps=budget)


def test_target_books_use_all_next_target_actions_not_stale_replay(config):
    learner = DAMADDPG(config)
    for actor, action in zip(learner.target_actors, [.2, .8, .5]):
        for parameter in actor.parameters():
            parameter.zero_()
        actor.net[-2].bias.fill_(float(np.log(action/(1-action))))

    class BookSum(nn.Module):
        def forward(self, obs, action, book):
            return book.sum(dim=-1)+action

    learner.target_critics = nn.ModuleList([BookSum() for _ in range(3)])
    batch = {"next_obs": np.zeros((2, 3, 5), np.float32),
             "next_quantities": np.array([[1, -2, 0], [1, -2, 0]]),
             "next_ties": np.array([[2, 1, 0], [2, 1, 0]]),
             "books": np.full((2, 3, 12), 999), "actions": np.zeros((2, 3)),
             "rewards": np.array([[1, 2, 3], [4, 5, 6]], np.float32), "done": np.array([False, True])}
    targets, next_actions, books, next_q = learner.next_targets(batch)
    np.testing.assert_allclose(next_actions[0], [.2, .8, .5], atol=1e-7)
    expected_next_q = [.26/.3+2/3+1+.2, .14/.3+1/3+1+.8,
                       .14/.3+1/3+1+.26/.3+2/3+1+.5]
    np.testing.assert_allclose(next_q[0], expected_next_q, atol=1e-6)
    np.testing.assert_allclose(targets[0], np.array([1, 2, 3])+expected_next_q, atol=1e-6)
    np.testing.assert_array_equal(targets[1], [4, 5, 6])
    assert not targets.requires_grad and not next_actions.requires_grad and not (books == 999).any()


def test_targets_start_identical_and_soft_update_is_correct(config):
    learner = DAMADDPG(config)
    _equal(learner.actors.state_dict(), learner.target_actors.state_dict())
    _equal(learner.critics.state_dict(), learner.target_critics.state_dict())
    assert not any(p.requires_grad for p in learner.target_actors.parameters())
    target, live = nn.Linear(1, 1), nn.Linear(1, 1)
    with torch.no_grad():
        target.weight.fill_(2); target.bias.fill_(2)
        live.weight.fill_(6); live.bias.fill_(6)
    soft_update(target, live, .25)
    assert target.weight.item() == 3 and target.bias.item() == 3


def test_one_agent_update_isolates_gradients_and_changes_intended_networks(config):
    learner = DAMADDPG(config)
    _fill(learner)
    batch = learner.replay.sample(128, learner.rngs["replay_sampling"])
    targets, _, _, _ = learner.next_targets(batch)
    actors_before = [_model_copy(module) for module in learner.actors]
    critics_before = [_model_copy(module) for module in learner.critics]
    stats, sample = learner.update_agent(batch, 0, targets, capture=True)
    assert stats["critic_gradient_norm"] > 0 and stats["actor_gradient_norm"] > 0
    assert np.isfinite(list(stats.values())).all() and np.isfinite(list(sample.values())).all()
    assert any(not torch.equal(v, actors_before[0][k]) for k, v in learner.actors[0].state_dict().items())
    assert any(not torch.equal(v, critics_before[0][k]) for k, v in learner.critics[0].state_dict().items())
    for index in (1, 2):
        _equal(actors_before[index], learner.actors[index].state_dict())
        _equal(critics_before[index], learner.critics[index].state_dict())
        assert all(parameter.grad is None for parameter in learner.actors[index].parameters())
    assert all(parameter.grad is None for parameter in learner.target_actors.parameters())
    assert all(parameter.grad is None for parameter in learner.target_critics.parameters())


def test_replay_ring_keeps_agents_aligned_and_round_trips(config):
    replay = JointReplay(3)
    for index in range(5):
        item = pricing_transition(config, "buyer", index/10)
        item["scenario_id"] = str(index)
        replay.add(item)
    assert replay.size == 3 and replay.position == 2
    assert set(replay.scenario_ids) == {"2", "3", "4"}
    restored = JointReplay(3)
    restored.load_state_dict(replay.state_dict())
    _equal(replay.sample(3, np.random.default_rng(0)), restored.sample(3, np.random.default_rng(0)))
    with pytest.raises(ValueError):
        replay.sample(4, np.random.default_rng(0))


def test_market_transition_records_exact_cash_and_next_context(config):
    env = MarketEnv(config, DATA)
    obs = env.reset("walkthrough-000")
    actions = {"A": float(np.float32(.3)), "B": float(np.float32(.7)), "C": float(np.float32(.1))}
    next_obs, cash, done, info = env.step(actions)
    item = transition_from_step(config, obs, actions, next_obs, cash, done, info)
    np.testing.assert_array_equal(item["cash"], [cash[agent] for agent in config.agent_ids])
    np.testing.assert_allclose(item["references"], [.4, -.2, -.2])
    np.testing.assert_array_equal(item["next_quantities"], [1, -2, 1])
    assert tuple(config.agent_ids[i] for i in item["next_ties"]) == info["next_tie_order"]
    assert not item["done"]
    for _ in range(5):
        expected_tie_order = info["next_tie_order"]
        _, _, done, info = env.step(actions)
        assert expected_tie_order == info["ledger"]["tie_order"]
    assert done and info["next_tie_order"] == config.agent_ids


def test_checkpoint_restores_replay_optimizers_rng_and_next_update(config, tmp_path):
    learner = DAMADDPG(config)
    _fill(learner)
    learner.update()
    source_hash = hashlib.sha256((DATA/"manifest.json").read_bytes()).hexdigest()
    trainer = {"episodes_completed": 0, "history": []}
    learner.save(tmp_path/"state.pt", trainer, source_hash)
    obs = dict(zip(config.agent_ids, pricing_transition(config, "buyer", .5)["obs"]))
    expected_actions = learner.exploratory_actions(obs)
    expected_update = learner.update(capture_trace=True)
    expected_rng = (random.random(), np.random.random(), torch.rand(3))
    restored, restored_trainer = DAMADDPG.load(tmp_path/"state.pt", config, source_hash)
    assert restored_trainer == trainer
    assert expected_actions == restored.exploratory_actions(obs)
    _equal(expected_update, restored.update(capture_trace=True))
    _equal(learner.actors.state_dict(), restored.actors.state_dict())
    _equal(learner.critics.state_dict(), restored.critics.state_dict())
    _equal(expected_rng, (random.random(), np.random.random(), torch.rand(3)))
    with pytest.raises(ValueError, match="mismatch"):
        DAMADDPG.load(tmp_path/"state.pt", config, "wrong-data")


def test_evaluation_is_local_and_does_not_change_any_learner_state(config, tmp_path):
    learner = DAMADDPG(config)
    _fill(learner)
    source_hash = hashlib.sha256((DATA/"manifest.json").read_bytes()).hexdigest()
    learner.save(tmp_path/"before.pt", {}, source_hash)
    expected_actions = learner.act(dict(zip(config.agent_ids, pricing_transition(config, "buyer", .5)["obs"])))
    report = evaluate_policy(learner, DATA, "validation")
    learner.save(tmp_path/"after.pt", {}, source_hash)
    _equal(torch.load(tmp_path/"before.pt", weights_only=False), torch.load(tmp_path/"after.pt", weights_only=False))
    assert report["scenario_count"] == 16 and report["split"] == "validation"
    assert expected_actions == learner.act(dict(zip(config.agent_ids, pricing_transition(config, "buyer", .5)["obs"])))
    # Mutating B's observation cannot change actor A's quote.
    obs = dict(zip(config.agent_ids, pricing_transition(config, "buyer", .5)["obs"]))
    obs["B"] = np.full(5, 9, dtype=np.float32)
    assert learner.act(obs)["A"] == expected_actions["A"]


def test_resume_matches_uninterrupted_training(config, tmp_path):
    # 45 episodes -> 270 steps, exercising updates after the 256-step warmup.
    full, full_state, _ = train(config, DATA, tmp_path/"full", seed=0, episodes=45, evaluate=False, progress_every=0)
    train(config, DATA, tmp_path/"partial", seed=0, episodes=45, stop_after=43, evaluate=False, progress_every=0)
    resumed, resumed_state, _ = train(config, DATA, tmp_path/"resumed", seed=0, resume=tmp_path/"partial/checkpoint.pt",
                                    evaluate=False, progress_every=0)
    _equal(full.actors.state_dict(), resumed.actors.state_dict())
    _equal(full.critics.state_dict(), resumed.critics.state_dict())
    _equal(full.target_actors.state_dict(), resumed.target_actors.state_dict())
    _equal(full.replay.state_dict(), resumed.replay.state_dict())
    _equal(full_state, resumed_state)
    assert (tmp_path/"full/learning.jsonl").read_bytes() == (tmp_path/"resumed/learning.jsonl").read_bytes()
