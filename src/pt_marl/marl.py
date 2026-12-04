"""CPU DA-MADDPG: local actors, order-book critics, fixed behavioral rewards."""

from copy import deepcopy
from pathlib import Path
import platform
import random

import numpy as np
import torch
from torch import nn

from pt_marl.config import validate
from pt_marl.preferences import RewardSpec, resolve_reward_spec
from pt_marl.seeds import make_rng, seed_everything, seed_manifest


def encode_books(actions, quantities, ties, config):
    """Return [batch, own_agent, 12] other-order features; sorting has no gradient.

    ties are agent indices in priority order. Prices/quantities are physical
    float64 before normalization, matching market.py's order construction.
    """
    actions, quantities = np.asarray(actions), np.asarray(quantities)
    ties = np.asarray(ties)
    if actions.ndim != 2 or actions.shape[1:] != (3,) or quantities.shape != actions.shape or ties.shape != actions.shape:
        raise ValueError("Expected joint arrays shaped [batch,3]")
    if (not np.isfinite(actions).all() or not np.isfinite(quantities).all()
            or np.any((actions < 0) | (actions > 1)) or not np.all(np.sort(ties, axis=1) == [0, 1, 2])):
        raise ValueError("Invalid actions, quantities or saved tie permutations")
    prices = config.market.grid_sell + actions.astype(np.float64)*(config.market.grid_buy-config.market.grid_sell)
    prices = np.clip(prices, config.market.grid_sell, config.market.grid_buy)
    ranks = np.argsort(ties, axis=1)
    books = np.zeros((len(actions), 3, 12), dtype=np.float32)
    batch = np.arange(len(actions))[:, None]
    for own in range(3):
        other = np.arange(3) != own
        for side, start in ((1, 0), (-1, 6)):
            valid = (quantities*side > 0) & other
            priority = np.where(valid, -side*prices, np.inf)
            indices = np.lexsort((ranks, priority), axis=1)[:, :2]
            mask = valid[batch, indices]
            rows = np.stack((prices[batch, indices]/.30, np.abs(quantities[batch, indices])/3,
                             mask.astype(np.float64)), axis=-1)
            rows *= mask[..., None]
            books[:, own, start:start+6] = rows.reshape(-1, 6)
    return books


class Actor(nn.Module):
    def __init__(self, hidden=(32, 32)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], 1), nn.Sigmoid())

    def forward(self, observations):
        return self.net(observations).squeeze(-1)


class Critic(nn.Module):
    def __init__(self, hidden=(32, 32)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(18, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], 1))

    def forward(self, observations, actions, books):
        return self.net(torch.cat((observations, actions.unsqueeze(-1), books), dim=-1)).squeeze(-1)


@torch.no_grad()
def soft_update(target, live, rate):
    for target_parameter, parameter in zip(target.parameters(), live.parameters(), strict=True):
        target_parameter.lerp_(parameter, rate)


def bellman_targets(rewards, next_q, done, gamma=1.0):
    return rewards + gamma*(~done.bool()).unsqueeze(-1)*next_q


class JointReplay:
    """A single ring buffer preserves alignment across all three agents."""

    SPECS = {
        "obs": ((3, 5), np.float32), "actions": ((3,), np.float32),
        "quantities": ((3,), np.float64), "ties": ((3,), np.int64),
        "books": ((3, 12), np.float32), "cash": ((3,), np.float64),
        "references": ((3,), np.float64), "rewards": ((3,), np.float32),
        "next_obs": ((3, 5), np.float32), "next_quantities": ((3,), np.float64),
        "next_ties": ((3,), np.int64), "done": ((), np.bool_), "period": ((), np.int64),
    }

    def __init__(self, capacity):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("Replay capacity must be a positive integer")
        self.capacity, self.size, self.position = capacity, 0, 0
        self.arrays = {key: np.zeros((capacity, *shape), dtype=dtype) for key, (shape, dtype) in self.SPECS.items()}
        self.scenario_ids = [""]*capacity

    def add(self, transition):
        if set(transition) != set(self.SPECS) | {"scenario_id"}:
            raise ValueError("Transition fields differ from the joint replay schema")
        converted = {}
        for key, (shape, dtype) in self.SPECS.items():
            value = np.asarray(transition[key], dtype=dtype)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid replay field: {key}")
            converted[key] = value
        if not isinstance(transition["scenario_id"], str):
            raise ValueError("Expected scenario ID")
        for key, value in converted.items():
            self.arrays[key][self.position] = value
        self.scenario_ids[self.position] = transition["scenario_id"]
        self.position = (self.position+1) % self.capacity
        self.size = min(self.capacity, self.size+1)

    def sample(self, size, rng):
        if not 0 < size <= self.size:
            raise ValueError("Not enough joint transitions")
        indices = rng.choice(self.size, size=size, replace=False)
        return {**{key: value[indices].copy() for key, value in self.arrays.items()},
                "indices": indices, "scenario_ids": [self.scenario_ids[i] for i in indices]}

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "position": self.position,
                "arrays": {key: value[:self.size].copy() for key, value in self.arrays.items()},
                "scenario_ids": self.scenario_ids[:self.size]}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or not 0 <= state["size"] <= self.capacity:
            raise ValueError("Replay checkpoint capacity/size mismatch")
        if not 0 <= state["position"] < self.capacity:
            raise ValueError("Invalid replay position")
        if state["size"] < self.capacity and state["position"] != state["size"]:
            raise ValueError("Partially filled replay must append at its current size")
        if set(state["arrays"]) != set(self.SPECS) or len(state["scenario_ids"]) != state["size"]:
            raise ValueError("Invalid replay checkpoint fields")
        for key, (shape, _) in self.SPECS.items():
            if state["arrays"][key].shape != (state["size"], *shape):
                raise ValueError(f"Invalid checkpoint array: {key}")
            self.arrays[key][:state["size"]] = state["arrays"][key]
        self.size, self.position = state["size"], state["position"]
        self.scenario_ids[:self.size] = state["scenario_ids"]


def transition_from_step(config, observations, actions, next_observations, cash, done, info, reward_spec=None):
    """Record physical float64 cash separately from float32 learning rewards."""
    ids = config.agent_ids
    ledger = info["ledger"]
    by_id = {row["agent_id"]: row for row in ledger["decisions"]}
    q = np.array([by_id[agent]["net_quantity_kwh"] for agent in ids])
    a = np.array([actions[agent] for agent in ids], dtype=np.float32)
    ties = np.array([ids.index(agent) for agent in ledger["tie_order"]])
    monetary = np.array([cash[agent] for agent in ids], dtype=np.float64)
    values = resolve_reward_spec(config, reward_spec=reward_spec).evaluate(monetary, q)
    return {"scenario_id": ledger["scenario_id"], "period": ledger["period"],
            "obs": np.stack([observations[agent] for agent in ids]), "actions": a,
            "quantities": q, "ties": ties, "books": encode_books(a[None], q[None], ties[None], config)[0],
            "cash": monetary, "references": values["reference"],
            "rewards": values["learning_reward"],
            "next_obs": np.stack([next_observations[agent] for agent in ids]),
            "next_quantities": np.array([info["next_quantities_kwh"][agent] for agent in ids]),
            "next_ties": np.array([ids.index(agent) for agent in info["next_tie_order"]]), "done": done}


class DAMADDPG:
    def __init__(self, config, seed=0, training_steps=None, setting=None, reward_spec=None):
        self.config, self.seed = validate(config), seed
        self._reward_spec = resolve_reward_spec(config, setting, reward_spec)
        seed_everything(seed, config.reproducibility.threads)
        self.training_steps = (config.learner.training_episodes*config.periods
                               if training_steps is None else training_steps)
        if type(self.training_steps) is not int or self.training_steps <= 0:
            raise ValueError("Training budget must be a positive integer")
        self.actors = nn.ModuleList([Actor(config.learner.hidden_sizes) for _ in config.agent_ids])
        self.critics = nn.ModuleList([Critic(config.learner.hidden_sizes) for _ in config.agent_ids])
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=config.learner.actor_lr) for actor in self.actors]
        self.critic_optimizers = [torch.optim.Adam(critic.parameters(), lr=config.learner.critic_lr) for critic in self.critics]
        self.replay = JointReplay(config.learner.replay_capacity)
        self.rngs = {name: make_rng(seed, name) for name in ("training_scenario_order", "exploration", "replay_sampling")}
        self.joint_steps, self.updates = 0, 0

    @property
    def reward_spec(self):
        return self._reward_spec

    @property
    def setting(self):
        return self.reward_spec.setting

    def exploration_std(self):
        fraction = min(1, self.joint_steps/(self.training_steps*self.config.learner.exploration_decay_fraction))
        return self.config.learner.exploration_start + fraction*(self.config.learner.exploration_end-self.config.learner.exploration_start)

    @torch.no_grad()
    def act(self, observations):
        values = np.stack([observations[agent] for agent in self.config.agent_ids]).astype(np.float32)
        if values.shape != (3, 5) or not np.isfinite(values).all():
            raise ValueError("Expected finite local observations [3,5]")
        # Every actor receives only its own five features.
        return {agent: float(self.actors[i](torch.from_numpy(values[i:i+1]))[0])
                for i, agent in enumerate(self.config.agent_ids)}

    def exploratory_actions(self, observations):
        rng = self.rngs["exploration"]
        if self.joint_steps < self.config.learner.warmup_steps:
            values = rng.uniform(0, 1, 3)
        else:
            values = np.array(list(self.act(observations).values())) + rng.normal(0, self.exploration_std(), 3)
        values = np.clip(values, 0, 1).astype(np.float32)
        return dict(zip(self.config.agent_ids, map(float, values)))

    def observe(self, transition):
        expected = self.reward_spec.evaluate(transition["cash"], transition["quantities"])
        if (not np.array_equal(expected["reference"], transition["references"])
                or not np.array_equal(expected["learning_reward"], transition["rewards"])):
            raise ValueError("Transition reward/profile mismatch")
        self.replay.add(transition)
        self.joint_steps += 1

    @torch.no_grad()
    def next_targets(self, batch):
        observations = torch.as_tensor(batch["next_obs"], dtype=torch.float32)
        actions = torch.stack([actor(observations[:, i]) for i, actor in enumerate(self.target_actors)], dim=1)
        books = encode_books(actions.numpy(), batch["next_quantities"], batch["next_ties"], self.config)
        values = torch.stack([critic(observations[:, i], actions[:, i], torch.from_numpy(books[:, i]))
                              for i, critic in enumerate(self.target_critics)], dim=1)
        targets = bellman_targets(torch.as_tensor(batch["rewards"]), values,
                                   torch.as_tensor(batch["done"]), self.config.learner.gamma)
        return targets, actions, books, values

    def update_agent(self, batch, agent, targets, capture=False):
        """Update one critic/actor; opponents' sampled orders are held fixed."""
        for actor in self.actors:
            actor.zero_grad(set_to_none=True)
        observations = torch.as_tensor(batch["obs"][:, agent], dtype=torch.float32)
        actions = torch.as_tensor(batch["actions"][:, agent], dtype=torch.float32)
        books = torch.as_tensor(batch["books"][:, agent], dtype=torch.float32)
        critic, actor = self.critics[agent], self.actors[agent]
        critic_optimizer, actor_optimizer = self.critic_optimizers[agent], self.actor_optimizers[agent]
        critic_optimizer.zero_grad(set_to_none=True)
        predicted = critic(observations, actions, books)
        critic_loss = nn.functional.mse_loss(predicted, targets[:, agent])
        critic_loss.backward()
        critic_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), self.config.learner.gradient_cap, error_if_nonfinite=True)
        critic_optimizer.step()
        critic.zero_grad(set_to_none=True)
        critic.requires_grad_(False)
        try:
            actor_optimizer.zero_grad(set_to_none=True)
            policy_actions = actor(observations)
            policy_values = critic(observations, policy_actions, books)
            actor_loss = -policy_values.mean()
            dq_da = torch.autograd.grad(policy_values.sum(), policy_actions, retain_graph=True)[0] if capture else None
            actor_loss.backward()
            actor_norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), self.config.learner.gradient_cap, error_if_nonfinite=True)
            actor_optimizer.step()
        finally:
            critic.requires_grad_(True)
        metrics = {"critic_loss": float(critic_loss.detach()), "actor_loss": float(actor_loss.detach()),
                   "critic_gradient_norm": float(critic_norm), "actor_gradient_norm": float(actor_norm)}
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("Non-finite update")
        sample = {"current_q_before_critic_update": float(predicted[0].detach()),
                  "policy_quote_before_actor_update": float(policy_actions[0].detach()),
                  "dq_da_after_critic_update": float(dq_da[0]),
                  "policy_quote_after_actor_update": float(actor(observations[:1])[0].detach())} if capture else None
        return metrics, sample

    def update(self, active_agents=(0, 1, 2), capture_trace=False):
        if self.joint_steps < self.config.learner.warmup_steps or self.replay.size < self.config.learner.batch_size:
            return None
        batch = self.replay.sample(self.config.learner.batch_size, self.rngs["replay_sampling"])
        targets, target_actions, target_books, next_q = self.next_targets(batch)
        metrics, samples = {}, {}
        for agent in active_agents:
            metrics[agent], samples[agent] = self.update_agent(batch, agent, targets, capture_trace)
        for target, actor in zip(self.target_actors, self.actors):
            soft_update(target, actor, self.config.learner.target_rate)
        for target, critic in zip(self.target_critics, self.critics):
            soft_update(target, critic, self.config.learner.target_rate)
        self.updates += 1
        trace = None
        if capture_trace:
            trace = {"schema_version": 2, "classification": "single-run learning update; not conclusive research evidence",
                     "setting": self.setting, "reward_spec": self.reward_spec.to_dict(),
                     "joint_step": self.joint_steps, "update": self.updates,
                     "replay_index": int(batch["indices"][0]), "scenario_id": batch["scenario_ids"][0],
                     "period": int(batch["period"][0]), "batch_size": len(batch["indices"]),
                     "terminal": bool(batch["done"][0]), "joint_actions": batch["actions"][0].tolist(),
                     "joint_quantities_kwh": batch["quantities"][0].tolist(),
                     "target_next_joint_actions": target_actions[0].tolist(),
                     "target_next_quantities_kwh": batch["next_quantities"][0].tolist(),
                     "agents": {self.config.agent_ids[i]: {
                         "local_observation": batch["obs"][0, i].tolist(),
                         "executed_quote_price": self.config.market.grid_sell+float(batch["actions"][0, i])*(self.config.market.grid_buy-self.config.market.grid_sell),
                         "other_submitted_book": batch["books"][0, i].reshape(4, 3).tolist(),
                         "cash": float(batch["cash"][0, i]), "reference_cash": float(batch["references"][0, i]),
                         "x": float((batch["cash"][0, i]-batch["references"][0, i])/self.reward_spec.money_scale),
                         "loss_aversion": None if self.reward_spec.loss_aversion is None else self.reward_spec.loss_aversion[i],
                         "learning_reward": float(batch["rewards"][0, i]),
                         "target_next_other_book": target_books[0, i].reshape(4, 3).tolist(),
                         "target_next_q": float(next_q[0, i]), "bellman_target": float(targets[0, i]),
                         **metrics[i], **samples[i]} for i in active_agents}}
        return {"metrics": metrics, "trace": trace}

    def save(self, path, trainer_state, scenario_manifest_sha256):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"schema_version": 2, "setting": self.setting, "reward_spec": self.reward_spec.to_dict(),
                 "checkpoint_position": "episode_boundary",
                 "config": self.config.to_dict(), "seed": self.seed, "training_steps": self.training_steps,
                 "scenario_manifest_sha256": scenario_manifest_sha256, "joint_steps": self.joint_steps,
                 "updates": self.updates, "models": {name: getattr(self, name).state_dict()
                 for name in ("actors", "critics", "target_actors", "target_critics")},
                 "actor_optimizers": [opt.state_dict() for opt in self.actor_optimizers],
                 "critic_optimizers": [opt.state_dict() for opt in self.critic_optimizers],
                 "replay": self.replay.state_dict(), "trainer": trainer_state,
                 "rngs": {name: deepcopy(rng.bit_generator.state) for name, rng in self.rngs.items()},
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                 "runtime": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
                 "seed_manifest": seed_manifest(self.seed)}
        temporary = path.with_suffix(path.suffix+".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, config, scenario_manifest_sha256, setting=None, reward_spec=None):
        # Our local checkpoints contain NumPy replay/RNG state as well as tensors.
        state = torch.load(path, map_location="cpu", weights_only=False)
        runtime = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}
        if (state["schema_version"] not in (1, 2) or state["config"] != config.to_dict()
                or state["scenario_manifest_sha256"] != scenario_manifest_sha256 or state["runtime"] != runtime
                or state["checkpoint_position"] != "episode_boundary"):
            raise ValueError("Checkpoint contract, data, runtime or position mismatch")
        if state["schema_version"] == 1:
            if state["setting"] != "rn":
                raise ValueError("Legacy checkpoint setting mismatch")
            saved_spec = RewardSpec.from_config(config)
        else:
            saved_spec = RewardSpec.from_dict(state["reward_spec"])
        if state["setting"] != saved_spec.setting:
            raise ValueError("Checkpoint reward profile mismatch")
        if setting is not None or reward_spec is not None:
            if resolve_reward_spec(config, setting, reward_spec) != saved_spec:
                raise ValueError("Checkpoint reward profile mismatch; cross-setting resume is prohibited")
        learner = cls(config, state["seed"], state["training_steps"], reward_spec=saved_spec)
        for name, weights in state["models"].items():
            getattr(learner, name).load_state_dict(weights)
        for optimizers, saved in ((learner.actor_optimizers, state["actor_optimizers"]),
                                  (learner.critic_optimizers, state["critic_optimizers"])):
            for optimizer, weights in zip(optimizers, saved, strict=True):
                optimizer.load_state_dict(weights)
        learner.replay.load_state_dict(state["replay"])
        learner.joint_steps, learner.updates = state["joint_steps"], state["updates"]
        for name, rng_state in state["rngs"].items():
            learner.rngs[name].bit_generator.state = rng_state
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        return learner, state["trainer"]
