"""Strict, immutable YAML configuration shared by all behavioral settings."""

from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """A missing, unknown, mistyped or scientifically invalid configuration."""


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str) or key in result:
            raise ConfigError(f"Duplicate or non-string YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


@dataclass(frozen=True)
class Market:
    grid_buy: float = 0.30
    grid_sell: float = 0.10


@dataclass(frozen=True)
class Profiles:
    demand_kwh: float = 1.0
    pv_kwh: float = 3.0
    pv_periods: tuple = ((1, 4), (2, 5), (3, 6))


@dataclass(frozen=True)
class Scenarios:
    noise_low: float = 0.8
    noise_high: float = 1.2
    train_episodes: int = 64
    validation_episodes: int = 16
    test_episodes: int = 16
    train_seed: int = 100
    validation_seed: int = 200
    test_seed: int = 300
    fixture_seed: int = 400


@dataclass(frozen=True)
class Behavior:
    reference_price: float = 0.20
    gain_curvature: float = 0.88
    loss_curvature: float = 0.88
    money_scale: float = 1.0
    homogeneous_lambdas: tuple = (2.0, 2.0, 2.0)
    heterogeneous_lambdas: tuple = (1.0, 2.0, 3.0)


@dataclass(frozen=True)
class Learner:
    hidden_sizes: tuple = (32, 32)
    gamma: float = 1.0
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    batch_size: int = 128
    replay_capacity: int = 20000
    warmup_steps: int = 256
    updates_per_agent_step: int = 1
    target_rate: float = 0.005
    gradient_cap: float = 10.0
    training_episodes: int = 2000
    exploration_start: float = 0.15
    exploration_end: float = 0.03
    exploration_decay_fraction: float = 0.8


@dataclass(frozen=True)
class Evaluation:
    training_seeds: tuple = (0, 1, 2)
    assignment_check_seed: int = 0
    cyclic_assignments: tuple = ((3.0, 1.0, 2.0), (2.0, 3.0, 1.0))


@dataclass(frozen=True)
class Reproducibility:
    device: str = "cpu"
    threads: int = 1
    deterministic: bool = True


@dataclass(frozen=True)
class MVPConfig:
    schema_version: int = 1
    name: str = "three-prosumer-pt-marl-mvp"
    agent_ids: tuple = ("A", "B", "C")
    periods: int = 6
    dt_hours: float = 1.0
    market: Market = Market()
    profiles: Profiles = Profiles()
    scenarios: Scenarios = Scenarios()
    behavior: Behavior = Behavior()
    learner: Learner = Learner()
    evaluation: Evaluation = Evaluation()
    reproducibility: Reproducibility = Reproducibility()

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def sha256(self):
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()

    def resolve_setting(self, setting, training_seed=0):
        if setting not in ("rn", "hom", "het"):
            raise ConfigError(f"Unknown setting: {setting}")
        _seed(training_seed, "training_seed")
        lambdas = {"rn": None, "hom": self.behavior.homogeneous_lambdas,
                   "het": self.behavior.heterogeneous_lambdas}[setting]
        return {"shared": self.to_dict(), "training_seed": training_seed,
                "setting": setting, "reward_mode": "profit" if setting == "rn" else "pt_value",
                "loss_aversion": list(lambdas) if lambdas is not None else None}


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _convert(value, template, path):
    if is_dataclass(template):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected mapping")
        expected = {f.name for f in fields(template)}
        if set(value) != expected:
            raise ConfigError(f"{path}: missing {sorted(expected-set(value))}; unknown {sorted(set(value)-expected)}")
        return type(template)(**{f.name: _convert(value[f.name], getattr(template, f.name), f"{path}.{f.name}")
                                 for f in fields(template)})
    if isinstance(template, tuple):
        if not isinstance(value, (list, tuple)) or len(value) != len(template):
            raise ConfigError(f"{path}: expected {len(template)} entries")
        return tuple(_convert(v, t, f"{path}[{i}]") for i, (v, t) in enumerate(zip(value, template)))
    if type(template) is float:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ConfigError(f"{path}: expected finite number")
        return float(value)
    if type(value) is not type(template):
        raise ConfigError(f"{path}: expected {type(template).__name__}")
    return value


def _require(condition, message):
    if not condition:
        raise ConfigError(message)


def _seed(value, path):
    _require(type(value) is int and 0 <= value < 2**32, f"{path}: expected uint32 seed")


def validate(config):
    c, b, l, s = config, config.behavior, config.learner, config.scenarios
    _require(c.schema_version == 1 and c.name.strip(), "Invalid schema version/name")
    _require(c.agent_ids == ("A", "B", "C") and c.periods == 6 and c.dt_hours == 1,
             "MVP requires A/B/C and six one-hour periods")
    _require(0 <= c.market.grid_sell < c.market.grid_buy, "Require 0 <= grid_sell < grid_buy")
    _require(c.market.grid_sell <= b.reference_price <= c.market.grid_buy, "Reference outside tariff spread")
    _require(0 < b.gain_curvature <= 1 and 0 < b.loss_curvature <= 1 and b.money_scale > 0,
             "Invalid curvature or money scale")
    _require(all(x > 0 for x in b.homogeneous_lambdas + b.heterogeneous_lambdas), "Lambdas must be positive")
    mean = math.fsum(b.heterogeneous_lambdas) / 3
    _require(all(abs(x-mean) < 1e-12 for x in b.homogeneous_lambdas), "HOM must match HET's mean")
    _require(c.profiles.pv_periods == ((1, 4), (2, 5), (3, 6)), "Use the declared rotating PV periods")
    _require(0 < s.noise_low < s.noise_high and c.profiles.demand_kwh > 0,
             "Invalid noise/demand bounds")
    _require(c.profiles.pv_kwh*s.noise_low > c.profiles.demand_kwh*s.noise_high,
             "PV must preserve the intended seller role even at noise bounds")
    scenario_seeds = [s.train_seed, s.validation_seed, s.test_seed, s.fixture_seed]
    for seed in scenario_seeds + list(c.evaluation.training_seeds) + [c.evaluation.assignment_check_seed]:
        _seed(seed, "seed")
    _require(len(set(scenario_seeds)) == 4, "Scenario split/fixture seeds must be distinct")
    _require(all(n > 0 for n in (s.train_episodes, s.validation_episodes, s.test_episodes)), "Empty split")
    _require(len(set(c.evaluation.training_seeds)) == 3, "Training seeds must be distinct")
    _require(c.evaluation.assignment_check_seed in c.evaluation.training_seeds, "Assignment seed not in training seeds")
    _require(all(sorted(row) == sorted(b.heterogeneous_lambdas) for row in c.evaluation.cyclic_assignments),
             "Assignment checks must preserve the HET population")
    _require(l.gamma == 1 and l.updates_per_agent_step == 1, "Use undiscounted, one-update-per-step MVP")
    _require(all(x > 0 for x in l.hidden_sizes) and l.actor_lr > 0 and l.critic_lr > 0 and l.gradient_cap > 0,
             "Invalid network/optimizer settings")
    _require(0 < l.batch_size <= l.warmup_steps <= l.replay_capacity and l.training_episodes > 0,
             "Invalid replay/batch/warmup/budget")
    _require(0 < l.target_rate <= 1 and 0 < l.exploration_decay_fraction <= 1
             and 0 <= l.exploration_end <= l.exploration_start, "Invalid target/exploration settings")
    _require(c.reproducibility.device == "cpu" and c.reproducibility.deterministic
             and c.reproducibility.threads > 0, "Use deterministic CPU execution")
    return c


def load_config(path="configs/mvp.yaml"):
    try:
        raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
        return validate(_convert(raw, MVPConfig(), "config"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML: {exc}") from exc
