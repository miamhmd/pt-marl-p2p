"""Deterministic PT value-component rewards; preferences never enter settlement."""

from dataclasses import asdict, dataclass
import csv
from pathlib import Path

import numpy as np


def _numeric(value):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError("Expected finite real numbers")
    return raw.astype(np.float64)


def reference_cash(quantities, reference_price=.20):
    price = _numeric(reference_price)
    if price.ndim or price < 0:
        raise ValueError("Reference price must be a nonnegative scalar")
    return -float(price)*_numeric(quantities)


def pt_value(x, loss_aversion, gain_curvature=.88, loss_curvature=.88):
    """Elementwise value of dimensionless deviations, with exact v(0)=0."""
    alpha, beta = _numeric(gain_curvature), _numeric(loss_curvature)
    if alpha.ndim or beta.ndim or not (0 < alpha <= 1 and 0 < beta <= 1):
        raise ValueError("Curvatures must be scalars in (0,1]")
    x, lam = np.broadcast_arrays(_numeric(x), _numeric(loss_aversion))
    if np.any(lam <= 0):
        raise ValueError("Loss aversion must be positive")
    result = np.zeros(x.shape, dtype=np.float64)
    gain, loss = x > 0, x < 0
    result[gain] = x[gain]**float(alpha)
    result[loss] = -lam[loss]*(-x[loss])**float(beta)
    if not np.isfinite(result).all():
        raise ValueError("PT value overflow")
    return result


@dataclass(frozen=True)
class RewardSpec:
    """Fixed for an entire run. Nonstandard overrides are for equivalence tests."""

    setting: str
    loss_aversion: tuple | None
    reference_price: float = .20
    money_scale: float = 1.
    gain_curvature: float = .88
    loss_curvature: float = .88

    def __post_init__(self):
        if self.setting not in ("rn", "hom", "het"):
            raise ValueError("Unknown behavioral setting")
        if self.setting == "rn":
            if self.loss_aversion is not None:
                raise ValueError("RN has no native PT loss aversion")
        else:
            lam = _numeric(self.loss_aversion)
            if lam.shape != (3,) or np.any(lam <= 0):
                raise ValueError("Expected three positive loss-aversion parameters")
            if self.setting == "hom" and not np.all(lam == lam[0]):
                raise ValueError("Homogeneous preferences must be identical")
            object.__setattr__(self, "loss_aversion", tuple(map(float, lam)))
        reference_cash([0], self.reference_price)
        scale = _numeric(self.money_scale)
        if scale.ndim or scale <= 0:
            raise ValueError("Money scale must be a positive scalar")
        pt_value(0., 1., self.gain_curvature, self.loss_curvature)

    @classmethod
    def from_config(cls, config, setting="rn"):
        b = config.behavior
        lambdas = {"rn": None, "hom": b.homogeneous_lambdas, "het": b.heterogeneous_lambdas}
        if setting not in lambdas:
            raise ValueError("Unknown behavioral setting")
        return cls(setting, lambdas[setting], b.reference_price, b.money_scale,
                   b.gain_curvature, b.loss_curvature)

    def to_dict(self):
        return {**asdict(self), "loss_aversion": list(self.loss_aversion) if self.loss_aversion else None}

    @classmethod
    def from_dict(cls, value):
        return cls(**value)

    def evaluate(self, cash, quantities):
        cash, quantities = _numeric(cash), _numeric(quantities)
        if cash.shape != quantities.shape or cash.ndim == 0 or cash.shape[-1] != 3:
            raise ValueError("Cash and quantities must have the same shape [...,3]")
        reference = reference_cash(quantities, self.reference_price)
        x = (cash-reference)/self.money_scale
        native = None if self.setting == "rn" else pt_value(
            x, self.loss_aversion, self.gain_curvature, self.loss_curvature)
        rewards = (cash if native is None else native).astype(np.float32)
        if not np.isfinite(rewards).all():
            raise ValueError("Non-finite float32 learning reward")
        return {"cash": cash, "reference": reference, "x": x,
                "native_pt_value": native, "learning_reward": rewards}


def resolve_reward_spec(config, setting=None, reward_spec=None):
    if reward_spec is not None:
        if not isinstance(reward_spec, RewardSpec) or (setting is not None and setting != reward_spec.setting):
            raise ValueError("Setting and reward profile mismatch")
        return reward_spec
    return RewardSpec.from_config(config, setting or "rn")


def exposure(x, agent_ids):
    """Tolerance labels near-zero exposure only; the actual reward is never clipped."""
    values = _numeric(x).reshape(-1, 3)
    return {agent: {"count": len(values), "gains": int(np.sum(values[:, i] > 1e-12)),
                    "losses": int(np.sum(values[:, i] < -1e-12)),
                    "zero": int(np.sum(np.abs(values[:, i]) <= 1e-12)),
                    "min_x": float(values[:, i].min()), "max_x": float(values[:, i].max())}
            for i, agent in enumerate(agent_ids)} if len(values) else {}


def score_outcomes(config, cash, quantities, native_spec):
    """Rescore a fixed monetary ledger without invoking the market or any RNG."""
    native = native_spec.evaluate(cash, quantities)
    common = {}
    for setting in ("hom", "het"):
        values = RewardSpec.from_config(config, setting).evaluate(cash, quantities)["native_pt_value"]
        by_agent = dict(zip(config.agent_ids, map(float, values.sum(axis=0))))
        common[setting] = {"by_agent": by_agent, "total": float(values.sum())}
    return {"learning_return": dict(zip(config.agent_ids, map(float, native["learning_reward"].sum(axis=0, dtype=np.float64)))),
            "native_pt_utility": None if native["native_pt_value"] is None else
                dict(zip(config.agent_ids, map(float, native["native_pt_value"].sum(axis=0)))),
            "common_pt_utility": common, "exposure": exposure(native["x"], config.agent_ids)}


def export_reward_audit(learner, destination):
    """Export chronological retained replay; complete for the 12k-step MVP budget."""
    replay, spec = learner.replay, learner.reward_spec
    slots = (np.arange(replay.size) if replay.size < replay.capacity else
             np.r_[np.arange(replay.position, replay.capacity), np.arange(replay.position)])
    result = spec.evaluate(replay.arrays["cash"][slots], replay.arrays["quantities"][slots])
    if not np.array_equal(result["learning_reward"], replay.arrays["rewards"][slots]):
        raise ValueError("Replay reward/profile mismatch")
    first_step = learner.joint_steps-replay.size+1
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["joint_step", "episode", "scenario_id", "period", "agent_id",
                                "pi", "R", "x", "lambda", "native_pt_value", "r_learning"])
        writer.writeheader()
        for n, slot in enumerate(slots):
            for i, agent in enumerate(learner.config.agent_ids):
                writer.writerow({"joint_step": first_step+n, "episode": (first_step+n-1)//learner.config.periods+1,
                    "scenario_id": replay.scenario_ids[slot], "period": replay.arrays["period"][slot], "agent_id": agent,
                    "pi": result["cash"][n, i], "R": result["reference"][n, i], "x": result["x"][n, i],
                    "lambda": "" if spec.loss_aversion is None else spec.loss_aversion[i],
                    "native_pt_value": "" if result["native_pt_value"] is None else result["native_pt_value"][n, i],
                    "r_learning": replay.arrays["rewards"][slot, i]})
    return {"retained_joint_steps": replay.size, "complete_training_history": replay.size == learner.joint_steps,
            "first_joint_step": first_step if replay.size else None, "last_joint_step": learner.joint_steps,
            "exposure": exposure(result["x"], learner.config.agent_ids)}
