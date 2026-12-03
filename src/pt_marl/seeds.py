"""Stable named RNG streams; behavioral setting is deliberately not a seed input."""

import random
import numpy as np

STREAM_IDS = {
    "scenario_values": 11, "tie_orders": 12, "network_init": 21,
    "training_scenario_order": 22, "exploration": 23, "replay_sampling": 24,
    "python": 25, "numpy_global": 26,
}


def stream_seed(root_seed, name):
    if type(root_seed) is not int or not 0 <= root_seed < 2**32:
        raise ValueError("root_seed must be uint32")
    return int(np.random.SeedSequence([root_seed, STREAM_IDS[name]]).generate_state(1)[0])


def make_rng(root_seed, name):
    return np.random.Generator(np.random.PCG64(stream_seed(root_seed, name)))


def seed_manifest(root_seed):
    return {"root_seed": root_seed, "derivation": "SeedSequence([root, stream_id]) -> uint32; PCG64",
            "streams": {name: {"id": tag, "seed": stream_seed(root_seed, name)}
                        for name, tag in STREAM_IDS.items()}}


def seed_everything(root_seed, threads=1):
    """Reset CPU reference execution; independent Generators remain explicit."""
    import torch
    random.seed(stream_seed(root_seed, "python"))
    np.random.seed(stream_seed(root_seed, "numpy_global"))
    torch.manual_seed(stream_seed(root_seed, "network_init"))
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return seed_manifest(root_seed)
