import random

import numpy as np
import pytest
import torch

from pt_marl.seeds import make_rng, seed_everything, seed_manifest, stream_seed


def test_streams_are_distinct_stable_and_independent():
    streams = seed_manifest(0)["streams"]
    assert len({v["seed"] for v in streams.values()}) == len(streams)
    exploration = make_rng(0, "exploration")
    reference = make_rng(0, "exploration")
    np.testing.assert_array_equal(exploration.normal(size=10), reference.normal(size=10))
    make_rng(0, "replay_sampling").random(1000)
    np.testing.assert_array_equal(exploration.normal(size=10), reference.normal(size=10))
    assert stream_seed(0, "network_init") != stream_seed(1, "network_init")
    with pytest.raises(ValueError):
        stream_seed(-1, "exploration")


def test_cpu_reference_seeding_resets_all_generators():
    seed_everything(0)
    first = (random.random(), np.random.random(), torch.rand(5))
    seed_everything(0)
    assert first[0] == random.random()
    assert first[1] == np.random.random()
    assert torch.equal(first[2], torch.rand(5))
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.get_num_threads() == 1
    assert torch.version.cuda is None
