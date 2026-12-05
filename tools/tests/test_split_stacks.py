import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import enyo_net_v1 as v1  # noqa: E402
import split_stacks  # noqa: E402


def phase_net(rng, stacks=8, hidden=1024, f0=32, f1=32):
    arrays = {
        "fc0_biases": rng.integers(-500, 500, (stacks, f0)).astype(np.int32),
        "fc0_weights": rng.integers(-127, 128, (stacks, f0, hidden)).astype(np.int8),
        "fc1_biases": rng.integers(-500, 500, (stacks, f1)).astype(np.int32),
        "fc1_weights": rng.integers(-127, 128, (stacks, f1, 2 * f0)).astype(np.int8),
        "fc2_bias": rng.integers(-500, 500, (stacks, 1)).astype(np.int32),
        "fc2_weights": rng.integers(-127, 128, (stacks, 2 * f0 + 2 * f1)).astype(np.int8),
        "psqt": rng.integers(-500, 500, (16, 8)).astype(np.int32),
    }
    layout = dict(v1.SUPPORTED_LAYOUT, bucket_scheme=1, stacks=stacks, hidden=hidden)
    return v1.NetV1(29, 0, 0, {"name": "src"}, arrays, layout)


def fine_stack(phase):
    if phase <= 10:
        return phase
    return 11 if phase <= 12 else 12 + (phase - 13) // 3


def test_every_phase_reads_a_copy_of_its_phase_stack():
    net = phase_net(np.random.default_rng(3))
    fine = split_stacks.split(net)
    assert fine.layout["stacks"] == 16 and fine.layout["bucket_scheme"] == 2
    v1.check_layout(fine.layout)
    for phase in range(25):
        old, new = min(7, phase * 8 // 25), fine_stack(phase)
        assert split_stacks.FINE_STACK_SOURCE[new] == old, phase
        for name, _, _ in v1.stack_sections(fine.layout):
            assert np.array_equal(fine.arrays[name][new], net.arrays[name][old]), (phase, name)
    assert fine.arrays["psqt"] is net.arrays["psqt"]


def test_only_8_stack_phase_nets_split():
    net = phase_net(np.random.default_rng(3))
    net.layout["bucket_scheme"] = 0
    with pytest.raises(SystemExit):
        split_stacks.split(net)


def test_layout_ties_16_stacks_to_bucket_scheme_2():
    fine = dict(v1.SUPPORTED_LAYOUT, hidden=1280, bucket_scheme=2, stacks=16)
    v1.check_layout(fine)
    for bad in (dict(fine, stacks=8), dict(fine, bucket_scheme=1), dict(fine, bucket_scheme=0)):
        with pytest.raises(ValueError):
            v1.check_layout(bad)
