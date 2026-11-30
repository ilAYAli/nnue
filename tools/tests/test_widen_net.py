import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import enyo_net_v1 as v1  # noqa: E402
import widen_net  # noqa: E402


def small_net(rng, stacks=2, hidden=8, f0=6, f1=3):
    arrays = {
        "fc0_biases": rng.integers(-500, 500, (stacks, f0)).astype(np.int32),
        "fc0_weights": rng.integers(-127, 128, (stacks, f0, hidden)).astype(np.int8),
        "fc1_biases": rng.integers(-500, 500, (stacks, f1)).astype(np.int32),
        "fc1_weights": rng.integers(-127, 128, (stacks, f1, 2 * f0)).astype(np.int8),
        "fc2_bias": rng.integers(-500, 500, (stacks, 1)).astype(np.int32),
        "fc2_weights": rng.integers(-127, 128, (stacks, 2 * f0 + 2 * f1)).astype(np.int8),
    }
    layout = {"stacks": stacks, "hidden": hidden, "fc0_out": f0, "fc1_out": f1}
    return v1.NetV1(v1.LAYER_STACKS, 0, 0, {}, arrays, layout)


def forward(net, x, stack):
    """The engine's stack shape in integers: fc1 reads [sqr(fc0), crelu(fc0)],
    fc2 reads that and [sqr(fc1), crelu(fc1)], and the passthrough pair
    fc0[-2] - fc0[-1] is added to the output."""
    a = {k: v[stack].astype(np.int64) for k, v in net.arrays.items()}
    y = a["fc0_biases"] + a["fc0_weights"] @ x
    z = np.concatenate([np.clip(y, 0, 127) ** 2 >> 7, np.clip(y, 0, 127)])
    h = a["fc1_biases"] + a["fc1_weights"] @ z
    z2 = np.concatenate([z, np.clip(h, 0, 127) ** 2 >> 7, np.clip(h, 0, 127)])
    return int(a["fc2_bias"][0] + a["fc2_weights"] @ z2 + y[-2] - y[-1])


def test_fc0_map_keeps_outputs_and_moves_the_passthrough_pair_to_the_end():
    src, new = widen_net.fc0_map(6, 10)
    assert src.tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
    assert new.tolist() == [False] * 4 + [True] * 4 + [False] * 2
    src, new = widen_net.fc0_map(32, 64)
    assert src[:30].tolist() == list(range(30)) and src[62:].tolist() == [30, 31]
    assert src[30:62].tolist() == [i % 30 for i in range(32)] and new.sum() == 32


def test_widened_fc0_evaluates_as_its_source():
    rng = np.random.default_rng(7)
    net = small_net(rng)
    wide = widen_net.widen_fc0(net, 14, seed=1)
    assert wide.layout["fc0_out"] == 14
    for name, dtype, shape in v1.stack_sections(wide.layout):
        assert wide.arrays[name].shape == (2,) + shape and wide.arrays[name].dtype == dtype, name
    for _ in range(50):
        x = rng.integers(0, 128, 8)
        for stack in range(2):
            assert forward(wide, x, stack) == forward(net, x, stack)
