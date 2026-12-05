#!/usr/bin/env python3
"""Split a phase net's 8 layer stacks into the 16 fine-phase stacks of
bucket_scheme 2, as the initialisation of an architecture-32 training.

Each fine stack is a copy of the phase stack whose phases it lies in, and the
PSQT buckets stay the phase scheme's, so the target evaluates exactly as its
source until training moves the copies apart.

usage: split_stacks.py SOURCE TARGET [--architecture 32] [--name NAME]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enyo_net_v1 as v1  # noqa: E402

BUCKET_SCHEME_PHASE = 1
# The phase stack each fine stack starts from: stack s covers phase s for
# s <= 10, phases 11-12 for s = 11, then three phases each from 13 on.
FINE_STACK_SOURCE = (0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 7)


def split(net: v1.NetV1) -> v1.NetV1:
    layout = net.layout
    if layout["bucket_scheme"] != BUCKET_SCHEME_PHASE or layout["stacks"] != 8:
        raise SystemExit(f"source must be a phase net with 8 stacks, got bucket_scheme "
                         f"{layout['bucket_scheme']} with {layout['stacks']} stacks")
    source = np.array(FINE_STACK_SOURCE)
    stack_names = {name for name, _, _ in v1.stack_sections(layout)}
    arrays = {name: (values[source].copy() if name in stack_names else values)
              for name, values in net.arrays.items()}
    fine = dict(layout, stacks=len(FINE_STACK_SOURCE), bucket_scheme=v1.BUCKET_SCHEME_PHASE_FINE)
    v1.check_layout(fine)
    return v1.NetV1(net.architecture, net.int_l1_shift, net.int_l2_shift, dict(net.metadata), arrays, fine)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("--architecture", type=int, default=32, help="the split net's architecture number")
    ap.add_argument("--name")
    args = ap.parse_args()
    net = v1.parse(Path(args.source).read_bytes(), args.source)
    fine = split(net)
    fine.metadata["name"] = args.name or Path(args.target).stem
    fine.architecture = args.architecture
    v1.write(args.target, fine)
    print(f"wrote {args.target}: stacks {net.layout['stacks']} -> {fine.layout['stacks']}, "
          f"bucket_scheme {net.layout['bucket_scheme']} -> {fine.layout['bucket_scheme']}, {fine.metadata}")


if __name__ == "__main__":
    main()
