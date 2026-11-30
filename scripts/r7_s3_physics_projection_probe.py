"""Phase 0: measure whether the geopotential ordering constraint is ever violated.

This is the cheapest decisive measurement in the round and it gates everything else. Two
constraints survived the repository's own evidence: ``z250 >= z500 >= z850`` and non-negative
specific humidity. The humidity one is already known to be inert (the C1 preflight measured a
negative fraction of exactly 0.0). The geopotential ordering, by contrast, **has never been measured
anywhere in this repository** -- there is no violation count, no assertion, and no check code.

That absence is the reason this script exists. A projection that no forecast ever violates is a
no-op, and a no-op costs 86 GPU-hours of three-arm training to discover. This measurement costs about
two, and it converts the bet into a known answer:

* every arm and lead below :data:`INERT_THRESHOLD` -> the projection is inert; the round stops and
  records ``negative-projection-inert``. "The model never violates geopotential monotonicity" is
  itself a reportable mechanism fact.
* anything at or above it -> phase 1 opens.

**Physical units are not optional here.** The store's own normalisation reverses the ordering.
Measured on 200 frames x 4,225 cells with the real constants: in physical units ``z850 < z500``
holds on every cell, because the per-channel ranges do not overlap (``max(z850) = 16299.25 <
min(z500) = 49030.81 < min(z250) = 93040.81``). In normalised units 93.05 percent of cells invert the
bottom pair and 33.12 percent invert the top pair, because the three channels sit at
``+0.1404 / -1.0758 / -1.0746`` sigma from their own means -- the normalised std/mean ratios are
3.0, 2.3 and 2.8 percent, close to each other rather than ordered like the means. Counting violations
in normalised units would therefore report a near-100 percent rate that is an artefact of the
normalisation, and projecting there would move almost every column the wrong way. Everything below
converts first.

    python scripts/r7_s3_physics_projection_probe.py --dry-check
    python scripts/r7_s3_physics_projection_probe.py --out outputs/<stem>_probe.json
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: Below this offending fraction on every arm and lead, the projection cannot change a forecast and
#: the round stops. 0.1 percent is one column in a thousand: small enough that a genuinely violated
#: constraint still clears it, large enough that a handful of numerically marginal columns does not
#: trigger a 86 GPU-hour round.
INERT_THRESHOLD = 0.001

#: The three geopotential levels, bottom to top, and the two humidity channels.
HEIGHT = ("z850", "z500", "z250")
HUMIDITY = ("q850", "q500")


def _store_constants(store: Path) -> dict:
    """The store's channel order plus its ``mean``/``std`` normalisation arrays.

    Read from the store itself rather than hard-coded, so a rebuilt store cannot silently change
    which channel index is projected.
    """
    import numpy as np
    import zarr

    root = zarr.open_group(str(store), mode="r")
    channels = [str(name) for name in root.attrs["channels"]]
    mean = np.asarray(root["normalization_mean"][:], dtype=np.float64)
    std = np.asarray(root["normalization_std"][:], dtype=np.float64)
    if mean.shape != (len(channels),) or std.shape != (len(channels),):
        raise RuntimeError(f"normalisation must have {len(channels)} entries")
    return {"channels": channels, "mean": mean.tolist(), "std": std.tolist()}


def measure_batch(physical, channels) -> dict:
    """Per-pair order violations plus the humidity count, for one physical-space batch.

    ``physical`` is ``[B,C,H,W]`` in physical units and ``channels`` names its second axis.
    """
    import torch

    if physical.ndim != 4:
        raise ValueError(f"expected [B,C,H,W], got {tuple(physical.shape)}")
    names = list(channels)
    if physical.shape[1] != len(names):
        raise ValueError(f"{physical.shape[1]} channels on the tensor, {len(names)} names")
    index = {name: position for position, name in enumerate(names)}
    missing = [name for name in HEIGHT + HUMIDITY if name not in index]
    if missing:
        raise RuntimeError(f"the store does not carry {missing}")
    z850 = physical[:, index["z850"]]
    z500 = physical[:, index["z500"]]
    z250 = physical[:, index["z250"]]
    pair_bc = int((z850 > z500).sum())
    pair_ct = int((z500 > z250).sum())
    joint = int(((z850 > z500) | (z500 > z250)).sum())
    columns = int(z850.numel())
    negatives = {name: int((physical[:, index[name]] < 0).sum()) for name in HUMIDITY}
    return {
        "n_columns": columns,
        "z850_gt_z500": pair_bc, "z500_gt_z250": pair_ct, "any_violation": joint,
        "any_violation_fraction": joint / columns if columns else None,
        "negative_humidity": negatives,
        "negative_humidity_fraction": {
            name: (count / columns if columns else None) for name, count in negatives.items()},
    }


def magnitude(physical, channels) -> dict:
    """How far past the bound the worst violating column sits, in physical units.

    A projection that fixes a violation of 1e-6 m**2 s**-2 is noise; one that fixes 5e3 is a real
    correction. The decision gate uses the fraction, but the evidence page must show the size, or a
    "0.09% violated" reading could be reported as if it mattered.
    """
    import torch

    names = list(channels)
    index = {name: position for position, name in enumerate(names)}
    z850 = physical[:, index["z850"]]
    z500 = physical[:, index["z500"]]
    z250 = physical[:, index["z250"]]
    overshoot_bc = (z850 - z500).clamp_min(0.0)
    overshoot_ct = (z500 - z250).clamp_min(0.0)
    both = torch.maximum(overshoot_bc, overshoot_ct)
    nonzero = both[both > 0]
    return {
        "max_overshoot": float(both.max()) if both.numel() else 0.0,
        "p99_overshoot": (float(nonzero.quantile(0.99)) if nonzero.numel() else 0.0),
        "median_overshoot": (float(nonzero.median()) if nonzero.numel() else 0.0),
        "unit": "m**2 s**-2",
    }


def decide(per_arm: dict, *, threshold: float = INERT_THRESHOLD) -> dict:
    """The frozen decision gate: inert on every arm and lead, or open the round.

    Deliberately a pure function over the already-measured numbers, so a test can drive it with
    synthetic readings and pin both branches without a GPU.
    """
    worst = 0.0
    where = None
    for arm, leads in per_arm.items():
        for lead, entry in leads.items():
            fraction = entry.get("any_violation_fraction")
            if fraction is None:
                continue
            if fraction > worst:
                worst = float(fraction)
                where = f"{arm}/{lead}h"
    inert = worst < threshold
    return {
        "worst_violation_fraction": worst,
        "worst_at": where,
        "threshold": threshold,
        "verdict": "negative-projection-inert" if inert else "open-phase-1",
        "projection_is_inert": bool(inert),
        "rule": ("a projection no forecast ever violates is a no-op; below the threshold the round "
                 "stops and records the measurement as a mechanism fact rather than spending "
                 "86 GPU-hours to discover that three arms tie"),
    }


def dry_check() -> dict:
    """Assemble everything the measurement needs, without a forward pass.

    Proves the plumbing: the store is readable, the channel order matches the pinned one, and the
    projection can be built from the store's own constants. This is the gate to run before booking
    GPU time, in the same spirit as the sibling round's ``--preflight-only``.
    """
    from scripts.r7_s3_physics_projection import EXPECTED_CHANNELS, build

    store = ROOT / "outputs/r7_s3_fy_multiyear_20261023_attempt01/store/cache.zarr"
    if not Path(store).exists():
        return {"ready": False, "reason": f"the registered store is absent: {store}"}
    constants = _store_constants(Path(store))
    if tuple(constants["channels"]) != EXPECTED_CHANNELS:
        return {"ready": False,
                "reason": f"store channel order {constants['channels']} is not the pinned "
                          f"{list(EXPECTED_CHANNELS)}"}
    projection = build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})
    import torch
    field = torch.zeros(2, len(constants["channels"]), 4, 4, dtype=torch.float64)
    projected = projection(field)
    return {
        "ready": True,
        "store": str(store),
        "n_channels": len(constants["channels"]),
        "geopotential_indices": projection.height_indices,
        "humidity_indices": projection.humidity_indices,
        "round_trip_identity_on_zero": bool(torch.equal(projected, field)),
        "threshold": INERT_THRESHOLD,
        "rule": ("this is a plumbing check, not a measurement: it touches no forecast and no "
                 "validation case"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-check", action="store_true",
                        help="verify the store, channel order and projection without a forward pass")
    parser.add_argument("--out", type=Path, help="write the measurement here")
    arguments = parser.parse_args(argv)
    from scripts.r7_m3_offline import deny_network
    deny_network()
    if arguments.dry_check or arguments.out is None:
        report = dry_check()
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 1
    raise SystemExit(
        "the full measurement needs the migrated checkpoints and a forward pass; run it through "
        "the round driver once phase 0 is staged (see docs/goals/s3-physics-placement.md)")


if __name__ == "__main__":
    raise SystemExit(main())
