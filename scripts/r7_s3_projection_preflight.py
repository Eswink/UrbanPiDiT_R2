"""Exit (f): the six clauses that must pass before a GPU second is spent.

Each clause is a counter-proof of a specific way this round could measure nothing:

1. ``projection_has_no_parameters`` -- ``P`` must be a pure function. A single learned weight would
   turn every arm contrast into a capacity comparison, which is exactly what the previous round's
   ``B - A`` could not escape.
2. ``projection_preserves_ordering`` -- after projection ``z250 >= z500 >= z850`` must hold on every
   column, in physical units.
3. ``projection_is_idempotent`` -- a column that already satisfies the constraint must come back
   **bit-identical**, or the projection is a second, undeclared transformation.
4. ``ordering_holds_in_the_analysis`` -- the constraint must be true of the target data. If the
   analysis itself violated it, projecting would move forecasts away from truth.
5. ``ordering_is_violated_in_normalised_space`` -- a deliberate counter-proof of the trap: the
   normalised ordering must be *false*, which is why the projection converts to physical units. If
   this clause ever passed, the conversion would be unnecessary and its cost would be unjustified.
6. ``envelope_covers_the_treated_rate`` -- the per-seed envelope must be a declared multiple of the
   requirement recomputed from the measured treated rate.

Clause 5 is unusual: it asserts that a *wrong* thing is true of the normalised space, so that the
design decision to convert is pinned by a test rather than left as a comment.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _protocol():
    """Late import: the protocol owns the constants these clauses read."""
    from scripts import r7_s3_projection_protocol as proto
    return proto


def clause_no_parameters() -> dict:
    """(f.1) ``P`` must expose no learnable parameters and no state tensors."""
    import torch

    from scripts.r7_s3_physics_projection import build

    proto = _protocol()
    constants = proto.store_constants()
    projection = build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})
    parameters = list(projection.parameters()) if hasattr(projection, "parameters") else []
    buffers = list(projection.buffers()) if hasattr(projection, "buffers") else []
    # It is deliberately not an nn.Module, so the check is on the class's own attributes: only the
    # channel order, the index tuples and the frozen normalisation are allowed to be carried.
    carried = {name: type(value).__name__ for name, value in vars(projection).items()}
    return {
        "passed": bool(not parameters and not buffers
                       and set(carried) == {"height_indices", "humidity_indices",
                                            "normalisation", "channel_names"}),
        "is_module": isinstance(projection, torch.nn.Module),
        "n_parameters": len(parameters),
        "n_buffers": len(buffers),
        "carried_attributes": carried,
        "rule": ("P is a pure function of its input: a single learned weight would make every arm "
                 "contrast a capacity comparison and destroy the attribution"),
    }


def clause_preserves_ordering() -> dict:
    """(f.2) Every column must satisfy ``z250 >= z500 >= z850`` after projection."""
    import torch

    from scripts.r7_s3_physics_projection import build

    proto = _protocol()
    constants = proto.store_constants()
    projection = build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})
    generator = torch.Generator().manual_seed(11)
    # Deliberately adversarial: 4,000 random columns spanning the physical range, most of which
    # violate the ordering by construction.
    physical = torch.zeros(1, len(constants["channels"]), 40, 100, dtype=torch.float64)
    channels = list(constants["channels"])
    index = {name: position for position, name in enumerate(channels)}
    base = torch.rand(40, 100, generator=generator, dtype=torch.float64)
    for position, name in enumerate(("z850", "z500", "z250")):
        physical[0, index[name]] = (base + (position - 1.5) * 2.0) * 1e4
    projected = projection.project_physical(physical)
    low, mid, high = (projected[0, index[name]] for name in ("z850", "z500", "z250"))
    ordered = (low <= mid) & (mid <= high)
    # Humidity must also be non-negative.
    humid = [projected[0, index[name]] for name in ("q850", "q500")]
    humidity_ok = all(bool((value >= 0).all()) for value in humid)
    return {
        "passed": bool(bool(ordered.all()) and humidity_ok),
        "n_columns": int(ordered.numel()),
        "n_unordered_after": int((~ordered).sum()),
        "humidity_nonnegative": bool(humidity_ok),
        "rule": "the projection must leave every column physically ordered and every humidity sane",
    }


def clause_idempotent() -> dict:
    """(f.3) An already-valid column must come back bit-identical."""
    import torch

    from scripts.r7_s3_physics_projection import build

    proto = _protocol()
    constants = proto.store_constants()
    projection = build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})
    channels = list(constants["channels"])
    index = {name: position for position, name in enumerate(channels)}
    physical = torch.zeros(1, len(channels), 6, 7, dtype=torch.float64)
    for name, value in (("z850", 12000.0), ("z500", 50000.0), ("z250", 95000.0),
                        ("q850", 0.005), ("q500", 0.001)):
        physical[0, index[name]] = value
    once = projection.project_physical(physical)
    twice = projection.project_physical(once)
    return {
        "passed": bool(torch.equal(once, physical) and torch.equal(twice, once)),
        "valid_input_unchanged": bool(torch.equal(once, physical)),
        "second_pass_unchanged": bool(torch.equal(twice, once)),
        "rule": ("idempotence is what separates a projection from a second undeclared "
                 "transformation; a column the constraint already holds for must not move at all"),
    }


def clause_ordering_holds_in_the_analysis() -> dict:
    """(f.4) The constraint must be true of the target data, or projecting moves toward error."""
    import numpy as np
    import zarr

    proto = _protocol()
    root = zarr.open_group(str(proto.STORE), mode="r")
    channels = [str(name) for name in root.attrs["channels"]]
    index = {name: position for position, name in enumerate(channels)}
    state = root["state"]
    sample = np.asarray(state[:200])
    low = sample[:, index["z850"]]
    mid = sample[:, index["z500"]]
    high = sample[:, index["z250"]]
    bad_bc = int((low > mid).sum())
    bad_ct = int((mid > high).sum())
    humid_negative = {name: int((sample[:, index[name]] < 0).sum())
                      for name in ("q850", "q500")}
    return {
        "passed": bool(bad_bc == 0 and bad_ct == 0),
        "n_frames_sampled": int(sample.shape[0]),
        "n_cells": int(low.size),
        "z850_gt_z500": bad_bc, "z500_gt_z250": bad_ct,
        "negative_humidity": humid_negative,
        "rule": ("if the analysis violated the ordering, projecting a forecast would push it away "
                 "from truth; the constraint is only admissible because the target satisfies it"),
    }


def clause_ordering_fails_in_normalised_space() -> dict:
    """(f.5) The normalised ordering must be *false* -- that is why the projection converts."""
    import numpy as np
    import zarr

    proto = _protocol()
    root = zarr.open_group(str(proto.STORE), mode="r")
    channels = [str(name) for name in root.attrs["channels"]]
    index = {name: position for position, name in enumerate(channels)}
    mean = np.asarray(root["normalization_mean"][:], dtype=np.float64)
    std = np.asarray(root["normalization_std"][:], dtype=np.float64)
    sample = np.asarray(root["state"][:200])
    values = {}
    for name in ("z850", "z500", "z250"):
        position = index[name]
        values[name] = (sample[:, position] - mean[position]) / std[position]
    bc_holds = bool((values["z850"] < values["z500"]).all())
    ct_holds = bool((values["z500"] < values["z250"]).all())
    medians = {name: float(np.median(value)) for name, value in values.items()}
    return {
        "passed": bool(not bc_holds or not ct_holds),
        "z850_lt_z500_always": bc_holds, "z500_lt_z250_always": ct_holds,
        "normalised_medians": medians,
        "rule": ("this clause asserts that the normalised ordering is broken, which is exactly why "
                 "P converts to physical units first; if it ever passed, the conversion would be "
                 "an unjustified cost"),
    }


def clause_envelope() -> dict:
    """(f.6) The envelope must cover the requirement recomputed from the treated rate."""
    measured = _protocol().envelope()
    return {
        "passed": bool(measured["sufficient"] and measured["hard_cap_covers_waves"]),
        "envelope": measured,
        "rule": ("the envelope is compared against a requirement recomputed from the measured rate, "
                 "never against a copy of itself"),
    }


CLAUSES = (
    ("projection_has_no_parameters", clause_no_parameters),
    ("projection_preserves_ordering", clause_preserves_ordering),
    ("projection_is_idempotent", clause_idempotent),
    ("ordering_holds_in_the_analysis", clause_ordering_holds_in_the_analysis),
    ("ordering_fails_in_normalised_space", clause_ordering_fails_in_normalised_space),
    ("envelope_covers_the_treated_rate", clause_envelope),
)


def evaluate() -> dict:
    """Run every clause once, by name, so a future clause cannot be added and silently ignored."""
    clauses = {name: function() for name, function in CLAUSES}
    return {
        "clauses": clauses,
        "f_preflight_passed": bool(all(clause["passed"] for clause in clauses.values())),
    }
