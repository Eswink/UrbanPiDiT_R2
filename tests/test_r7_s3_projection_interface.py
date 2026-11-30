"""The physics-placement round's freeze-time interface contract.

These pins live apart from ``test_r7_s3_projection.py`` because they test the round's *wiring* --
driver-to-wrapper names, brief-to-driver budgets, the frozen device block, the frozen channel
order -- rather than the projection operator or the verdict logic. Each records a failure that
actually happened: the round reached ``r7_round.py freeze`` or ``stage prepare`` before anything
noticed, because the sibling rounds pin this interface and this round did not.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import r7_s3_projection_protocol as proto


def require_store(what: str) -> dict:
    """The store's real constants, or a skip with a named reason on a bare checkout.

    CI has no ``outputs/`` directory. The assertion is never relaxed: it runs in full wherever
    the store is present, and where it is absent the skip names the missing artifact rather than
    letting a printed message stand in for a pass.
    """
    store = Path(proto.STORE)
    if not store.exists():
        pytest.skip(f"{what} reads {store}, an untracked outputs/ artifact a bare checkout does "
                    f"not carry; the assertion is not relaxed and runs wherever it is present")
    return proto.store_constants()


def test_the_driver_exposes_the_interface_the_stage_wrapper_requires():
    """``r7_round_stages.load_driver`` refuses a driver missing any of these names.

    Failed for real: the driver re-exported ``SEEDS``/``PER_SEED_SECONDS`` but not the budget
    constants, so ``r7_round.py freeze`` refused the round before any GPU second was spent.
    """
    from scripts import study_r7_s3_projection as driver

    for name in ("freeze", "SEEDS", "PER_SEED_SECONDS", "PLANNED_SECONDS", "HARD_CAP_SECONDS"):
        assert hasattr(driver, name), name
    assert callable(driver.freeze)          # a delegating wrapper here, not an alias
    assert tuple(driver.SEEDS) == (41, 42, 43)


def test_the_brief_and_the_freeze_block_agree_with_the_driver():
    """The round-spec budget and the device block must both be freezable as written.

    Two real failures sharing a cause -- written against an older interface. A spec declaring one
    hard cap while the driver enforces another describes two rounds. And ``protocol_fields`` takes
    ``single_uuid`` with no default, so a ``"dual"`` mode with no card raises ``TypeError``.
    """
    from scripts import study_r7_s3_projection as driver
    from training import r7_device_selection as devices

    spec = json.loads(Path(ROOT, "docs/goals/s3-physics-placement.md").read_text(encoding="utf-8")
                      .split("<!-- round-spec: ", 1)[1].split(" -->", 1)[0])
    assert spec["driver"] == "scripts/study_r7_s3_projection.py"
    assert (spec["planned_seconds"], spec["hard_cap_seconds"]) \
        == (driver.PLANNED_SECONDS, driver.HARD_CAP_SECONDS)
    assert proto.DEVICE_MODE in devices.MODES
    assert proto.GPU_UUID in devices.frozen_uuids(
        devices.protocol_fields(proto.DEVICE_MODE, single_uuid=proto.GPU_UUID))


def test_the_frozen_protocol_carries_the_channel_order():
    """Three consumers read ``body["channel_order"]``; the protocol must freeze it.

    Failed for real: ``stage prepare`` raised ``KeyError: 'channel_order'`` inside
    ``projection_for`` after the attempt directory was frozen. The driver, the readings assembly
    and the verdict all address cells by channel name, so the order is protocol state, not
    something a consumer may re-derive from a store that could have moved after freeze.
    """
    constants = require_store("the frozen channel order")
    frozen = proto._frozen_constants()
    assert frozen["channel_order"] == constants["channels"]
    assert set(frozen["families"]["physical-pathway-inputs"]["channels"]) \
        <= set(frozen["channel_order"])


def test_the_worker_addresses_the_declared_card_by_index_not_by_uuid():
    """``select_device`` takes a torch device string; a UUID raises at CUDA init.

    Failed for real at ``stage prepare``: the driver passed ``devices.assigned_uuid(body)``
    straight to ``select_device``/``device_name``, so the worker raised
    ``RuntimeError: Invalid device string: 'GPU-408ad137-...'``. The working rounds pin the
    UUID through ``CUDA_VISIBLE_DEVICES`` and then address ``cuda:0``, where index 0 *is* the
    pinned card because it is the only visible one.
    """
    from scripts import study_r7_s3_projection as driver

    source = Path(driver.__file__).read_text(encoding="utf-8")
    assert "select_device(devices.assigned_uuid" not in source
    assert "device_name=devices.assigned_uuid" not in source
    assert "def declared_device(" in source
