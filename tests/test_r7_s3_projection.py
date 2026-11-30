"""Counter-proofs for the physics-placement round.

Every test here fails if a specific way of reading this round goes wrong. They are organised by the
defect they pin, and each docstring says which, because a test that only asserts a happy path would
stay green through the failures this repository has actually had.

The load-bearing ones:

* ``P`` must be parameter-free, so an arm contrast cannot be a capacity contrast;
* ``P`` must be **exactly inert** where the constraint already holds, or the round cannot tell a
  no-op from an effect -- this is the one that caught the normalisation round trip moving every
  column by an ULP;
* the channel axis must be ``dim=-3``, or a five-dimensional draft batch normalises on the wrong axis;
* the hard arm must project **every** draft, not just the forecast, because the loss reads the drafts;
* an untested arm is ``null``, never ``false`` and never ``true``.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import r7_s3_projection_protocol as proto
from scripts import r7_s3_projection_verdict as verdict
from scripts.r7_s3_physics_projection import build, isotonic_three


def require_store(what: str) -> dict:
    """The store's real constants, or a skip with a named reason on a bare checkout.

    CI has no ``outputs/`` directory at all. The synthetic tests below build their own fields and run
    everywhere; only the ones that must use the registered normalisation come through here. The
    assertion is never relaxed -- it runs in full wherever the store is present.
    """
    store = Path(proto.STORE)
    if not store.exists():
        pytest.skip(f"{what} reads {store}, an untracked outputs/ artifact a bare checkout does not "
                    f"carry; the assertion is not relaxed and runs wherever the store is present")
    return proto.store_constants()


def projection():
    constants = require_store("the projection's normalisation")
    return build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})


# -- 1-6: the operator itself -------------------------------------------------------------------

class TestOperator:
    """The six properties ``P`` must have, each with the failure it rules out."""

    def test_1_has_no_learnable_parameters(self):
        """A single learned weight would make every arm contrast a capacity comparison."""
        operator = projection()
        assert not isinstance(operator, torch.nn.Module)
        assert not hasattr(operator, "parameters")
        assert not hasattr(operator, "state_dict")
        carried = set(vars(operator))
        assert carried == {"height_indices", "humidity_indices", "normalisation", "channel_names"}

    def test_2_preserves_ordering_on_violating_columns(self):
        """After projection ``z250 >= z500 >= z850`` must hold on every column."""
        operator = projection()
        generator = torch.Generator().manual_seed(11)
        physical = torch.zeros(2, 17, 8, 9, dtype=torch.float64)
        base = torch.rand(2, 8, 9, generator=generator, dtype=torch.float64)
        # Adversarial: every level in the same band, so most columns violate.
        for offset, index in enumerate(operator.height_indices):
            physical[:, index] = (base * 3.0 + offset) * 1e4
        projected = operator.project_physical(physical)
        low = projected[:, operator.height_indices[0]]
        mid = projected[:, operator.height_indices[1]]
        high = projected[:, operator.height_indices[2]]
        assert bool(((low <= mid) & (mid <= high)).all())

    def test_3_is_idempotent_and_bit_identical_on_valid_columns(self):
        """A valid column must come back bit-identical, or ``P`` is a second transformation."""
        operator = projection()
        physical = torch.zeros(1, 17, 4, 5, dtype=torch.float64)
        for index, value in zip(operator.height_indices, (12_000.0, 50_000.0, 95_000.0)):
            physical[:, index] = value
        physical[:, operator.humidity_indices[0]] = 0.004
        physical[:, operator.humidity_indices[1]] = 0.001
        once = operator.project_physical(physical)
        twice = operator.project_physical(once)
        assert torch.equal(once, physical)
        assert torch.equal(twice, once)

    def test_4_projects_in_physical_space_not_normalised(self):
        """The registered store's own analysis reverses the bottom pair once normalised.

        This is measured, not argued. In physical units ``z850 < z500`` holds on **every** cell of
        the store, because the per-channel ranges do not overlap at all. In normalised units the
        same pair is inverted on essentially every cell, because ``z850`` sits at its own mean
        (+0.14 sigma) while ``z500`` sits more than a sigma below its own (-1.08 sigma). A projection
        applied in normalised space would therefore pull the wrong way, and the conversion to
        physical units is what makes the operator meaningful.
        """
        import numpy as np
        import zarr

        constants = require_store("the normalised-ordering measurement")
        operator = projection()
        root = zarr.open_group(str(proto.STORE), mode="r")
        sample = np.asarray(root["state"][:200])
        index = {name: position for position, name in enumerate(constants["channels"])}
        low = sample[:, index["z850"]]
        mid = sample[:, index["z500"]]
        assert bool((low < mid).all()), "the analysis must satisfy the ordering in physical units"
        normalised_low = (low - constants["mean"][index["z850"]]) / constants["std"][index["z850"]]
        normalised_mid = (mid - constants["mean"][index["z500"]]) / constants["std"][index["z500"]]
        inverted = float((normalised_low > normalised_mid).mean())
        # Measured on the registered store: 0.930480 of all cells invert this pair once normalised.
        # The threshold is a floor on the measurement, not a copy of it, so a store whose constants
        # moved far enough to change the conclusion fails here instead of passing silently.
        assert inverted > 0.90, (
            f"only {inverted:.4f} of the analysis inverts the bottom pair once normalised; the "
            f"conversion to physical units would be unjustified")


class TestRoundTrip:
    """Converting to physical units and back must not by itself move a valid field.

    ``to_normalised(to_physical(x))`` is *not* the identity in floating point. On the registered
    constants it differs on 1.8 percent of float32 and 51.5 percent of float64 values drawn from a
    wide standard-normal range -- tiny (about 1e-15) but nonzero, and nonzero is what matters: a
    whole-field round trip would make ``D`` differ from ``C`` by pure float noise on a projection
    that changed nothing, and the round's central counter-proof would be unpassable. This class
    exists because a mutation test showed the earlier version of it was vacuous: a fixture of round
    numbers happens to round-trip exactly, so removing the selector did not turn it red.
    """

    def test_the_round_trip_is_not_the_identity_on_a_wide_range(self):
        """The premise of the selector, measured rather than assumed."""
        operator = projection()
        generator = torch.Generator().manual_seed(99)
        normalised = torch.randn(200_000, 17, generator=generator) * 3.0
        normalised = normalised.T.reshape(17, 200, 1_000).unsqueeze(0)
        round_tripped = operator.normalisation.to_normalised(
            operator.normalisation.to_physical(normalised))
        differing = int((round_tripped != normalised).sum())
        assert differing > 0, (
            "the round trip was bit-identical on this range, so the selector cannot be tested; "
            "pick values whose conversion actually rounds")
        assert torch.allclose(round_tripped.double(), normalised.double(), rtol=0.0, atol=1e-9)

    def test_the_operator_is_still_exactly_inert_on_those_values(self):
        """And ``P`` must be bit-identical on valid values, because nothing there violates.

        This is the counter-proof the selector earns: the round trip is shown above to be lossy, so
        an operator that lacked the selector would return a perturbed field here and fail. The
        fixture keeps every humidity channel well inside its physical range and puts the geopotential
        levels where the ordering holds, so the only thing that can move the result is the round trip
        itself.
        """
        operator = projection()
        generator = torch.Generator().manual_seed(99)
        normalised = (torch.randn(200_000, 17, generator=generator) * 2.0)
        normalised = normalised.T.reshape(17, 200, 1_000).unsqueeze(0)
        physical = operator.normalisation.to_physical(normalised)
        # Supersede the humidity channels with values strictly inside their physical range; the
        # normalised values stay as drawn, so the round trip is still the lossy one measured above.
        for index in operator.humidity_indices:
            physical[:, index] = physical[:, index].abs() + 1e-3
        low, mid, high = (physical[:, index] for index in operator.height_indices)
        assert bool((low <= mid).all()) and bool((mid <= high).all())
        normalised = operator.normalisation.to_normalised(physical)
        round_tripped = operator.normalisation.to_normalised(
            operator.normalisation.to_physical(normalised))
        assert int((round_tripped != normalised).sum()) > 0, \
            "the round trip was lossless here, so this fixture cannot discriminate"
        assert torch.equal(operator(normalised), normalised)

    def test_5_is_differentiable_with_a_nonzero_gradient(self):
        """It sits inside the training graph, so gradients must flow through it."""
        operator = projection()
        physical = torch.zeros(1, 17, 3, 4, dtype=torch.float64)
        for index, value in zip(operator.height_indices, (60_000.0, 50_000.0, 95_000.0)):
            physical[:, index] = value
        field = operator.normalisation.to_normalised(physical).requires_grad_(True)
        operator(field).square().sum().backward()
        assert field.grad is not None
        assert bool(torch.isfinite(field.grad).all())
        assert bool((field.grad.abs() > 0).any())

    def test_6_humidity_threshold_is_minus_mean_over_std(self):
        """``clamp_min(0)`` in normalised space would add most of a sigma of moisture.

        The threshold is not zero: it is ``-mean/std``, measured at -1.282334 for ``q850`` and
        -0.923233 for ``q500`` on the registered store. A test on the constant rather than on a
        comment, because the wrong threshold produces a plausible-looking field.
        """
        constants = require_store("the humidity normalisation")
        operator = projection()
        index = {name: position for position, name in enumerate(constants["channels"])}
        for name, expected in (("q850", -1.282334), ("q500", -0.923233)):
            threshold = -constants["mean"][index[name]] / constants["std"][index[name]]
            assert threshold == pytest.approx(expected, abs=5e-7)
        # A column exactly at physical zero must be untouched, and one just below must be raised.
        physical = torch.zeros(1, 17, 2, 3, dtype=torch.float64)
        for position, value in zip(operator.height_indices, (12_000.0, 50_000.0, 95_000.0)):
            physical[:, position] = value
        physical[:, index["q850"]] = 0.0
        physical[:, index["q500"]] = 0.0
        normalised = operator.normalisation.to_normalised(physical)
        assert torch.equal(operator(normalised), normalised)
        physical[:, index["q850"]] = -0.001
        raised = operator.normalisation.to_physical(
            operator(operator.normalisation.to_normalised(physical)))
        assert float(raised[:, index["q850"]].min()) >= 0.0


class TestChannelAxis:
    """A five-dimensional draft batch must normalise on ``dim=-3``, not ``dim=1``.

    ``[B,K+1,C,H,W]`` and ``[B,C,H,W]`` both reach the operator. Writing the channel axis as
    ``shape[1]`` broadcasts over the draft axis for the five-dimensional case and applies the wrong
    channel's constants -- silently, because every shape still lines up.
    """

    def test_five_and_four_dimensional_inputs_agree_on_their_shared_slice(self):
        operator = projection()
        physical = torch.zeros(2, 4, 17, 3, 5, dtype=torch.float64)
        generator = torch.Generator().manual_seed(19)
        base = torch.rand(2, 4, 3, 5, generator=generator, dtype=torch.float64)
        for offset, position in enumerate(operator.height_indices):
            physical[:, :, position] = (12_000.0 + offset * 45_000.0) + base * 500.0
        physical[:, :, operator.humidity_indices[0]] = 0.004
        physical[:, :, operator.humidity_indices[1]] = 0.001
        batch = operator.normalisation.to_normalised(physical)
        single = operator(batch[0, 0])
        assert torch.equal(single, batch[0, 0])
        assert torch.equal(operator(batch), batch)


# -- 7-9: the inertness gate and the verdict's null discipline -----------------------------------

class TestInertness:
    """Phase 0's decision gate rests on this: inert must mean bit-identical, not approximately so."""

    def test_7_a_fully_valid_field_survives_the_round_trip_bit_identically(self):
        """The defect this pins: ``to_normalised(to_physical(x))`` is off by about one ULP.

        Feeding the whole field through that round trip moved every column even when nothing
        violated, which would have made ``D`` differ from ``C`` by pure float noise and turned the
        round's central counter-proof into a guaranteed failure.
        """
        operator = projection()
        physical = torch.zeros(1, 17, 7, 8, dtype=torch.float32)
        generator = torch.Generator().manual_seed(23)
        base = torch.rand(1, 7, 8, generator=generator)
        for offset, position in enumerate(operator.height_indices):
            physical[:, position] = (12_000.0 + offset * 45_000.0) + base * 500.0
        physical[:, operator.humidity_indices[0]] = 0.004
        physical[:, operator.humidity_indices[1]] = 0.001
        normalised = operator.normalisation.to_normalised(physical)
        assert torch.equal(operator(normalised), normalised)

    def test_7b_a_violating_field_is_changed(self):
        """The complement: the selector must not be a blanket no-op."""
        operator = projection()
        physical = torch.zeros(1, 17, 2, 2, dtype=torch.float64)
        for position, value in zip(operator.height_indices, (90_000.0, 50_000.0, 95_000.0)):
            physical[:, position] = value
        normalised = operator.normalisation.to_normalised(physical)
        assert not torch.equal(operator(normalised), normalised)

    def test_7c_inert_clause_is_null_while_activation_is_unmeasured(self):
        """An unmeasured activation is not a zero one, and must not be read as a pass."""
        report = verdict.evaluate({"arms": {"control": {"41": {}}}, "seeds": [41],
                                   "lead_hours": [6], "channel_order": ["t2m"]})
        assert report["clauses"]["inert"]["value"] is None


class TestNullDiscipline:
    """``None`` means untested. Collapsing it into ``False`` published the opposite of the truth."""

    def test_9_an_empty_reading_returns_null_for_every_clause(self):
        report = verdict.evaluate({})
        assert set(report["values"]) == {"primary_48h", "bonus_72h", "placement", "form",
                                         "components", "inert", "g1_g2_guard"}
        assert all(value is None for value in report["values"].values())
        assert report["verdict"] == "untested-no-arm-contrast"

    def test_9b_a_reading_with_no_leads_is_null_not_false(self):
        report = verdict.evaluate({"arms": {"control": {"41": {}}}, "seeds": [41],
                                   "lead_hours": [], "channel_order": ["t2m"]})
        assert report["values"]["primary_48h"] is None


# -- 10-12: the 48 h criterion's conjuncts ------------------------------------------------------

def _cell_rows(offset: float, *, sign: int = 1, n: int = 420, lead: int = 48,
               channel: str = "t500") -> dict:
    """A ``family_cells``-shaped table for one cell, with a per-case spread and per-seed means.

    ``family_cells`` returns ``{"keys", "deltas", "by_seed"}``: ``deltas`` is the seed-averaged
    per-case series the interval is built from, and ``by_seed`` holds each seed's own mean, which the
    sign rule reads. A fixture that omits ``by_seed`` would make every cell look non-concordant and
    every criterion report ``False`` for the wrong reason -- so both are produced here.

    ``n`` must clear the frozen ``minimum_family_cases`` of 400, or ``build_family`` returns
    ``insufficient-evidence`` and every clause becomes ``None`` instead of exercising its logic.
    The spread's period must also exceed ``block_length_cases`` (28), or the moving-block bootstrap
    sees a deterministic pattern inside every block.
    """
    keys = [f"{lead}h-{position:05d}" for position in range(n)]
    deltas = [sign * offset * (1.0 + 0.5 * ((position % 31) - 15) / 15.0) for position in range(n)]
    by_seed = {seed: sign * offset for seed in (41, 42, 43)}
    return {"cells": {f"{lead}h|{channel}": {"keys": keys, "deltas": deltas,
                                            "by_seed": by_seed}},
            "missing": []}


class TestPrimaryCriterion:
    """The 48 h rule has four conjuncts, and each has to be able to fail on its own."""

    def test_10_one_channel_alone_does_not_satisfy_the_criterion(self):
        """The rule requires the clearing cells to span at least two distinct channels."""
        import scripts.r7_s3_in_protocol_verdict as shared

        collected = _cell_rows(0.02)
        original = shared.family_cells
        try:
            shared.family_cells = lambda *a, **k: collected        # noqa: ARG005
            report = verdict.clause_lead(
                {}, [41, 42, 43], 48, ["t500", "t850"], "readout", "control", order=["t500", "t850"],
                floor=0.001, alpha=0.05, block_length=28, resamples=400, resample_seed=7)
        finally:
            shared.family_cells = original
        # One channel cleared, so the two-channel requirement is not met.
        assert report["clearing_channels"] == ["t500"]
        assert report["value"] is False

    def test_10b_two_channels_do_satisfy_it(self):
        import scripts.r7_s3_in_protocol_verdict as shared

        first = _cell_rows(0.02, channel="t500")
        second = _cell_rows(0.02, channel="t850")
        collected = {"cells": {**first["cells"], **second["cells"]}, "missing": []}
        original = shared.family_cells
        try:
            shared.family_cells = lambda *a, **k: collected        # noqa: ARG005
            report = verdict.clause_lead(
                {}, [41, 42, 43], 48, ["t500", "t850"], "readout", "control", order=["t500", "t850"],
                floor=0.001, alpha=0.05, block_length=28, resamples=400, resample_seed=7)
        finally:
            shared.family_cells = original
        assert report["clearing_channels"] == ["t500", "t850"]
        assert report["value"] is True

    def test_11_a_floor_below_the_declared_minimum_does_not_clear(self):
        """``Δskill = 0.0009`` is below the frozen floor of 0.001 and must not count."""
        import scripts.r7_s3_in_protocol_verdict as shared

        first = _cell_rows(0.0009, channel="t500")
        second = _cell_rows(0.0009, channel="t850")
        collected = {"cells": {**first["cells"], **second["cells"]}, "missing": []}
        original = shared.family_cells
        try:
            shared.family_cells = lambda *a, **k: collected        # noqa: ARG005
            report = verdict.clause_lead(
                {}, [41, 42, 43], 48, ["t500", "t850"], "readout", "control", order=["t500", "t850"],
                floor=0.001, alpha=0.05, block_length=28, resamples=400, resample_seed=7)
        finally:
            shared.family_cells = original
        assert report["n_clearing"] == 0
        assert report["value"] is False

    def test_12_the_penalty_arm_cannot_carry_the_primary_claim(self):
        """A soft penalty leaves the constraint violable at inference, so it cannot be the win.

        Driven through ``clause_primary``'s eligibility rule with the measured values pinned: even
        when all three arms clear, only ``readout`` and ``trained`` are eligible.
        """
        import scripts.r7_s3_in_protocol_verdict as shared

        rows = {name: _cell_rows(0.02, channel=name)["cells"]
                for name in ("t500", "t850")}
        collected = {"cells": {cell: row for table in rows.values() for cell, row in table.items()},
                     "missing": []}
        original = shared.family_cells
        try:
            shared.family_cells = lambda *a, **k: collected        # noqa: ARG005
            report = verdict.clause_primary(
                {}, [41, 42, 43], ["t500", "t850"], order=["t500", "t850"], floor=0.001,
                alpha=0.05, block_length=28, resamples=400, resample_seed=7)
        finally:
            shared.family_cells = original
        assert report["satisfied_by"] == [verdict.READOUT, verdict.TRAINED]
        assert verdict.PENALTY not in report["eligible_arms"]


# -- 13-15: the training path and the parent ----------------------------------------------------

class TestTrainingPath:
    """The hard arm must project the drafts, not the forecast: the loss reads ``drafts``."""

    def test_13_every_draft_is_projected(self):
        from training.r7_long_rollout import _DraftProjector

        operator = projection()
        drafts = torch.zeros(1, 5, 17, 2, 3, dtype=torch.float64)
        # z850 above z500 *in physical units*, which is what the operator must repair.
        for position, value in zip(operator.height_indices, (60_000.0, 50_000.0, 95_000.0)):
            drafts[:, :, position] = value
        normalised = operator.normalisation.to_normalised(drafts)
        forecast, projected = _DraftProjector(operator).apply(normalised[:, -1], normalised)
        restored = operator.normalisation.to_physical(projected)
        levels = restored[:, :, list(operator.height_indices), :, :]
        assert bool(((levels[:, :, 0] <= levels[:, :, 1])
                     & (levels[:, :, 1] <= levels[:, :, 2])).all())
        # The forecast must be the projected final draft, or the trajectory push breaks the
        # ``torch.equal(drafts[:, -1], forecast)`` identity ``_forward_final`` enforces.
        assert torch.equal(projected[:, -1], forecast)

    def test_13b_projection_disabled_returns_the_forward_pass_untouched(self):
        from training.r7_long_rollout import _DraftProjector

        drafts = torch.zeros(1, 5, 17, 2, 3, dtype=torch.float64)
        forecast, projected = _DraftProjector(None).apply(drafts[:, -1], drafts)
        assert torch.equal(projected, drafts)
        assert torch.equal(forecast, drafts[:, -1])

    def test_14_the_forecast_draft_identity_survives_projection(self):
        """``_forward_final`` requires ``drafts[:, -1] == forecast``; projection must not break it."""
        from training.r7_long_rollout import _DraftProjector

        operator = projection()
        drafts = torch.zeros(2, 5, 17, 3, 4, dtype=torch.float64)
        generator = torch.Generator().manual_seed(29)
        base = torch.rand(2, 5, 3, 4, generator=generator, dtype=torch.float64)
        for offset, position in enumerate(operator.height_indices):
            drafts[:, :, position] = (12_000.0 + offset * 45_000.0) + base * 500.0
        normalised = operator.normalisation.to_normalised(drafts)
        forecast, projected = _DraftProjector(operator).apply(normalised[:, -1], normalised)
        assert torch.equal(projected[:, -1], forecast)
        assert projected.shape == normalised.shape

    def test_14b_the_penalty_is_zero_on_a_valid_field_and_positive_on_a_violation(self):
        from training.r7_long_rollout import _DraftProjector

        operator = projection()
        physical = torch.zeros(1, 17, 3, 4, dtype=torch.float64)
        for position, value in zip(operator.height_indices, (12_000.0, 50_000.0, 95_000.0)):
            physical[:, position] = value
        valid = operator.normalisation.to_normalised(physical)
        arm = _DraftProjector(operator, penalty_weight=1.0)
        assert float(arm.penalty(valid)) == 0.0
        physical[:, operator.height_indices[0]] = 60_000.0
        violating = operator.normalisation.to_normalised(physical)
        assert float(arm.penalty(violating)) > 0.0
        # A zero weight is a separate branch, not a weight-0 graph.
        assert _DraftProjector(operator, penalty_weight=0.0).penalty(violating) is None


class TestParentsAndEnvelope:
    """The parent pin and the envelope guard, both of which have to disagree with a bad input."""

    def test_15_the_migrated_parents_load_on_the_live_tree(self):
        store = Path(proto.STORE)
        parents = Path(proto.MIGRATED_PARENTS)
        if not store.exists() or not parents.exists():
            pytest.skip("the migrated parents are an untracked outputs/ artifact")
        from training.r7_experiment import load_checkpoint, model_code_digest

        digest = model_code_digest()
        for seed in proto.SEEDS:
            saved = load_checkpoint(proto.parent_checkpoint(seed))
            assert saved["model_code_sha256"] == digest
            assert int(saved["updates"]) == proto.PARENT_UPDATES

    def test_15b_the_envelope_is_compared_to_an_independent_requirement(self):
        """The envelope must be at least the declared multiple of the treated-rate requirement.

        The previous round's guard read the same constant the envelope was built from, so it was
        green by construction while the run was already doomed. Here the requirement is recomputed
        from the rate constant and compared to the envelope as two independent numbers, and the
        incumbent rate (1.1536 s/update) is checked to be *below* the treated one so a re-sizing
        from it would be caught.
        """
        require_store("the envelope's treated-rate requirement")
        measure = proto.envelope()
        assert measure["sufficient"] is True
        assert measure["margin"] >= proto.ENVELOPE_MARGIN
        # The requirement is recomputed here from the rate constants, independently of the value
        # ``envelope()`` reports, so the guard cannot pass by comparing the envelope to itself.
        need = (measure["training_arms_per_seed"]
                * (proto.UPDATES * proto.TREATED_SECONDS_PER_UPDATE
                   + proto.MEASURED_SECONDS_PER_EVALUATION))
        assert proto.PER_SEED_SECONDS >= proto.ENVELOPE_MARGIN * need
        assert proto.TREATED_SECONDS_PER_UPDATE > 1.1536, \
            "the treated rate must exceed the incumbent rate, or sizing from it is not a defect"


class TestProtocolSurface:
    """The frozen surface: arm names, the nine-arm registry, and the reading's own discipline."""

    def test_the_registry_holds_nine_arms_with_the_declared_placements(self):
        require_store("the arm registry's parents")
        registry = proto.arm_registry()
        assert len(registry) == 9
        assert {(entry["arm"], entry["seed"]) for entry in registry} == {
            (arm, seed) for arm in proto.ARMS for seed in proto.SEEDS}
        for entry in registry:
            assert entry["projection"]["has_parameters"] is False
            assert entry["projection"]["space"] == "physical"

    def test_the_readout_arm_trains_nothing(self):
        require_store("the arm registry's parents")
        for entry in proto.arm_registry():
            if entry["arm"] == proto.READOUT:
                assert entry["updates"] == 0
            else:
                assert entry["updates"] == proto.UPDATES

    def test_write_refuses_to_overwrite_a_reading(self, tmp_path):
        target = tmp_path / "readings.json"
        verdict.write(target, {"verdict": "first"})
        with pytest.raises(FileExistsError):
            verdict.write(target, {"verdict": "second"})
        assert json.loads(target.read_text(encoding="utf-8"))["verdict"] == "first"

    def test_the_primary_lead_is_ahead_of_the_bonus_lead(self):
        assert verdict.PRIMARY_LEAD_HOURS < verdict.BONUS_LEAD_HOURS
        assert proto.PRIMARY_LEAD_HOURS == verdict.PRIMARY_LEAD_HOURS


class TestIsotonic:
    """``isotonic_three`` must be the L2 optimum, not merely ordered output."""

    def test_it_matches_a_generic_pava_on_the_integer_grid(self):
        def generic_pava(values):
            blocks = [[float(value), 1] for value in values]
            position = 0
            while position < len(blocks) - 1:
                if blocks[position][0] > blocks[position + 1][0]:
                    total = blocks[position][0] * blocks[position][1] \
                        + blocks[position + 1][0] * blocks[position + 1][1]
                    count = blocks[position][1] + blocks[position + 1][1]
                    blocks[position:position + 2] = [[total / count, count]]
                    position = max(0, position - 1)
                else:
                    position += 1
            output = []
            for mean, count in blocks:
                output.extend([mean] * count)
            return output

        triples = [(a, b, c) for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)]
        values = torch.tensor(triples, dtype=torch.float64)
        observed = isotonic_three(values).tolist()
        for triple, got in zip(triples, observed):
            expected = generic_pava(triple)
            assert got == pytest.approx(expected, abs=1e-12), triple

    def test_it_rejects_a_wrong_level_count(self):
        with pytest.raises(ValueError):
            isotonic_three(torch.zeros(4, 2, dtype=torch.float64))

# -- the stage-wrapper interface ---------------------------------------------------------------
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
