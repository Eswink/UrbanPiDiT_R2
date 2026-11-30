"""The physics-placement verdict: 48 h is the primary criterion, 72 h the bonus.

The criterion is the user's, fixed before the round opened: clearing 48 h is a full win, 72 h an
unexpected bonus, and moving only 6/12/24 h does **not** count. It is encoded here rather than left
to a reading of the tables so that an evidence page cannot re-anchor to whichever lead moved.

Three things this module refuses to do:

* **It never turns "untested" into "failed".** An arm that was never scored returns ``None`` for
  every clause. ``False`` means measured-and-did-not-clear.
* **It never grades an arm against a floor it can choose.** The per-cell gate is a *simultaneous*
  interval over the whole family plus a dimensionless floor, both frozen in the protocol. The
  three-seed sign rule and the two-channel span are separate conjuncts, each reported.
* **It never compares an arm whose information differs.** ``D``/``E``/``F`` all add zero parameters and
  zero input channels, so ``arm - C`` is the constraint's contribution. That is the entire reason
  this round needs no placebo.

The rule for the physical family is quoted from the plan verbatim: at least one cell's simultaneous
interval must exclude zero in the improving direction, the clearing cells must span at least two
distinct channels, all three seeds must agree in sign, and the largest must clear the skill floor.
"""
from __future__ import annotations

import json
from pathlib import Path

#: The three placements, and the control they are compared against.
READOUT, TRAINED, PENALTY = "readout", "trained", "penalty"
TREATED_ARMS = (READOUT, TRAINED, PENALTY)
CONTROL = "control"

PRIMARY_LEAD_HOURS = 48
BONUS_LEAD_HOURS = 72

MINIMUM_CELL_GAIN_SKILL = 0.001
MINIMUM_CHANNELS_PER_CELL_SET = 2
MINIMUM_FAMILY_CASES = 400
Z500_72H_TOLERANCE = 0.05
MAX_WORSE_CELL_FRACTION = 0.5


def _protocol():
    from scripts import r7_s3_projection_protocol as proto
    return proto


def _shared():
    """The previous round's family machinery, reused so the two rounds use one ruler."""
    from scripts import r7_s3_in_protocol_verdict as shared
    return shared


def arm_for(arms: dict, name: str, seed):
    """One arm's table for one seed; arm name first, seed second.

    Imported rather than re-implemented: the key-order defect that silently nulled every clause in
    the previous round was fixed there and its tests pin it.
    """
    return _shared().arm_for(arms, name, seed)


def load_provenance(directory) -> dict | None:
    return _shared().load_provenance(directory)


def _lead_dir(arm: dict, lead: int):
    return _shared()._lead_dir(arm, lead)


def channel_order(readings: dict) -> list[str]:
    """The store's channel order, taken from the reading and never guessed."""
    order = readings.get("channel_order")
    if not order:
        raise RuntimeError("the reading carries no channel order; the verdict cannot address cells")
    return [str(name) for name in order]


def _family_cells(arms, seeds, lead, channels, left, right, *, order):
    """This lead's cells for one family, from the shared builder."""
    shared = _shared()
    collected = shared.family_cells(arms, seeds, [lead], channels, left, right,
                                    channel_order=order)
    return collected


def _interval_for_lead(cells: dict, *, block_length: int, resamples: int, resample_seed: int,
                       alpha: float, minimum_cases: int = MINIMUM_FAMILY_CASES) -> dict:
    """A simultaneous interval over exactly one lead's cells."""
    shared = _shared()
    return shared.build_family(cells, block_length=block_length, resamples=resamples,
                               seed=resample_seed, alpha=alpha, minimum_cases=minimum_cases)


def clause_lead(arms, seeds, lead: int, channels, left: str, right: str, *,
                order, floor: float, alpha: float, block_length: int, resamples: int,
                resample_seed: int, minimum_channels: int = MINIMUM_CHANNELS_PER_CELL_SET) -> dict:
    """One treated arm against the control, at one lead, on the physical family.

    This is the primary criterion's unit of evidence, so every conjunct is reported separately:
    ``clearing`` (interval excludes zero improving), ``concordant`` (three seeds same sign),
    ``clears_floor``, and then the two structural requirements -- how many distinct channels the
    clearing cells span, and whether that reaches the declared minimum.
    """
    collected = _family_cells(arms, seeds, lead, channels, left, right, order=order)
    cells = collected["cells"]
    pair = f"{left} - {right}"
    common = {"pair": pair, "lead_hours": int(lead), "channels": list(channels),
              "sign_convention": "positive means the left arm has lower MSE",
              "floor": floor, "minimum_channels": minimum_channels,
              "missing": collected["missing"]}
    if not cells:
        return {**common, "value": None, "n_clearing": 0, "clearing_channels": [],
                "reason": ("no cell at this lead has a complete provenance pair; an arm that was "
                           "never scored is untested, not false")}
    complete = {cell: row for cell, row in cells.items() if len(row["by_seed"]) == len(seeds)}
    if not complete:
        return {**common, "value": None, "n_clearing": 0, "clearing_channels": [],
                "incomplete_cells": sorted(set(cells) - set(complete)),
                "reason": f"no cell has all {len(seeds)} seeds; untested rather than failed"}
    outcome = _interval_for_lead(complete, block_length=block_length, resamples=resamples,
                                 resample_seed=resample_seed, alpha=alpha)
    if outcome.get("status") != "ok":
        return {**common, "value": None, "family": outcome, "cells": {},
                "n_clearing": 0, "clearing_channels": [],
                "incomplete_cells": sorted(set(cells) - set(complete)),
                "reason": ("the family could not be given a simultaneous interval; untested rather "
                           "than failed")}
    report = {}
    for cell, row in outcome["cells"].items():
        means = complete[cell]["by_seed"]
        report[cell] = {
            "difference": row["difference"],
            "simultaneous_low": row["simultaneous_low"],
            "simultaneous_high": row["simultaneous_high"],
            "excludes_zero": row["excludes_zero"],
            "by_seed": means,
            "concordant": bool(all(value > 0.0 for value in means.values())),
            "clears_floor": bool(row["difference"] is not None and row["difference"] >= floor),
            "improving": bool(row["difference"] is not None and row["difference"] > 0.0),
        }
    clearing = sorted(cell for cell, row in report.items()
                      if row["excludes_zero"] is True and row["improving"]
                      and row["clears_floor"] and row["concordant"])
    clearing_channels = sorted({cell.split("|")[1] for cell in clearing})
    value = bool(len(clearing) >= 1 and len(clearing_channels) >= minimum_channels)
    return {
        **common, "value": value, "cells": report, "n_cells": len(report),
        "n_clearing": len(clearing), "clearing_cells": clearing,
        "clearing_channels": clearing_channels,
        "incomplete_cells": sorted(set(cells) - set(complete)),
        "family": {key: outcome.get(key) for key in
                   ("status", "critical_value", "n_cases", "block_length", "n_blocks",
                    "n_union_cases", "n_dropped_cases", "resamples", "resample_seed", "alpha")},
        "reason": (f"a cell counts only when its simultaneous interval excludes zero in the "
                   f"improving direction, its difference clears {floor} and all {len(seeds)} seeds "
                   f"agree in sign; the clearing set must then span at least {minimum_channels} "
                   f"distinct channels at this single lead"),
    }


def clause_primary(arms, seeds, channels, *, order, floor: float, alpha: float,
                   block_length: int, resamples: int, resample_seed: int,
                   lead: int = PRIMARY_LEAD_HOURS) -> dict:
    """D or E or F clears the physical family at the primary lead.

    The plan names ``D`` or ``E``: the two placements that keep the model's own output untouched
    between training and scoring. ``F`` (the soft penalty) is measured and reported as the form
    contrast, but clearing there does not satisfy the primary criterion, because a penalty leaves
    the constraint violable at inference -- exactly the arrangement the round exists to test against.
    """
    per_arm = {}
    for arm in TREATED_ARMS:
        per_arm[arm] = clause_lead(arms, seeds, lead, channels, arm, CONTROL, order=order,
                                   floor=floor, alpha=alpha, block_length=block_length,
                                   resamples=resamples, resample_seed=resample_seed)
    eligible = {arm: per_arm[arm]["value"] for arm in (READOUT, TRAINED)}
    measured = [value for value in per_arm.values() if value is not None]
    if not measured:
        value = None
    elif any(value is True for value in eligible.values()):
        value = True
    elif all(value is False for value in measured) and len(measured) == len(TREATED_ARMS):
        value = False
    else:
        # Some arm is measured and fails, another is untested: the criterion is not satisfied, but
        # calling it ``False`` would assert more than was measured.
        value = None
    return {
        "value": value, "lead_hours": int(lead), "per_arm": per_arm,
        "eligible_arms": sorted(eligible), "measured_arms": sorted(
            arm for arm, entry in per_arm.items() if entry["value"] is not None),
        "satisfied_by": sorted(arm for arm, cleared in eligible.items() if cleared is True),
        "reason": ("the primary criterion is met when D (readout) or E (in-training projection) "
                   "clears the physical family at this lead; F is measured as the form contrast but "
                   "a soft penalty leaves the constraint violable at inference, so it cannot carry "
                   "the primary claim"),
    }


def clause_components(readings: dict) -> dict:
    """Which moment term moved, per arm. Descriptive: this clause never carries the criterion.

    The +0.0045 of the previous round's ``B - A`` could be a shifted mean, a flattened amplitude or
    a decorrelated pattern, and those are three different physical stories. The decomposition says
    which, and it is reported for every arm including the control so a reader can see the baseline.

    It is deliberately **not** a pass/fail test. A component split is a description of where an
    aggregate error came from; turning it into a criterion would let a tidy story substitute for a
    measured gain.
    """
    rows = readings.get("moment_decomposition") or {}
    if not rows:
        return {"value": None, "per_arm": {},
                "reason": ("no moment decomposition was recorded; the components cannot be read from "
                           "the per-case MSE alone, so this stays untested rather than empty")}
    per_arm = {}
    for arm, table in rows.items():
        entries = table.get("rows") or []
        if not entries:
            continue
        closes = [entry for entry in entries if entry.get("closes") is True]
        per_arm[arm] = {
            "n_rows": len(entries), "n_closing": len(closes),
            "closes_exactly": bool(len(closes) == len(entries)),
            "total_bias_term": sum(float(entry["bias_term"]) for entry in entries),
            "total_amplitude_term": sum(float(entry["amplitude_term"]) for entry in entries),
            "total_correlation_term": sum(float(entry["correlation_term"]) for entry in entries),
        }
    return {"value": None, "descriptive_only": True, "per_arm": per_arm,
            "reason": ("the decomposition localises a gain in bias, amplitude or correlation; it is "
                       "reported, not graded, because a component split is a description of an "
                       "aggregate error rather than an independent measurement of skill")}


def clause_inert(readings: dict) -> dict:
    """If the projection never activates, ``D`` must reproduce ``C`` exactly.

    This is the load-bearing counter-proof of the phase-0 decision gate. An inert projection is
    supposed to be indistinguishable from no projection; a difference there is an implementation
    defect, not an effect, and the round's entire attribution rests on being able to tell those two
    apart. Equality is checked on the per-case MSE list, which is bit-exact in the provenance file.

    The activation check comes **before** anything reaches for the store's channel order. An
    unmeasured activation is untested by definition, and resolving the order first made this clause
    raise ``FileNotFoundError`` from zarr on a checkout without ``outputs/`` instead of returning
    ``None`` -- the same ordering defect the previous round's ``evaluate`` had. A bare checkout is
    exactly what CI is, so this branch has to work without any artifact present.
    """
    activation = readings.get("activation") or {}
    rate = activation.get("violating_fraction")
    if rate is None:
        return {"value": None,
                "reason": ("the activation rate was not measured, so inertness cannot be asserted; "
                           "an unmeasured activation is not the same as a zero one")}
    arms = readings.get("arms") or {}
    seeds = [int(seed) for seed in (readings.get("seeds") or [])]
    leads = [int(lead) for lead in (readings.get("lead_hours") or [])]
    if not arms or not seeds or not leads:
        return {"value": None, "activation_fraction": rate,
                "reason": "no scored arms are declared; nothing to compare"}
    if not readings.get("channel_order"):
        return {"value": None, "activation_fraction": rate,
                "reason": ("the reading carries no channel order, so the per-case rows cannot be "
                           "addressed; untested rather than failed")}
    order = channel_order(readings)
    differences = {}
    missing = []
    for seed in seeds:
        for lead in leads:
            control_prov = load_provenance(_lead_dir(arm_for(arms, CONTROL, seed), lead))
            readout_prov = load_provenance(_lead_dir(arm_for(arms, READOUT, seed), lead))
            if control_prov is None or readout_prov is None:
                missing.append(f"{lead}h/seed{seed}")
                continue
            left = _shared().per_case_mse(control_prov, channels=order, lead_hours=lead)
            right = _shared().per_case_mse(readout_prov, channels=order, lead_hours=lead)
            shared = _shared()._shared_keys(left, right)
            if not shared:
                missing.append(f"{lead}h/seed{seed}: no shared initialization")
                continue
            worst = 0.0
            for key in shared:
                for channel in order:
                    worst = max(worst, abs(left[key][channel] - right[key][channel]))
            differences[f"{lead}h/seed{seed}"] = worst
    if missing:
        return {"value": None, "activation_fraction": rate, "max_abs_difference": differences,
                "missing": missing,
                "reason": "readout and control are not both scored everywhere; untested, not failed"}
    worst_overall = max(differences.values()) if differences else 0.0
    if float(rate) > 0.0:
        return {"value": None, "activation_fraction": float(rate),
                "max_abs_difference": worst_overall,
                "reason": ("the projection activates on some columns, so readout need not equal the "
                           "control; the inertness clause does not apply and must not be reported as "
                           "a pass")}
    return {"value": bool(worst_overall == 0.0), "activation_fraction": float(rate),
            "max_abs_difference": worst_overall, "per_lead_seed": differences,
            "reason": ("with a zero activation rate the projected forecast must be bit-identical to "
                       "the unprojected one; any difference is an implementation defect, because an "
                       "inert operator may not perturb a single column")}


def clause_guard(readings: dict, *, arms, seeds, leads, order, tolerance: float,
                 max_worse_fraction: float) -> dict:
    """G1 and G2: no broad regression, and z500 at 72 h within tolerance.

    The throughput ladder already moved z500@72h the wrong way between p4000 and p1600, so this can
    fail for a reason unrelated to the projection. When it does, the evidence page must say that.
    """
    shared = _shared()
    broad = {}
    for arm in TREATED_ARMS:
        broad[arm] = shared.worry_fraction(arms, seeds, leads, order, arm, CONTROL,
                                           channel_order=order)
    z500 = {}
    missing = []
    for seed in seeds:
        base_dir = _lead_dir(arm_for(arms, CONTROL, seed), 72)
        base_prov = load_provenance(base_dir)
        if base_prov is None:
            missing.append(f"control/seed{seed}")
            continue
        base_rows = shared.per_case_mse(base_prov, channels=order, lead_hours=72)
        for arm in TREATED_ARMS:
            directory = _lead_dir(arm_for(arms, arm, seed), 72)
            arm_prov = load_provenance(directory)
            if arm_prov is None:
                missing.append(f"{arm}/seed{seed}")
                continue
            arm_rows = shared.per_case_mse(arm_prov, channels=order, lead_hours=72)
            keys = shared._shared_keys(base_rows, arm_rows)
            if not keys:
                missing.append(f"{arm}/seed{seed}: no shared initialization")
                continue
            base = sum(base_rows[key]["z500"] for key in keys) / len(keys)
            value = sum(arm_rows[key]["z500"] for key in keys) / len(keys)
            if base <= 0.0:
                missing.append(f"{arm}/seed{seed}: nonpositive control z500 mse")
                continue
            change = (value - base) / base
            z500[f"{arm}/seed{seed}"] = {
                "control_mse": base, "arm_mse": value, "relative_change": change,
                "within_tolerance": bool(change <= tolerance), "n_cases": len(keys)}
    fractions = [entry["worse_fraction"] for entry in broad.values()
                 if entry["worse_fraction"] is not None]
    if missing or not fractions:
        return {"value": None, "z500_72h": z500, "broad": broad, "missing": missing,
                "tolerance": tolerance, "max_worse_fraction": max_worse_fraction,
                "reason": "a guard quantity is missing; untested, not failed"}
    z500_ok = all(row["within_tolerance"] for row in z500.values())
    broad_ok = all(value <= max_worse_fraction for value in fractions)
    return {
        "value": bool(z500_ok and broad_ok), "z500_72h": z500, "broad": broad,
        "z500_within_tolerance": bool(z500_ok), "broad_within_fraction": bool(broad_ok),
        "tolerance": tolerance, "max_worse_fraction": max_worse_fraction,
        "max_relative_change": (max(row["relative_change"] for row in z500.values())
                                if z500 else None),
        "reason": (f"no arm may worsen z500 at 72 h by more than {tolerance:.0%} against the control, "
                   f"and no arm may score worse on more than {max_worse_fraction:.0%} of the "
                   f"declared cells"),
    }


_READING_RULE = (
    "The primary criterion is 48 h on the physical family, fixed by the user before the round "
    "opened: at least one cell's simultaneous interval excluding zero in the improving direction, "
    "the clearing cells spanning at least two distinct channels, all three seeds agreeing in sign, "
    "and the largest difference clearing the dimensionless floor. 72 h is the same rule as a bonus. "
    "Moving only 6/12/24 h is recorded as a short-lead increment and does not satisfy the primary "
    "criterion. D, E and F carry the same parameter count and the same inputs as C, so each arm's "
    "difference from C is attributable to the constraint. F is measured as the form contrast but a "
    "soft penalty cannot carry the primary claim, because it leaves the constraint violable at "
    "inference. Untested is null, never false and never true.")


def evaluate(readings: dict) -> dict:
    """Every clause, plus the verdict string.

    The empty-reading branch is taken **before** the store's channel order is resolved. An empty
    reading is untested by definition, and reaching for an artifact first made the analogous branch
    in the previous round unreachable on a checkout without ``outputs/`` -- it raised from zarr
    instead of returning the nulls the contract promises.
    """
    arms = readings.get("arms") or {}
    seeds = [int(seed) for seed in (readings.get("seeds") or [])]
    leads = [int(lead) for lead in (readings.get("lead_hours") or [])]
    proto = _protocol()
    families = readings.get("families") or {}
    # Both guards come before anything touches the store. A reading that declares no arms is
    # untested; one that declares arms but no family partition cannot be judged either, because the
    # partition *is* part of the frozen criterion. Neither branch may look up the channel order or
    # the families from disk first -- that raised ``FileNotFoundError`` from zarr on a bare checkout,
    # which is what CI is.
    if not arms or not seeds or not leads or not families:
        reason = ("the reading declares no arms, no seeds or no leads" if not arms or not seeds
                  or not leads else
                  "the reading carries no frozen family partition, so no cell can be assigned")
        clauses = {name: {"value": None, "reason": reason} for name in
                   ("primary_48h", "bonus_72h", "placement", "form", "components", "inert",
                    "g1_g2_guard")}
        return {"clauses": clauses, "values": {name: None for name in clauses},
                "verdict": "untested-no-arm-contrast", "reading_rule": _READING_RULE}
    order = channel_order(readings)
    thresholds = readings.get("thresholds") or {}
    primary_label = proto.FAMILY_PRIMARY_LABEL
    primary_channels = list((families.get(primary_label) or {}).get("channels") or [])
    if not primary_channels:
        raise RuntimeError(f"the reading's families omit {primary_label}")
    floor = float(thresholds.get("minimum_cell_gain_skill", MINIMUM_CELL_GAIN_SKILL))
    alpha = float(thresholds.get("alpha_family", proto.ALPHA_FAMILY))
    block_length = int(thresholds.get("block_length_cases", proto.BLOCK_LENGTH_CASES))
    resamples = int(thresholds.get("resamples", proto.RESAMPLES))
    resample_seed = int(thresholds.get("resample_seed", proto.RESAMPLE_SEED))
    primary_lead = int(thresholds.get("primary_lead_hours", PRIMARY_LEAD_HOURS))
    bonus_lead = int(thresholds.get("bonus_lead_hours", BONUS_LEAD_HOURS))

    def at_lead(lead: int) -> dict:
        return clause_primary(arms, seeds, primary_channels, order=order, floor=floor, alpha=alpha,
                              block_length=block_length, resamples=resamples,
                              resample_seed=resample_seed, lead=lead)

    primary = at_lead(primary_lead)
    bonus = at_lead(bonus_lead)
    guard = clause_guard(readings, arms=arms, seeds=seeds, leads=leads, order=order,
                         tolerance=float(thresholds.get("z500_72h_tolerance",
                                                        Z500_72H_TOLERANCE)),
                         max_worse_fraction=float(thresholds.get("max_worse_cell_fraction",
                                                                 MAX_WORSE_CELL_FRACTION)))
    placement = {
        "value": None, "descriptive_only": True,
        "per_arm_at_primary_lead": {arm: {"value": primary["per_arm"][arm]["value"],
                                          "n_clearing": primary["per_arm"][arm]["n_clearing"],
                                          "clearing_channels": primary["per_arm"][arm]
                                          ["clearing_channels"]}
                                    for arm in TREATED_ARMS},
        "comparison": "readout (post-hoc) vs trained (in-loop, hard) vs penalty (in-loop, soft)",
        "reason": ("this answers 'where does physics pay', which is a relative statement over three "
                   "measured placements; it is not a pass/fail test and is never reported as one"),
    }
    form = {
        "value": None, "descriptive_only": True, "hard": TRAINED, "soft": PENALTY,
        "per_arm_at_primary_lead": {arm: primary["per_arm"][arm]["value"]
                                    for arm in (TRAINED, PENALTY)},
        "reason": ("the hard and soft placements carry the same physical knowledge, so their "
                   "difference isolates the form; it is descriptive, because neither arm is a "
                   "control for the other's optimisation path"),
    }
    clauses = {
        "primary_48h": primary,
        "bonus_72h": bonus,
        "placement": placement,
        "form": form,
        "components": clause_components(readings),
        "inert": clause_inert(readings),
        "g1_g2_guard": guard,
    }
    values = {name: clause.get("value") for name, clause in clauses.items()}
    if values["primary_48h"] is True and values["bonus_72h"] is True:
        verdict = "positive-primary-and-bonus"
    elif values["primary_48h"] is True:
        verdict = "positive-primary-48h"
    elif values["primary_48h"] is False:
        verdict = "negative-no-placement-clears-48h"
    else:
        verdict = "untested-no-arm-contrast"
    return {"clauses": clauses, "values": values, "verdict": verdict,
            "reading_rule": _READING_RULE}


def write(path, body: dict) -> None:
    """Write one reading, refusing to overwrite: a second run is a new attempt directory."""
    path = Path(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(body, handle, indent=2, ensure_ascii=False, allow_nan=False)


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
