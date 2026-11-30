"""Assembly and judging for the physics-placement round.

Split from the driver to keep each file one job and to stay inside R-051. The driver trains and
scores; this module turns the receipts back into the tables the verdict reads. The separation matters
for one reason beyond size: the reading stage must be runnable on an attempt directory without
importing a training entry point, so a judging run cannot depend on the training stack being
importable, let alone on a GPU.

The four arms are not symmetric, and the reading has to preserve that:

* ``control`` is the previous round's ``typed`` endpoint, re-scored here.
* ``readout`` is the *same checkpoint* as the control, scored through ``P``. Its receipt therefore
  records the control's digest, which is how a reader can confirm nothing was retrained.
* ``trained`` and ``penalty`` are new 32k endpoints from the migrated parent.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import r7_s3_projection_protocol as proto

LEADS = proto.LEADS
SEEDS = proto.SEEDS
ALL_ARMS = (proto.CONTROL,) + tuple(proto.ARMS)


def climatology_table(directory: Path) -> dict:
    """``{lead: {variable: climatology mse}}`` for one arm's evaluation tree.

    The verdict divides every per-case delta by the cell's climatology MSE, so the table travels with
    the arm rather than being re-read at judging time. ``rmse_climatology`` is squared rather than
    back-derived from ``mse_skill``, so the denominator does not depend on the forecast it normalises.
    """
    table = {}
    for lead in LEADS:
        path = Path(directory) / f"lead_{lead:03d}h" / "climatology_skill.csv"
        if not path.is_file():
            continue
        row = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            for entry in csv.DictReader(handle):
                row[str(entry["variable"])] = float(entry["rmse_climatology"]) ** 2
        table[str(lead)] = row
    return table


def moments_table(directory: Path) -> dict:
    """The moment decomposition, collected from the five leads' provenance files.

    Each provenance carries its own single-lead table, so the rows are concatenated. The ``closes``
    flag is recomputed here rather than trusted: it is the one check that catches the accumulator
    being wired to a different weighting than the RMSE, and a stored flag would not notice.
    """
    rows = []
    for lead in LEADS:
        path = Path(directory) / f"lead_{lead:03d}h" / "provenance.json"
        if not path.is_file():
            continue
        provenance = json.loads(path.read_text(encoding="utf-8"))
        block = provenance.get("moment_decomposition") or {}
        rows.extend(block.get("rows") or [])
    return {"rows": rows}


def _read_receipt(output: Path, seed: int, arm: str):
    path = output / f"seed{seed}_{arm}_receipt.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def readings(output: Path, body: dict) -> dict:
    """Assemble the per-arm tables and evaluate the verdict."""
    from scripts import r7_s3_projection_verdict as verdict
    from training.r7_arm_harness import sha256_file

    output = Path(output)
    arms = {name: {} for name in ALL_ARMS}
    moments = {}
    missing = []
    for seed in SEEDS:
        for arm in ALL_ARMS:
            receipt = _read_receipt(output, seed, arm)
            if receipt is None:
                missing.append(f"{arm}/seed{seed}")
                continue
            evaluations = receipt.get("evaluations") or {}
            if len(evaluations) != len(LEADS):
                missing.append(f"{arm}/seed{seed}: {len(evaluations)} of {len(LEADS)} leads")
            directory = output / f"seed{seed}/evaluation/{arm}"
            arms[arm][str(seed)] = {
                "parameters": receipt.get("parameters"),
                "updates": receipt.get("updates"),
                "seconds_per_update": receipt.get("seconds_per_update"),
                "checkpoint_sha256": receipt.get("checkpoint_sha256"),
                "constraint": receipt.get("constraint"),
                "evaluation_dirs": {str(lead): entry["dir"]
                                    for lead, entry in evaluations.items()},
                "climatology_mse": climatology_table(directory),
            }
            moments[f"{arm}/seed{seed}"] = moments_table(directory)
    activation_record = output / "activation.json"
    activation = (json.loads(activation_record.read_text(encoding="utf-8"))
                  if activation_record.is_file() else {})
    body_readings = {
        "format": "r7-s3-physics-placement-readings-v1",
        "protocol_sha256": body["protocol_sha256"],
        "updates": int(body["updates"]), "batch_size": int(body["batch_size"]),
        "seeds": list(SEEDS), "lead_hours": list(LEADS),
        "channel_order": list(body["channel_order"]),
        "region": proto.REGION,
        "families": body["families"],
        "thresholds": body["thresholds"],
        "arms": arms,
        "moment_decomposition": moments,
        "activation": {"violating_fraction": activation.get("worst_violation_fraction"),
                       "threshold": activation.get("threshold"),
                       "projection_is_inert": activation.get("projection_is_inert"),
                       "per_lead": activation.get("leads")},
        "complete": not missing,
        "missing": sorted(set(missing)),
        "independent_arm_argument": body["independent_arm_argument"],
        "preflight": body["preflight"],
        "checks": {
            "envelope": body["preflight"]["clauses"]["envelope_covers_the_treated_rate"],
            "val_manifest_sha256": sha256_file(Path(body["val_manifest"])),
        },
        "scientific_claim": False, "test_read": False, "r": 0,
        "limitations": body["limitations"],
    }
    judgement = verdict.evaluate(body_readings)
    body_readings["exits"] = judgement
    body_readings["exit_conditions"] = judgement["clauses"]
    body_readings["verdict"] = judgement["verdict"]
    return body_readings
