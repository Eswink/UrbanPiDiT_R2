"""The physics-placement round's frozen registry, arms, and duration envelope.

The round asks *where* a physical constraint has to sit for it to pay. Three arms share one
projection operator ``P`` and differ only in where it is applied:

``D``  readout only -- the checkpoint is untouched, ``P`` runs on the forecast at scoring time.
``E``  inside training -- ``P`` sits between the forward pass and the loss, so gradients see it.
``F``  soft penalty -- the same constraint as an additive term, the classic PINN arrangement.

All three carry the same parameter count and see the same inputs, because ``P`` has no parameters
and adds no channels. That is what makes ``D - C``, ``E - C`` and ``F - C`` attributable to the
constraint rather than to capacity, and it is why this round needs no placebo arm.

**The 48-hour anchor is the user's, not a choice made after looking.** It was fixed before the round
opened: clearing 48 h counts as a full win and 72 h as a bonus. The criterion block below records it
as :data:`PRIMARY_LEAD_HOURS` so an evidence page cannot quietly re-anchor to whichever lead
happened to move.

``--preflight-only`` is the cheap gate the executor runs before freezing anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import r7_s3_projection_preflight as preflight_module  # noqa: E402

FORMAT = "r7-s3-physics-placement-v1"
STAGE = "S3-PHYSICS-PLACEMENT"

#: The three placement arms. ``C`` (the previous round's typed arm) is the control and is not
#: retrained here -- it is read from the registered in-protocol attempt.
READOUT, TRAINED, PENALTY, CONTROL = "readout", "trained", "penalty", "control"
ARMS = (READOUT, TRAINED, PENALTY)
TRAINING_ARMS = (TRAINED, PENALTY)

#: Phase 0's decision threshold: below this on every lead the projection is inert and the round
#: stops. 0.1 percent is one column in a thousand -- small enough that a genuinely violated
#: constraint still clears it, large enough that numerically marginal columns do not trigger a
#: 97 GPU-hour round.
ACTIVATION_THRESHOLD = 0.001

#: How many validation cases the activation probe rolls out per lead. 120 cases is about 500k
#: columns per lead at 65x65 -- enough that a 0.1 percent rate is thirty sigma above the sampling
#: noise of a zero rate, and small enough that the probe costs well under an hour per lead.
ACTIVATION_SAMPLES = 120

#: The soft arm's weight. Frozen before any reading. It is small on purpose: the penalty is measured
#: in squared normalised units, so a violating column of one sigma contributes 1.0 and this weight
#: makes a wholesale violation cost about a tenth of a unit of normalised MSE per cell -- loud enough
#: to pull the forecast back inside the cone, quiet enough that it does not become the only term.
PENALTY_WEIGHT = 0.1

SEEDS = (41, 42, 43)
LEADS = (6, 12, 24, 48, 72)
STEP_HOURS = 6

#: The user's success definition, frozen. Clearing 48 h is a full win; 72 h is a bonus. Anything that
#: only moves 6/12/24 h does **not** satisfy the primary criterion.
PRIMARY_LEAD_HOURS = 48
BONUS_LEAD_HOURS = 72

#: The training arms run the same dose as the round whose checkpoints they are compared against, so
#: the only difference from ``C`` is the placement of ``P``.
UPDATES = 32_132
BATCH_SIZE = 4
STEPS = 4
LR = 2e-5
WARMUP = 10
WEIGHT_DECAY = 1e-4
CLIP = 1.0
PHYSICAL_WEIGHTS = (1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5)
CHECKPOINT_EVERY = 5_000

BOUNDARY_MARGINS = (1,)
REGION = "full"

TRAIN_MANIFEST = ROOT / "outputs/r7_s3_fy_multiyear_20261023_attempt01/store/manifests_treatment/train.jsonl"
VAL_MANIFEST = ROOT / "outputs/r7_s3_fy_multiyear_20261023_attempt01/store/manifests_treatment/val.jsonl"
STORE = ROOT / "outputs/r7_s3_fy_multiyear_20261023_attempt01/store/cache.zarr"
SIDECAR_RUN = ROOT / "outputs/r7_s3_typed_evidence_fy65_20261103_attempt01"
SIDECAR_DATA_IDENTITY = "81307008b572e3ff032d5251e788c582f339b0e3dbbc3fea4226d44c6a335af0"
SOURCE_SHA256 = "1db839554cce30cd14c5730633e166a6e370b3dd8c954fc6572ebdba853b32f5"

#: The previous round's attempt: it holds the 32k ``typed`` endpoint that ``C`` names, and the
#: ``incumbent``/``generic`` endpoints the moment decomposition in phase 1 re-scores.
CONTROL_RUN = ROOT / "outputs/r7_s3_typed_evidence_in_protocol_20261120_attempt02"
CONTROL_RECORD = "s3-typed-evidence-in-protocol"

#: The migration of the three registered ``typed`` 32k endpoints to the live revision
#: (2026-11-30). The control arm ``C`` and the ``E``/``F`` fine-tuning parent are the *same*
#: checkpoint: the frozen ``independent_arm_argument`` requires parameter parity with ``C``, and
#: only the typed architecture has it (3,434,837 parameters in 163 tensors).
MIGRATED_TYPED = ROOT / "outputs/r7_s3_typed_endpoint_migrated_20261130_attempt01"
MIGRATION_RECEIPT = MIGRATED_TYPED / "migration_receipt.json"

#: The visit-gain migration, kept for reference only: it moved the ``incumbent`` endpoints
#: (3,286,037 parameters) and is **not** this round's control or parent. Reading it here would
#: reintroduce the parameter mismatch the round's own arm argument forbids, so no code path
#: below uses it.
MIGRATED_PARENTS = ROOT / "outputs/r7_s3_visit_gain_parent_migrated_20261126_attempt01"
PARENT_UPDATES = 32_132
MODEL_CODE_SHA = "a6cf6bbbdb2263e7da4e50e3d15562652d24101c02a1f2c8d55ee14d5036fda0"

#: The treated rate, measured on the closest comparable work: three ``typed`` arms at 1.4576 /
#: 1.4387 / 1.4186 s/update over a full 32,132-update run. 1.47 sits above all three.
TREATED_SECONDS_PER_UPDATE = 1.47
MEASURED_SECONDS_PER_EVALUATION = 3_200.0
ENVELOPE_MARGIN = 2.0

#: Two training arms per seed (``E`` and ``F``); ``D`` is inference only. 2 x 32,132 updates at the
#: treated rate plus five-lead scoring, with the declared margin.
PLANNED_SECONDS = 260_000.0
HARD_CAP_SECONDS = 700_000.0
PER_SEED_SECONDS = 330_000.0

ESTIMATED_PEAK_BYTES = 9_728 * 2**20
HEADROOM_MARGIN_BYTES = 512 * 2**20
DEVICE_MODE = "dual"
#: The card this round declares as its primary. ``protocol_fields`` takes it positionally-ish
#: (keyword-only, no default) and derives the candidate order from it, so a protocol that omits
#: it cannot freeze at all. The value is the first card of the host's two-card pair, the same one
#: every recent round declares.
GPU_UUID = "GPU-408ad137-a60e-6a04-e2c8-22f5f64e5e3b"

#: The primary family: the four channels the physical pathway consumes. Fixed by the model's own
#: declaration and reused so the criterion is comparable with the previous round.
FAMILY_PRIMARY_CHANNELS = ("t500", "t850", "u850", "v850")
FAMILY_PRIMARY_LABEL = "physical-pathway-inputs"
FAMILY_SECONDARY_LABEL = "other-channels"

ALPHA_FAMILY = 0.05
BLOCK_LENGTH_CASES = 28
RESAMPLES = 4_000
RESAMPLE_SEED = 41

#: The dimensionless gain floor, unchanged from the previous round so the 48 h test is the same test.
MINIMUM_CELL_GAIN_SKILL = 0.001
MINIMUM_CHANNELS_PER_FAMILY = 2
MINIMUM_FAMILY_CASES = 400

Z500_72H_TOLERANCE = 0.05
MAX_WORSE_CELL_FRACTION = 0.5

INDEPENDENT_ARM_ARGUMENT = (
    "The three arms share one projection operator and differ only in where it is applied. The "
    "operator has no parameters and adds no input channel: it enforces z250 >= z500 >= z850 and "
    "q850, q500 >= 0 in physical units, both of which hold in the analysis with a wide margin. "
    "Therefore D, E and F have the same parameter count and see exactly the same information as the "
    "control arm C, and any difference between them is the constraint's own contribution. No "
    "placebo arm is required, because there is no added information to permute away -- unlike the "
    "urban-static round, where the treatment added eight fields and a shuffled-field control was "
    "mandatory.")

LIMITATIONS = [
    "imposing a hard constraint shrinks the hypothesis space, so a small increase in mean RMSE is an "
    "expected cost rather than a failure; the primary criterion is therefore 48 h on the physical "
    "family, not an average over leads",
    "the geopotential ordering constraint may be inert: the previous rounds never measured whether "
    "this model violates it. Phase 0 measures that before any training, and an inert result stops "
    "the round",
    "the two training arms change training_code_sha256, so this round is not bit-comparable with the "
    "in-protocol round; the comparison is metric-level and is stated as such",
    "each lead scores a slightly different case set; the families are built on the case-key "
    "intersection shared by all five leads, as in the previous round",
    "the climatology denominator is a train-only month-hour grid mean held fixed across arms; "
    "uncertainty in it is not propagated",
    "the simultaneous interval is over initialisation times and covers the family-wise error rate; "
    "seed-to-seed variability is covered separately by the three-seed sign rule",
    "z500 at 72 h already worsened between p4000 and p1600 in the throughput ladder, so the dynamics "
    "guard can fail for reasons unrelated to the constraint",
    "development screening on one 65x65 instance (2000-2021 train / 2022 val, 17 channels)",
    "the 2023 test split stays sealed; r = 0",
    "GPU runs are co-resident; latency and memory observations include neighbour load",
]


def _arm_path(relative: Path) -> str:
    return str(relative.relative_to(ROOT))


def registered_spec() -> dict:
    """The control arm's production spec, read from the migrated typed endpoint's contract.

    This used to read the ``incumbent`` endpoint and strip the pathway, which (a) cannot load at
    all on the live tree and (b) describes a different model from ``C``. The typed contract is
    the one the round's arms actually share, so it is the one returned here.
    """
    from training.r7_experiment import load_checkpoint

    reference = control_checkpoint(SEEDS[0])
    spec = dict(load_checkpoint(reference)["contract"]["model"])
    if int(spec.get("in_channels", 0)) != 17:
        raise RuntimeError("the reference spec is not the 17-channel instance")
    if spec.get("typed_evidence_mode") != "typed_routing":
        raise RuntimeError("the reference spec is not the typed arm the control names")
    return spec


def control_checkpoint(seed: int) -> Path:
    """The migrated ``typed`` 32k endpoint that names the control arm ``C``.

    The archived endpoint was written under ``59340710...`` and the live tree is
    ``a6cf6bbb...``, so it cannot be loaded directly. ``scripts/migrate_r7_s3_typed_endpoints.py``
    installed the same bytes under the current identity (verified per seed by a state digest that
    is equal before and after), which is the documented model-only migration and not a
    substitution of a different model.
    """
    path = MIGRATED_TYPED / f"seed{seed}/typed_endpoint_{PARENT_UPDATES:07d}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"the control arm checkpoint is missing: {path}")
    return path


def parent_checkpoint(seed: int) -> Path:
    """The migrated typed 32k endpoint ``E`` and ``F`` fine-tune from.

    **This is the same checkpoint ``C`` is scored from, deliberately.** The frozen
    ``independent_arm_argument`` requires ``E`` and ``F`` to hold "the same parameter count and
    see exactly the same information as the control arm ``C``"; the typed endpoint carries
    3,434,837 parameters in 163 tensors while the incumbent endpoint the visit-gain round
    migrated carries 3,286,037 in 155. Fine-tuning from the incumbent parent would have put a
    model swap inside every ``arm - C`` difference, so the typed endpoint is both the control
    and the fine-tuning parent.
    """
    return control_checkpoint(seed)


def parent_pin(seed: int):
    """The migrated typed endpoint plus its digest, re-checked against the migration receipt."""
    from training.r7_arm_harness import sha256_file
    from training.r7_experiment import model_code_digest

    if seed not in SEEDS:
        raise ValueError(f"declared seeds are {SEEDS}; {seed} is not among them")
    receipt = json.loads(MIGRATION_RECEIPT.read_text(encoding="utf-8"))
    if receipt.get("current_model_code_sha256") != model_code_digest():
        raise RuntimeError("the migration was produced under a different model revision")
    path = parent_checkpoint(seed)
    observed = sha256_file(path)
    record = (receipt.get("seeds") or {}).get(str(seed)) or {}
    if record and record.get("migrated_sha256") not in (None, observed):
        raise RuntimeError(f"parent seed {seed} drifted from its migration receipt")
    return path, observed


def store_constants() -> dict:
    """The store's channel order and its ``mean``/``std`` arrays, for the projection."""
    import numpy as np
    import zarr

    root = zarr.open_group(str(STORE), mode="r")
    channels = [str(name) for name in root.attrs["channels"]]
    return {"channels": channels,
            "mean": np.asarray(root["normalization_mean"][:], dtype=np.float64).tolist(),
            "std": np.asarray(root["normalization_std"][:], dtype=np.float64).tolist()}


def store_channels() -> list[str]:
    """The channel order alone, for readings and verdicts that need to address cells."""
    return store_constants()["channels"]


def families() -> dict:
    """The two families, partitioned by mechanism exactly as in the previous round."""
    from model.r7_process_tensor_diagnostics import TYPED_EVIDENCE_CHANNELS

    constants = store_constants()
    channels = constants["channels"]
    primary = tuple(TYPED_EVIDENCE_CHANNELS)
    if primary != FAMILY_PRIMARY_CHANNELS:
        raise RuntimeError("the pathway's declared channels moved; the primary family is frozen")
    missing = [name for name in primary if name not in channels]
    if missing:
        raise RuntimeError(f"the pathway reads channels the store does not carry: {missing}")
    secondary = tuple(name for name in channels if name not in primary)
    return {
        FAMILY_PRIMARY_LABEL: {"channels": list(primary),
                               "grids": len(primary) * len(LEADS),
                               "rule": "the channels typed_local_fields consumes"},
        FAMILY_SECONDARY_LABEL: {"channels": list(secondary),
                                 "grids": len(secondary) * len(LEADS),
                                 "rule": "every other channel, tested as its own family"},
    }


def envelope() -> dict:
    """One seed's requirement recomputed from the treated rate, versus the frozen envelope.

    A seed worker runs **two** training arms (``E`` and ``F``); ``D`` is inference only and is priced
    separately. The requirement and the envelope are independent numbers, so a test can compare them
    instead of comparing the envelope to a copy of itself -- the defect that made the in-protocol
    round's guard green while its run was doomed.
    """
    training_arms = 2
    need = training_arms * (UPDATES * TREATED_SECONDS_PER_UPDATE + MEASURED_SECONDS_PER_EVALUATION)
    return {
        "treated_seconds_per_update": TREATED_SECONDS_PER_UPDATE,
        "seconds_per_evaluation": MEASURED_SECONDS_PER_EVALUATION,
        "updates": UPDATES,
        "training_arms_per_seed": training_arms,
        "need_seconds": round(need, 1),
        "need_hours": round(need / 3_600.0, 3),
        "per_seed_seconds": PER_SEED_SECONDS,
        "margin": round(PER_SEED_SECONDS / need, 4),
        "declared_margin": ENVELOPE_MARGIN,
        "sufficient": bool(PER_SEED_SECONDS >= ENVELOPE_MARGIN * need),
        "hard_cap_seconds": HARD_CAP_SECONDS,
        "waves": 2,
        "hard_cap_covers_waves": bool(HARD_CAP_SECONDS >= 2 * PER_SEED_SECONDS),
        "rule": ("the envelope is sized from the measured treated rate with a declared multiple; "
                 "the guard compares it to this requirement, never to a copy of the envelope"),
    }


def preflight() -> dict:
    """Exit (f): the clauses live in the preflight module and run by name."""
    clauses = preflight_module.evaluate()
    parents = {}
    for seed in SEEDS:
        path, digest = parent_pin(seed)
        parents[str(seed)] = {"path": _arm_path(path), "sha256": digest,
                              "control": _arm_path(control_checkpoint(seed))}
    return {
        "format": FORMAT, "stage": STAGE,
        "store": _arm_path(STORE), "val_manifest": _arm_path(VAL_MANIFEST),
        "parents": parents, "families": families(), "envelope": envelope(),
        "clauses": clauses["clauses"],
        "f_preflight_passed": clauses["f_preflight_passed"],
        "scientific_claim": False, "test_read": False, "r": 0, "gpu_hours": 0.0,
        "limitations": ["this is a preflight, not a reading: it synthesises inputs and touches no "
                        "forecast, no validation case and no test case"],
    }


def arm_registry() -> list[dict]:
    """The nine arm records: three placements x three seeds.

    Each record carries the control checkpoint and the trained parent. ``D`` records the control's
    checkpoint as its own, because the readout arm *is* the control model with ``P`` at scoring time;
    ``E`` and ``F`` record the migrated 32k parent they fine-tune from.
    """
    records = []
    for seed in SEEDS:
        parent, digest = parent_pin(seed)
        control = control_checkpoint(seed)
        for arm in ARMS:
            records.append({
                "arm": arm, "seed": seed,
                "projection": {
                    "kind": "hard-constraint",
                    "constraints": ["z250 >= z500 >= z850", "q850 >= 0", "q500 >= 0"],
                    "space": "physical",
                    "has_parameters": False,
                    "placement": ("readout" if arm == READOUT
                                  else "loss" if arm == TRAINED else "penalty"),
                    "penalty_weight": (0.0 if arm != PENALTY else PENALTY_WEIGHT),
                },
                "control": {"checkpoint": _arm_path(control), "record_id": CONTROL_RECORD},
                "parent": {"checkpoint": _arm_path(parent), "sha256": digest,
                           "endpoint_updates": PARENT_UPDATES},
                "updates": (0 if arm == READOUT else UPDATES),
            })
    if len(records) != len(ARMS) * len(SEEDS):
        raise RuntimeError("the registry does not hold the predeclared nine arms")
    return records


def _frozen_constants() -> dict:
    return {
        "format": FORMAT, "stage": STAGE,
        "arms": [{"arm": name, "placement": placement}
                 for name, placement in ((READOUT, "readout"), (TRAINED, "loss"),
                                         (PENALTY, "penalty"))],
        "seeds": list(SEEDS), "lead_hours": list(LEADS), "step_hours": STEP_HOURS,
        "updates": UPDATES, "batch_size": BATCH_SIZE, "steps": STEPS,
        "lr": LR, "warmup_updates": WARMUP, "weight_decay": WEIGHT_DECAY, "clip": CLIP,
        "physical_weights": list(PHYSICAL_WEIGHTS),
        "checkpoint_every": CHECKPOINT_EVERY,
        "train_manifest": _arm_path(TRAIN_MANIFEST),
        "val_manifest": _arm_path(VAL_MANIFEST), "store": _arm_path(STORE),
        # The channel order the projection and the verdict both address cells by. Frozen here,
        # from the store, because three consumers read it off the protocol: ``projection_for``
        # (which refuses to build if the store's order moved after freeze), the readings assembly
        # (which copies it into ``readings.json``) and the verdict (which addresses cells by name).
        # It was missing, so ``stage prepare`` died on ``KeyError: 'channel_order'`` before any
        # GPU second -- a freeze-time interface gap, not a data problem.
        "channel_order": store_channels(),
        "scientific_claim": False, "test_read": False, "r": 0,
        "independent_arm_argument": INDEPENDENT_ARM_ARGUMENT,
        "control_round": {"record_id": CONTROL_RECORD, "run": _arm_path(CONTROL_RUN)},
        "families": families(), "envelope": envelope(),
        "budgets": {"planned_seconds": PLANNED_SECONDS, "hard_cap_seconds": HARD_CAP_SECONDS,
                    "per_seed_seconds": PER_SEED_SECONDS,
                    "soft_rule": ("a soft overrun continues and is recorded; only the envelope "
                                  "truncates a worker, and a truncated worker is not a pass"),
                    "decision": "0121"},
        "exits": {
            "primary": (f"a placement arm clears the primary family at {PRIMARY_LEAD_HOURS} h: at "
                        f"least one cell's simultaneous interval excludes zero in the improving "
                        f"direction, the clearing cells span at least "
                        f"{MINIMUM_CHANNELS_PER_FAMILY} channels, every clearing cell agrees in "
                        f"sign on all three seeds, and the largest reaches the skill floor"),
            "bonus": f"the same rule also holds at {BONUS_LEAD_HOURS} h",
            "placement": "the relative size of readout, trained and penalty answers where physics pays",
            "form": "trained (hard) versus penalty (soft) at the same knowledge",
            "components": "the moment decomposition says whether a win is bias, amplitude or correlation",
            "inert": ("if the projection changes nothing, the readout arm must be bit-identical to "
                      "the control; a difference there is an implementation defect, not an effect"),
            "reading_rule": ("a family with no arm contrast is null (untested), never false and "
                             "never true. A lead that only moves at 6/12/24 h does not satisfy the "
                             "primary criterion."),
        },
        "thresholds": {
            "primary_lead_hours": PRIMARY_LEAD_HOURS, "bonus_lead_hours": BONUS_LEAD_HOURS,
            "alpha_family": ALPHA_FAMILY, "block_length_cases": BLOCK_LENGTH_CASES,
            "resamples": RESAMPLES, "resample_seed": RESAMPLE_SEED,
            "minimum_cell_gain_skill": MINIMUM_CELL_GAIN_SKILL,
            "minimum_channels_per_family": MINIMUM_CHANNELS_PER_FAMILY,
            "minimum_family_cases": MINIMUM_FAMILY_CASES,
            "z500_72h_tolerance": Z500_72H_TOLERANCE,
            "max_worse_cell_fraction": MAX_WORSE_CELL_FRACTION,
        },
        "limitations": LIMITATIONS,
    }


def freeze(output, *, started, deadline, code_archive, code_commit, code_sha256):
    """Write the preparation protocol, including the nine-arm registry."""
    from training.r7_device_selection import protocol_fields
    from training.r7_experiment import canonical_digest

    measured = envelope()
    if not measured["sufficient"]:
        raise RuntimeError(f"the per-seed envelope {PER_SEED_SECONDS} s is only "
                           f"{measured['margin']}x the {measured['need_seconds']} s the treated "
                           f"rate requires; declaring {ENVELOPE_MARGIN}x is the frozen contract")
    body = {**_frozen_constants(),
            "registry": arm_registry(),
            "estimated_peak_bytes": ESTIMATED_PEAK_BYTES,
            **protocol_fields(DEVICE_MODE, single_uuid=GPU_UUID),
            "headroom_margin_bytes": HEADROOM_MARGIN_BYTES,
            "execution_mode": "direct owned bounded workers, no descendants; failure stops this attempt",
            "planned_seconds": PLANNED_SECONDS, "hard_cap_seconds": HARD_CAP_SECONDS,
            "per_seed_seconds": PER_SEED_SECONDS,
            "started_perf_counter": started, "deadline_perf_counter": deadline,
            "identity": "metadata and the arm registry prepared in a bounded CPU worker below",
            "code_archive_input": str(code_archive), "code_commit": code_commit,
            "code_zip_sha256": code_sha256}
    body.pop("protocol_sha256", None)
    body["protocol_sha256"] = canonical_digest(body)
    _write_exclusive(Path(output) / "preparation_protocol.json", body)
    return body


def train_windows() -> dict:
    """The train windows the training contract must declare, discovered from the manifest."""
    from data.r7_long_rollout_dataset import preflight_long_rollout_windows

    found = preflight_long_rollout_windows(str(TRAIN_MANIFEST), physical_steps=12)
    return {"window_sha256": found["window_sha256"],
            "excluded_sample_ids": list(found["excluded_sample_ids"])}


def prepared_protocol(output):
    """Add the live identities and the measured (f); a failing preflight writes no protocol."""
    from training.r7_arm_harness import sha256_file
    from training.r7_experiment import canonical_digest, dataset_identity, model_code_digest
    from training.r7_long_rollout_runner import training_code_digest

    output = Path(output)
    preliminary = json.loads((output / "preparation_protocol.json").read_text(encoding="utf-8"))
    if preliminary["protocol_sha256"] != canonical_digest(
            {key: value for key, value in preliminary.items() if key != "protocol_sha256"}):
        raise RuntimeError("preparation protocol digest mismatch")
    measurements = preflight()
    if not measurements["f_preflight_passed"]:
        raise RuntimeError(f"exit (f) failed before any GPU second was spent: "
                           f"{ {name: clause['passed'] for name, clause in measurements['clauses'].items()} }")
    train_identity, _ = dataset_identity(TRAIN_MANIFEST)
    val_identity, _ = dataset_identity(VAL_MANIFEST)
    for label, value in (("train", train_identity), ("validation", val_identity)):
        if not isinstance(value, str) or len(value) < 32:
            raise RuntimeError(f"the {label} data identity is not a digest: {value!r}")
    body = {**preliminary,
            "model_code_sha256": model_code_digest(),
            "training_code_sha256": training_code_digest(),
            "train_data_identity": train_identity, "val_data_identity": val_identity,
            "train_windows": train_windows(), "source_sha256": SOURCE_SHA256,
            "train_manifest_sha256": sha256_file(TRAIN_MANIFEST),
            "val_manifest_sha256": sha256_file(VAL_MANIFEST),
            "preflight": measurements,
            "execution_files_sha256": {name: sha256_file(ROOT / name)
                                       for name in execution_files()}}
    body.pop("protocol_sha256", None)
    body["protocol_sha256"] = canonical_digest(body)
    _write_exclusive(output / "prepared_protocol.json", body)
    return body


def validate_protocol(output):
    """Re-check every frozen identity, the parents, the envelope and the preflight."""
    from training.r7_arm_harness import sha256_file
    from training.r7_experiment import canonical_digest, model_code_digest
    from training.r7_long_rollout_runner import training_code_digest

    body = json.loads((Path(output) / "protocol.json").read_text(encoding="utf-8"))
    if body["protocol_sha256"] != canonical_digest(
            {key: value for key, value in body.items() if key != "protocol_sha256"}):
        raise RuntimeError("frozen protocol digest mismatch")
    if model_code_digest() != body["model_code_sha256"]:
        raise RuntimeError("the model revision moved after freeze")
    if training_code_digest() != body["training_code_sha256"]:
        raise RuntimeError("the training revision moved after freeze")
    for name, expected in body["execution_files_sha256"].items():
        if sha256_file(ROOT / name) != expected:
            raise RuntimeError(f"execution source changed: {name}")
    if set(body["execution_files_sha256"]) != set(execution_files()):
        raise RuntimeError("incomplete execution source inventory")
    if body.get("test_read") is not False or body.get("scientific_claim") is not False:
        raise RuntimeError("this round claims nothing and never reads the test split")
    for label in ("train_data_identity", "source_sha256", "val_manifest_sha256"):
        value = body.get(label)
        if not isinstance(value, str) or len(value) < 32:
            raise RuntimeError(f"the frozen {label} is not a digest: {value!r}")
    measured = body["preflight"]
    if measured.get("f_preflight_passed") is not True:
        raise RuntimeError("the frozen preflight did not pass")
    if measured["envelope"]["sufficient"] is not True:
        raise RuntimeError("the frozen envelope does not cover the treated requirement")
    registry = body["registry"]
    if len(registry) != len(ARMS) * len(SEEDS):
        raise RuntimeError(f"the frozen registry holds {len(registry)} arms")
    for record in registry:
        if sha256_file(ROOT / record["parent"]["checkpoint"]) != record["parent"]["sha256"]:
            raise RuntimeError(f"arm {record['arm']}/seed{record['seed']} parent moved")
        if not (ROOT / record["control"]["checkpoint"]).is_file():
            raise RuntimeError(f"arm {record['arm']}/seed{record['seed']} control is missing")
    if sha256_file(VAL_MANIFEST) != body["val_manifest_sha256"]:
        raise RuntimeError("the validation manifest moved after freeze")
    return body


def execution_files():
    """Decision 0067: this round's import closure, from a named entry file."""
    from tools.r7_explicit_inventory import explicit_execution_files
    return explicit_execution_files("scripts/study_r7_s3_projection.py",
                                    extra=("scripts/r7_s3_projection_protocol.py",
                                           "scripts/r7_s3_projection_preflight.py",
                                           "scripts/r7_s3_projection_verdict.py",
                                           "scripts/r7_s3_physics_projection.py",
                                           "scripts/r7_s3_physics_projection_probe.py",
                                           "training/r7_rollout_moments.py"))


def _write_exclusive(path: Path, body: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(body, handle, indent=2, ensure_ascii=False, allow_nan=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args(argv)
    if not arguments.preflight_only:
        raise SystemExit("this module is the protocol layer; the round runs through "
                         "`r7_round.py stage`. Use --preflight-only for the (f) gate.")
    from scripts.r7_m3_offline import deny_network
    deny_network()
    measurements = preflight()
    payload_body = {"format": FORMAT, "stage": STAGE, "scientific_claim": False,
                    "test_read": False, "gpu_hours": 0.0, **measurements}
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(
            json.dumps(payload_body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"f_preflight_passed": measurements["f_preflight_passed"],
                      "clauses": {name: clause["passed"]
                                  for name, clause in measurements["clauses"].items()},
                      "envelope": {key: measurements["envelope"][key]
                                   for key in ("need_hours", "per_seed_seconds", "margin",
                                               "sufficient", "hard_cap_covers_waves")},
                      "family_grids": {name: family["grids"]
                                       for name, family in measurements["families"].items()},
                      "out": str(arguments.out) if arguments.out else None}, indent=2))
    return 0 if measurements["f_preflight_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
