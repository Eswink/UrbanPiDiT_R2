"""The physics-placement driver: readout, in-training projection, and soft penalty.

Three arms against one control, all at the same dose and from the same parent::

    C  control     the previous round's typed 32k endpoint, already registered, not retrained
    D  readout     C scored through ``P`` at evaluation time -- no training at all
    E  trained     fine-tuned 32,132 updates with ``P`` between the forward pass and the loss
    F  penalty     fine-tuned 32,132 updates with the same constraint as an additive cost, unprojected

``P`` has no parameters and adds no input channel, so ``D``, ``E`` and ``F`` see exactly what ``C``
sees. That is what makes ``arm - C`` attributable, and it is why this round needs no placebo: there
is no added information to permute away.

**Phase order is the point.** The activation probe runs first and can stop the round for about two
GPU-hours. A projection the model never violates is a no-op, and discovering that after paying for
two training arms would be the expensive way to learn it.

Layout written under the attempt directory::

    activation.json                    phase 0: violation rate per arm and lead
    seed41/evaluation/readout/lead_XXXh/...      D, scored through the same evaluate_local
    seed41/training/{trained,penalty}/update_*.pt
    seed41/evaluation/{trained,penalty}/lead_XXXh/...
    seed41_{arm}_receipt.json          digest, s/update, evaluations
    seed41_{arm}_partial_receipt.json  only when an arm stopped short of its endpoint
    readings.json                      per-arm tables, moment decomposition, verdict
    archive_receipt.json               code identity

**The control is scored, not assumed.** ``C``'s five leads are re-scored in this attempt's own
directory. Reusing the previous attempt's CSVs would compare two rounds' scoring stacks as well as
two arms, and the moment decomposition does not exist in that older output.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import r7_s3_projection_protocol as proto
from training import r7_device_selection as devices

SEEDS = proto.SEEDS
LEADS = proto.LEADS
PER_SEED_SECONDS = proto.PER_SEED_SECONDS
#: The stage wrapper (``tools/r7_round_stages.py``, ``DRIVER_REQUIRED_NAMES``) reads the budget
#: off the driver, not off the protocol module, so these are re-exported here the way every
#: sibling driver does. Without them ``r7_round.py freeze`` refuses the driver outright.
PLANNED_SECONDS = proto.PLANNED_SECONDS
HARD_CAP_SECONDS = proto.HARD_CAP_SECONDS

#: The probe length for the training arms. 400 updates is 0.012 epochs: long enough that allocation
#: and autotuning stop dominating the measured rate, short enough that being wrong costs minutes.
PROBE_UPDATES = 400
#: An arm is refused when its extrapolated completion exceeds this fraction of the remaining
#: envelope. The headroom is not spent: the same worker also pays for five-lead scoring.
REFUSAL_FRACTION = 0.60


def freeze(output, *, started, deadline, code_archive, code_commit, code_sha256):
    return proto.freeze(output, started=started, deadline=deadline, code_archive=code_archive,
                        code_commit=code_commit, code_sha256=code_sha256)


def envelope_check(*, probe_seconds_per_update: float, updates: int,
                   evaluation_seconds: float, remaining_seconds: float,
                   arms_left: int = 1) -> dict:
    """Whether the remaining arms can finish, from the rate the probe measured.

    Recomputed rather than compared against a frozen constant, so a rate worse than the one that
    sized the envelope shows up here. The previous round's guard read the same constant the
    envelope was built from, which made it structurally green while its run was already doomed.
    """
    per_arm = int(updates) * float(probe_seconds_per_update) + float(evaluation_seconds)
    need = max(1, int(arms_left)) * per_arm
    fraction = (need / remaining_seconds) if remaining_seconds > 0 else float("inf")
    return {
        "probe_seconds_per_update": round(float(probe_seconds_per_update), 4),
        "updates": int(updates), "arms_left": max(1, int(arms_left)),
        "per_arm_seconds": round(per_arm, 1), "need_seconds": round(need, 1),
        "remaining_seconds": round(float(remaining_seconds), 1),
        "fraction_of_remaining": (round(fraction, 4) if math.isfinite(fraction) else None),
        "refusal_fraction": REFUSAL_FRACTION,
        "permitted": bool(math.isfinite(fraction) and fraction <= REFUSAL_FRACTION),
        "rule": ("the envelope is a prediction; this re-derives the requirement from the measured "
                 "rate and refuses before the arm is doomed rather than after"),
    }


def measured_rate(progress_path: Path, after_update: int) -> float | None:
    """Seconds per update over the second half of a run's own progress log."""
    path = Path(progress_path)
    if not path.is_file():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    usable = [row for row in rows
              if isinstance(row.get("update"), int)
              and isinstance(row.get("elapsed_seconds"), (int, float))]
    if len(usable) < 2:
        return None
    latest = usable[-1]
    if int(latest["update"]) < after_update:
        return None
    earlier = next((row for row in reversed(usable)
                    if int(row["update"]) <= max(1, int(latest["update"]) // 2)), None)
    if earlier is None or int(latest["update"]) <= int(earlier["update"]):
        return None
    delta_updates = int(latest["update"]) - int(earlier["update"])
    delta_seconds = float(latest["elapsed_seconds"]) - float(earlier["elapsed_seconds"])
    if delta_updates <= 0 or delta_seconds <= 0.0:
        return None
    return delta_seconds / delta_updates


def declared_device(body: dict) -> str:
    """The torch device string for this worker, after the frozen card is pinned.

    ``devices.assigned_uuid`` returns a **UUID** (``GPU-408ad137-...``), and handing that to
    ``select_device`` raises ``RuntimeError: Invalid device string`` because ``torch.device``
    only accepts an index. The working rounds pin the UUID through ``CUDA_VISIBLE_DEVICES`` and
    then address ``cuda:0``, which is what this does: the pin makes the declared card the only
    visible one, so index 0 *is* that card and no other card can be reached by mistake.
    """
    from training.r7_s3_v3_screen import pin_declared_gpu

    pin_declared_gpu(devices.assigned_uuid(body))
    return "cuda:0"


def projection_for(body: dict):
    """The operator, built from the store's own constants and the frozen channel order."""
    from scripts.r7_s3_physics_projection import build

    constants = proto.store_constants()
    if list(constants["channels"]) != list(body["channel_order"]):
        raise RuntimeError("the store's channel order moved after freeze")
    return build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})


def activation(output: Path, body: dict, seed: int, deadline: float) -> dict:
    """Phase 0: how often the projection would change a column of the control's forecast.

    This is the measurement the round rests on, and it needs no training: the control checkpoint is
    loaded, rolled out over the validation split, and each lead's forecast is checked for
    ``z250 >= z500 >= z850`` and non-negative humidity **in physical units**. A rate below the frozen
    threshold on every lead makes the projection inert, and an inert projection cannot change any
    metric -- so the round would compare three arms that are identical by construction.

    **This does not go through ``evaluate_local``.** That function writes a complete evaluation
    directory (RMSE, ACC, climatology, provenance) which would be a scored reading, not a preflight,
    and it would sit in the attempt tree looking like an arm's result. The rollout here is the same
    ``autoregressive_rollout`` the evaluation uses, driven directly, and nothing is written except
    this measurement.
    """
    import torch

    from model.r7_rollout import autoregressive_rollout, rollout_model_input
    from training.r7_evaluate import EvaluationPreparation
    from training.r7_experiment import load_checkpoint, make_model, select_device

    projection = projection_for(body)
    record = next(item for item in body["registry"]
                  if item["arm"] == proto.READOUT and int(item["seed"]) == seed)
    saved = load_checkpoint(ROOT / record["control"]["checkpoint"])
    model = make_model(saved["contract"]["kind"], saved["contract"]["model"])
    model.load_state_dict(saved["model"], strict=True)
    device = select_device(declared_device(body))
    model = model.to(device).eval()
    prepared = EvaluationPreparation(Path(body["val_manifest"]), deadline=deadline)
    report = {"scientific_claim": False, "test_read": False, "r": 0, "seed": seed,
              "threshold": proto.ACTIVATION_THRESHOLD, "leads": {},
              "limitations": ["a violation-rate measurement, not a skill reading: it scores no "
                              "forecast, reports no metric and writes no evaluation directory"]}
    worst = 0.0
    inference = {"reasoning_steps": int(body["steps"])}
    # The dataset builds one lead set at a time, so the loops are nested lead-first.
    with torch.no_grad():
        for lead in LEADS:
            dataset = prepared.dataset([lead])
            allowed = {record["init_time"] for record in prepared.reader.records}
            dataset.windows = [window for window in dataset.windows
                              if dataset.times[window[0][-1]].isoformat() in allowed]
            if not dataset.windows:
                raise RuntimeError(f"lead {lead}: no complete rollout window in the validation split")
            counters = {"n_columns": 0, "n_unordered": 0, "n_negative_humidity": 0}
            for position in range(min(proto.ACTIVATION_SAMPLES, len(dataset))):
                if time.perf_counter() >= deadline:
                    raise RuntimeError("deadline reached inside the activation probe")
                case = dataset[position]
                initial = rollout_model_input(
                    case, lead_hours=float(case["lead_time_hours"]), device=device)
                trajectory = autoregressive_rollout(
                    model, initial, lead_hours=[lead], step_hours=proto.STEP_HOURS,
                    history_interval_hours=proto.STEP_HOURS, inference_kwargs=inference)
                measured = projection.violations(trajectory.forecasts)
                counters["n_columns"] += int(measured["n_columns"])
                counters["n_unordered"] += int(measured["n_unordered_before"])
                counters["n_negative_humidity"] += int(measured["n_negative_humidity_before"])
            columns = max(1, counters["n_columns"])
            counters["unordered_fraction"] = counters["n_unordered"] / columns
            counters["negative_humidity_fraction"] = counters["n_negative_humidity"] / columns
            counters["n_cases"] = min(proto.ACTIVATION_SAMPLES, len(dataset))
            report["leads"][str(lead)] = counters
            worst = max(worst, counters["unordered_fraction"])
    report["worst_violation_fraction"] = worst
    report["projection_is_inert"] = bool(worst < proto.ACTIVATION_THRESHOLD)
    report["verdict"] = ("negative-projection-inert" if report["projection_is_inert"]
                         else "open-phase-1")
    _write_exclusive(output / "activation.json", report)
    return report


def _model_and_state(body: dict, seed: int, arm: str):
    """Build one training arm's model from the pinned migrated typed endpoint.

    The spec comes from the *parent's own contract*, not from ``proto.registered_spec()``. That
    helper reads the ``incumbent`` endpoint and strips the typed pathway, which produced a
    3,286,037-parameter model whose ``load_state_dict`` could not even accept the parent: the
    frozen ``independent_arm_argument`` requires ``E``/``F`` to match ``C``'s parameter count, and
    only the typed contract does.
    """
    from training.r7_arm_harness import sha256_file
    from training.r7_experiment import load_checkpoint, make_model, model_code_digest

    record = next(item for item in body["registry"]
                  if item["arm"] == arm and int(item["seed"]) == seed)
    parent = ROOT / record["parent"]["checkpoint"]
    if sha256_file(parent) != record["parent"]["sha256"]:
        raise RuntimeError(f"seed {seed} arm {arm}: the parent moved since freeze")
    saved = load_checkpoint(parent)
    if saved["model_code_sha256"] != model_code_digest():
        raise RuntimeError("the parent's code identity is not the current tree's")
    if int(saved["updates"]) != proto.PARENT_UPDATES:
        raise RuntimeError(f"the parent is at {saved['updates']} updates, not {proto.PARENT_UPDATES}")
    spec = dict(saved["contract"]["model"])
    if spec.get("typed_evidence_mode") != "typed_routing":
        raise RuntimeError(f"seed {seed} arm {arm}: the parent is not the typed arm "
                           f"(mode={spec.get('typed_evidence_mode')!r}); E/F must match C")
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = make_model("process", spec)
    model.load_state_dict(saved["model"], strict=True)
    return record, parent, model, dict(saved["model"])


def _arm_contract(body: dict, spec: dict, parent: Path, parent_sha: str, arm: str, seed: int,
                  *, total_updates: int, description: str) -> dict:
    return {
        "kind": "process", "model": spec, "seed": seed,
        "data_identity": body["train_data_identity"], "source_sha256": body["source_sha256"],
        "protocol_sha256": body["protocol_sha256"],
        "training_code_sha256": body["training_code_sha256"],
        "total_updates": int(total_updates), "batch_size": int(body["batch_size"]),
        "steps": int(body["steps"]), "lr": float(body["lr"]),
        "warmup_updates": int(body["warmup_updates"]), "weight_decay": float(body["weight_decay"]),
        "clip": float(body["clip"]), "bf16": False, "process_weight": 0.0,
        "initialization": {
            "parent_run": str(proto.MIGRATED_PARENTS.relative_to(ROOT)),
            "parent_checkpoint": str(parent), "parent_checkpoint_sha256": parent_sha,
            "parent_endpoint_updates": proto.PARENT_UPDATES, "arm": arm,
            "description": description},
        "autoregression": {"physical_steps": 12,
                           "physical_weights": list(body["physical_weights"]),
                           "window_sha256": body["train_windows"]["window_sha256"],
                           "excluded_sample_ids": body["train_windows"]["excluded_sample_ids"],
                           "supervision": {"kind": "full_grid",
                                           "description": "every cell of the target grid is "
                                                          "supervised"}},
    }


def _attach(model, arm: str) -> dict:
    """Attach the constraint to the model instance; the checkpoint contract is untouched.

    ``PhysicsProjection`` is deliberately not an ``nn.Module``, so it never enters ``state_dict``:
    the state digest, the saved tensors and the digest check are all exactly what they would be
    without it. ``E`` projects inside the forward; ``F`` adds the violation as a cost and does not
    project. ``D`` never trains, so nothing is attached to anything it saves.
    """
    projection = projection_for_state()
    model.physics_projection = projection
    if arm == proto.TRAINED:
        model.physics_penalty_weight = 0.0
    elif arm == proto.PENALTY:
        # The penalty is applied by ``training_long_rollout`` from this attribute, and the projection
        # here is used only for its normalisation and its violation measure -- never to project.
        model.physics_penalty_weight = float(proto.PENALTY_WEIGHT)
    else:
        raise ValueError(f"{arm} does not train")
    return {"constraint": "z250>=z500>=z850 and q850,q500>=0",
            "placement": ("loss" if arm == proto.TRAINED else "penalty"),
            "penalty_weight": float(getattr(model, "physics_penalty_weight", 0.0)),
            "has_parameters": False}


def projection_for_state():
    """The operator without needing a prepared protocol, for the arm-attachment path."""
    from scripts.r7_s3_physics_projection import build

    constants = proto.store_constants()
    return build(constants["channels"], {"mean": constants["mean"], "std": constants["std"]})


def _train_arm(output: Path, body: dict, seed: int, arm: str, deadline: float) -> dict:
    """Fine-tune one training arm, then score its five leads."""
    import torch

    from training.r7_arm_harness import sha256_file
    from training.r7_long_rollout_runner import fine_tune_long_rollout

    record, parent, model, state = _model_and_state(body, seed, arm)
    attachment = _attach(model, arm)
    spec = dict(record["model"]["spec"])
    contract = _arm_contract(body, spec, parent, record["parent"]["sha256"], arm, seed,
                             total_updates=int(body["updates"]),
                             description=f"32k parent installed bit for bit; {arm} adds the frozen "
                                         f"physical constraint as {attachment['placement']}")
    folder = output / f"seed{seed}/training/{arm}"
    print(f"[seed {seed}] training {arm}: {body['updates']} updates", flush=True)
    checkpoint, report = fine_tune_long_rollout(
        Path(body["train_manifest"]), folder, model=model, contract=contract,
        parent_weights=state, physical_weights=tuple(body["physical_weights"]),
        steps=int(body["steps"]), updates=int(body["updates"]), lr=float(body["lr"]),
        warmup=int(body["warmup_updates"]), seed=seed, device_name=declared_device(body),
        deadline=deadline, batch_size=int(body["batch_size"]),
        checkpoint_every=int(body["checkpoint_every"]), loader=(4, 4))
    if int(report["updates_this_run"]) != int(body["updates"]):
        raise RuntimeError(f"seed {seed} arm {arm} did not reach the frozen endpoint")
    losses = [float(entry["loss"]) for entry in report["losses"]]
    if not all(math.isfinite(value) for value in losses):
        raise RuntimeError(f"seed {seed} arm {arm} produced a nonfinite training loss")
    receipt = {
        "seed": seed, "arm": arm, "constraint": attachment,
        "training_dir": str(Path(checkpoint).parent), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "training_report_sha256": sha256_file(Path(checkpoint).parent / "training_report.json"),
        "parent_checkpoint_sha256": record["parent"]["sha256"],
        "elapsed_seconds": report["elapsed_seconds"],
        "seconds_per_update": round(report["elapsed_seconds"] / int(body["updates"]), 4),
        "updates": int(body["updates"]), "batch_size": int(body["batch_size"]),
        "reasoning_steps": int(body["steps"]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "loss_curve": {"first": losses[0], "last": losses[-1],
                       "min": min(losses), "max": max(losses), "n": len(losses)},
        "evaluations": {}}
    receipt["evaluations"] = _score(output, body, seed, arm, Path(checkpoint), deadline)
    receipt["owned_cuda_reserved_peak_bytes"] = int(torch.cuda.max_memory_reserved())
    return receipt


def _score(output: Path, body: dict, seed: int, arm: str, checkpoint: Path, deadline: float,
           *, projection=None) -> dict:
    """Score five leads with the one evaluation path, optionally through the readout projection."""
    from training.r7_arm_harness import sha256_file
    from training.r7_evaluate import EvaluationPreparation, evaluate_local

    prepared = EvaluationPreparation(Path(body["val_manifest"]), deadline=deadline)
    evaluations = {}
    for lead in LEADS:
        destination = output / f"seed{seed}/evaluation/{arm}/lead_{lead:03d}h"
        print(f"[seed {seed}] arm {arm}: evaluating lead {lead}h", flush=True)
        provenance = evaluate_local(
            str(body["val_manifest"]), output_dir=destination, checkpoint=str(checkpoint),
            lead_hours=(lead,), max_samples=10**9, device_name=declared_device(body),
            reasoning_steps=int(body["steps"]), boundary_margins=proto.BOUNDARY_MARGINS,
            deadline=deadline, prepared=prepared, projection=projection)
        if provenance["n_evaluated"] < 1:
            raise RuntimeError(f"seed {seed} arm {arm} lead {lead}: nothing evaluated")
        evaluations[str(lead)] = {
            "dir": str(destination), "n_evaluated": provenance["n_evaluated"],
            "n_available_windows": provenance["n_available_windows"],
            "elapsed_seconds": provenance["elapsed_seconds"],
            "boundary_rmse_csv_sha256": sha256_file(destination / "boundary_rmse.csv"),
            "provenance_sha256": sha256_file(destination / "provenance.json")}
    return evaluations


def _readout(output: Path, body: dict, seed: int, deadline: float) -> dict:
    """``D``: the control's checkpoint scored through ``P``, with no training at all."""
    from training.r7_arm_harness import sha256_file

    record = next(item for item in body["registry"]
                  if item["arm"] == proto.READOUT and int(item["seed"]) == seed)
    control = ROOT / record["control"]["checkpoint"]
    if not control.is_file():
        raise FileNotFoundError(f"the control checkpoint is missing: {control}")
    projection = projection_for(body)
    receipt = {"seed": seed, "arm": proto.READOUT,
               "checkpoint": str(control), "checkpoint_sha256": sha256_file(control),
               "constraint": {"constraint": "z250>=z500>=z850 and q850,q500>=0",
                              "placement": "readout", "has_parameters": False},
               "updates": 0, "seconds_per_update": 0.0, "elapsed_seconds": 0.0,
               "parameters": None,
               "evaluations": _score(output, body, seed, proto.READOUT, control, deadline,
                                     projection=projection)}
    return receipt


def _partial(output: Path, body: dict, seed: int, arm: str, *, reason: str, detail: dict) -> dict:
    """The receipt a stopped arm writes, so the ledger cannot silently undercount it."""
    folder = output / f"seed{seed}/training/{arm}"
    progress = folder / "progress.jsonl"
    rows = []
    if progress.is_file():
        for line in progress.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    usable = [row for row in rows if isinstance(row.get("update"), int)
              and isinstance(row.get("elapsed_seconds"), (int, float))]
    reached = int(usable[-1]["update"]) if usable else 0
    elapsed = float(usable[-1]["elapsed_seconds"]) if usable else 0.0
    record = {"scientific_claim": False, "test_read": False, "r": 0,
              "seed": seed, "arm": arm, "status": "partial", "reason": reason,
              "updates_reached": reached, "updates_planned": int(body["updates"]),
              "elapsed_seconds": elapsed,
              "seconds_per_update": (round(elapsed / reached, 4) if reached else None),
              "gpu_hours_in_failed_attempt": round(elapsed / 3_600.0, 4),
              "progress_file": str(progress), "progress_rows": len(usable), "detail": detail,
              "limitations": ["a partial arm scored nothing; it is recorded so the ledger counts "
                              "the compute it consumed, and it contributes no reading to any "
                              "clause"]}
    _write_exclusive(output / f"seed{seed}_{arm}_partial_receipt.json", record)
    return record


def _seed(output: Path, body: dict, seed: int, deadline: float) -> dict:
    """One seed: control, readout, then the two training arms, each with its own receipt."""
    receipts = {}
    order = ((proto.CONTROL, None), (proto.READOUT, None),
             (proto.TRAINED, proto.TRAINED), (proto.PENALTY, proto.PENALTY))
    for arm, trains in order:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            _partial(output, body, seed, arm, reason="envelope-exhausted-before-start",
                     detail={"remaining_seconds": round(remaining, 1)})
            raise TimeoutError(f"deadline reached before seed {seed} arm {arm}")
        try:
            if arm == proto.CONTROL:
                record = next(item for item in body["registry"]
                              if item["arm"] == proto.READOUT and int(item["seed"]) == seed)
                control = ROOT / record["control"]["checkpoint"]
                receipt = {"seed": seed, "arm": proto.CONTROL,
                           "checkpoint": str(control),
                           "updates": proto.UPDATES,
                           "evaluations": _score(output, body, seed, proto.CONTROL, control,
                                                 deadline)}
            elif arm == proto.READOUT:
                receipt = _readout(output, body, seed, deadline)
            elif trains is None:
                raise ValueError(f"{arm} declares no training path")
            else:
                receipt = _train_arm(output, body, seed, arm, deadline)
        except BaseException as error:                      # noqa: BLE001 - recorded, then re-raised
            _partial(output, body, seed, arm, reason=f"{type(error).__name__}: {error}",
                     detail={"remaining_seconds": round(deadline - time.perf_counter(), 1),
                             "refusal_fraction": REFUSAL_FRACTION})
            raise
        _write_exclusive(output / f"seed{seed}_{arm}_receipt.json", receipt)
        receipts[arm] = receipt
        print(f"[seed {seed}] {arm}: done", flush=True)
    return {"seed": seed, "arms": {arm: {"checkpoint_sha256": receipt.get("checkpoint_sha256"),
                                         "evaluations": len(receipt["evaluations"])}
                                   for arm, receipt in receipts.items()}}


def worker(output, phase, seed, deadline):
    """One stage of this round, matching the wrapper's ``--worker`` contract.

    The wrapper's stage set is fixed at ``prepare / archive / seed / reading`` and refuses an
    unknown phase, so phase 0 (the activation measurement) cannot be its own stage. It runs inside
    ``prepare`` instead, before ``prepared_protocol.json`` is written: an inert projection must stop
    the round *before* the protocol is frozen, not after the envelope has been committed. A
    measurement that only reports and does not gate would leave the decision gate decorative.
    """
    from scripts.r7_m3_offline import deny_network
    deny_network()
    output = Path(output)
    print(f"[worker] phase={phase} seed={seed} out={output}", flush=True)
    if phase == "prepare":
        body = proto.prepared_protocol(output)
        measured = activation(output, body, SEEDS[0], float(body["deadline_perf_counter"]))
        if measured.get("projection_is_inert") is True:
            raise RuntimeError(
                f"the projection is inert: the worst violating fraction over every lead at seed "
                f"{SEEDS[0]} is {measured['worst_violation_fraction']}, below the frozen threshold "
                f"{proto.ACTIVATION_THRESHOLD}. An inert projection cannot change any metric, so the "
                f"round records negative-projection-inert and stops here rather than training two "
                f"arms that are identical by construction. The measurement is the reportable result.")
        return body
    if phase == "archive":
        return _archive(output, proto.validate_protocol(output))
    body = proto.validate_protocol(output)
    if deadline is None or not math.isfinite(deadline) or deadline > body["deadline_perf_counter"]:
        raise RuntimeError("worker deadline outside the frozen round")
    from training.r7_s3_v3_screen import pin_declared_gpu
    pin_declared_gpu(devices.assigned_uuid(body))
    if phase == "reading":
        from scripts import r7_s3_projection_assembly as assembly
        from scripts import r7_s3_projection_verdict as verdict_module
        assembled = assembly.readings(output, body)
        if not assembled.get("complete"):
            raise RuntimeError(
                "refusing to write readings.json: the round is incomplete, missing "
                f"{assembled.get('missing')}; an incomplete reading would become this stage's "
                "immutable receipt and the missing arms would never be scored")
        verdict_module.write(output / "readings.json", assembled)
        return
    if seed not in SEEDS or deadline - time.perf_counter() > PER_SEED_SECONDS:
        raise RuntimeError("seed/deadline differs from freeze")
    _write_exclusive(output / f"seed{seed}_receipt.json", _seed(output, body, seed, deadline))


def _archive(output: Path, body: dict) -> dict:
    """Verify the code archive's comment and execution sources match the freeze."""
    import hashlib
    from io import BytesIO
    import zipfile

    from training.r7_arm_harness import sha256_file

    archive = Path(body["code_archive_input"])
    if any(path.is_symlink() for path in (archive, *archive.parents)):
        raise ValueError("linked archive input forbidden")
    payload = archive.read_bytes()
    if hashlib.sha256(payload).hexdigest() != body["code_zip_sha256"]:
        raise RuntimeError("prepared code archive SHA mismatch")
    with zipfile.ZipFile(BytesIO(payload)) as zipped:
        if zipped.comment.decode() != body["code_commit"]:
            raise RuntimeError("archive commit differs from freeze")
        for name, expected in body["execution_files_sha256"].items():
            if name.endswith(".py") and hashlib.sha256(zipped.read(name)).hexdigest() != expected:
                raise RuntimeError(f"archive omits or changes execution source: {name}")
    with (output / "code_commit.txt").open("x", encoding="utf-8") as handle:
        handle.write(body["code_commit"] + "\n")
    with (output / "code.zip").open("xb") as handle:
        handle.write(payload)
    receipt = {"scientific_claim": False, "code_commit": body["code_commit"],
               "code_zip_sha256": sha256_file(output / "code.zip")}
    _write_exclusive(output / "archive_receipt.json", receipt)
    return receipt


def _write_exclusive(path: Path, body: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(body, handle, indent=2, ensure_ascii=False, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("prepare", "archive", "seed", "reading"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--deadline", type=float)
    arguments = parser.parse_args(argv)
    if not arguments.worker:
        raise SystemExit("this round is driven by `r7_round.py stage-seeds`; invoke the driver "
                         "with --worker <prepare|archive|activation|seed|reading>")
    worker(arguments.out, arguments.worker, arguments.seed, arguments.deadline)


if __name__ == "__main__":
    main()
