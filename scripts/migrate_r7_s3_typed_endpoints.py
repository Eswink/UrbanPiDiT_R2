"""Model-only migration of the three registered ``typed`` 32,132-update endpoints.

The physics-placement round names the previous round's **typed** endpoint as its control arm
``C``, and the protocol's frozen ``independent_arm_argument`` requires ``D``, ``E`` and ``F``
to have "the same parameter count and see exactly the same information as the control arm
``C``". ``typed`` carries 3,434,837 parameters in 163 tensors; the ``incumbent`` endpoint the
visit-gain round migrated carries 3,286,037 in 155. So the migrated ``incumbent`` checkpoints
that the round originally named as ``E``/``F`` parents are *not* the same model as ``C``, and
that gap -- not any projection -- would have been inside every ``arm - C`` difference.

The endpoints themselves were written under ``model_code_sha256 59340710...`` and the live tree
is ``a6cf6bbb...``, so ``training.r7_experiment.load_checkpoint`` refuses them by design. This
tool performs the documented model-only migration instead of weakening that guard, exactly as
``scripts/r7_s3_visit_gain_parent.py`` did for the incumbent endpoints on 2026-11-26.

What it proves, per seed, before a single weight is written:

1. the source checkpoint matches this module's frozen SHA256 pin;
2. the archived contract is self-consistent (``signature == canonical_digest(contract)``);
3. the endpoint really is the ``typed`` arm (``typed_evidence_mode == "typed_routing"`` and the
   eight ``typed_evidence.*`` tensors are present) -- migrating the wrong arm would silently
   restore exactly the defect this fixes;
4. the current model tree builds the archived spec to the same 163 tensor keys, shapes and
   dtypes;
5. the installed state digest equals the archived one, so the weights are the same bytes and
   only the code identity moved.

Scientific value: none. It never carries the optimizer, cursor or RNG forward.

Usage::

    python scripts/migrate_r7_s3_typed_endpoints.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FORMAT = "r7-s3-typed-endpoint-migration-v1"
SEEDS = (41, 42, 43)
ENDPOINT_UPDATES = 32_132
ARCHIVED_MODEL_CODE = "59340710623ca24c7ee59ebb5711f52193ebfbaa72ed4532b41bdd987f5d9324"
SOURCE_RUN = ROOT / "outputs/r7_s3_typed_evidence_in_protocol_20261120_attempt02"
CONTROL_RECORD = "s3-typed-evidence-in-protocol"
DEFAULT_OUT = ROOT / "outputs/r7_s3_typed_endpoint_migrated_20261130_attempt01"

#: Measured SHA256 of the three archived ``typed`` endpoints, so a moved source is refused
#: rather than silently migrated.
SOURCE_PINS = {
    41: "4b82f668355801fe78ad1b9fb1fc95c20ae355a54eb433f270cfdb1e8e1d7b55",
    42: "7642a95cfd95a466797eb969cc22ccdbcb20c1c5dd4582b2a5a9ac1da6fc3802",
    43: "562ca2482828acc473faa239eac78e53185d9b904f1067ca4086a21f8c11853d",
}

#: The typed endpoint's total, asserted rather than trusted: it is the whole reason this
#: migration exists and a shape change would make the comparison meaningless.
TYPED_PARAMETERS = 3_434_837


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_checkpoint(seed: int) -> Path:
    return SOURCE_RUN / f"seed{seed}/training/typed/update_{ENDPOINT_UPDATES:07d}.pt"


def migrate(out_root: Path) -> dict:
    """Install each seed's archived ``typed`` state under the current code identity."""
    from training.r7_arm_harness import sha256_file
    from training.r7_experiment import model_code_digest

    out_root = Path(out_root).resolve()
    current = model_code_digest()
    if current == ARCHIVED_MODEL_CODE:
        raise RuntimeError(
            "the live model digest still equals the archived one, so this migration has nothing "
            "to translate; refusing to produce a receipt that would look like an identity "
            "translation while proving nothing")
    if out_root.exists():
        raise RuntimeError(f"fresh migration output only: {out_root}")
    out_root.mkdir(parents=True, exist_ok=False)
    receipt = {
        "format": FORMAT, "scientific_claim": False, "test_read": False, "r": 0,
        "operation": "model-only state install; no optimizer, cursor or RNG carried forward",
        "archived_model_code_sha256": ARCHIVED_MODEL_CODE,
        "current_model_code_sha256": current,
        "migration_tool_sha256": sha256_file(Path(__file__)),
        "source_run": str(SOURCE_RUN.relative_to(ROOT)),
        "control_record": CONTROL_RECORD,
        "arm": "typed", "typed_evidence_mode": "typed_routing",
        "endpoint_updates": ENDPOINT_UPDATES,
        "typed_parameters": TYPED_PARAMETERS,
        "checks": ["source SHA256 vs frozen pin",
                   "archived contract/signature self-consistency",
                   "the endpoint is the typed arm (mode and pathway tensors)",
                   "tensor keys/shapes/dtypes/finite against the current tree",
                   "strict load_state_dict", "installed state digest vs archived digest",
                   "read-back digest and code identity"],
        "seeds": {},
    }
    for seed in SEEDS:
        receipt["seeds"][str(seed)] = migrate_seed(seed, out_root, current, receipt["checks"])
    with (out_root / "migration_receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return receipt


def migrate_seed(seed: int, out_root: Path, current: str, checks: list[str]) -> dict:
    """Install one seed's archived typed state and return its receipt entry."""
    import torch

    from training.r7_arm_harness import sha256_file
    from training.r7_autoregressive_runner import _state_digest
    from training.r7_experiment import canonical_digest, make_model, save_exclusive

    source = source_checkpoint(seed)
    if not source.is_file():
        raise FileNotFoundError(f"seed {seed}: the archived typed endpoint is missing: {source}")
    pinned = SOURCE_PINS[seed]
    if sha256_file(source) != pinned:
        raise RuntimeError(f"seed {seed}: the source drifted from its frozen pin")
    archived = torch.load(source, map_location="cpu", weights_only=True)
    if archived.get("format") != "r7-local-v1":
        raise ValueError(f"seed {seed}: source is not an r7-local-v1 checkpoint")
    if archived.get("model_code_sha256") != ARCHIVED_MODEL_CODE:
        raise ValueError(f"seed {seed}: source was not written under the archived revision")
    if int(archived.get("updates", -1)) != ENDPOINT_UPDATES:
        raise ValueError(f"seed {seed}: source is not at {ENDPOINT_UPDATES} updates")
    contract = dict(archived["contract"])
    if canonical_digest(contract) != archived.get("signature"):
        raise ValueError(f"seed {seed}: archived contract/signature is not self-consistent")
    spec = dict(contract["model"])
    if spec.get("typed_evidence_mode") != "typed_routing":
        raise ValueError(f"seed {seed}: source is not the typed arm "
                         f"(mode={spec.get('typed_evidence_mode')!r})")
    state = archived["model"]
    pathway = [name for name in state if name.startswith("typed_evidence.")]
    if len(pathway) != 8:
        raise ValueError(f"seed {seed}: expected the eight typed_evidence tensors, "
                         f"found {len(pathway)}")
    archived_digest = _state_digest(state)
    with torch.random.fork_rng(devices=[]):
        template = make_model("process", spec)
    expected = template.state_dict()
    if set(expected) != set(state):
        raise ValueError(f"seed {seed}: tensor keys differ between archived and current model "
                         f"code; missing={sorted(set(expected) - set(state))[:5]} "
                         f"extra={sorted(set(state) - set(expected))[:5]}")
    for name, reference in expected.items():
        value = state[name]
        if (not torch.is_tensor(value) or value.shape != reference.shape
                or value.dtype != reference.dtype or not torch.isfinite(value).all()):
            raise ValueError(f"seed {seed}: tensor {name} shape/dtype/finite contract differs")
    parameters = int(sum(value.numel() for value in state.values() if torch.is_tensor(value)))
    if parameters != TYPED_PARAMETERS:
        raise ValueError(f"seed {seed}: typed endpoint holds {parameters} parameters, "
                         f"not the frozen {TYPED_PARAMETERS}")
    template.load_state_dict(state, strict=True)
    if _state_digest(template.state_dict()) != archived_digest:
        raise ValueError(f"seed {seed}: installed state digest differs from the archived one")
    migrated_contract = dict(contract)
    migrated_contract["model_only_migration"] = {
        "archived_model_code_sha256": ARCHIVED_MODEL_CODE,
        "archived_contract_signature": archived.get("signature"),
        "archived_state_digest": archived_digest,
        "source_checkpoint_path": str(source),
        "source_checkpoint_sha256": pinned,
        "operation": "model-only state install; no optimizer, cursor or RNG carried forward",
        "checks": checks,
    }
    migrated_contract["model_code_sha256"] = current
    destination = out_root / f"seed{seed}" / f"typed_endpoint_{ENDPOINT_UPDATES:07d}.pt"
    save_exclusive(destination, {
        "format": "r7-local-v1", "model": state, "contract": migrated_contract,
        "signature": canonical_digest(migrated_contract),
        "updates": ENDPOINT_UPDATES, "epoch": int(archived.get("epoch", 0) or 0), "cursor": 0,
    })
    reloaded = torch.load(destination, map_location="cpu", weights_only=True)
    readback_digest = _state_digest(reloaded["model"])
    if (reloaded["model_code_sha256"] != current
            or int(reloaded["updates"]) != ENDPOINT_UPDATES
            or reloaded["signature"] != canonical_digest(reloaded["contract"])
            or readback_digest != archived_digest):
        raise ValueError(f"seed {seed}: migrated checkpoint failed its own read-back")
    return {
        "source_checkpoint_path": str(source), "source_checkpoint_sha256": pinned,
        "archived_contract_signature": archived.get("signature"),
        "archived_state_digest": archived_digest, "readback_state_digest": readback_digest,
        "state_digest_equal": readback_digest == archived_digest,
        "migrated_path": str(destination), "migrated_sha256": sha256_file(destination),
        "n_tensors": len(state), "typed_parameters": parameters,
        "typed_evidence_mode": spec["typed_evidence_mode"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arguments = parser.parse_args(argv)
    receipt = migrate(arguments.out)
    print(json.dumps({key: receipt[key] for key in
                      ("format", "archived_model_code_sha256", "current_model_code_sha256",
                       "typed_parameters", "endpoint_updates")}, indent=2))
    for seed, record in receipt["seeds"].items():
        print(f"seed {seed}: {record['n_tensors']} tensors, state_digest_equal="
              f"{record['state_digest_equal']}, {record['migrated_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
