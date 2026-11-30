"""Direct multi-physical-step supervision with full physical and internal-K BPTT.

Targets only supervise losses. Every 6 h transition, including zero-weighted
ones, pushes its final forecast into the next history without detaching. This
module selects neither a scientific horizon/threshold nor a training stage.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping

import torch
from torch import nn

from .r7_autoregressive_rollout import _advance_inputs, _draft_loss, _forward_final, _training_inputs
from .r7_recursive_losses import DRAFT_SUPERVISION_DEEP


@dataclass
class LongTrainingRolloutOutput:
    forecasts: torch.Tensor  # [B,N,C,H,W], graph retained
    loss: torch.Tensor
    per_step_losses: torch.Tensor  # [N], normalized all-draft supervision
    l6: torch.Tensor
    l12: torch.Tensor | None


class _DraftProjector:
    """Applies the round's hard physical constraint to every draft, in place of the raw drafts.

    ``P`` (``scripts/r7_s3_physics_projection``) has no parameters and enforces
    ``z250 >= z500 >= z850`` and ``q850, q500 >= 0`` in physical units. It is injected here, between
    the forward pass and the loss, because this module is where the drafts are produced and pushed
    into the next history -- and the loss is computed from ``drafts``, not from ``forecast``.

    ``_draft_loss`` validates ``forecast``'s shape and finiteness and then computes the loss from
    ``drafts``. So projecting ``forecast`` alone is worth exactly zero: the loss never sees it. Both
    are projected, and ``forecast`` is taken from the projected final draft so that
    ``_forward_final``'s ``torch.equal(drafts[:, -1], forecast)`` identity continues to hold for the
    *projected* pair. That identity is a precondition of the trajectory push, not an assertion about
    the raw model output.

    ``None`` -- the incumbent -- returns the forward pass untouched, byte for byte, so an arm without
    the constraint is bit-identical to the registered objective.
    """

    def __init__(self, projection, *, penalty_weight=0.0):
        self.projection = projection
        self.penalty_weight = float(penalty_weight)

    def apply(self, forecast: torch.Tensor, drafts: torch.Tensor):
        if self.projection is None:
            return forecast, drafts
        projected = self.projection(drafts)
        return projected[:, -1], projected

    def penalty(self, forecast: torch.Tensor) -> torch.Tensor | None:
        """The soft form of the same constraint: a differentiable violation measure.

        ``F`` deliberately does **not** project. It adds a squared violation of the same two
        constraints to the objective and leaves the forward pass alone, which is the classic PINN
        arrangement and the exact contrast the round wants: ``E`` makes the constraint
        unviolatable, ``F`` makes it expensive. Sharing the operator's geometry makes the two arms
        carry the same physical knowledge, so a difference between them is the *form*, not the
        physics.

        Measured in physical units and normalised by each channel's own ``std``, so the penalty is
        a number in squared normalised units and its weight means the same thing across the three
        geopotential levels. Returns ``None`` when the weight is zero, so the registered branch is
        reached without building a graph.
        """
        if self.projection is None or self.penalty_weight == 0.0:
            return None
        physical = self.projection.normalisation.to_physical(forecast)
        violation = self.projection.violation_magnitude(physical)
        return self.penalty_weight * violation.mean()


def validate_physical_weights(physical_weights) -> tuple[float, ...]:
    """Finite nonnegative numeric sequence, nonempty with at least one positive."""
    if isinstance(physical_weights, (str, bytes)):
        raise ValueError("physical_weights must be a sequence of finite nonnegative numeric weights")
    try:
        supplied = tuple(physical_weights)
    except TypeError as error:
        raise ValueError("physical_weights must be a sequence of finite nonnegative numeric weights") from error
    weights = []
    for value in supplied:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("physical_weights must be finite nonnegative numeric weights; bool/string forbidden")
        try:
            weight = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError("physical_weights must be finite nonnegative numeric weights") from error
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("physical_weights must be finite nonnegative numeric weights")
        weights.append(weight)
    if not weights or not any(weight > 0 for weight in weights):
        raise ValueError("physical_weights must be nonempty with at least one positive weight")
    return tuple(weights)


def _physical_targets(batch, history, physical_steps):
    targets = batch["physical_targets"]
    expected = (history.shape[0], physical_steps, *history.shape[2:])
    if (not torch.is_tensor(targets) or not targets.is_floating_point()
            or targets.shape != expected or targets.device != history.device or targets.dtype != history.dtype):
        raise ValueError("physical_targets must be floating [B,N,C,H,W] on the exact history grid/device/dtype")
    if not torch.isfinite(targets).all():
        raise ValueError("physical_targets must be finite")
    return targets


def training_long_rollout(model: nn.Module, batch: Mapping[str, torch.Tensor], reasoning_steps: int = 4,
                          *, physical_weights, supervision_mask=None,
                          draft_supervision=DRAFT_SUPERVISION_DEEP,
                          gradient_lambda=0.0, projector=None) -> LongTrainingRolloutOutput:
    """Weighted sum of unchanged K-axis draft losses over N physical 6 h steps.

    N is the number of physical weights, with no maximum horizon here. Known
    initialization calendar fields advance before every subsequent call; lead
    remains 6 h and regular relative history offsets remain unchanged. History
    and forecast dtypes are promoted, never rounded down when pushing a frame.
    ``physical_targets``, compatibility targets and old ``init_year`` cannot
    pass the existing model-input whitelist. ``supervision_mask`` optionally
    restricts every step's supervision to a spatial region; ``None`` keeps the
    registered objective unchanged. ``draft_supervision`` selects the K-axis
    organization (default ``deep``, bit-identical to the registered objective;
    ``final_only`` scores only the last draft of each physical step).
    ``gradient_lambda`` optionally adds the frozen first-difference spatial
    penalty to every draft on every physical step; ``0.0`` is a separate branch
    that reproduces the registered loss bit for bit.

    ``projector`` optionally applies a parameter-free physical constraint to every draft before the
    loss and before the trajectory push (see ``_DraftProjector``). ``None`` -- the default -- is the
    registered objective, unchanged: the projector's ``apply`` returns the forward pass's own
    tensors, so no arithmetic is added and no rounding differs.

    The projection is read off the model instance (``model.physics_projection``) when no projector is
    passed, because the caller is ``training/r7_long_rollout_runner.py`` at R-051's line cap: it cannot
    grow a keyword argument. An instance attribute cannot drift a positional argument, and a
    ``PhysicsProjection`` is not a submodule, so it never enters ``state_dict`` -- the checkpoint
    contract, the state digest and ``torch.equal(drafts[:, -1], forecast)`` are all unaffected.
    """
    weights = validate_physical_weights(physical_weights)
    inputs = _training_inputs(model, batch, reasoning_steps)
    targets = _physical_targets(batch, inputs["coarse_history"], len(weights))
    projections = None if projector is None else projector
    if projections is None:
        projections = getattr(model, "physics_projection", None)
    constraint = _DraftProjector(projections,
                                 penalty_weight=float(getattr(model, "physics_penalty_weight", 0.0)))
    forecasts, losses, penalties = [], [], []
    for step in range(len(weights)):
        forecast, drafts = _forward_final(model, inputs, reasoning_steps)
        forecast, drafts = constraint.apply(forecast, drafts)
        forecasts.append(forecast)
        losses.append(_draft_loss(forecast, drafts, targets[:, step], batch.get("latitude"),
                                  supervision_mask, draft_supervision, gradient_lambda))
        term = constraint.penalty(forecast)
        if term is not None:
            penalties.append(term)
        if step + 1 < len(weights):
            next_inputs = _advance_inputs(inputs)
            history = inputs["coarse_history"]
            dtype = torch.promote_types(history.dtype, forecast.dtype)
            next_inputs["coarse_history"] = torch.cat(
                [history[:, 1:].to(dtype), forecast[:, None].to(dtype)], dim=1)
            inputs = next_inputs
    # Sequential addition preserves the existing L6 + .5*L12 arithmetic for N=2.
    loss = weights[0] * losses[0]
    for weight, step_loss in zip(losses[1:], weights[1:]):
        loss = loss + weight * step_loss
    if penalties:
        # The soft arm: the same constraint as a cost rather than a projection. Added once, after
        # the registered weighting, so the penalty's own weight is the only knob and the registered
        # term is unchanged in shape and arithmetic.
        loss = loss + sum(penalties)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite long-rollout training loss")
    per_step_losses = torch.stack(losses)
    return LongTrainingRolloutOutput(torch.stack(forecasts, dim=1), loss, per_step_losses,
                                     losses[0], losses[1] if len(weights) >= 2 else None)
