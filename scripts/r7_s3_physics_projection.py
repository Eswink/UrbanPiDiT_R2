"""The physics projection ``P``: no learnable parameters, differentiable, physical space.

This module answers one question with code rather than argument: *can a physically certain
constraint be imposed on a forecast without adding a single weight or a single input bit?* If it
can, then any improvement it buys is attributable to the physics alone -- there is nothing else in
the delta. That is the whole reason this round exists.

Two constraints survive the repository's own measurements:

1. **``z250 >= z500 >= z850``** (geopotential increases as pressure falls). Hydrostatic balance with
   a positive virtual temperature makes this a physical necessity, and the data satisfies it with a
   wide margin: the per-channel extrema do not overlap at all
   (``max(z850)=16299.25 < min(z500)=49030.81 < min(z250)=93040.81``). Three values per column have
   a closed-form L2 isotonic projection (PAVA), so no solver and no iteration over a grid.
2. **``q850, q500 >= 0``** (specific humidity is non-negative). The data's minima are 9.56e-7 and
   5.76e-8 kg/kg. The C1 preflight measured the model's negative fraction as exactly 0.0, so today
   this constraint is inert; it is kept as insurance and **must not** be reported as the reason for
   any result.

**Three failure modes this module is built to avoid**, each measured in this repository:

* **Normalised space is not physical space.** Measured on this store (200 frames x 4,225 cells,
  real constants): in physical units ``z850 < z500`` and ``z500 < z250`` hold **always**; in
  normalised units **both adjacent pairs are violated**, because the normalised medians run
  ``+0.1404 / -1.0758 / -1.0746`` from 850 to 250 hPa -- the top two levels collapse to within
  0.0012 of each other in normalised units while they differ by more than 46,000 in physical ones.
  Projecting there would push nearly every column to the wrong value. ``q`` has the same trap: its
  non-negativity threshold in normalised units is ``-mean/std``, not zero, so a naive
  ``clamp_min(0)`` would add most of a sigma of moisture to every point.
* **Silent non-idempotence.** A column that already satisfies the constraint must come back
  bit-identical, or the projection is a second, undeclared transformation.
* **Non-differentiability.** The projection sits inside the training graph, so gradients must flow
  through it. ``torch.sort`` and a weighted average are both differentiable; the tie-breaking cases
  are handled by averaging over the violating block rather than by selection.

The ordering of the three channels in the store is ``z850, z500, z250`` at indices 4, 9, 14. The
indices are resolved from channel names at call time and a missing name raises, because projecting
the wrong channel would be undetectable downstream.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

#: The three geopotential channels, **bottom to top**. The isotonic constraint is that the height
#: increases along this order.
GEOPOTENTIAL_CHANNELS = ("z850", "z500", "z250")
#: The humidity channels the non-negativity constraint applies to.
HUMIDITY_CHANNELS = ("q850", "q500")

#: The store's channel order, pinned so an index shift fails loudly instead of projecting ``t850``.
EXPECTED_CHANNELS = ("t2m", "u10", "v10", "mslp", "z850", "t850", "q850", "u850", "v850",
                     "z500", "t500", "q500", "u500", "v500", "z250", "u250", "v250")


def _indices(channel_names: Sequence[str]) -> tuple[list[int], list[int]]:
    """Resolve the geopotential and humidity channel indices from names.

    A name that is not present raises: a projection applied to the wrong channel produces a
    plausible-looking field, and nothing downstream can tell that the physics was applied to
    temperature instead of geopotential.
    """
    names = list(channel_names)
    if tuple(names) != EXPECTED_CHANNELS:
        raise ValueError(f"channel order is {names}, not the pinned {list(EXPECTED_CHANNELS)}")
    height = [names.index(name) for name in GEOPOTENTIAL_CHANNELS]
    humidity = [names.index(name) for name in HUMIDITY_CHANNELS]
    return height, humidity


def isotonic_three(values: torch.Tensor, *, weights: torch.Tensor | None = None) -> torch.Tensor:
    """L2-closest non-decreasing vector for three values per column, differentiable.

    ``values`` is ``[..., 3]`` ordered bottom to top. Written as the pooling-adjacent-violators
    algorithm rather than as four hand-enumerated cases, because the enumeration has a trap: with
    ``(1, 1, 0)`` the top pair violates (``1 > 0``) but averaging them gives ``(1, .5, .5)``, which
    is **not** ordered -- the pooled block has to swallow the first level as well. Enumerating the
    four "shapes" by pairwise comparison gets that case wrong, and it is not rare in a field whose
    values sit on a plateau.

    The algorithm: pool the first violating adjacent pair, then re-check the pooled value against
    its neighbour and pool again if needed. For three values this terminates in at most two pools
    and the result is a block-wise mean, so every output is a convex combination of inputs and the
    map is differentiable everywhere (a mean is smooth even where the branch switches).

    A column that already satisfies ``x0 <= x1 <= x2`` is returned **bit-identical**, which is what
    makes the projection idempotent; a test pins that.
    """
    if values.shape[-1] != 3:
        raise ValueError(f"expected three levels, got shape {tuple(values.shape)}")
    one = torch.ones_like(values[..., 0])
    w0 = one if weights is None else weights[..., 0]
    w1 = one if weights is None else weights[..., 1]
    w2 = one if weights is None else weights[..., 2]
    x0, x1, x2 = values[..., 0], values[..., 1], values[..., 2]

    # The four structural cases, mutually exclusive and exhaustive. **The pair-violation flags decide
    # the branch, never the pooled means alone.** Testing ``bottom_mean <= x2`` as the first branch
    # picks the wrong case whenever the *top* pair is the one that violates and the bottom pair
    # happens to pool below ``x2``: ``(-2, 0, -1)`` has ``bottom_mean = -1 <= x2 = -1``, so that test
    # answers "fix the bottom" and returns ``(-1, -1, -1)``, while the L2 optimum is
    # ``(-2, -0.5, -0.5)``. Caught by comparing against a generic PAVA on all 125 integer triples;
    # the mean alone cannot distinguish "the bottom pair violates" from "the top pair violates and
    # the bottom pair's mean is low".
    bottom_mean = (w0 * x0 + w1 * x1) / (w0 + w1)
    top_mean = (w1 * x1 + w2 * x2) / (w1 + w2)
    overall_mean = (w0 * x0 + w1 * x1 + w2 * x2) / (w0 + w1 + w2)

    bottom_violates = x0 > x1
    top_violates = x1 > x2
    already = ~bottom_violates & ~top_violates
    # Pooling only the bottom pair is correct when that pool reaches ``x2``; otherwise the block has
    # to swallow the top level too (case D, where both pairs violate, always collapses: with
    # ``x0 > x1 > x2`` the bottom mean exceeds ``x1`` and therefore ``x2``).
    fix_bottom = bottom_violates & ~top_violates & (bottom_mean <= x2)
    # Symmetrically for the top pair, with the same collapse condition expressed on the originals.
    fix_top = ~bottom_violates & top_violates & (x0 <= top_mean)
    collapse = ~(already | fix_bottom | fix_top)

    out0 = torch.where(already, x0,
                       torch.where(fix_bottom, bottom_mean,
                                   torch.where(fix_top, x0, overall_mean)))
    out1 = torch.where(already, x1,
                       torch.where(fix_bottom, bottom_mean,
                                   torch.where(fix_top, top_mean, overall_mean)))
    out2 = torch.where(already, x2,
                       torch.where(fix_bottom, x2,
                                   torch.where(fix_top, top_mean, overall_mean)))
    return torch.stack([out0, out1, out2], dim=-1)


@dataclass(frozen=True)
class Normalisation:
    """The store's per-channel ``mean`` and ``std``, the only bridge to physical units.

    The training batch does not carry them (the dataset normalises inside ``__getitem__``), so they
    have to be handed in explicitly -- the same arrangement ``training/r7_physical_constraints``
    already uses through ``contract["autoregression"]["normalization"]``.
    """

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def from_payload(cls, body: Mapping) -> "Normalisation":
        mean = torch.as_tensor(body["mean"], dtype=torch.float64)
        std = torch.as_tensor(body["std"], dtype=torch.float64)
        if mean.numel() != len(EXPECTED_CHANNELS) or std.numel() != len(EXPECTED_CHANNELS):
            raise ValueError(f"normalisation must have {len(EXPECTED_CHANNELS)} entries")
        if not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError("normalisation std must be finite and strictly positive")
        return cls(mean=mean, std=std)

    def to_physical(self, normalised: torch.Tensor) -> torch.Tensor:
        """Normalised -> physical. The channel axis is ``dim=-3``, not ``dim=1``.

        ``[B,C,H,W]`` and ``[B,K+1,C,H,W]`` both reach here: the training path projects every draft
        of every physical step, so the channel axis has to be addressed from the right. Writing
        ``shape[1] = -1`` broadcasts over the draft axis for a five-dimensional input and applies the
        wrong channel's constants to every field -- silently, because the shapes still line up.
        """
        shape = [1] * normalised.dim()
        shape[normalised.dim() - 3] = -1
        return normalised * self.std.to(normalised.device).view(shape) \
            + self.mean.to(normalised.device).view(shape)

    def to_normalised(self, physical: torch.Tensor) -> torch.Tensor:
        shape = [1] * physical.dim()
        shape[physical.dim() - 3] = -1
        return (physical - self.mean.to(physical.device).view(shape)) \
            / self.std.to(physical.device).view(shape)


class PhysicsProjection:
    """``P``: enforce the two surviving constraints, in physical space, with no parameters.

    Deliberately **not** an ``nn.Module``: it must have no state and no parameters, so that a test
    can assert ``len(list(P.parameters())) == 0`` by construction rather than by inspection. It is
    still differentiable because every operation is a tensor op on its input.
    """

    def __init__(self, channel_names: Sequence[str], normalisation: Normalisation):
        self.height_indices, self.humidity_indices = _indices(channel_names)
        self.normalisation = normalisation
        self.channel_names = list(channel_names)

    # -- the two constraints, each in physical space -------------------------------------------

    def column_violations(self, physical: torch.Tensor) -> torch.Tensor:
        """``[..., 1, H, W]`` boolean: which columns violate either constraint.

        Kept separate from :meth:`project_physical` because the normalised-space entry point needs
        to know **which** columns to replace. Without that mask the round trip
        ``to_physical -> project -> to_normalised`` perturbs every column by about one ULP, so a
        projection that changes nothing would still move ``D`` away from ``C`` and the inertness
        counter-proof could never pass. A test pins that a fully ordered, non-negative field comes
        back bit-identical through :meth:`__call__`.
        """
        levels = torch.cat([physical[..., index:index + 1, :, :]
                            for index in self.height_indices], dim=-3)
        violated = ~((levels[..., 0:1, :, :] <= levels[..., 1:2, :, :])
                     & (levels[..., 1:2, :, :] <= levels[..., 2:3, :, :]))
        for index in self.humidity_indices:
            violated = violated | (physical[..., index:index + 1, :, :] < 0.0)
        return violated

    # -- the two constraints, each in physical space -------------------------------------------

    def project_physical(self, field: torch.Tensor) -> torch.Tensor:
        """Apply both constraints to one ``[..., C, H, W]`` batch already in physical units.

        Returns a new tensor; the input is never modified in place, because an in-place write on a
        leaf that requires grad raises, and because the caller may hold the unprojected field for
        the "did the projection change anything" count.
        """
        if field.shape[-3] != len(self.channel_names):
            raise ValueError(f"expected {len(self.channel_names)} channels in dim -3, "
                             f"got {field.shape[-3]}")
        out = field
        # Humidity first: it is element-wise and cannot interfere with the ordering constraint.
        for index in self.humidity_indices:
            out = torch.cat([out[..., :index, :, :],
                             out[..., index:index + 1, :, :].clamp_min(0.0),
                             out[..., index + 1:, :, :]], dim=-3)
        # Geopotential ordering: gather the three levels, project, scatter back.
        levels = torch.cat([out[..., index:index + 1, :, :] for index in self.height_indices],
                           dim=-3).movedim(-3, -1)          # [..., H, W, 3]
        projected = isotonic_three(levels).movedim(-1, -3)   # [..., 3, H, W]
        # Scatter by position in ``height_indices``, not by channel index: the two differ for
        # z850/z500/z250 (4/9/14), and using the channel index would read past the three levels.
        pieces = []
        for channel in range(len(self.channel_names)):
            if channel in self.height_indices:
                position = self.height_indices.index(channel)
                pieces.append(projected[..., position:position + 1, :, :])
            else:
                pieces.append(out[..., channel:channel + 1, :, :])
        return torch.cat(pieces, dim=-3)

    def __call__(self, normalised: torch.Tensor) -> torch.Tensor:
        """Project a normalised field and return it normalised, leaving valid columns untouched.

        The round trip through physical units is the point: applying the same mask in normalised
        units would be a different, wrong transformation (see the module docstring).

        The selector matters as much as the conversion. ``to_physical`` then
        ``to_normalised`` is not the identity in floating point -- it is off by about one ULP on
        essentially every element -- so feeding the whole field through the round trip would move
        every forecast even when nothing violates. ``torch.where`` selects only the columns the
        constraints actually touch, which makes the operator exactly inert exactly when it should
        be. That is the counter-proof this round's phase-0 decision gate rests on.
        """
        physical = self.normalisation.to_physical(normalised)
        violated = self.column_violations(physical)
        projected = self.normalisation.to_normalised(self.project_physical(physical))
        return torch.where(violated.expand_as(normalised), projected, normalised)

    def violation_magnitude(self, physical: torch.Tensor) -> torch.Tensor:
        """``[..., 1, H, W]`` squared violation of both constraints, in squared normalised units.

        The soft arm's penalty term. Each constraint's overshoot is divided by the ``std`` of the
        channel it belongs to before squaring, so one channel's Pa is not compared to another's
        kg/kg -- a raw sum would let the geopotential overshoot (order 1e3 in m**2 s**-2) dominate a
        humidity overshoot by nine orders of magnitude and the penalty would silently be about
        geopotential only.

        Differentiable everywhere, and **not** a projection: nothing here changes the field.
        """
        levels = torch.cat([physical[..., index:index + 1, :, :]
                            for index in self.height_indices], dim=-3)
        scale = self.normalisation.std.to(physical.device)
        height_scale = torch.stack([scale[index] for index in self.height_indices]).view(
            *([1] * (levels.dim() - 3)), 3, 1, 1)
        # ``clamp_min(0)`` on the difference is exactly the L1 distance to the ordering cone.
        gap_bottom = (levels[..., 0:1, :, :] - levels[..., 1:2, :, :]).clamp_min(0.0) / height_scale[..., 0:1, :, :]
        gap_top = (levels[..., 1:2, :, :] - levels[..., 2:3, :, :]).clamp_min(0.0) / height_scale[..., 1:2, :, :]
        total = gap_bottom.square() + gap_top.square()
        for index in self.humidity_indices:
            humidity = physical[..., index:index + 1, :, :]
            total = total + ((-humidity).clamp_min(0.0) / scale[index]).square()
        return total

    # -- measurement -----------------------------------------------------------------------------

    def violations(self, normalised: torch.Tensor) -> dict:
        """Count violations before and after, in physical units. Never used to decide anything.

        Returned as integer counts plus the offending fraction, so the phase-0 decision gate can be
        read off the same function the training path uses. Counting is done on the physical field
        because the ordered relation holds there and is reversed in normalised units.
        """
        physical = self.normalisation.to_physical(normalised)
        levels = torch.cat([physical[..., index:index + 1, :, :]
                            for index in self.height_indices], dim=-3)
        ordered_before = ((levels[..., 0:1, :, :] <= levels[..., 1:2, :, :])
                          & (levels[..., 1:2, :, :] <= levels[..., 2:3, :, :]))
        humidity_before = torch.stack([physical[..., index:index + 1, :, :] >= 0.0
                                       for index in self.humidity_indices], dim=-3)
        projected = self.project_physical(physical)
        levels_after = torch.cat([projected[..., index:index + 1, :, :]
                                  for index in self.height_indices], dim=-3)
        ordered_after = ((levels_after[..., 0:1, :, :] <= levels_after[..., 1:2, :, :])
                         & (levels_after[..., 1:2, :, :] <= levels_after[..., 2:3, :, :]))
        total = int(ordered_before.numel())
        return {
            "n_columns": total,
            "n_unordered_before": int((~ordered_before).sum()),
            "n_unordered_after": int((~ordered_after).sum()),
            "unordered_fraction_before": float((~ordered_before).float().mean()),
            "unordered_fraction_after": float((~ordered_after).float().mean()),
            "n_negative_humidity_before": int((~humidity_before).sum()),
            "n_negative_humidity_after": int(
                (~torch.stack([projected[..., index:index + 1, :, :] >= 0.0
                               for index in self.humidity_indices], dim=-3)).sum()),
            "changed_columns": int((ordered_before != ordered_after).sum()),
        }


def build(channel_names: Sequence[str], normalisation_payload: Mapping) -> PhysicsProjection:
    """Construct ``P`` from the store's channel order and its normalisation arrays."""
    return PhysicsProjection(channel_names, Normalisation.from_payload(normalisation_payload))
