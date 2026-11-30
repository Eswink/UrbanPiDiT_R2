"""Per-case moment decomposition of MSE into bias, amplitude and correlation.

The round needs to say *what* a physical constraint fixes, not only that a metric moved. With only a
scalar per-case MSE (everything this repository has ever written) that is impossible: the same MSE
increase can be a shifted mean, a flattened amplitude, or a decorrelated pattern, and those are three
different physical stories. This accumulator keeps the second-order sufficient statistics needed to
tell them apart, and nothing else.

The identity it makes computable, per lead and channel::

    MSE = bias**2 + (sigma_f - sigma_t)**2 + 2*sigma_f*sigma_t*(1 - r)

where ``bias`` is the area-weighted mean of ``f - t``, ``sigma`` are area-weighted standard
deviations, and ``r`` is their area-weighted correlation. All five terms are in the same units as
the existing ``rmse.csv`` because the same ``std`` scaling is applied to every moment -- that is
what makes the components **sum to the registered MSE**, and a test pins it.

**The area weighting is copied, not invented.** ``RolloutRMSEAccumulator.update`` computes
``(squared.mean(-1) * weight).sum(-1) / total``, i.e. a longitude mean followed by a
cos(latitude)-weighted latitude mean. Re-deriving that here with a different reduction would put the
components and the registered MSE on two subtly different measures, and the closing identity would
fail by a few percent in a way that looks like a real effect.
"""
from __future__ import annotations

from typing import Sequence

import torch
from model.r7_rollout import validate_horizons


class RolloutMomentAccumulator:
    """Per-initialization bias, amplitude ratio and correlation, area-weighted like the RMSE.

    Inputs are normalised ``[B,L,C,H,W]`` and a training-only ``std`` restores physical units,
    exactly as the RMSE accumulator does. The five raw moments are kept as ``[L,C]`` float64 sums
    over initializations, so no per-case field is ever retained and the whole thing costs
    ``5 * L * C * 8`` bytes.
    """

    def __init__(self, lead_hours: Sequence[int], variables: Sequence[str], *,
                 training_std: torch.Tensor | Sequence[float] | None = None):
        self.lead_hours = validate_horizons(lead_hours)
        self.variables = tuple(variables)
        if not self.variables or len(set(self.variables)) != len(self.variables):
            raise ValueError("variables must be unique nonempty names")
        channels = len(self.variables)
        self.std = torch.ones(channels, dtype=torch.float64)
        if training_std is not None:
            std = torch.as_tensor(training_std, dtype=torch.float64).detach().cpu().clone()
            if std.shape != (channels,) or not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError("training_std must be positive finite [C]")
            self.std = std
        shape = (len(self.lead_hours), channels)
        # Area-weighted sums over every case, of: f, t, f^2, t^2, f*t.
        self.sum_f = torch.zeros(shape, dtype=torch.float64)
        self.sum_t = torch.zeros(shape, dtype=torch.float64)
        self.sum_ff = torch.zeros(shape, dtype=torch.float64)
        self.sum_tt = torch.zeros(shape, dtype=torch.float64)
        self.sum_ft = torch.zeros(shape, dtype=torch.float64)
        self.initializations = 0

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor,
               latitude: torch.Tensor | None = None) -> None:
        """Accumulate one batch. Mirrors ``RolloutRMSEAccumulator.update``'s weighting exactly."""
        if prediction.ndim != 5 or prediction.shape != target.shape or min(prediction.shape) < 1:
            raise ValueError("prediction/target must be equal nonempty [B,L,C,H,W]")
        b, l, c, h, _ = prediction.shape
        if (l, c) != self.sum_f.shape or prediction.device != target.device:
            raise ValueError("horizon/channel/device mismatch")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise ValueError("inputs must be floating point")
        if latitude is None:
            weight = torch.ones(b, h, dtype=torch.float64, device=prediction.device)
        else:
            lat = torch.as_tensor(latitude, dtype=torch.float64, device=prediction.device)
            if lat.shape == (h,):
                lat = lat.unsqueeze(0).expand(b, h)
            if lat.shape != (b, h) or not torch.isfinite(lat).all() or (lat.abs() > 90).any():
                raise ValueError("latitude must be finite [H] or [B,H] within [-90,90]")
            weight = torch.cos(torch.deg2rad(lat)).clamp_min(0)
        total = weight.sum(-1)
        if (total < 1e-12).any():
            raise ValueError("latitude weights have no usable area")
        scale = self.std.to(prediction.device)[None, None, :, None, None]
        # ``prediction`` is normalised; multiply by std to reach physical units. The normalisation
        # mean cancels in every centred term but NOT in the raw moments, so it is applied here
        # rather than assumed away: bias needs mean(f) - mean(t), and those two means are both
        # shifted by the same channel mean, which cancels -- but sigma_f and sigma_t need the raw
        # second moments, where a wrong scale would bias the amplitude term by its square.
        forecast = prediction.detach().double() * scale
        truth = target.detach().double() * scale

        def area_mean(field: torch.Tensor) -> torch.Tensor:
            """The RMSE accumulator's reduction: longitude mean, then cos(lat)-weighted latitude."""
            return (field.mean(-1) * weight[:, None, None, :]).sum(-1) / total[:, None, None]

        for name, field in (("f", forecast), ("t", truth)):
            if not torch.isfinite(field).all():
                raise ValueError(f"nonfinite {name} field; no sample is silently dropped")
        self.sum_f += area_mean(forecast).sum(0).cpu()
        self.sum_t += area_mean(truth).sum(0).cpu()
        self.sum_ff += area_mean(forecast.square()).sum(0).cpu()
        self.sum_tt += area_mean(truth.square()).sum(0).cpu()
        self.sum_ft += area_mean(forecast * truth).sum(0).cpu()
        self.initializations += b

    def compute(self) -> dict:
        """The four statistics and the three components, per lead and channel.

        Every returned tensor is ``[L,C]``. ``components_sum`` is reported so a caller can check the
        identity against the registered MSE instead of trusting it.
        """
        if self.initializations == 0:
            raise RuntimeError("no initialization samples were accumulated")
        n = float(self.initializations)
        mean_f = self.sum_f / n
        mean_t = self.sum_t / n
        # Population variance around the weighted mean; the RMSE accumulator is also a population
        # average, so the two are on the same footing.
        var_f = (self.sum_ff / n - mean_f.square()).clamp_min(0.0)
        var_t = (self.sum_tt / n - mean_t.square()).clamp_min(0.0)
        cov = self.sum_ft / n - mean_f * mean_t
        bias = mean_f - mean_t
        sigma_f = var_f.sqrt()
        sigma_t = var_t.sqrt()
        # Correlation: undefined where either amplitude is zero. Reported as NaN rather than zero so
        # a degenerate cell cannot be mistaken for perfect decorrelation.
        denominator = sigma_f * sigma_t
        correlation = torch.where(denominator > 0.0, cov / denominator,
                                  torch.full_like(denominator, float("nan")))
        amplitude = (sigma_f - sigma_t).square()
        correlation_term = 2.0 * sigma_f * sigma_t * (1.0 - correlation)
        components_sum = bias.square() + amplitude + correlation_term
        return {
            "bias": bias, "sigma_forecast": sigma_f, "sigma_truth": sigma_t,
            "correlation": correlation,
            "bias_term": bias.square(), "amplitude_term": amplitude,
            "correlation_term": correlation_term,
            "components_sum": components_sum,
            "mse": (self.sum_ff / n - 2.0 * self.sum_ft / n + self.sum_tt / n),
            "initializations": self.initializations,
            "lead_hours": list(self.lead_hours),
            "variables": list(self.variables),
        }

    def rows(self) -> list[dict]:
        """One flat record per (lead, channel), ready for JSON."""
        computed = self.compute()
        rows = []
        for i, lead in enumerate(self.lead_hours):
            for j, variable in enumerate(self.variables):
                rows.append({
                    "lead_hours": int(lead), "variable": variable,
                    "bias": float(computed["bias"][i, j]),
                    "sigma_forecast": float(computed["sigma_forecast"][i, j]),
                    "sigma_truth": float(computed["sigma_truth"][i, j]),
                    "correlation": float(computed["correlation"][i, j]),
                    "bias_term": float(computed["bias_term"][i, j]),
                    "amplitude_term": float(computed["amplitude_term"][i, j]),
                    "correlation_term": float(computed["correlation_term"][i, j]),
                    "components_sum": float(computed["components_sum"][i, j]),
                    "mse": float(computed["mse"][i, j]),
                    "closes": bool(abs(float(computed["components_sum"][i, j])
                                       - float(computed["mse"][i, j]))
                                   <= 1e-9 * max(1.0, abs(float(computed["mse"][i, j])))),
                    "n_initializations": int(computed["initializations"]),
                })
        return rows
