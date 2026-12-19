"""Потери FM и физические штрафы в исходном масштабе температуры u."""

import torch
from torch.nn import functional as F

from physics.constraints import (
    energy_loss,
    maximum_principle_loss,
    pde_loss,
    variance_loss,
)


def correction_loss(
    model,
    state,
    prediction,
    target,
    lambda_energy=0.0,
    lambda_maximum=0.0,
    r=0.15,
    generator=None,
):
    """Возвращает общую потерю и отдельные слагаемые; PDE только диагностируется."""

    residual = target - prediction
    normalized_residual = model.normalize(residual)
    fm_loss = residual.new_zeros(())
    regression_loss = residual.new_zeros(())

    if model.mode == "flow":
        z0 = torch.randn(
            residual.shape,
            device=residual.device,
            dtype=residual.dtype,
            generator=generator,
        )
        tau = torch.rand(
            (len(residual), 1, 1, 1),
            device=residual.device,
            dtype=residual.dtype,
            generator=generator,
        )

        zt = (1 - tau) * z0 + tau * normalized_residual
        target_velocity = normalized_residual - z0

        velocity = model(zt, tau, state, prediction)
        fm_loss = F.mse_loss(velocity, target_velocity)

        normalized_endpoint = zt + (1 - tau) * velocity
    else:
        tau = residual.new_zeros((len(residual), 1, 1, 1))
        z = torch.zeros_like(residual)

        normalized_endpoint = model(z, tau, state, prediction)
        regression_loss = F.mse_loss(normalized_endpoint, normalized_residual)

    residual_hat = model.denormalize(normalized_endpoint)
    corrected = prediction + residual_hat

    energy = energy_loss(state, corrected)
    maximum = maximum_principle_loss(state, corrected)
    total = (
        fm_loss + regression_loss + lambda_energy * energy + lambda_maximum * maximum
    )

    variance = variance_loss(state, corrected.detach())
    pde = pde_loss(state, corrected.detach(), r)

    return {
        "loss": total,
        "fm_loss": fm_loss,
        "regression_loss": regression_loss,
        "energy_loss": energy,
        "maximum_loss": maximum,
        "variance_loss": variance,
        "pde_loss": pde,
    }
