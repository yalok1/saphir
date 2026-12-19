"""Интегрирование потока из нормального шума методом Эйлера."""

import torch


@torch.no_grad()
def euler_sample(model, state, prediction, steps=5, generator=None):
    """Возвращает стандартизированную поправку с управляемым начальным шумом."""

    if steps < 1:
        raise ValueError("steps must be positive")

    z = torch.randn(
        prediction.shape,
        device=prediction.device,
        dtype=prediction.dtype,
        generator=generator,
    )
    dt = 1.0 / steps

    for i in range(steps):
        tau = torch.full(
            (len(z), 1, 1, 1),
            i / steps,
            device=z.device,
            dtype=z.dtype,
        )

        velocity = model(z, tau, state, prediction)

        z = z + dt * velocity

    return z
