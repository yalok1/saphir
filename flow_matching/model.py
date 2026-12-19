"""Корректоры на U-Net с транспонированными свёртками в декодере."""

import torch
from torch import nn
from torch.nn import functional as F

from .sampling import euler_sample


def convolution_block(in_channels, out_channels):
    """Создаёт пару свёрток с периодическим дополнением границ."""

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.SiLU(),
    )


class UNet(nn.Module):
    """Обрабатывает входные поля и восстанавливает разрешение через ConvTranspose2d."""

    def __init__(self, in_channels, base_channels=32):
        """Создаёт два уровня сжатия и симметричные skip connections."""

        super().__init__()
        self.encoder1 = convolution_block(in_channels, base_channels)
        self.encoder2 = convolution_block(base_channels, 2 * base_channels)
        self.middle = convolution_block(2 * base_channels, 4 * base_channels)
        self.up2 = nn.ConvTranspose2d(4 * base_channels, 2 * base_channels, 2, stride=2)
        self.decoder2 = convolution_block(4 * base_channels, 2 * base_channels)
        self.up1 = nn.ConvTranspose2d(2 * base_channels, base_channels, 2, stride=2)
        self.decoder1 = convolution_block(2 * base_channels, base_channels)
        self.output = nn.Conv2d(base_channels, 1, 1)

    def forward(self, inputs):
        """Возвращает одноканальное поле с пространственным размером входа."""

        first = self.encoder1(inputs)
        second = self.encoder2(F.avg_pool2d(first, 2))
        hidden = self.middle(F.avg_pool2d(second, 2))

        hidden = self.up2(hidden, output_size=second.shape)
        hidden = self.decoder2(torch.cat((hidden, second), dim=1))

        hidden = self.up1(hidden, output_size=first.shape)
        hidden = self.decoder1(torch.cat((hidden, first), dim=1))

        return self.output(hidden)


class FlowCorrector(nn.Module):
    """Хранит U-Net и train-статистики; возвращает полное исправленное поле."""

    def __init__(self, base_channels=32, mode="flow"):
        """Выбирает FM либо детерминированную регрессию на том же U-Net."""

        super().__init__()
        if mode not in {"flow", "regression"}:
            raise ValueError("mode must be flow or regression")

        self.base_channels = base_channels
        self.mode = mode
        in_channels = 4 if mode == "flow" else 2
        self.network = UNet(in_channels=in_channels, base_channels=base_channels)
        self.register_buffer("residual_mean", torch.tensor(0.0))
        self.register_buffer("residual_std", torch.tensor(1.0))

    def forward(self, z, tau, state, prediction):
        """Предсказывает скорость FM по четырём каналам, включая шум и время."""

        time_channel = tau.reshape(-1, 1, 1, 1).expand_as(z)
        inputs = torch.cat((z, state, prediction, time_channel), dim=1)

        return self.network(inputs)

    def regress(self, state, prediction):
        """Предсказывает стандартизированный residual только по T и прогнозу T+1."""

        inputs = torch.cat((state, prediction), dim=1)

        return self.network(inputs)

    def normalize(self, residual):
        """Переводит residual из масштаба u в стандартизированный масштаб."""

        return (residual - self.residual_mean) / (self.residual_std + 1e-8)

    def denormalize(self, residual):
        """Возвращает поправку в масштаб u до физических штрафов."""

        return residual * (self.residual_std + 1e-8) + self.residual_mean

    @torch.no_grad()
    def correct(self, prev, cur, pred, steps=5, generator=None):
        """Соблюдает интерфейс rollout; условие U-Net содержит cur и pred."""

        if self.mode == "regression":
            residual = self.regress(cur, pred)
        else:
            residual = euler_sample(self, cur, pred, steps, generator)

        residual = self.denormalize(residual)
        corrected = pred + residual

        return corrected
