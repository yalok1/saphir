"""Адаптер замороженной World Model к двухкадровому контракту README."""

import torch
from torch import nn


class FrozenWorldModel(nn.Module):
    """Адаптирует модуль с тензорным выходом [B,2,H,W] к predict(prev, cur)."""

    def __init__(self, model):
        """Замораживает переданную модель; извлечение тензора выполняет участник 2."""

        super().__init__()
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def forward(self, prev, cur):
        """Выбирает второй канал полного прогноза и сохраняет размерность."""

        self.model.eval()
        inputs = torch.cat((prev, cur), dim=1)
        pred_all = self.model(inputs)
        prediction = pred_all[:, 1:2]

        if prediction.shape != cur.shape or not torch.isfinite(prediction).all():
            raise ValueError("World Model must return finite states with shape cur")

        return prediction
