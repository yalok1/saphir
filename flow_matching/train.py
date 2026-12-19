"""Обучение корректора без хранения всех развёрнутых траекторий в памяти."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from tqdm import tqdm, trange

from physics.generate_dataset import batches

from .model import FlowCorrector
from .physics_guidance import correction_loss


@dataclass
class TrainingConfig:
    """Параметры обучения и выбора checkpoint по validation loss."""

    epochs: int = 25
    batch_size: int = 64
    trajectory_batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    lambda_energy: float = 0.0
    lambda_maximum: float = 0.0
    patience: int = 5
    seed: int = 42


def transition_batches(root, split, predict, device, config, shuffle=False):
    """Формирует teacher-forced тройки внутри заранее разделённых траекторий."""

    for trajectory in batches(root, split, config.trajectory_batch_size):
        trajectory = trajectory.to(device)
        shape = (-1, *trajectory.shape[2:])
        previous = trajectory[:, :-2].reshape(shape)
        current = trajectory[:, 1:-1].reshape(shape)
        target = trajectory[:, 2:].reshape(shape)
        indices = torch.arange(len(current))
        if shuffle:
            indices = torch.randperm(len(current))

        for selected in indices.split(config.batch_size):
            state = current[selected]
            with torch.no_grad():
                prediction = predict(previous[selected], state).detach()

            yield state, prediction, target[selected]


@torch.no_grad()
def fit_residual_statistics(model, predict, root, config):
    """Вычисляет скалярные mean/std по всем residual исключительно train."""

    device = model.residual_mean.device
    total = torch.zeros((), dtype=torch.float64, device=device)
    squared_total = torch.zeros_like(total)
    count = 0

    for _, prediction, target in transition_batches(
        root, "train", predict, device, config
    ):
        residual = (target - prediction).double()
        total += residual.sum()
        squared_total += residual.square().sum()
        count += residual.numel()

    mean = total / count
    variance = (squared_total / count - mean.square()).clamp_min(0)

    model.residual_mean.copy_(mean)
    model.residual_std.copy_(variance.sqrt())


def run_epoch(model, predict, root, split, config, r, generator, optimizer=None):
    """Считает средние по переходам потери; обновляет веса только с optimizer."""

    training = optimizer is not None
    model.train(training)
    device = model.residual_mean.device
    totals = {}
    count = 0

    with torch.set_grad_enabled(training):
        for state, prediction, target in transition_batches(
            root,
            split,
            predict,
            device,
            config,
            shuffle=training,
        ):
            losses = correction_loss(
                model,
                state,
                prediction,
                target,
                lambda_energy=config.lambda_energy,
                lambda_maximum=config.lambda_maximum,
                r=r,
                generator=generator,
            )
            if not torch.isfinite(losses["loss"]):
                raise ValueError("Non-finite correction loss")

            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                optimizer.step()

            for name, value in losses.items():
                batch_total = float(value.detach()) * len(state)
                totals[name] = totals.get(name, 0.0) + batch_total
            count += len(state)

    return {name: value / count for name, value in totals.items()}


def fit(model, predict, root, output_dir, config=None, on_epoch=None, metadata=None):
    """Обучает один вариант, сохраняет лучший checkpoint и историю каждой эпохи."""

    if config is None:
        config = TrainingConfig()
    if config.epochs < 1 or config.patience < 1:
        raise ValueError("epochs and patience must be positive")
    if config.lambda_energy < 0 or config.lambda_maximum < 0:
        raise ValueError("Physical penalty weights must be non-negative")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if isinstance(predict, nn.Module):
        predict.eval()
        for parameter in predict.parameters():
            parameter.requires_grad_(False)

    torch.manual_seed(config.seed)
    device = model.residual_mean.device
    generator = torch.Generator(device=device).manual_seed(config.seed)
    fit_residual_statistics(model, predict, root, config)

    dataset = {}
    for split in ("train", "validation"):
        record = torch.load(
            Path(root) / f"{split}.pt", weights_only=True, map_location="cpu"
        )
        dataset[split] = {
            "r": record["r"],
            "frames": record["frames"],
            "seed": record["seed"],
            "count": len(record["initial"]),
        }
    if dataset["train"]["r"] != dataset["validation"]["r"]:
        raise ValueError("Train and validation must use the same r")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history = []
    best_loss = float("inf")
    stale_epochs = 0
    cuda_devices = (
        [] if device.type == "cpu" else [device.index or torch.cuda.current_device()]
    )

    for epoch in trange(1, config.epochs + 1):
        train_scores = run_epoch(
            model,
            predict,
            root=root,
            split="train",
            config=config,
            r=dataset["train"]["r"],
            generator=generator,
            optimizer=optimizer,
        )

        # Разные seed разделяют шум WM и FM и сохраняют его между эпохами.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(config.seed + 1)
            validation_generator = torch.Generator(device=device).manual_seed(
                config.seed + 2
            )

            validation_scores = run_epoch(
                model,
                predict,
                root=root,
                split="validation",
                config=config,
                r=dataset["validation"]["r"],
                generator=validation_generator,
            )

        row = {"epoch": epoch}
        row.update({f"train_{name}": value for name, value in train_scores.items()})
        row.update(
            {f"validation_{name}": value for name, value in validation_scores.items()}
        )
        history.append(row)

        if validation_scores["loss"] < best_loss:
            best_loss = validation_scores["loss"]
            stale_epochs = 0

            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": {
                    "base_channels": model.base_channels,
                    "mode": model.mode,
                },
                "training_config": asdict(config),
                "dataset": dataset,
                "metadata": metadata or {},
                "epoch": epoch,
                "validation_loss": best_loss,
            }
            torch.save(checkpoint, output_dir / "best.pt")
        else:
            stale_epochs += 1

        (output_dir / "history.json").write_text(
            json.dumps(history, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        with (output_dir / "history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)

        if on_epoch is not None:
            on_epoch(history)
        if stale_epochs >= config.patience:
            break

    best, _ = load_checkpoint(output_dir / "best.pt", device)
    model.load_state_dict(best.state_dict())
    model.eval()

    return history


def load_checkpoint(path, device="cpu"):
    """Восстанавливает архитектуру, train-статистики и веса для генерации."""

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = FlowCorrector(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    return model, checkpoint
