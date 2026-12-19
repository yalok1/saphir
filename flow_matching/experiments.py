"""Авторегрессионное сравнение методов на отдельных ID/OOD выборках."""

import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from evaluation.metrics import evaluate, rollout
from physics.constraints import energy_projection
from physics.generate_dataset import batches


def synchronize(device):
    """Дожидается CUDA перед измерением времени выполненных операций."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_rollout(predict, trajectory, correct, seed, device):
    """Измеряет rollout и отдельно коррекцию, изолируя состояние генераторов."""

    correction_seconds = 0.0
    correction_calls = 0
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index or torch.cuda.current_device()]

    def timed_correct(prev, cur, pred):
        """Измеряет один вызов корректора на всём батче."""

        nonlocal correction_seconds, correction_calls

        synchronize(device)
        started = perf_counter()
        corrected = correct(prev, cur, pred)
        synchronize(device)

        correction_seconds += perf_counter() - started
        correction_calls += 1

        return corrected

    with torch.random.fork_rng(devices=cuda_devices):
        # WM-шум совпадает между методами, FM-шум идёт отдельным потоком.
        torch.manual_seed(seed)
        synchronize(device)
        started = perf_counter()

        prediction = rollout(
            predict,
            trajectory[:, :2],
            correct=timed_correct if correct is not None else None,
            steps=trajectory.shape[1] - 2,
        )
        synchronize(device)
        elapsed = perf_counter() - started

    timing = {
        "rollout_seconds": elapsed,
        "correction_seconds": correction_seconds,
        "correction_calls": correction_calls,
    }
    return prediction, timing


def accumulate_scores(summary, label, scores, raw_scores, timing):
    """Накапливает суммы по объектам и счётчики компромисса с исходным прогнозом."""

    if label not in summary:
        summary[label] = {
            "metric_sums": {
                key: torch.zeros_like(value[0]) for key, value in scores.items()
            },
            "trajectories": 0,
            "rollout_seconds": 0.0,
            "correction_seconds": 0.0,
            "correction_calls": 0,
            "tradeoff": {
                key: {"total": 0, "improved": 0, "conflicts": 0}
                for key in ("energy_drift_K", "step_residual_K")
            },
        }

    result = summary[label]
    result["trajectories"] += len(scores["rmse_K"])
    for key, value in timing.items():
        result[key] += value
    for key, values in scores.items():
        result["metric_sums"][key] += values.sum(0)

    worse = scores["rmse_K"] > raw_scores["rmse_K"] + 1e-4
    for key, counts in result["tradeoff"].items():
        improved = scores[key] < raw_scores[key] - 1e-4
        counts["total"] += improved.numel()
        counts["improved"] += int(improved.sum())
        counts["conflicts"] += int((improved & worse).sum())


def metric_rows(scores, split, label, seed, trajectory_offset):
    """Разворачивает метрики [объект, горизонт] в строки CSV с номерами кадров."""

    batch_size, horizons = scores["rmse_K"].shape
    for index in range(batch_size):
        for horizon in range(horizons):
            row = {
                "split": split,
                "method": label,
                "seed": seed,
                "trajectory": trajectory_offset + index,
                "horizon": horizon + 1,
                "frame": horizon + 2,
            }
            row.update(
                {key: float(value[index, horizon]) for key, value in scores.items()}
            )

            yield row


def finalize_summary(summary):
    """Заменяет накопленные суммы средними и вычисляет доли конфликтов."""

    for result in summary.values():
        result["mean"] = {
            key: (values / result["trajectories"]).tolist()
            for key, values in result.pop("metric_sums").items()
        }
        result["rollout_seconds_per_trajectory"] = (
            result["rollout_seconds"] / result["trajectories"]
        )

        calls = result["correction_calls"]
        correction_milliseconds = None
        if calls:
            correction_milliseconds = 1000 * result["correction_seconds"] / calls
        result["correction_ms_per_batch_call"] = correction_milliseconds

        for counts in result["tradeoff"].values():
            fraction_improved = None
            if counts["improved"]:
                fraction_improved = counts["conflicts"] / counts["improved"]

            counts["fraction_all"] = counts["conflicts"] / counts["total"]
            counts["fraction_among_improvements"] = fraction_improved


@torch.no_grad()
def compare_methods(
    predict,
    models,
    root,
    split,
    output_dir,
    device="cpu",
    batch_size=8,
    seeds=(42, 43, 44),
    euler_steps=(1, 5, 10),
):
    """Пишет метрики каждого объекта/горизонта и средние, не подбирая параметры."""

    if split not in {"validation", "test_id", "test_ood"}:
        raise ValueError("Comparison requires validation, test_id or test_ood")

    device = torch.device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    record = torch.load(
        Path(root) / f"{split}.pt", map_location="cpu", weights_only=True
    )
    if isinstance(predict, torch.nn.Module):
        predict.eval()

    variants = [("raw", None, None), ("projection", None, None)]
    for name, model in models.items():
        model.to(device).eval()
        steps_to_test = euler_steps if model.mode == "flow" else (1,)
        for steps in steps_to_test:
            label = f"{name}_euler_{steps}" if model.mode == "flow" else name
            variants.append((label, model, steps))

    summary = {}
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        trajectory_offset = 0
        for trajectory in batches(root, split, batch_size):
            trajectory = trajectory.to(device)

            for seed in seeds:
                forecast_seed = seed + trajectory_offset
                correction_seed = forecast_seed + 1
                raw_scores = None
                for label, model, steps in variants:
                    generator = torch.Generator(device=device).manual_seed(
                        correction_seed
                    )
                    correct = None
                    if label == "projection":
                        correct = project_prediction
                    elif model is not None:
                        correct = partial(
                            model.correct, steps=steps, generator=generator
                        )

                    prediction, timing = timed_rollout(
                        predict, trajectory, correct, forecast_seed, device
                    )
                    scores = {
                        key: value.cpu()
                        for key, value in evaluate(
                            prediction, trajectory, r=record["r"]
                        ).items()
                    }
                    if raw_scores is None:
                        raw_scores = scores
                    accumulate_scores(summary, label, scores, raw_scores, timing)

                    rows = metric_rows(scores, split, label, seed, trajectory_offset)
                    for row in rows:
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)

            trajectory_offset += len(trajectory)

    finalize_summary(summary)

    report = {
        "split": split,
        "r": record["r"],
        "frames": record["frames"],
        "seeds": list(seeds),
        "euler_steps": list(euler_steps),
        "batch_size": batch_size,
        "device": str(device),
        "methods": summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    return report


def project_prediction(prev, cur, pred):
    """Приводит проекцию среднего к общему интерфейсу корректоров."""

    return energy_projection(cur, pred)
