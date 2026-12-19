"""Проверки формул и интеграции корректора без обучения моделей."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch import nn

from evaluation.metrics import rollout
from flow_matching import (
    FlowCorrector,
    FrozenWorldModel,
    TrainingConfig,
    fit,
    load_checkpoint,
)
from flow_matching.experiments import compare_methods
from flow_matching.physics_guidance import correction_loss
from flow_matching.sampling import euler_sample
from flow_matching.train import fit_residual_statistics, run_epoch
from physics.simulator import initial_fields, simulate


class ConstantVelocity(nn.Module):
    """Возвращает известное поле для проверки интегратора."""

    def forward(self, inputs):
        """Задаёт скорость, линейно зависящую от времени."""

        z = inputs[:, :1]
        tau = inputs[:, 3:4]

        return torch.ones_like(z) * (1 + tau)


class TensorWorldModel(nn.Module):
    """Имитирует двухканальный тензорный выход World Model."""

    def __init__(self):
        """Создаёт параметр, замораживание которого можно проверить."""

        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.02))

    def forward(self, inputs):
        """Сохраняет первый кадр и смещает прогноз во втором канале."""

        return torch.cat((inputs[:, :1], inputs[:, 1:2] + self.offset), dim=1)


def persistence(prev, cur):
    """Удерживает текущее поле без доступа к будущему."""

    return cur


class TestFlowMatching(unittest.TestCase):
    """Проверяет необученный U-Net, нормализацию, потери и протокол сравнения."""

    def setUp(self):
        """Подготавливает небольшие независимые train/validation/test выборки."""

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.state = initial_fields(2, seed=7, size=8)
        for index, split in enumerate(("train", "validation", "test_id", "test_ood")):
            torch.save(
                {"initial": self.state + index, "frames": 4, "r": 0.1, "seed": index},
                self.root / f"{split}.pt",
            )

    def test_unet_shapes_and_gradients(self):
        """Проверяет контракт 64×64 и передачу градиента через периодический U-Net."""

        model = FlowCorrector(base_channels=2)
        state = torch.zeros(1, 1, 64, 64)
        z = torch.randn_like(state, requires_grad=True)
        velocity = model(z, torch.tensor([0.5]), state, state)

        self.assertEqual(velocity.shape, state.shape)
        velocity.square().mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0)
        convolutions = [
            layer for layer in model.modules() if isinstance(layer, nn.Conv2d)
        ]
        self.assertTrue(
            all(layer.padding_mode == "circular" for layer in convolutions[:-1])
        )

        for layer in (model.network.up2, model.network.up1):
            self.assertIsInstance(layer, nn.ConvTranspose2d)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)

    def test_euler_steps_and_shared_noise(self):
        """Сверяет 1/5/10 шагов с аналитической суммой и одинаковым начальным шумом."""

        model = FlowCorrector(base_channels=2)
        model.network = ConstantVelocity()
        for steps in (1, 5, 10):
            generator = torch.Generator().manual_seed(19)
            z0 = torch.randn(self.state.shape, generator=generator)
            generator.manual_seed(19)

            sampled = euler_sample(model, self.state, self.state, steps, generator)
            integral = 1 + (steps - 1) / (2 * steps)

            torch.testing.assert_close(sampled, z0 + integral)

        with self.assertRaises(ValueError):
            euler_sample(model, self.state, self.state, steps=0)

    def test_physics_losses_use_original_scale(self):
        """Проверяет endpoint, обратную стандартизацию и слагаемые по формулам ТЗ."""

        model = FlowCorrector(base_channels=2)
        model.network = ConstantVelocity()
        model.residual_mean.fill_(0.1)
        model.residual_std.fill_(0.2)
        prediction = self.state + 0.03
        target = self.state + 0.01
        seed = 31

        generator = torch.Generator().manual_seed(seed)
        residual = model.normalize(target - prediction)
        z0 = torch.randn(residual.shape, generator=generator)
        tau = torch.rand((len(residual), 1, 1, 1), generator=generator)
        zt = (1 - tau) * z0 + tau * residual
        velocity = torch.ones_like(zt) * (1 + tau)
        corrected = prediction + model.denormalize(zt + (1 - tau) * velocity)
        expected_fm = (velocity - (residual - z0)).square().mean()
        expected_energy = (
            (corrected.mean((-2, -1)) - self.state.mean((-2, -1))).square().mean()
        )
        high = (corrected.amax((-2, -1)) - self.state.amax((-2, -1))).relu()
        low = (self.state.amin((-2, -1)) - corrected.amin((-2, -1))).relu()
        expected_maximum = (high.square() + low.square()).mean()

        losses = correction_loss(
            model,
            self.state,
            prediction,
            target,
            lambda_energy=2,
            lambda_maximum=3,
            r=0.1,
            generator=torch.Generator().manual_seed(seed),
        )

        torch.testing.assert_close(losses["fm_loss"], expected_fm)
        torch.testing.assert_close(losses["energy_loss"], expected_energy)
        torch.testing.assert_close(losses["maximum_loss"], expected_maximum)
        torch.testing.assert_close(
            losses["loss"], expected_fm + 2 * expected_energy + 3 * expected_maximum
        )

    def test_physics_gradient_and_regression(self):
        """Проверяет градиент физического штрафа без обновления весов."""

        model = FlowCorrector(base_channels=2, mode="regression")
        losses = correction_loss(
            model,
            self.state,
            self.state,
            self.state,
            lambda_energy=10,
            lambda_maximum=10,
        )
        losses["energy_loss"].backward()
        gradient = model.network.output.weight.grad

        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0)
        self.assertEqual(float(losses["fm_loss"]), 0)
        self.assertFalse(losses["pde_loss"].requires_grad)

    def test_regression_uses_only_state_and_prediction(self):
        """Проверяет двухканальный вход регрессии в обучении и при коррекции."""

        model = FlowCorrector(base_channels=2, mode="regression").eval()
        model.residual_mean.fill_(0.03)
        model.residual_std.fill_(0.2)
        prediction = self.state + 0.01
        target = self.state + 0.2
        observed_inputs = []

        def capture_inputs(module, inputs):
            """Сохраняет фактический вход первой свёртки U-Net."""

            observed_inputs.append(inputs[0].detach().clone())

        handle = model.network.encoder1[0].register_forward_pre_hook(capture_inputs)
        self.addCleanup(handle.remove)

        residual = model.regress(self.state, prediction)
        losses = correction_loss(model, self.state, prediction, target)
        corrected = model.correct(self.state, self.state, prediction)
        expected_loss = (residual - model.normalize(target - prediction)).square().mean()
        expected_inputs = torch.cat((self.state, prediction), dim=1)

        self.assertEqual(model.network.encoder1[0].in_channels, 2)
        self.assertEqual(len(observed_inputs), 3)
        for inputs in observed_inputs:
            torch.testing.assert_close(inputs, expected_inputs)

        torch.testing.assert_close(losses["regression_loss"], expected_loss)
        torch.testing.assert_close(corrected, prediction + model.denormalize(residual))

    def test_checkpoint_restores_both_unet_modes(self):
        """Сверяет прогноз после загрузки весов двух- и четырёхканального U-Net."""

        prediction = self.state + 0.01
        for mode in ("flow", "regression"):
            with self.subTest(mode=mode):
                model = FlowCorrector(base_channels=2, mode=mode).eval()
                model.residual_mean.fill_(0.03)
                model.residual_std.fill_(0.2)
                path = self.root / f"{mode}_checkpoint.pt"
                checkpoint = {
                    "model_config": {"base_channels": 2, "mode": mode},
                    "model_state": model.state_dict(),
                }
                torch.save(checkpoint, path)

                expected = model.correct(
                    self.state, self.state, prediction,
                    generator=torch.Generator().manual_seed(17),
                )
                restored, _ = load_checkpoint(path)
                actual = restored.correct(
                    self.state, self.state, prediction,
                    generator=torch.Generator().manual_seed(17),
                )

                torch.testing.assert_close(actual, expected)

    def test_statistics_use_train_only(self):
        """Отличающаяся validation не влияет на статистики train residual."""

        model = FlowCorrector(base_channels=2)
        config = TrainingConfig(batch_size=3, trajectory_batch_size=1)

        def predict(prev, cur):
            """Создаёт residual, зависящий от уровня поля каждой выборки."""

            return 2 * cur + 0.02

        truth = simulate(self.state, frames=4, r=0.1)
        expected = (truth[:, 2:] - (2 * truth[:, 1:-1] + 0.02)).flatten()
        fit_residual_statistics(model, predict, self.root, config)

        torch.testing.assert_close(model.residual_mean, expected.mean())
        torch.testing.assert_close(model.residual_std, expected.std(unbiased=False))
        torch.testing.assert_close(
            model.denormalize(model.normalize(expected)), expected
        )

    def test_frozen_world_model_adapter(self):
        """Проверяет конкатенацию двух кадров, второй канал и замораживание WM."""

        model = TensorWorldModel()
        predict = FrozenWorldModel(model)
        prediction = predict(self.state + 1, self.state)

        torch.testing.assert_close(prediction, self.state + 0.02)
        self.assertFalse(model.training)
        self.assertFalse(model.offset.requires_grad)
        self.assertFalse(prediction.requires_grad)

    def test_torchscript_world_model_adapter(self):
        """Проверяет загрузку и замораживание TorchScript, используемого в ноутбуке."""

        path = self.root / "world_model.pt"
        torch.jit.script(TensorWorldModel()).save(str(path))
        module = torch.jit.load(str(path), map_location="cpu")
        predict = FrozenWorldModel(module)

        prediction = predict(self.state + 1, self.state)

        torch.testing.assert_close(prediction, self.state + 0.02)
        self.assertFalse(module.offset.requires_grad)

    def test_fifty_step_rollout_isolates_future(self):
        """Будущие эталоны не меняют коррекцию; выход содержит ровно 50 прогнозов."""

        model = FlowCorrector(base_channels=2).eval()
        history = simulate(self.state, frames=52, r=0.1)
        changed = history.clone()
        changed[:, 2:] += 100
        generator = torch.Generator().manual_seed(5)

        def correct(prev, cur, pred):
            """Передаёт единый поток шума в авторегрессионную коррекцию."""

            return model.correct(prev, cur, pred, steps=1, generator=generator)

        first = rollout(persistence, history, correct=correct)
        generator.manual_seed(5)
        second = rollout(persistence, changed, correct=correct)

        self.assertEqual(first.shape, (2, 50, 1, 8, 8))
        torch.testing.assert_close(first, second)

    def test_validation_epoch_does_not_update_weights(self):
        """Валидация считает потери на частичном батче без градиентов и обучения."""

        model = FlowCorrector(base_channels=2)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        scores = run_epoch(
            model,
            persistence,
            self.root,
            "validation",
            TrainingConfig(batch_size=3),
            r=0.1,
            generator=torch.Generator().manual_seed(2),
        )

        self.assertGreater(scores["fm_loss"], 0)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_validation_uses_separate_reproducible_noise(self):
        """Шумы WM и FM различаются и повторяются по эпохам, RNG обучения сохранён."""

        model = FlowCorrector(base_channels=2)
        config = TrainingConfig(epochs=2, patience=2)
        validation_noises = []
        training_rng_states = []

        def epoch_without_training(model, predict, *, split, generator, **kwargs):
            """Проверяет потоки шума в fit без обучения и обновления весов."""

            if split == "train":
                training_rng_states.append(torch.get_rng_state().clone())
                return {"loss": 1.0}

            forecast_noise = torch.randn_like(self.state)
            correction_noise = torch.randn(self.state.shape, generator=generator)
            validation_noises.append((forecast_noise, correction_noise))

            return {"loss": 1.0}

        def check_training_rng(history):
            """Проверяет восстановление RNG сразу после валидации каждой эпохи."""

            torch.testing.assert_close(torch.get_rng_state(), training_rng_states[-1])

        with patch("flow_matching.train.run_epoch", side_effect=epoch_without_training):
            fit(
                model,
                persistence,
                self.root,
                self.root / "validation_noise",
                config,
                on_epoch=check_training_rng,
            )

        self.assertEqual(len(validation_noises), 2)
        for forecast_noise, correction_noise in validation_noises:
            self.assertFalse(torch.equal(forecast_noise, correction_noise))

        for first_epoch, second_epoch in zip(
            validation_noises[0], validation_noises[1]
        ):
            torch.testing.assert_close(first_epoch, second_epoch)

    def test_training_branch_without_weight_updates(self):
        """Проверяет backward и вызовы optimizer через заглушку без обновления весов."""

        model = FlowCorrector(base_channels=2)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        optimizer = Mock()
        optimizer.zero_grad.side_effect = model.zero_grad

        scores = run_epoch(
            model,
            persistence,
            self.root,
            "train",
            TrainingConfig(batch_size=3),
            r=0.1,
            generator=torch.Generator().manual_seed(2),
            optimizer=optimizer,
        )

        self.assertGreater(scores["fm_loss"], 0)
        self.assertEqual(optimizer.step.call_count, 2)
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.parameters())
        )
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])

    def test_best_checkpoint_and_history_without_training(self):
        """Проверяет сохранение лучшей эпохи, заменяя обучение готовыми оценками."""

        model = FlowCorrector(base_channels=2)
        config = TrainingConfig(epochs=5, patience=1)
        output = self.root / "run"
        # Реальные backward/optimizer.step в этой проверке не вызываются.
        with patch("flow_matching.train.run_epoch") as epoch:
            epoch.side_effect = [
                {"loss": 3.0},
                {"loss": 2.0},
                {"loss": 1.0},
                {"loss": 4.0},
            ]
            history = fit(model, persistence, self.root, output, config)

        restored, checkpoint = load_checkpoint(output / "best.pt")
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(len(history), 2)
        self.assertEqual(json.loads((output / "history.json").read_text()), history)
        torch.testing.assert_close(restored.residual_mean, model.residual_mean)
        self.assertTrue((output / "history.csv").is_file())
        with self.assertRaises(FileExistsError):
            fit(model, persistence, self.root, output, config)

    def test_comparison_separates_forecast_and_correction_noise(self):
        """Разделяет шум WM и FM для каждого seed, батча и варианта коррекции."""

        model = FlowCorrector(base_channels=2)
        model.network = ConstantVelocity()
        forecast_noises = []
        correction_noises = []

        def noisy_predict(prev, cur):
            """Добавляет шум глобального генератора, как диагностическая WM."""

            noise = torch.randn_like(cur)
            forecast_noises.append(noise.clone())

            return cur + noise

        def check_initial_noise(module, inputs):
            """Сверяет начальный шум FM с шумом текущего прогноза."""

            z, tau, state, prediction = inputs
            if bool((tau == 0).all()):
                self.assertFalse(torch.equal(z, forecast_noises[-1]))
                correction_noises.append(z.clone())

        handle = model.register_forward_pre_hook(check_initial_noise)
        self.addCleanup(handle.remove)
        rng_state = torch.get_rng_state().clone()
        for run in range(2):
            compare_methods(
                noisy_predict,
                {"fm": model, "physics_fm": model},
                self.root,
                "test_id",
                self.root / f"noise_comparison_{run}",
                batch_size=1,
                seeds=(3, 11),
                euler_steps=(1, 5),
            )

        torch.testing.assert_close(torch.get_rng_state(), rng_state)
        forecasts = torch.stack(forecast_noises).reshape(
            2, -1, 6, 2, *self.state[:1].shape
        )
        corrections = torch.stack(correction_noises).reshape(
            2, -1, 4, 2, *self.state[:1].shape
        )
        torch.testing.assert_close(forecasts[0], forecasts[1])
        torch.testing.assert_close(corrections[0], corrections[1])
        torch.testing.assert_close(forecasts, forecasts[:, :, :1].expand_as(forecasts))
        torch.testing.assert_close(
            corrections, corrections[:, :, :1].expand_as(corrections)
        )

    def test_comparison_uses_metadata_and_paired_seeds(self):
        """Сверяет CSV/JSON, истинный r и парность одинаковых FM моделей."""

        model = FlowCorrector(base_channels=2)
        report = compare_methods(
            persistence,
            {"fm": model, "physics_fm": model},
            self.root,
            "test_ood",
            self.root / "comparison",
            seeds=(3,),
            euler_steps=(1, 5, 10),
        )

        self.assertEqual(report["r"], 0.1)
        for steps in (1, 5, 10):
            first = report["methods"][f"fm_euler_{steps}"]["mean"]
            second = report["methods"][f"physics_fm_euler_{steps}"]["mean"]
            self.assertEqual(first, second)

        with (self.root / "comparison" / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2 * 2 * 8)
        self.assertEqual({row["frame"] for row in rows}, {"2", "3"})
        self.assertEqual({row["split"] for row in rows}, {"test_ood"})


if __name__ == "__main__":
    unittest.main()
