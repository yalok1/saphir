# Техническое задание: World Model и Physics-Guided Flow Matching

## Участник №2 — World Model Engineer

### Цель

Разработать нейросетевую модель прогнозирования динамики двумерного температурного поля. Модель должна предсказывать следующее состояние физической системы и поддерживать авторегрессионное прогнозирование на длительном горизонте.

Полученные прогнозы впоследствии корректируются с помощью Physics-Guided Flow Matching.

### 1. Входные данные

Датасет предоставляет участник №1.

| Параметр | Значение |
| --- | --- |
| Фреймворк | PyTorch |
| Размер изображения | 32 × 32 |
| Количество каналов | 1 |
| Формат состояния | `[B, 1, 32, 32]` |
| Формат траектории | `[B, 51, 1, 32, 32]` |
| Тип данных | `float32` |
| Нормализация | $(T - 300) / 100$ |
| Seed | 42 |

### 2. Архитектура модели

Реализовать компактную Residual CNN, предсказывающую изменение температурного поля.

$$
\hat T_{t+1}=T_t+f_\theta(T_t)
$$

Рекомендуемая архитектура:

- Input Conv2D, 1 → 32 канала.
- 4–6 Residual Blocks.
- Свёртки 3×3.
- SiLU activation.
- Output Conv2D, 32 → 1 канал.
- Глобальное residual connection.
- Replicate padding для согласования с теплоизолированными границами.

На первом этапе не усложнять архитектуру трансформерами, attention и прочими вычислительными излишествами.

### 3. Обучение

Функция потерь:

$$
\mathcal L_{\mathrm{WM}}=
\mathrm{MSE}(\hat T_{t+1},T_{t+1})
$$

Стартовые гиперпараметры:

| Параметр | Значение |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs | 20–30 |
| Early stopping patience | 5 |
| Loss | MSE |

Разделение train/validation/test производится по целым траекториям. Не перемешивать временные шаги между выборками.

Сохранять лучшие веса по validation loss.

### 4. Обязательные функции

```python
class WorldModel(nn.Module):
    def forward(self, state):
        ...
```

Вход и выход:

```text
[B, 1, 32, 32]
```

Авторегрессионное прогнозирование:

```python
def rollout(model, initial_state, steps=50):
    ...
```

Выход с учётом начального состояния:

```text
[B, 51, 1, 32, 32]
```

Функция загрузки модели:

```python
def load_world_model(checkpoint_path, device):
    ...
```

### 5. Подготовка данных для Flow Matching

После обучения заморозить веса World Model и сформировать тройки:

```python
state = trajectory[:, t]
target = trajectory[:, t + 1]

with torch.no_grad():
    prediction = model(state)

residual = target - prediction
```

Передать участнику №3:

- исходное состояние;
- предварительный прогноз;
- истинное следующее состояние;
- residual;
- обученные веса;
- код загрузки модели.

Желательно выделить отдельную часть обучающих траекторий для обучения корректора, чтобы он видел реалистичные ошибки World Model на ранее не встречавшихся состояниях.

### 6. Baselines

Обязательно реализовать:

- Persistence — следующее состояние равно текущему.
- World Model — обычный прогноз CNN.
- World Model + Energy Projection — коррекция среднего значения температуры.

Формула простой энергетической коррекции:

$$
T_{\mathrm{corr}}=
\hat T_{t+1}+
\mathrm{mean}(T_t)-
\mathrm{mean}(\hat T_{t+1})
$$

Дополнительно при наличии времени:

- World Model + Physics Loss.
- World Model + детерминированная CNN-коррекция.

### 7. Структура файлов

```text
world_model/
├── __init__.py
├── model.py
├── train.py
├── inference.py
├── rollout.py
├── baselines.py
└── prepare_residuals.py

checkpoints/
└── world_model_best.pt
```

### 8. Критерии готовности

- [ ] Модель обучается на предоставленном датасете.
- [ ] Реализован прогноз на один шаг.
- [ ] Реализован авторегрессионный прогноз на 50 шагов.
- [ ] Сохранены лучшие веса.
- [ ] Реализованы базовые методы сравнения.
- [ ] Подготовлены данные для Flow Matching.
- [ ] Проверено отсутствие NaN и Inf.
- [ ] Получены прогнозы для ID и OOD выборок.

Главный приоритет — максимально быстро получить рабочий checkpoint и передать его участнику №3. Оптимизацию модели проводить после интеграции.

---

## Участник №3 — Physics-Guided Flow Matching Engineer

### Цель

Разработать условную генеративную модель, корректирующую ошибки прогнозирования World Model с помощью Flow Matching и физических ограничений.

Необходимо сравнить обычную генеративную коррекцию с физически обусловленной.

### 1. Математическая постановка

World Model формирует предварительный прогноз:

$$
\tilde T_{t+1}=F_\theta(T_t)
$$

Определяем истинную поправку:

$$
r=T_{t+1}-\tilde T_{t+1}
$$

Задача Flow Matching — моделировать условное распределение поправок:

$$
p(r\mid T_t,\tilde T_{t+1})
$$

Итоговый прогноз:

$$
\hat T_{t+1}=\tilde T_{t+1}+\hat r
$$

### 2. Архитектура

Реализовать компактную Conditional U-Net или Residual CNN с временным эмбеддингом.

Входные каналы:

| Канал | Содержание |
| --- | --- |
| 1 | Текущее состояние поправки $z_\tau$ |
| 2 | Текущее температурное поле $T_t$ |
| 3 | Прогноз World Model $\tilde T_{t+1}$ |

Дополнительно передавать время генерации $\tau$ через sinusoidal time embedding или отдельный пространственный канал.

Выход — предсказанное поле скоростей размером `[B, 1, 32, 32]`.

Рекомендуемое количество базовых каналов — 32.

### 3. Обучение Conditional Flow Matching

Сначала стандартизировать residual по статистикам обучающей выборки.

$$
r_{\mathrm{norm}}=
\frac{r-\mu_r}{\sigma_r+\epsilon}
$$

Сохранить параметры стандартизации в checkpoint.

Алгоритм обучения:

```python
residual = target - prediction

r = (residual - residual_mean) / (
    residual_std + 1e-8
)

z0 = torch.randn_like(r)

tau = torch.rand(
    len(r), 1, 1, 1,
    device=r.device
)

zt = (1 - tau) * z0 + tau * r

target_velocity = r - z0

velocity = model(
    zt, tau, state, prediction
)

loss_fm = F.mse_loss(
    velocity,
    target_velocity
)
```

Стартовые гиперпараметры:

| Параметр | Значение |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Batch size | 64 |
| Epochs | 20–30 |
| Seed | 42 |

World Model во время обучения корректора заморожена.

### 4. Physics-Guided Flow Matching

На основании предсказанной скорости получить оценку конечной поправки.

$$
\hat r_{\mathrm{norm}}
=z_\tau+(1-\tau)v_\phi
$$

Выполнить обратную стандартизацию и получить скорректированное состояние.

```python
r_hat = zt + (1 - tau) * velocity

r_hat = (
    r_hat * (residual_std + 1e-8)
    + residual_mean
)

corrected = prediction + r_hat
```

Затем применить физические функции, предоставленные участником №1.

#### Сохранение тепловой энергии

$$
\mathcal L_E=
\left(
\overline{T}_{\mathrm{corr}}-
\overline{T}_t
\right)^2
$$

#### Принцип максимума

$$
\mathcal L_M=
\mathrm{ReLU}
(\max T_{\mathrm{corr}}-\max T_t)^2
+
\mathrm{ReLU}
(\min T_t-\min T_{\mathrm{corr}})^2
$$

#### Итоговая функция потерь

$$
\mathcal L=
\mathcal L_{\mathrm{FM}}
+\lambda_E\mathcal L_E
+\lambda_M\mathcal L_M
$$

Коэффициенты подобрать по масштабу отдельных функций потерь на validation. Логировать каждое слагаемое отдельно.

Все физические штрафы вычислять для каждого объекта батча независимо.

### 5. Реализация генерации

Использовать метод Эйлера для решения ODE.

```python
@torch.no_grad()
def correct(state, prediction, steps=5):

    z = torch.randn_like(prediction)
    dt = 1.0 / steps

    for i in range(steps):

        tau = torch.full(
            (len(z), 1, 1, 1),
            i / steps,
            device=z.device
        )

        velocity = model(
            z, tau, state, prediction
        )

        z = z + dt * velocity

    residual = (
        z * (residual_std + 1e-8)
        + residual_mean
    )

    return prediction + residual
```

Проверить генерацию при 1, 5 и 10 шагах.

### 6. Обязательные эксперименты

| Модель | Физические ограничения |
| --- | --- |
| WM + FM | Отсутствуют |
| WM + Physics-Guided FM | Energy + Maximum Principle |

Дополнительная абляция при наличии времени:

- Только Energy Loss.
- Только Maximum Principle Loss.
- Оба ограничения.
- Различное количество шагов интегрирования.

Для честного сравнения использовать одинаковые наборы начального шума для разных вариантов FM.

### 7. Обязательный интерфейс

```python
class FlowCorrector(nn.Module):

    def forward(
        self,
        z,
        tau,
        state,
        prediction
    ):
        ...

    def correct(
        self,
        state,
        prediction,
        steps=5
    ):
        ...
```

Интеграция с World Model:

```python
state = initial_state

for step in range(50):

    prediction = world_model(state)

    state = flow_model.correct(
        state,
        prediction,
        steps=5
    )
```

### 8. Структура файлов

```text
flow_matching/
├── __init__.py
├── model.py
├── train.py
├── sampling.py
├── correction.py
└── physics_guidance.py

checkpoints/
├── flow_matching_best.pt
└── physics_fm_best.pt
```

### 9. Критерии готовности

- [ ] Реализована Conditional Flow Matching.
- [ ] Реализована стандартизация residual.
- [ ] Реализована физическая функция потерь.
- [ ] Обучены FM и Physics-Guided FM.
- [ ] Реализована генерация методом Эйлера.
- [ ] Проведена интеграция с World Model.
- [ ] Проверена работа на горизонте 50 шагов.
- [ ] Измерено время коррекции.
- [ ] Сохранены веса и конфигурации.

Пока участник №2 обучает World Model, разработку вести на искусственных прогнозах с добавленным шумом и систематическим смещением.

---

## Общее для обоих участников

### Литература для ознакомления

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — математическая основа.
- [ArchesWeather & ArchesWeatherGen](https://arxiv.org/abs/2412.12971) — близкий подход к генеративной коррекции физических прогнозов.
- [Flow Matching Meets PDEs](https://arxiv.org/abs/2506.08604) — интеграция физических ограничений.

### Правила разработки

- Единый репозиторий.
- Отдельные ветки `world-model` и `flow-matching`.
- Все гиперпараметры вынести в конфигурацию.
- Поддерживать CUDA и CPU.
- Не использовать абсолютные пути.
- Не использовать тестовые данные при обучении и подборе параметров.
- Не менять общий формат данных без согласования.
- Сохранять экспериментальные результаты в CSV или JSON.

### Приоритеты

| Приоритет | Задача |
| --- | --- |
| P0 | Рабочая World Model и обычный FM |
| P0 | Интеграция двух моделей |
| P0 | Physics-Guided FM |
| P1 | Авторегрессионные эксперименты |
| P1 | Сравнение с простой физической проекцией |
| P1 | ID/OOD тестирование |
| P2 | Абляции и адаптивная коррекция |

Ключевая цель исследования — установить, помогает ли физически обусловленная генеративная коррекция уменьшить накопление ошибок World Model и в каких случаях улучшение физической согласованности не приводит к улучшению фактической точности прогноза.

Отрицательный результат тоже допустим. Подгонять эксперименты под красивую табличку ради защиты не надо — мы всё-таки статью собираемся писать.
