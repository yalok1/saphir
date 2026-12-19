import csv
import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluation.metrics import evaluate, rollout, tradeoff

torch.set_num_threads(2)
out = Path("results")
out.mkdir(exist_ok=True)
x = torch.load("data/demo_frames/000.pt", map_location="cpu", weights_only=True)
r = json.loads(Path("data/manifest.json").read_text())["r"]
hold = rollout(lambda previous, current: current, x)
shift = x[:, 2:].roll(6, -1)  # diagnostic only, uses the reference
with (out/"controls.csv").open("w", newline="") as f:
    w = csv.writer(f)
    for label, pred in [("persistence", hold), ("shifted_reference", shift)]:
        scores = evaluate(pred, x, r)
        if label == "persistence":
            w.writerow(["method", "horizon", *scores])
        for h in range(1,51):
            w.writerow([label, h, *[float(v[:,h-1].mean()) for v in scores.values()]])
        print(label, {k:round(float(v[:,-1].mean()),6) for k,v in scores.items()})
print("Controlled shift after removing +1 K bias",
      tradeoff(x[:,2:]+.01, shift, x, r=r))
fig, axes = plt.subplots(1, 4, figsize=(12, 3.75), layout="constrained")
fig.suptitle("Теплопроводность   /   Проверка сохранения средней температуры",
             fontsize=16, weight="bold", color="#163348")
for ax, u, title in zip(axes, [x[0,1], x[0,11], x[0,51], shift[0,49]],
                         ["Входной кадр", "Через 10 шагов", "Через 50 шагов", "Сдвиг на 6 пикселей"]):
    t = 300 + 100*u[0]
    im = ax.imshow(t, vmin=300, vmax=400, cmap="inferno")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f"Средняя {t.mean():.2f} К   •   Пик {t.max():.1f} К", fontsize=10)
fig.colorbar(im, ax=axes, shrink=.75, label="К")
fig.savefig(out/"heat.png", dpi=150)
