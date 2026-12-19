import json
from pathlib import Path
import torch
from physics.generate_dataset import SIZES, batches

torch.set_num_threads(2)
summary = {}
for name, expected in SIZES.items():
    count, drift, violation, growth = 0, 0., 0., 0.
    for u in batches("data", name):
        assert torch.isfinite(u).all() and u.min() >= 0 and u.max() <= 1
        count += len(u)
        avg = u.mean((-1,-2))
        drift = max(drift, float((avg - avg[:, :1]).abs().max())*100)
        violation = max(violation, float(u.amax((-1,-2)).diff(dim=1).max())*100,
                        -float(u.amin((-1,-2)).diff(dim=1).min())*100)
        growth = max(growth, float(u.var((-1,-2), unbiased=False).diff(dim=1).max()))
    summary[name] = dict(count=count, max_drift_K=drift, max_violation_K=violation,
                         max_variance_growth=growth)
    print(name, summary[name], flush=True)
    assert count == expected and drift < 1e-4 and violation < 1e-4 and growth < 1e-6
Path("results").mkdir(exist_ok=True)
Path("results/checks.json").write_text(json.dumps(summary, indent=2))
