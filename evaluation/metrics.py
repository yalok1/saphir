import torch
from physics.simulator import step

D = (-3, -2, -1)


@torch.no_grad()
def rollout(predict, history, correct=None, steps=50):
    """Only the first two states are visible. Output excludes both inputs."""
    prev, cur = history[:, 0], history[:, 1]
    result = []
    for _ in range(steps):
        pred = predict(prev, cur)
        if correct is not None:
            pred = correct(prev, cur, pred)
        if pred.shape != cur.shape or not torch.isfinite(pred).all():
            raise ValueError("Invalid prediction")
        result.append(pred)
        prev, cur = cur, pred
    return torch.stack(result, 1)


def evaluate(pred, truth, r=.15):
    """Return one value per trajectory and horizon [B,H]."""
    target = truth[:, 2:]
    if pred.shape != target.shape or pred.ndim != 5:
        raise ValueError("Expected predictions [B,H,1,N,N] and truth with H+2 frames")
    if not torch.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    prev = torch.cat((truth[:, 1:2], pred[:, :-1]), 1)
    err = (pred - target) * 100
    return dict(
        rmse_K=err.square().mean(D).sqrt(),
        mae_K=err.abs().mean(D),
        peak_error_K=(pred.amax(D)-target.amax(D)).abs()*100,
        energy_drift_K=(pred.mean(D)-truth[:, :1].mean(D)).abs()*100,
        step_residual_K=(pred-step(prev, r)).square().mean(D).sqrt()*100,
        max_violation_K=((pred.amax(D)-prev.amax(D)).relu() +
                         (prev.amin(D)-pred.amin(D)).relu())*100,
    )


def tradeoff(raw, corrected, truth, key="energy_drift_K", r=.15, tol=1e-4):
    a, b = evaluate(raw, truth, r), evaluate(corrected, truth, r)
    improved = b[key] < a[key] - tol
    worse = b["rmse_K"] > a["rmse_K"] + tol
    n = int(improved.sum())
    m = int((improved & worse).sum())
    return dict(total=improved.numel(), improved=n, conflicts=m,
                fraction_all=m/improved.numel(), fraction_among_improvements=m/n if n else None)
