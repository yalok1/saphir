from .simulator import step

D = (-2, -1)


def energy_loss(current, corrected):
    return (corrected.mean(D) - current.mean(D)).square().mean()


def maximum_principle_loss(current, corrected):
    high = (corrected.amax(D) - current.amax(D)).relu()
    low = (current.amin(D) - corrected.amin(D)).relu()
    return (high.square() + low.square()).mean()


def variance_loss(current, corrected):
    return (corrected.var(D, unbiased=False) -
            current.var(D, unbiased=False)).relu().square().mean()


def pde_loss(current, corrected, r=0.15):
    return (corrected - step(current, r)).square().mean()


def energy_projection(current, prediction):
    return prediction + (current - prediction).mean(D, keepdim=True)
