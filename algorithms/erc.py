import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize_erc(returns_df: pd.DataFrame) -> dict[str, float]:
    assets = list(returns_df.columns)
    n = len(assets)
    cov = returns_df.cov().values * 252
    cov += 1e-8 * np.eye(n)

    def risk_contributions(w):
        vol = np.sqrt(max(w @ cov @ w, 1e-12))
        return w * (cov @ w) / vol

    def obj(w):
        rc = risk_contributions(w)
        target = rc.sum() / n
        return float(np.sum((rc - target) ** 2))

    bounds = [(0.001, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    best = None
    rng = np.random.default_rng(42)
    starts = [np.ones(n) / n]
    for _ in range(4):
        starts.append(rng.dirichlet(np.ones(n)))

    for w0 in starts:
        try:
            res = minimize(
                obj, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-14, "maxiter": 3000, "disp": False}
            )
            if res.success and (best is None or res.fun < best.fun):
                best = res
        except Exception:
            continue

    if best is None:
        w = np.ones(n) / n
    else:
        w = np.clip(best.x, 0, 1)
        w /= w.sum()

    weights = {assets[i]: float(w[i]) for i in range(n) if w[i] > 1e-4}
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()} if total > 0 else {assets[i]: 1/n for i in range(n)}