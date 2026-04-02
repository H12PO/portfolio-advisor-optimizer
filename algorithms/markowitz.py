import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _cov_matrix(returns_df: pd.DataFrame) -> np.ndarray:
    """Covariance annualisée avec regularisation."""
    cov = returns_df.cov().values * 252
    # Regularisation de Ledoit-Wolf manuelle
    n = cov.shape[0]
    mu_trace = np.trace(cov) / n
    cov_reg = cov + 1e-8 * mu_trace * np.eye(n)
    return cov_reg


def _mu_vector(returns_df: pd.DataFrame) -> np.ndarray:
    return returns_df.mean().values * 252


def _portfolio_vol(w, cov):
    return float(np.sqrt(max(w @ cov @ w, 1e-12)))


def _portfolio_ret(w, mu):
    return float(w @ mu)


def _optimize(
    n: int,
    cov: np.ndarray,
    mu: np.ndarray,
    objective_fn,
    min_w: float = 0.0,
    max_w: float = 1.0,
    extra_constraints: list = None,
) -> np.ndarray:
    """Optimisation scipy SLSQP robuste."""
    bounds = [(min_w, max_w)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if extra_constraints:
        constraints.extend(extra_constraints)

    best_result = None
    # Plusieurs points de départ pour éviter les optima locaux
    starts = [
        np.ones(n) / n,
        _ivp_weights(cov),
    ]
    # Ajouter quelques starts aléatoires
    rng = np.random.default_rng(42)
    for _ in range(3):
        w0 = rng.dirichlet(np.ones(n))
        starts.append(w0)

    for w0 in starts:
        w0 = np.clip(w0, min_w, max_w)
        w0 /= w0.sum()
        try:
            res = minimize(
                objective_fn, w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-12, "maxiter": 2000, "disp": False}
            )
            if res.success and (best_result is None or res.fun < best_result.fun):
                best_result = res
        except Exception:
            continue

    if best_result is None or not best_result.success:
        # Fallback : inverse variance
        return _ivp_weights(cov)

    w = np.clip(best_result.x, 0, 1)
    w /= w.sum()
    return w


def _ivp_weights(cov: np.ndarray) -> np.ndarray:
    var = np.diag(cov)
    var = np.where(var <= 0, 1e-8, var)
    ivp = 1.0 / var
    return ivp / ivp.sum()


def optimize_markowitz(
    returns_df: pd.DataFrame,
    objective: str = "MAX_SHARPE",
    risk_free_rate: float = 0.02,
    target_return: float = None,
    constraints: dict = None,
) -> dict[str, float]:

    assets = list(returns_df.columns)
    n = len(assets)
    cov = _cov_matrix(returns_df)
    mu  = _mu_vector(returns_df)
    min_w = constraints.get("min_weight", 0.0) if constraints else 0.0
    max_w = constraints.get("max_weight", 1.0) if constraints else 1.0

    if objective == "MAX_SHARPE":
        def obj(w):
            ret = _portfolio_ret(w, mu)
            vol = _portfolio_vol(w, cov)
            return -(ret - risk_free_rate) / vol if vol > 1e-8 else 1e6

    elif objective == "MIN_VARIANCE":
        def obj(w):
            return _portfolio_vol(w, cov) ** 2

    elif objective == "MAX_RETURN":
        def obj(w):
            return -_portfolio_ret(w, mu)

    else:
        def obj(w):
            ret = _portfolio_ret(w, mu)
            vol = _portfolio_vol(w, cov)
            return -(ret - risk_free_rate) / vol if vol > 1e-8 else 1e6

    extra = []
    if objective == "MAX_RETURN" and target_return is not None:
        extra.append({
            "type": "ineq",
            "fun": lambda w: _portfolio_ret(w, mu) - target_return
        })

    w = _optimize(n, cov, mu, obj, min_w, max_w, extra)

    weights = {assets[i]: float(w[i]) for i in range(n) if w[i] > 1e-4}
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()} if total > 0 else {assets[i]: 1/n for i in range(n)}