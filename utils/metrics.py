import numpy as np
import pandas as pd


def portfolio_metrics(
    weights: dict[str, float],
    returns_df: pd.DataFrame,
    risk_free_rate: float = 0.02
) -> dict:
    isins = [k for k in weights.keys() if k in returns_df.columns]
    if not isins:
        return {"expected_return": 0, "volatility": 0, "sharpe_ratio": 0,
                "diversification": 1.0, "risk_contributions": {}}

    w = np.array([weights[i] for i in isins])
    w = w / w.sum()

    rets = returns_df[isins].values
    cov = np.cov(rets.T) * 252
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov += 1e-8 * np.eye(len(isins))

    mu = rets.mean(axis=0) * 252

    expected_return = float(w @ mu)
    variance       = float(w @ cov @ w)
    volatility     = float(np.sqrt(max(variance, 0)))
    sharpe         = (expected_return - risk_free_rate) / volatility if volatility > 1e-8 else 0.0
    diversification = float(1.0 / float(np.sum(w ** 2))) if np.sum(w ** 2) > 0 else 1.0

    risk_contrib = {}
    if volatility > 1e-8:
        marginal = cov @ w
        rc = w * marginal / volatility
        total_rc = rc.sum()
        rc_norm = rc / total_rc if abs(total_rc) > 1e-10 else rc
        risk_contrib = {isins[i]: float(rc_norm[i]) for i in range(len(isins))}

    return {
        "expected_return":    round(expected_return, 6),
        "volatility":         round(volatility, 6),
        "sharpe_ratio":       round(sharpe, 6),
        "diversification":    round(diversification, 4),
        "risk_contributions": risk_contrib,
    }