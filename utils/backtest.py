import numpy as np
import pandas as pd
from datetime import datetime


def backtest_portfolio(
    weights: dict[str, float],
    returns_df: pd.DataFrame,
) -> list[dict]:
    """
    Simule la performance historique du portefeuille (base 100).
    Retourne une serie de points {date, value}.
    """
    isins = [k for k in weights.keys() if k in returns_df.columns]
    if not isins:
        return []

    w = np.array([weights[i] for i in isins])
    w = w / w.sum()

    port_returns = returns_df[isins].values @ w

    # Cumul base 100
    cumulative = 100.0 * np.cumprod(1 + port_returns)

    dates  = returns_df.index
    result = []
    # Sous-echantillonner pour ne pas renvoyer 7000 points
    step = max(1, len(cumulative) // 500)
    for i in range(0, len(cumulative), step):
        d = dates[i]
        date_str = d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
        result.append({"date": date_str, "value": round(float(cumulative[i]), 4)})

    return result