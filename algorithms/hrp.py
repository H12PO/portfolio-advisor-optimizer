import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def optimize_hrp(returns_df: pd.DataFrame) -> dict[str, float]:
    assets = list(returns_df.columns)
    n = len(assets)

    if n == 1:
        return {assets[0]: 1.0}

    # Matrice de covariance et corrélation
    cov = returns_df.cov().values * 252
    std = np.sqrt(np.diag(cov))
    corr = returns_df.corr().values
    np.fill_diagonal(corr, 1.0)

    # Distance et clustering
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0)
    dist_condensed = squareform(dist)
    link = linkage(dist_condensed, method='single')
    order = leaves_list(link)

    # Bissection récursive
    weights = _hrp_weights(cov, order)
    weights_dict = {assets[i]: float(weights[i]) for i in range(n) if weights[i] > 1e-6}
    total = sum(weights_dict.values())
    return {k: v / total for k, v in weights_dict.items()}


def _hrp_weights(cov: np.ndarray, order: list) -> np.ndarray:
    n = len(order)
    weights = np.ones(n)
    clusters = [list(order)]

    while clusters:
        clusters_new = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left  = cluster[:mid]
            right = cluster[mid:]

            var_left  = _cluster_var(cov, left)
            var_right = _cluster_var(cov, right)
            total_var = var_left + var_right

            alpha = 1 - var_left / total_var if total_var > 0 else 0.5

            for i in left:
                idx = list(order).index(i)
                weights[idx] *= alpha
            for i in right:
                idx = list(order).index(i)
                weights[idx] *= (1 - alpha)

            clusters_new.extend([left, right])
        clusters = clusters_new

    return weights


def _cluster_var(cov: np.ndarray, indices: list) -> float:
    sub_cov = cov[np.ix_(indices, indices)]
    ivp = _ivp_weights(sub_cov)
    return float(ivp @ sub_cov @ ivp)


def _ivp_weights(cov: np.ndarray) -> np.ndarray:
    var = np.diag(cov)
    var = np.where(var <= 0, 1e-8, var)
    ivp = 1.0 / var
    return ivp / ivp.sum()