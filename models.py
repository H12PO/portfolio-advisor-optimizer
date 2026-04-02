from pydantic import BaseModel
from typing import Optional
from enum import Enum


class ObjectiveEnum(str, Enum):
    MAX_SHARPE    = "MAX_SHARPE"
    MIN_VARIANCE  = "MIN_VARIANCE"
    HRP           = "HRP"
    ERC           = "ERC"
    MAX_RETURN    = "MAX_RETURN"


class Constraints(BaseModel):
    min_weight:       float = 0.0
    max_weight:       float = 1.0
    max_weight_per_tag: Optional[dict[str, float]] = None
    max_ter:          Optional[float] = None
    min_positions:    Optional[int]   = None
    max_positions:    Optional[int]   = None
    target_return:    Optional[float] = None
    max_volatility:   Optional[float] = None


class OptimizeRequest(BaseModel):
    # ISINs des produits eligibles (pre-selectionnés par Java)
    universe:         list[str]
    # Rendements journaliers : { "ISIN": [r1, r2, ...] }
    returns:          dict[str, list[float]]
    # Objectif d'optimisation
    objective:        ObjectiveEnum = ObjectiveEnum.MAX_SHARPE
    # Contraintes
    constraints:      Constraints = Constraints()
    # Taux sans risque annuel
    risk_free_rate:   float = 0.02


class Position(BaseModel):
    isin:             str
    weight:           float
    risk_contribution: Optional[float] = None


class PortfolioMetrics(BaseModel):
    expected_return:  float
    volatility:       float
    sharpe_ratio:     float
    max_drawdown:     Optional[float] = None
    diversification:  float           # indice Herfindahl inversé


class BacktestPoint(BaseModel):
    date:  str
    value: float


class OptimizeResult(BaseModel):
    positions:        list[Position]
    metrics:          PortfolioMetrics
    algorithm_used:   str
    backtest_series:  Optional[list[BacktestPoint]] = None
    error:            Optional[str] = None