import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import OptimizeRequest, OptimizeResult, Position, PortfolioMetrics, BacktestPoint
from algorithms.hrp import optimize_hrp
from algorithms.markowitz import optimize_markowitz
from algorithms.erc import optimize_erc
from utils.metrics import portfolio_metrics
from utils.backtest import backtest_portfolio

app = FastAPI(
    title="Portfolio Optimizer",
    description="Microservice d'optimisation de portefeuille — HRP, Markowitz, ERC",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "portfolio-optimizer"}
from semantic_search import encode_query

@app.post("/encode")
def encode(body: dict):
    text = body.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="text requis")
    vector = encode_query(text)
    return {"vector": vector, "dimensions": len(vector)}

@app.get("/algorithms")
def list_algorithms():
    return {
        "algorithms": [
            {"id": "HRP",          "name": "Hierarchical Risk Parity",   "description": "Robuste, anti-crise, sans prevision de rendement"},
            {"id": "MAX_SHARPE",   "name": "Markowitz Max Sharpe",       "description": "Meilleur rendement par unite de risque"},
            {"id": "MIN_VARIANCE", "name": "Markowitz Min Variance",     "description": "Volatilite minimale — profil defensif"},
            {"id": "ERC",          "name": "Equal Risk Contribution",    "description": "Chaque actif contribue autant au risque"},
            {"id": "MAX_RETURN",   "name": "Maximum Return",             "description": "Rendement maximum, risque eleve"},
        ]
    }


@app.post("/optimize", response_model=OptimizeResult)
def optimize(request: OptimizeRequest):
    try:
        # ── Construire le DataFrame de rendements ─────────────
        common_isins = [
            isin for isin in request.universe
            if isin in request.returns and len(request.returns[isin]) > 20
        ]

        if len(common_isins) < 2:
            raise HTTPException(
                status_code=400,
                detail=f"Pas assez de produits avec suffisamment de donnees ({len(common_isins)})"
            )

        returns_df = pd.DataFrame(
            {isin: request.returns[isin] for isin in common_isins}
        )
        returns_df = returns_df.dropna(axis=0, how="any")

        if len(returns_df) < 20:
            raise HTTPException(status_code=400, detail="Pas assez de donnees historiques communes")

        # ── Choisir l'algorithme ──────────────────────────────
        objective = request.objective.value
        constraints = request.constraints.model_dump()

        if objective == "HRP":
            weights = optimize_hrp(returns_df)
            algo_used = "Hierarchical Risk Parity"

        elif objective == "ERC":
            weights = optimize_erc(returns_df)
            algo_used = "Equal Risk Contribution"

        else:
            weights = optimize_markowitz(
                returns_df,
                objective=objective,
                risk_free_rate=request.risk_free_rate,
                target_return=request.constraints.target_return,
                constraints=constraints,
            )
            algo_labels = {
                "MAX_SHARPE":   "Markowitz Max Sharpe",
                "MIN_VARIANCE": "Markowitz Min Variance",
                "MAX_RETURN":   "Markowitz Max Return",
            }
            algo_used = algo_labels.get(objective, "Markowitz")

        if not weights:
            raise HTTPException(status_code=500, detail="L'optimiseur n'a retourne aucun poids")

        max_pos = request.constraints.max_positions
        if max_pos and len(weights) > max_pos:
            # Garder les max_positions plus grands poids
            sorted_weights = sorted(weights.items(), key=lambda x: -x[1])
            weights = dict(sorted_weights[:max_pos])
            # Renormaliser à 100%
            total = sum(weights.values())
            weights = {k: v / total for k, v in weights.items()}

        # ── Calculer les metriques ────────────────────────────
        m = portfolio_metrics(weights, returns_df, request.risk_free_rate)

        # ── Backtest ──────────────────────────────────────────
        bt = backtest_portfolio(weights, returns_df)

        # ── Construire la reponse ─────────────────────────────
        rc = m.get("risk_contributions", {})
        positions = [
            Position(
                isin=isin,
                weight=round(weight, 6),
                risk_contribution=rc.get(isin)
            )
            for isin, weight in sorted(weights.items(), key=lambda x: -x[1])
        ]

        metrics = PortfolioMetrics(
            expected_return=m["expected_return"],
            volatility=m["volatility"],
            sharpe_ratio=m["sharpe_ratio"],
            diversification=m["diversification"],
        )

        backtest_series = [BacktestPoint(**p) for p in bt] if bt else None

        return OptimizeResult(
            positions=positions,
            metrics=metrics,
            algorithm_used=algo_used,
            backtest_series=backtest_series,
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne : {e}")