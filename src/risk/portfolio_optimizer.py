import numpy as np
import pandas as pd

from pathlib import Path
from scipy.optimize import minimize


# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "daily_returns.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

WEIGHTS_FILE = OUTPUT_DIR / "optimized_portfolio_weights.csv"
METRICS_FILE = OUTPUT_DIR / "optimized_portfolio_metrics.csv"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.0


# --------------------------------------------------
# PORTFOLIO METRICS
# --------------------------------------------------

def calculate_portfolio_metrics(weights, mean_returns, covariance):
    annual_return = np.dot(weights, mean_returns) * TRADING_DAYS

    annual_volatility = np.sqrt(
        np.dot(weights.T, np.dot(covariance, weights))
        * TRADING_DAYS
    )

    sharpe_ratio = (
        (annual_return - RISK_FREE_RATE) / annual_volatility
        if annual_volatility > 0
        else 0
    )

    return annual_return, annual_volatility, sharpe_ratio


# --------------------------------------------------
# OPTIMIZATION OBJECTIVES
# --------------------------------------------------

def minimum_variance_objective(weights, covariance):
    variance = np.dot(weights.T, np.dot(covariance, weights))
    return variance


def negative_sharpe_objective(weights, mean_returns, covariance):
    _, volatility, sharpe = calculate_portfolio_metrics(
        weights, mean_returns, covariance
    )

    return -sharpe


# --------------------------------------------------
# MAIN OPTIMIZATION FUNCTION
# --------------------------------------------------

def optimize_portfolios():

    print("=" * 60)
    print("PSX PORTFOLIO OPTIMIZATION ENGINE")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Daily returns file not found: {DATA_FILE}"
        )

    returns = pd.read_csv(DATA_FILE, index_col=0)

    returns = returns.apply(pd.to_numeric, errors="coerce")
    returns = returns.dropna()

    if returns.empty:
        raise ValueError("No valid return observations available.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid numerical values found in returns.")

    stocks = returns.columns.tolist()
    number_of_stocks = len(stocks)

    mean_returns = returns.mean().to_numpy()
    covariance = returns.cov().to_numpy()

    # Initial equal weights
    initial_weights = np.repeat(1 / number_of_stocks, number_of_stocks)

    # Long-only constraints: each weight must be between 0 and 1
    bounds = tuple((0, 1) for _ in range(number_of_stocks))

    # Total portfolio weights must equal 100%
    constraints = {
        "type": "eq",
        "fun": lambda weights: np.sum(weights) - 1
    }

    # --------------------------------------------------
    # 1. EQUAL-WEIGHT PORTFOLIO
    # --------------------------------------------------

    equal_weights = initial_weights.copy()

    # --------------------------------------------------
    # 2. MINIMUM-VARIANCE PORTFOLIO
    # --------------------------------------------------

    min_variance_result = minimize(
        minimum_variance_objective,
        initial_weights,
        args=(covariance,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if not min_variance_result.success:
        raise RuntimeError(
            "Minimum-variance optimization failed: "
            + min_variance_result.message
        )

    min_variance_weights = min_variance_result.x

    # --------------------------------------------------
    # 3. MAXIMUM-SHARPE PORTFOLIO
    # --------------------------------------------------

    max_sharpe_result = minimize(
        negative_sharpe_objective,
        initial_weights,
        args=(mean_returns, covariance),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if not max_sharpe_result.success:
        raise RuntimeError(
            "Maximum-Sharpe optimization failed: "
            + max_sharpe_result.message
        )

    max_sharpe_weights = max_sharpe_result.x

    # --------------------------------------------------
    # COLLECT WEIGHTS
    # --------------------------------------------------

    weight_table = pd.DataFrame({
        "Stock": stocks,
        "Equal Weight (%)": equal_weights * 100,
        "Minimum Variance (%)": min_variance_weights * 100,
        "Maximum Sharpe (%)": max_sharpe_weights * 100
    })

    # --------------------------------------------------
    # CALCULATE PERFORMANCE METRICS
    # --------------------------------------------------

    portfolios = {
        "Equal Weight": equal_weights,
        "Minimum Variance": min_variance_weights,
        "Maximum Sharpe": max_sharpe_weights
    }

    performance_results = []

    for portfolio_name, weights in portfolios.items():

        annual_return, annual_volatility, sharpe_ratio = (
            calculate_portfolio_metrics(
                weights, mean_returns, covariance
            )
        )

        performance_results.append({
            "Portfolio": portfolio_name,
            "Annualized Return (%)": annual_return * 100,
            "Annualized Volatility (%)": annual_volatility * 100,
            "Sharpe Ratio": sharpe_ratio
        })

    performance_table = pd.DataFrame(performance_results)

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    weight_table.to_csv(WEIGHTS_FILE, index=False)
    performance_table.to_csv(METRICS_FILE, index=False)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nOPTIMIZED PORTFOLIO WEIGHTS")
    print("-" * 60)
    print(weight_table.round(2).to_string(index=False))

    print("\nPORTFOLIO PERFORMANCE COMPARISON")
    print("-" * 60)
    print(performance_table.round(4).to_string(index=False))

    print("\nWEIGHT VALIDATION")
    print("-" * 40)

    for column in [
        "Equal Weight (%)",
        "Minimum Variance (%)",
        "Maximum Sharpe (%)"
    ]:
        print(f"{column}: {weight_table[column].sum():.4f}%")

    print("\nSaved files:")
    print(WEIGHTS_FILE)
    print(METRICS_FILE)

    print("\nPortfolio optimization completed successfully!")


if __name__ == "__main__":
    optimize_portfolios()