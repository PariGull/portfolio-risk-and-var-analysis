
import numpy as np
import pandas as pd

from pathlib import Path
from statistics import NormalDist


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "daily_returns.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "risk_metrics_summary.csv"


# Portfolio configuration
INVESTMENT = 1_000_000
RISK_FREE_RATE = 0.0       # Initial assumption: 0% annual
TRADING_DAYS = 252
SIMULATIONS = 100_000

CONFIDENCE_LEVELS = [0.95, 0.99]


def calculate_var(returns, investment, confidence):
    """
    Calculate historical VaR and Expected Shortfall.
    """

    cutoff = returns.quantile(1 - confidence)

    historical_var = -cutoff * investment

    tail_returns = returns[returns <= cutoff]

    expected_shortfall = -tail_returns.mean() * investment

    return historical_var, expected_shortfall


def calculate_risk_metrics():

    print("=" * 60)
    print("PSX PORTFOLIO RISK CALCULATION ENGINE")
    print("=" * 60)

    # Load daily returns
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Returns file not found: {DATA_FILE}"
        )

    returns = pd.read_csv(DATA_FILE, index_col=0)

    returns.index = pd.to_datetime(returns.index)
    returns = returns.apply(pd.to_numeric, errors="coerce")

    if returns.isna().any().any():
        raise ValueError("Missing or invalid return values found.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Non-finite returns found.")

    # Equal-weight portfolio
    stocks = returns.columns.tolist()
    number_of_stocks = len(stocks)

    weights = np.repeat(
        1 / number_of_stocks,
        number_of_stocks
    )

    weight_series = pd.Series(
        weights,
        index=stocks
    )

    # Calculate portfolio daily returns
    portfolio_returns = returns @ weight_series

    # Expected return and volatility
    daily_mean = portfolio_returns.mean()
    daily_volatility = portfolio_returns.std(ddof=1)

    annual_return = daily_mean * TRADING_DAYS

    annual_volatility = (
        daily_volatility * np.sqrt(TRADING_DAYS)
    )

    sharpe_ratio = (
        (annual_return - RISK_FREE_RATE) / annual_volatility
        if annual_volatility > 0 else np.nan
    )

    # Portfolio value
    investment = INVESTMENT

    print("\nPORTFOLIO CONFIGURATION")
    print("-" * 40)

    print(f"Investment: PKR {investment:,.2f}")
    print(f"Companies: {number_of_stocks}")
    print(f"Weight per company: {100 / number_of_stocks:.2f}%")

    print("\nPORTFOLIO PERFORMANCE")
    print("-" * 40)

    print(f"Daily expected return: {daily_mean:.4%}")
    print(f"Annualized arithmetic return: {annual_return:.4%}")
    print(f"Annualized volatility: {annual_volatility:.4%}")
    print(f"Sharpe ratio: {sharpe_ratio:.4f}")

    results = []

    # Historical and parametric VaR
    for confidence in CONFIDENCE_LEVELS:

        historical_var, historical_es = calculate_var(
            portfolio_returns,
            investment,
            confidence
        )

        z_score = NormalDist().inv_cdf(
            1 - confidence
        )

        parametric_var = -(
            daily_mean + z_score * daily_volatility
        ) * investment

        # Historical Expected Shortfall
        parametric_es = (
            daily_volatility
            * np.exp(-0.5 * z_score ** 2)
            / ((1 - confidence) * np.sqrt(2 * np.pi))
            - daily_mean
        ) * investment

        results.append({
            "Confidence": f"{confidence:.0%}",
            "Historical VaR (PKR)": historical_var,
            "Historical ES (PKR)": historical_es,
            "Parametric VaR (PKR)": parametric_var,
            "Parametric ES (PKR)": parametric_es
        })

    # Monte Carlo simulation
    mean_vector = returns.mean().to_numpy()
    covariance_matrix = returns.cov().to_numpy()

    rng = np.random.default_rng(42)

    simulated_returns = rng.multivariate_normal(
        mean_vector,
        covariance_matrix,
        size=SIMULATIONS,
        check_valid="raise"
    )

    simulated_portfolio_returns = (
        simulated_returns @ weights
    )

    print("\nMONTE CARLO SIMULATION")
    print("-" * 40)
    print(f"Simulations: {SIMULATIONS:,}")

    for result, confidence in zip(
        results, CONFIDENCE_LEVELS
    ):

        cutoff = np.quantile(
            simulated_portfolio_returns,
            1 - confidence
        )

        mc_var = -cutoff * investment

        tail = simulated_portfolio_returns[
            simulated_portfolio_returns <= cutoff
        ]

        mc_es = -tail.mean() * investment

        result["Monte Carlo VaR (PKR)"] = mc_var
        result["Monte Carlo ES (PKR)"] = mc_es

    # Display risk results
    result_df = pd.DataFrame(results)

    print("\nVALUE AT RISK AND EXPECTED SHORTFALL")
    print("-" * 60)

    print(result_df.round(2).to_string(index=False))

    # Save results
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved risk results to:")
    print(OUTPUT_FILE)

    print("\nRisk calculation completed successfully!")


if __name__ == "__main__":
    calculate_risk_metrics()
