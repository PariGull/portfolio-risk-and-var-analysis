
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "total_return_portfolio.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "updated_risk_metrics.csv"
)

INVESTMENT = 1_000_000
TRADING_DAYS = 252
SIMULATIONS = 100_000
CONFIDENCE_LEVELS = [0.95, 0.99]

# Load portfolio return series.
df = pd.read_csv(INPUT_FILE)

returns = pd.to_numeric(
    df["portfolio_return"],
    errors="coerce"
).dropna()

if len(returns) < 100:
    raise ValueError("Insufficient portfolio return observations.")

# Daily return statistics.
daily_mean = returns.mean()
daily_std = returns.std(ddof=1)

annual_return = daily_mean * TRADING_DAYS
annual_volatility = daily_std * np.sqrt(TRADING_DAYS)

risk_free_rate = 0.0
sharpe_ratio = (
    (annual_return - risk_free_rate) / annual_volatility
    if annual_volatility > 0 else np.nan
)

print("=" * 65)
print("UPDATED PORTFOLIO RISK METRICS")
print("=" * 65)

print("\nPortfolio observations:", len(returns))
print("Investment: PKR", f"{INVESTMENT:,.2f}")

print("\nPORTFOLIO PERFORMANCE")
print("-" * 65)

print(f"Daily mean return: {daily_mean * 100:.4f}%")
print(f"Daily volatility: {daily_std * 100:.4f}%")
print(f"Annualized arithmetic return: {annual_return * 100:.4f}%")
print(f"Annualized volatility: {annual_volatility * 100:.4f}%")
print(f"Sharpe ratio (0% risk-free assumption): {sharpe_ratio:.4f}")

# Monte Carlo simulation with a normal distribution.
rng = np.random.default_rng(42)

simulated_returns = rng.normal(
    loc=daily_mean,
    scale=daily_std,
    size=SIMULATIONS
)

results = []

print("\nONE-DAY VaR AND EXPECTED SHORTFALL")
print("-" * 65)

for confidence in CONFIDENCE_LEVELS:

    alpha = 1 - confidence

    # Historical simulation.
    historical_quantile = returns.quantile(alpha)

    historical_var = -historical_quantile * INVESTMENT

    historical_tail = returns[
        returns <= historical_quantile
    ]

    historical_es = -historical_tail.mean() * INVESTMENT

    # Parametric normal VaR and ES.
    z = norm.ppf(alpha)

    parametric_var = -(daily_mean + z * daily_std) * INVESTMENT

    parametric_es = (
        daily_std * norm.pdf(z) / alpha - daily_mean
    ) * INVESTMENT

    # Monte Carlo VaR and ES.
    mc_quantile = np.quantile(simulated_returns, alpha)

    mc_var = -mc_quantile * INVESTMENT

    mc_tail = simulated_returns[
        simulated_returns <= mc_quantile
    ]

    mc_es = -mc_tail.mean() * INVESTMENT

    results.append({
        "Confidence": f"{confidence * 100:.0f}%",
        "Historical VaR (PKR)": historical_var,
        "Historical ES (PKR)": historical_es,
        "Parametric VaR (PKR)": parametric_var,
        "Parametric ES (PKR)": parametric_es,
        "Monte Carlo VaR (PKR)": mc_var,
        "Monte Carlo ES (PKR)": mc_es
    })

    print(f"\nConfidence level: {confidence * 100:.0f}%")
    print(f"Historical VaR: PKR {historical_var:,.2f}")
    print(f"Historical ES: PKR {historical_es:,.2f}")
    print(f"Parametric VaR: PKR {parametric_var:,.2f}")
    print(f"Parametric ES: PKR {parametric_es:,.2f}")
    print(f"Monte Carlo VaR: PKR {mc_var:,.2f}")
    print(f"Monte Carlo ES: PKR {mc_es:,.2f}")

# Save results.
result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved updated metrics:")
print(OUTPUT_FILE)

print("\nRisk calculation completed.")
