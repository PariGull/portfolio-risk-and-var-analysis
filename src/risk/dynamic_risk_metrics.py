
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
    / "dynamic_risk_metrics.csv"
)

PARAMETER_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "dynamic_drift_volatility.csv"
)

INVESTMENT = 1_000_000
TRADING_DAYS = 252
ROLLING_WINDOW = 30
LAMBDA = 0.94
SIMULATIONS = 100_000
CONFIDENCE_LEVELS = [0.95, 0.99]

# --------------------------------------------------
# 1. LOAD PORTFOLIO RETURNS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

returns = pd.to_numeric(
    df["portfolio_return"],
    errors="coerce"
)

if "date" in df.columns:
    dates = pd.to_datetime(df["date"], errors="coerce")
else:
    dates = pd.Series(df.index, index=df.index)

valid = returns.notna()

returns = returns[valid].reset_index(drop=True)
dates = dates[valid].reset_index(drop=True)

if len(returns) < ROLLING_WINDOW + 50:
    raise ValueError("Insufficient return observations.")

if (returns <= -1).any():
    raise ValueError("Returns must be greater than -100%.")

# Convert simple returns to log returns.
log_returns = np.log1p(returns)

# --------------------------------------------------
# 2. DYNAMIC DRIFT
# --------------------------------------------------

# Rolling mean of the last 30 daily log returns.
dynamic_drift = log_returns.rolling(
    window=ROLLING_WINDOW
).mean()

# --------------------------------------------------
# 3. DYNAMIC EWMA VOLATILITY
# --------------------------------------------------

# EWMA variance gives greater weight to recent returns.
dynamic_variance = (
    log_returns.pow(2)
    .ewm(
        alpha=1 - LAMBDA,
        adjust=False,
        min_periods=ROLLING_WINDOW
    )
    .mean()
)

dynamic_volatility = np.sqrt(dynamic_variance)

parameters = pd.DataFrame({
    "date": dates,
    "daily_log_drift": dynamic_drift,
    "daily_log_volatility": dynamic_volatility
}).dropna().reset_index(drop=True)

if parameters.empty:
    raise ValueError("Dynamic parameter estimation failed.")

# Save the time-varying parameter history.
parameters.to_csv(PARAMETER_FILE, index=False)

# Latest estimates for one-day risk forecasting.
latest_drift = float(parameters["daily_log_drift"].iloc[-1])
latest_volatility = float(
    parameters["daily_log_volatility"].iloc[-1]
)

# Convert log-return parameters into simple-return
# parameters for the parametric normal approximation.
daily_mean = returns.rolling(
    ROLLING_WINDOW
).mean().iloc[-1]

daily_std = returns.pow(2).ewm(
    alpha=1 - LAMBDA,
    adjust=False,
    min_periods=ROLLING_WINDOW
).mean().iloc[-1] ** 0.5

# --------------------------------------------------
# 4. PERFORMANCE SUMMARY
# --------------------------------------------------

annual_return = daily_mean * TRADING_DAYS
annual_volatility = daily_std * np.sqrt(TRADING_DAYS)

risk_free_rate = 0.0

sharpe_ratio = (
    (annual_return - risk_free_rate) / annual_volatility
    if annual_volatility > 0 else np.nan
)

print("=" * 65)
print("DYNAMIC PSX PORTFOLIO RISK ENGINE")
print("=" * 65)

print("Portfolio observations:", len(returns))
print("Rolling window:", ROLLING_WINDOW)
print("EWMA lambda:", LAMBDA)

print("\nLATEST DYNAMIC PARAMETERS")
print("-" * 65)
print(f"Daily drift (log): {latest_drift * 100:.4f}%")
print(f"Daily volatility (EWMA): {latest_volatility * 100:.4f}%")

print("\nPORTFOLIO PERFORMANCE")
print("-" * 65)
print(f"Daily mean return: {daily_mean * 100:.4f}%")
print(f"Daily EWMA volatility: {daily_std * 100:.4f}%")
print(f"Annualized arithmetic return: {annual_return * 100:.4f}%")
print(f"Annualized volatility: {annual_volatility * 100:.4f}%")
print(f"Sharpe ratio: {sharpe_ratio:.4f}")

# --------------------------------------------------
# 5. DYNAMIC GBM MONTE CARLO
# --------------------------------------------------

rng = np.random.default_rng(42)

# One-day log-return simulation using the latest
# dynamically estimated drift and volatility.
simulated_log_returns = rng.normal(
    loc=latest_drift,
    scale=latest_volatility,
    size=SIMULATIONS
)

# Convert simulated log returns into simple returns.
simulated_returns = np.expm1(simulated_log_returns)

# --------------------------------------------------
# 6. HISTORICAL, PARAMETRIC AND DYNAMIC MC VaR
# --------------------------------------------------

results = []

for confidence in CONFIDENCE_LEVELS:

    alpha = 1 - confidence

    # Historical VaR and ES.
    historical_quantile = returns.quantile(alpha)

    historical_var = -historical_quantile * INVESTMENT

    historical_tail = returns[
        returns <= historical_quantile
    ]

    historical_es = -historical_tail.mean() * INVESTMENT

    # Dynamic parametric normal VaR and ES.
    z = norm.ppf(alpha)

    parametric_var = -(
        daily_mean + z * daily_std
    ) * INVESTMENT

    parametric_es = (
        daily_std * norm.pdf(z) / alpha - daily_mean
    ) * INVESTMENT

    # Dynamic GBM Monte Carlo VaR and ES.
    mc_quantile = np.quantile(
        simulated_returns,
        alpha
    )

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
        "Dynamic GBM VaR (PKR)": mc_var,
        "Dynamic GBM ES (PKR)": mc_es
    })

    print(f"\n{confidence * 100:.0f}% CONFIDENCE")
    print(f"Historical VaR: PKR {historical_var:,.2f}")
    print(f"Historical ES: PKR {historical_es:,.2f}")
    print(f"Parametric VaR: PKR {parametric_var:,.2f}")
    print(f"Parametric ES: PKR {parametric_es:,.2f}")
    print(f"Dynamic GBM VaR: PKR {mc_var:,.2f}")
    print(f"Dynamic GBM ES: PKR {mc_es:,.2f}")

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved risk results:")
print(OUTPUT_FILE)

print("\nSaved dynamic parameter history:")
print(PARAMETER_FILE)

print("\nDynamic risk calculation completed.")
