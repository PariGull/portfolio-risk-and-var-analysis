
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import norm, chi2

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "total_return_portfolio.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CONFIDENCE = 0.95
WINDOW = 120
INVESTMENT = 1_000_000

df = pd.read_csv(INPUT_FILE)

returns = pd.to_numeric(
    df["portfolio_return"],
    errors="coerce"
).dropna().reset_index(drop=True)

if len(returns) <= WINDOW:
    raise ValueError("Not enough observations for backtesting.")

alpha = 1 - CONFIDENCE

results = []

for i in range(WINDOW, len(returns)):

    # Use only past observations to estimate VaR.
    historical_window = returns.iloc[i-WINDOW:i]

    actual_return = returns.iloc[i]

    # Historical VaR.
    historical_var = -historical_window.quantile(alpha)

    # Parametric normal VaR.
    mu = historical_window.mean()
    sigma = historical_window.std(ddof=1)

    parametric_var = -(mu + norm.ppf(alpha) * sigma)

    # A breach occurs when actual loss exceeds VaR.
    historical_breach = actual_return < -historical_var
    parametric_breach = actual_return < -parametric_var

    results.append({
        "Observation": i + 1,
        "Actual Return (%)": actual_return * 100,
        "Historical VaR (%)": historical_var * 100,
        "Parametric VaR (%)": parametric_var * 100,
        "Historical Breach": int(historical_breach),
        "Parametric Breach": int(parametric_breach)
    })

backtest = pd.DataFrame(results)

def kupiec_test(breaches, total, alpha):

    if total == 0:
        return np.nan, np.nan

    observed_rate = breaches / total

    if breaches == 0 or breaches == total:
        return np.nan, np.nan

    log_likelihood_null = (
        (total - breaches) * np.log(1 - alpha)
        + breaches * np.log(alpha)
    )

    log_likelihood_actual = (
        (total - breaches) * np.log(1 - observed_rate)
        + breaches * np.log(observed_rate)
    )

    statistic = -2 * (
        log_likelihood_null - log_likelihood_actual
    )

    p_value = chi2.sf(statistic, df=1)

    return statistic, p_value


total = len(backtest)

historical_count = int(backtest["Historical Breach"].sum())
parametric_count = int(backtest["Parametric Breach"].sum())

historical_lr, historical_p = kupiec_test(
    historical_count, total, alpha
)

parametric_lr, parametric_p = kupiec_test(
    parametric_count, total, alpha
)

summary = pd.DataFrame([
    {
        "Model": "Historical VaR",
        "Confidence": "95%",
        "Test Observations": total,
        "Expected Breaches": total * alpha,
        "Actual Breaches": historical_count,
        "Breach Rate (%)": historical_count / total * 100,
        "Kupiec LR": historical_lr,
        "Kupiec P-value": historical_p
    },
    {
        "Model": "Parametric VaR",
        "Confidence": "95%",
        "Test Observations": total,
        "Expected Breaches": total * alpha,
        "Actual Breaches": parametric_count,
        "Breach Rate (%)": parametric_count / total * 100,
        "Kupiec LR": parametric_lr,
        "Kupiec P-value": parametric_p
    }
])

backtest.to_csv(
    OUTPUT_DIR / "var_backtest_observations.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "var_backtest_summary.csv",
    index=False
)

print("=" * 65)
print("95% VaR BACKTESTING RESULTS")
print("=" * 65)

print("\nTest observations:", total)
print("Expected breaches:", round(total * alpha, 2))

print("\nModel comparison:")
print(summary.round(4).to_string(index=False))

print("\nInterpretation:")
print("A breach occurs when actual loss exceeds estimated VaR.")
print("Kupiec p-value below 0.05 indicates rejection")
print("of the model's unconditional coverage at the 5% level.")

print("\nSaved files:")
print(OUTPUT_DIR / "var_backtest_observations.csv")
print(OUTPUT_DIR / "var_backtest_summary.csv")
