
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import norm, chi2

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "processed" / "total_return_portfolio.csv"
OUTPUT = ROOT / "data" / "processed" / "all_var_models_comparison.csv"
OBS_OUTPUT = ROOT / "data" / "processed" / "all_var_models_observations.csv"

INVESTMENT = 1_000_000
WINDOW = 120
DRIFT_WINDOW = 30
LAMBDA = 0.94
CONFIDENCE_LEVELS = [0.95, 0.99]

df = pd.read_csv(INPUT)

returns = pd.to_numeric(
    df["portfolio_return"], errors="coerce"
)

valid = returns.notna()
returns = returns[valid].reset_index(drop=True)

if "date" in df.columns:
    dates = pd.to_datetime(
        df.loc[valid, "date"], errors="coerce"
    ).reset_index(drop=True)
else:
    dates = pd.Series(range(len(returns)))

if len(returns) <= WINDOW:
    raise ValueError("Insufficient observations.")

if (returns <= -1).any():
    raise ValueError("Returns must be greater than -100%.")

log_returns = np.log1p(returns)

observation_rows = []

for t in range(WINDOW, len(returns)):

    # Only observations before date t are used
    past = returns.iloc[t-WINDOW:t]
    past_log = log_returns.iloc[t-WINDOW:t]

    # Historical model inputs
    actual_return = returns.iloc[t]

    # Parametric model inputs
    param_mean = past.mean()
    param_std = past.std(ddof=1)

    # Dynamic GBM model inputs
    dynamic_drift = past_log.tail(DRIFT_WINDOW).mean()

    dynamic_volatility = np.sqrt(
        past_log.pow(2)
        .ewm(alpha=1-LAMBDA, adjust=False)
        .mean()
        .iloc[-1]
    )

    if param_std <= 0 or dynamic_volatility <= 0:
        raise ValueError(f"Invalid volatility at index {t}")

    for confidence in CONFIDENCE_LEVELS:

        alpha = 1 - confidence
        z = norm.ppf(alpha)

        # Historical VaR
        historical_var = -INVESTMENT * past.quantile(alpha)

        # Parametric normal VaR
        parametric_var = -INVESTMENT * (
            param_mean + z * param_std
        )

        # Dynamic GBM VaR
        dynamic_log_quantile = (
            dynamic_drift + dynamic_volatility * z
        )

        dynamic_var = -INVESTMENT * (
            np.exp(dynamic_log_quantile) - 1
        )

        actual_loss = -INVESTMENT * actual_return

        model_vars = {
            "Historical VaR": historical_var,
            "Parametric VaR": parametric_var,
            "Dynamic GBM VaR": dynamic_var
        }

        for model, predicted_var in model_vars.items():

            observation_rows.append({
                "date": dates.iloc[t],
                "model": model,
                "confidence": f"{confidence:.0%}",
                "actual_loss": actual_loss,
                "predicted_var": predicted_var,
                "breach": int(actual_loss > predicted_var)
            })

observations = pd.DataFrame(observation_rows)

observations.to_csv(OBS_OUTPUT, index=False)

# Summarize results and calculate Kupiec POF test
summary_rows = []

for (model, confidence), group in observations.groupby(
    ["model", "confidence"], sort=False
):

    n = len(group)
    breaches = int(group["breach"].sum())

    expected_rate = 1 - float(confidence.strip("%")) / 100
    observed_rate = breaches / n

    eps = 1e-10
    p0 = np.clip(expected_rate, eps, 1-eps)
    phat = np.clip(observed_rate, eps, 1-eps)

    log_null = (
        (n-breaches) * np.log(1-p0)
        + breaches * np.log(p0)
    )

    log_alt = (
        (n-breaches) * np.log(1-phat)
        + breaches * np.log(phat)
    )

    lr = max(0, -2 * (log_null - log_alt))
    p_value = chi2.sf(lr, df=1)

    summary_rows.append({
        "Model": model,
        "Confidence": confidence,
        "Test Observations": n,
        "Expected Breaches": n * expected_rate,
        "Actual Breaches": breaches,
        "Breach Rate (%)": observed_rate * 100,
        "Kupiec LR": lr,
        "Kupiec P-Value": p_value
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(OUTPUT, index=False)

print("\nALL THREE VAR MODELS: COMPARISON")
print("=" * 80)
print(summary.round(4).to_string(index=False))

print("\nFILES SAVED")
print(OUTPUT)
print(OBS_OUTPUT)
