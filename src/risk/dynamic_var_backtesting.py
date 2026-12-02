
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import norm, chi2

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "total_return_portfolio.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "dynamic_var_backtest_summary.csv"
)

OBSERVATIONS_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "dynamic_var_backtest_observations.csv"
)

INVESTMENT = 1_000_000
INITIAL_WINDOW = 120
DRIFT_WINDOW = 30
LAMBDA = 0.94
CONFIDENCE_LEVELS = [0.95, 0.99]

df = pd.read_csv(INPUT_FILE)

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

if len(returns) <= INITIAL_WINDOW:
    raise ValueError("Not enough observations for backtesting.")

log_returns = np.log1p(returns)

results = []
observation_rows = []

for t in range(INITIAL_WINDOW, len(returns)):

    # Use only information available before the forecast date
    past_log_returns = log_returns.iloc[:t]

    # Dynamic drift: latest 30-observation mean
    mu = past_log_returns.tail(DRIFT_WINDOW).mean()

    # Dynamic volatility: EWMA of squared log returns
    sigma = np.sqrt(
        past_log_returns.pow(2)
        .ewm(
            alpha=1 - LAMBDA,
            adjust=False
        )
        .mean()
        .iloc[-1]
    )

    actual_return = returns.iloc[t]

    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError(f"Invalid volatility at index {t}")

    for confidence in CONFIDENCE_LEVELS:

        alpha = 1 - confidence

        z = norm.ppf(alpha)

        # Lower-tail log-return quantile
        log_quantile = mu + sigma * z

        # Convert log-return quantile into simple-return VaR
        predicted_var = -INVESTMENT * (
            np.exp(log_quantile) - 1
        )

        # Analytical expected return conditional on
        # log return being below the lower-tail quantile
        conditional_growth = (
            np.exp(mu + 0.5 * sigma**2)
            * norm.cdf(
                (log_quantile - mu - sigma**2) / sigma
            )
            / alpha
        )

        predicted_es = INVESTMENT * (
            1 - conditional_growth
        )

        actual_loss = -INVESTMENT * actual_return

        breach = actual_loss > predicted_var

        observation_rows.append({
            "date": dates.iloc[t],
            "confidence": f"{confidence:.0%}",
            "actual_return": actual_return,
            "actual_loss": actual_loss,
            "dynamic_var": predicted_var,
            "dynamic_es": predicted_es,
            "dynamic_drift": mu,
            "dynamic_volatility": sigma,
            "breach": int(breach)
        })

observations = pd.DataFrame(observation_rows)

observations.to_csv(
    OBSERVATIONS_FILE,
    index=False
)

# Kupiec unconditional coverage test
for confidence in CONFIDENCE_LEVELS:

    subset = observations[
        observations["confidence"] == f"{confidence:.0%}"
    ]

    n = len(subset)
    breaches = int(subset["breach"].sum())

    expected_breaches = n * (1 - confidence)
    observed_rate = breaches / n
    expected_rate = 1 - confidence

    eps = 1e-10

    p_hat = np.clip(observed_rate, eps, 1 - eps)
    p_expected = np.clip(expected_rate, eps, 1 - eps)

    log_likelihood_null = (
        (n - breaches) * np.log(1 - p_expected)
        + breaches * np.log(p_expected)
    )

    log_likelihood_alternative = (
        (n - breaches) * np.log(1 - p_hat)
        + breaches * np.log(p_hat)
    )

    lr_statistic = max(
        0,
        -2 * (
            log_likelihood_null
            - log_likelihood_alternative
        )
    )

    p_value = chi2.sf(lr_statistic, df=1)

    results.append({
        "Confidence": f"{confidence:.0%}",
        "Test Observations": n,
        "Expected Breaches": expected_breaches,
        "Actual Breaches": breaches,
        "Breach Rate": observed_rate,
        "Kupiec LR Statistic": lr_statistic,
        "Kupiec P-Value": p_value
    })

summary = pd.DataFrame(results)

summary.to_csv(OUTPUT_FILE, index=False)

print("\nDYNAMIC GBM VaR BACKTESTING RESULTS")
print("=" * 65)
print(summary.to_string(index=False))

print("\nFILES SAVED")
print(OUTPUT_FILE)
print(OBSERVATIONS_FILE)
