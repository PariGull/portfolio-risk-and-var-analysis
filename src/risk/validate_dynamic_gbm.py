import pandas as pd
import numpy as np
from pathlib import Path
from statistics import NormalDist

# ============================================================
# DYNAMIC GBM VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FILE_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "total_return_portfolio.csv"
)

INVESTMENT = 1_000_000
CONFIDENCE_LEVELS = [0.95, 0.99]

EWMA_ALPHA = 0.06
EWMA_LAMBDA = 0.94
DRIFT_WINDOW = 30

# ============================================================
# LOAD DATA
# ============================================================

data = pd.read_csv(FILE_PATH)

returns = pd.to_numeric(
    data["portfolio_return"],
    errors="coerce"
).dropna()

log_returns = np.log1p(returns)

# ============================================================
# DYNAMIC DRIFT
# ============================================================

dynamic_drift = log_returns.tail(
    DRIFT_WINDOW
).mean()

# ============================================================
# EWMA DYNAMIC VOLATILITY
# ============================================================

dynamic_variance_series = (
    log_returns.pow(2)
    .ewm(
        alpha=EWMA_ALPHA,
        adjust=False,
        min_periods=DRIFT_WINDOW
    )
    .mean()
)

dynamic_variance = (
    dynamic_variance_series.iloc[-1]
)

dynamic_volatility = np.sqrt(
    dynamic_variance
)

print("=" * 75)
print("DYNAMIC GBM INDEPENDENT VALIDATION")
print("=" * 75)

print(f"\nObservations: {len(returns)}")

print(
    f"Daily Dynamic Drift: "
    f"{dynamic_drift:.6%}"
)

print(
    f"Daily Dynamic Volatility: "
    f"{dynamic_volatility:.6%}"
)

print(f"EWMA Lambda: {EWMA_LAMBDA}")
print(f"Drift Window: {DRIFT_WINDOW} days")

# ============================================================
# VALIDATE VaR AND EXPECTED SHORTFALL
# ============================================================

for confidence in CONFIDENCE_LEVELS:

    alpha = 1 - confidence

    z = NormalDist().inv_cdf(alpha)

    # --------------------------------------------------------
    # Dynamic GBM VaR
    # --------------------------------------------------------

    dynamic_log_quantile = (
        dynamic_drift
        + dynamic_volatility * z
    )

    dynamic_gbm_var = (
        -INVESTMENT
        * (
            np.exp(dynamic_log_quantile)
            - 1
        )
    )

    # --------------------------------------------------------
    # Dynamic GBM Expected Shortfall
    # --------------------------------------------------------

    conditional_growth = (
        np.exp(
            dynamic_drift
            + 0.5 * dynamic_volatility**2
        )
        * NormalDist().cdf(
            (
                dynamic_log_quantile
                - dynamic_drift
                - dynamic_volatility**2
            )
            / dynamic_volatility
        )
        / alpha
    )

    dynamic_gbm_es = (
        INVESTMENT
        * (1 - conditional_growth)
    )

    print("\n" + "=" * 75)
    print(f"CONFIDENCE LEVEL: {confidence:.0%}")
    print("=" * 75)

    print(
        f"Dynamic GBM VaR: "
        f"PKR {dynamic_gbm_var:,.2f}"
    )

    print(
        f"Dynamic GBM ES: "
        f"PKR {dynamic_gbm_es:,.2f}"
    )

    # --------------------------------------------------------
    # VALIDATION CHECKS
    # --------------------------------------------------------

    print("\nValidation Checks:")

    print(
        "VaR positive:",
        dynamic_gbm_var > 0
    )

    print(
        "ES positive:",
        dynamic_gbm_es > 0
    )

    print(
        "ES >= VaR:",
        dynamic_gbm_es >= dynamic_gbm_var
    )

    print(
        "Drift finite:",
        np.isfinite(dynamic_drift)
    )

    print(
        "Volatility finite:",
        np.isfinite(dynamic_volatility)
    )

    print(
        "Volatility positive:",
        dynamic_volatility > 0
    )

    print(
        "Results finite:",
        np.isfinite(dynamic_gbm_var)
        and np.isfinite(dynamic_gbm_es)
    )

print("\n" + "=" * 75)
print("DYNAMIC GBM VALIDATION COMPLETE")
print("=" * 75)