import pandas as pd
import numpy as np
from pathlib import Path
from statistics import NormalDist

# ============================================================
# INDEPENDENT VaR AND EXPECTED SHORTFALL VALIDATION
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
MC_SIMULATIONS = 30_000
RANDOM_SEED = 42

# Load actual portfolio returns
data = pd.read_csv(FILE_PATH)

returns = pd.to_numeric(
    data["portfolio_return"],
    errors="coerce"
).dropna()

print("=" * 75)
print("INDEPENDENT RISK CALCULATION VALIDATION")
print("=" * 75)

print(f"\nObservations: {len(returns)}")
print(f"Investment: PKR {INVESTMENT:,.2f}")
print(f"Daily Mean: {returns.mean():.6%}")
print(f"Daily Standard Deviation: {returns.std(ddof=1):.6%}")

# ============================================================
# VALIDATE EACH CONFIDENCE LEVEL
# ============================================================

for confidence in CONFIDENCE_LEVELS:

    alpha = 1 - confidence

    print("\n" + "=" * 75)
    print(f"CONFIDENCE LEVEL: {confidence:.0%}")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. HISTORICAL VaR AND ES
    # --------------------------------------------------------

    cutoff = returns.quantile(alpha)

    historical_var = -cutoff * INVESTMENT

    historical_tail = returns[
        returns <= cutoff
    ]

    historical_es = (
        -historical_tail.mean()
        * INVESTMENT
    )

    # --------------------------------------------------------
    # 2. PARAMETRIC VaR AND ES
    # --------------------------------------------------------

    mean = returns.mean()
    std = returns.std(ddof=1)

    z = NormalDist().inv_cdf(alpha)

    parametric_var = (
        -(mean + z * std)
        * INVESTMENT
    )

    parametric_es = (
        std
        * np.exp(-0.5 * z**2)
        / (alpha * np.sqrt(2 * np.pi))
        - mean
    ) * INVESTMENT

    # --------------------------------------------------------
    # 3. MONTE CARLO VaR AND ES
    # --------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    simulated_returns = rng.normal(
        mean,
        std,
        MC_SIMULATIONS
    )

    mc_cutoff = np.quantile(
        simulated_returns,
        alpha
    )

    monte_carlo_var = (
        -mc_cutoff * INVESTMENT
    )

    mc_tail = simulated_returns[
        simulated_returns <= mc_cutoff
    ]

    monte_carlo_es = (
        -mc_tail.mean() * INVESTMENT
    )

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    results = pd.DataFrame({
        "Model": [
            "Historical",
            "Parametric",
            "Monte Carlo"
        ],
        "VaR (PKR)": [
            historical_var,
            parametric_var,
            monte_carlo_var
        ],
        "ES (PKR)": [
            historical_es,
            parametric_es,
            monte_carlo_es
        ]
    })

    print(
        results.to_string(
            index=False,
            formatters={
                "VaR (PKR)": "{:,.2f}".format,
                "ES (PKR)": "{:,.2f}".format
            }
        )
    )

    # --------------------------------------------------------
    # BASIC VALIDATION CHECKS
    # --------------------------------------------------------

    print("\nValidation Checks:")

    print(
        "VaR values positive:",
        (results["VaR (PKR)"] > 0).all()
    )

    print(
        "ES values positive:",
        (results["ES (PKR)"] > 0).all()
    )

    print(
        "ES >= VaR for all models:",
        (
            results["ES (PKR)"]
            >= results["VaR (PKR)"]
        ).all()
    )

    print(
        "Results finite:",
        np.isfinite(
            results[["VaR (PKR)", "ES (PKR)"]]
        ).all().all()
    )

print("\n" + "=" * 75)
print("INDEPENDENT VALIDATION COMPLETE")
print("=" * 75)