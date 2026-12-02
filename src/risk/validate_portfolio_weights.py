import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# PORTFOLIO WEIGHT VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FILE_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "optimized_portfolio_weights.csv"
)

# Load portfolio weights
weights_data = pd.read_csv(FILE_PATH)

print("=" * 65)
print("PORTFOLIO WEIGHT VALIDATION")
print("=" * 65)

print("\nOriginal file columns:")
print(weights_data.columns.tolist())


# Normalize column names
def normalize_name(name):
    return "".join(
        character.lower()
        for character in str(name)
        if character.isalnum()
    )


weights_data.columns = [
    normalize_name(column)
    for column in weights_data.columns
]

weights_data["stock"] = (
    weights_data["stock"].astype(str).str.upper()
)

portfolio_columns = {
    "Equal Weight": "equalweight",
    "Minimum Variance": "minimumvariance",
    "Maximum Sharpe": "maximumsharpe"
}

# ============================================================
# VALIDATE EACH PORTFOLIO
# ============================================================

for portfolio_name, column in portfolio_columns.items():

    print(f"\n{'-' * 65}")
    print(f"Portfolio: {portfolio_name}")
    print("-" * 65)

    weights = pd.to_numeric(
        weights_data[column],
        errors="coerce"
    ).fillna(0)

    # Convert percentages into decimal weights
    weights = weights / 100

    total_weight = weights.sum()
    minimum_weight = weights.min()
    maximum_weight = weights.max()

    negative_weights = weights[weights < 0]

    print(f"Total weight: {total_weight:.6f}")
    print(f"Total weight (%): {total_weight * 100:.4f}%")
    print(f"Minimum weight: {minimum_weight:.6f}")
    print(f"Maximum weight: {maximum_weight:.6f}")

    print(
        "Weight sum valid:",
        np.isclose(total_weight, 1.0, atol=1e-6)
    )

    print(
        "Negative weights exist:",
        len(negative_weights) > 0
    )

    print(
        "Number of stocks:",
        len(weights_data["stock"])
    )

    # Display portfolio composition
    composition = pd.DataFrame({
        "Stock": weights_data["stock"],
        "Weight (%)": weights * 100
    })

    composition = composition.sort_values(
        by="Weight (%)",
        ascending=False
    )

    print("\nPortfolio Composition:")
    print(
        composition.to_string(
            index=False,
            formatters={
                "Weight (%)": "{:.4f}".format
            }
        )
    )

    # ========================================================
    # VALIDATION STATUS
    # ========================================================

    valid_sum = np.isclose(
        total_weight,
        1.0,
        atol=1e-6
    )

    valid_negative = (
        len(negative_weights) == 0
    )

    if valid_sum and valid_negative:
        print("\nRESULT: PASS")
    else:
        print("\nRESULT: CHECK REQUIRED")

print("\n" + "=" * 65)
print("VALIDATION COMPLETE")
print("=" * 65)