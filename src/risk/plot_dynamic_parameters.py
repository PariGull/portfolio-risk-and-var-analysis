
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "dynamic_drift_volatility.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "reports"
    / "dynamic_drift_volatility.png"
)

# Load dynamic parameter estimates
df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"])

# Create reports folder if it does not exist
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Create two separate plots
fig, axes = plt.subplots(
    2, 1,
    figsize=(13, 9),
    sharex=True
)

# Plot dynamic drift
axes[0].plot(
    df["date"],
    df["daily_log_drift"],
    label="Daily Log Drift"
)

axes[0].axhline(
    0,
    linestyle="--",
    linewidth=1
)

axes[0].set_title("Time-Varying Daily Drift")
axes[0].set_ylabel("Daily Drift")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot dynamic volatility
axes[1].plot(
    df["date"],
    df["daily_log_volatility"],
    label="EWMA Daily Volatility"
)

axes[1].set_title("Time-Varying Daily Volatility")
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Daily Volatility")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle(
    "PSX Portfolio: Dynamic Drift and Volatility",
    fontsize=15
)

fig.tight_layout()

fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Dynamic parameter plots saved successfully:")
print(OUTPUT_FILE)
