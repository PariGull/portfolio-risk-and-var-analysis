
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_RETURNS = DATA_DIR / "total_return_portfolio.csv"
INPUT_BACKTEST = DATA_DIR / "var_backtest_observations.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load portfolio returns and backtest results.
returns = pd.read_csv(INPUT_RETURNS)
backtest = pd.read_csv(INPUT_BACKTEST)

returns["date"] = pd.to_datetime(returns["date"])

# The backtest starts after the initial 120 observations.
test_dates = returns["date"].iloc[120:].reset_index(drop=True)

if len(test_dates) != len(backtest):
    raise ValueError("Backtest dates and observations do not match.")

backtest["Date"] = test_dates

# Convert percentage values into decimal returns.
actual = backtest["Actual Return (%)"] / 100
historical_var = backtest["Historical VaR (%)"] / 100
parametric_var = backtest["Parametric VaR (%)"] / 100

plt.figure(figsize=(14, 7))

plt.plot(
    backtest["Date"],
    actual,
    label="Actual Portfolio Return",
    linewidth=1
)

plt.plot(
    backtest["Date"],
    -historical_var,
    label="Historical VaR Threshold",
    linestyle="--"
)

plt.plot(
    backtest["Date"],
    -parametric_var,
    label="Parametric VaR Threshold",
    linestyle=":"
)

# Highlight historical VaR breaches.
historical_breaches = backtest["Historical Breach"] == 1

plt.scatter(
    backtest.loc[historical_breaches, "Date"],
    actual[historical_breaches],
    label="Historical VaR Breach",
    marker="x",
    s=70
)

plt.title("95% VaR Backtesting - Out-of-Sample Results")
plt.xlabel("Date")
plt.ylabel("Daily Portfolio Return")
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

output_file = REPORT_DIR / "var_backtesting_chart.png"

plt.savefig(output_file, dpi=300)
plt.show()

print("Backtesting chart saved successfully:")
print(output_file)
