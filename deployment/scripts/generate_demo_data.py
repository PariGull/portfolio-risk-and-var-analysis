
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from scipy.stats import norm, chi2
from scipy.special import xlogy


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "demo_data" / "processed"
REPORT_DIR = ROOT / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

STOCKS = [
    "DEMO01", "DEMO02", "DEMO03", "DEMO04", "DEMO05",
    "DEMO06", "DEMO07", "DEMO08", "DEMO09", "DEMO10"
]

INVESTMENT = 1_000_000
TRADING_DAYS = 252
CONFIDENCE_LEVELS = [0.95, 0.99]


# ============================================================
# 1. GENERATE SYNTHETIC STOCK RETURNS AND PRICES
# ============================================================

number_of_dates = 248
number_of_returns = number_of_dates - 1
number_of_stocks = len(STOCKS)

dates = pd.bdate_range(
    start="2025-11-28",
    periods=number_of_dates
)

# Common market factor creates realistic cross-stock dependence.
market_factor = rng.normal(0, 0.009, number_of_returns)

loadings = rng.uniform(0.45, 0.85, number_of_stocks)
idiosyncratic_volatility = rng.uniform(
    0.007, 0.014, number_of_stocks
)

daily_means = rng.uniform(
    0.00005, 0.00035, number_of_stocks
)

returns_array = (
    market_factor[:, None] * loadings[None, :]
    + rng.normal(
        0,
        idiosyncratic_volatility,
        size=(number_of_returns, number_of_stocks)
    )
    + daily_means[None, :]
)

returns_array = np.clip(returns_array, -0.08, 0.08)

returns = pd.DataFrame(
    returns_array,
    columns=STOCKS
)

returns.insert(0, "date", dates[1:])

# Arbitrary starting prices: these are not actual PSX prices.
starting_prices = rng.uniform(80, 250, number_of_stocks)

price_values = np.vstack([
    starting_prices,
    starting_prices * np.cumprod(1 + returns_array, axis=0)
])

prices = pd.DataFrame(
    price_values,
    columns=STOCKS
)

prices.insert(0, "date", dates)

prices.to_csv(
    DATA_DIR / "closing_prices.csv",
    index=False
)

# Equal-weight portfolio returns.
portfolio_returns = returns[STOCKS].mean(axis=1)

returns["portfolio_return"] = portfolio_returns

returns.to_csv(
    DATA_DIR / "total_return_portfolio.csv",
    index=False
)


# ============================================================
# 2. CORRELATION MATRIX
# ============================================================

correlation = returns[STOCKS].corr()

correlation.index.name = "ticker"

correlation.to_csv(
    DATA_DIR / "correlation_matrix.csv"
)


# ============================================================
# 3. PORTFOLIO OPTIMIZATION
# ============================================================

stock_returns = returns[STOCKS]

mean_returns = stock_returns.mean().values
covariance = stock_returns.cov().values

equal_weights = np.repeat(
    1 / number_of_stocks,
    number_of_stocks
)


def annualized_return(weights):
    return np.dot(mean_returns, weights) * TRADING_DAYS


def annualized_volatility(weights):
    return np.sqrt(
        weights @ covariance @ weights * TRADING_DAYS
    )


def minimum_variance_objective(weights):
    return annualized_volatility(weights) ** 2


def negative_sharpe_objective(weights):
    volatility = annualized_volatility(weights)

    if volatility <= 0:
        return 1e6

    return -annualized_return(weights) / volatility


constraints = [
    {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
]

bounds = [(0, 1)] * number_of_stocks

minimum_variance_result = minimize(
    minimum_variance_objective,
    equal_weights.copy(),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

maximum_sharpe_result = minimize(
    negative_sharpe_objective,
    equal_weights.copy(),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)

if not minimum_variance_result.success:
    raise RuntimeError(
        minimum_variance_result.message
    )

if not maximum_sharpe_result.success:
    raise RuntimeError(
        maximum_sharpe_result.message
    )

minimum_variance_weights = minimum_variance_result.x
maximum_sharpe_weights = maximum_sharpe_result.x

weight_table = pd.DataFrame({
    "Stock": STOCKS,
    "Equal Weight (%)": equal_weights * 100,
    "Minimum Variance (%)": minimum_variance_weights * 100,
    "Maximum Sharpe (%)": maximum_sharpe_weights * 100
})

weight_table.to_csv(
    DATA_DIR / "optimized_portfolio_weights.csv",
    index=False
)


# ============================================================
# 4. PORTFOLIO PERFORMANCE METRICS
# ============================================================

def portfolio_metrics(weights):
    annual_return = annualized_return(weights) * 100
    annual_volatility = annualized_volatility(weights) * 100

    sharpe = (
        annual_return / annual_volatility
        if annual_volatility > 0
        else 0
    )

    return annual_return, annual_volatility, sharpe


portfolio_definitions = {
    "Equal Weight": equal_weights,
    "Minimum Variance": minimum_variance_weights,
    "Maximum Sharpe": maximum_sharpe_weights
}

metric_rows = []

for name, weights in portfolio_definitions.items():
    annual_return, annual_volatility, sharpe = (
        portfolio_metrics(weights)
    )

    metric_rows.append({
        "Portfolio": name,
        "Annualized Return (%)": annual_return,
        "Annualized Volatility (%)": annual_volatility,
        "Sharpe Ratio": sharpe
    })

metrics_table = pd.DataFrame(metric_rows)

metrics_table.to_csv(
    DATA_DIR / "optimized_portfolio_metrics.csv",
    index=False
)


# ============================================================
# 5. RISK METRICS
# ============================================================

def calculate_var_es(series, confidence):
    alpha = 1 - confidence

    mean = series.mean()
    std = series.std(ddof=1)

    historical_cutoff = series.quantile(alpha)

    historical_var = -historical_cutoff * INVESTMENT

    historical_tail = series[series <= historical_cutoff]

    historical_es = (
        -historical_tail.mean() * INVESTMENT
    )

    z_score = norm.ppf(alpha)

    parametric_var = -(
        mean + z_score * std
    ) * INVESTMENT

    parametric_es = -(
        mean - std * norm.pdf(z_score) / alpha
    ) * INVESTMENT

    simulated = rng.normal(
        mean,
        std,
        30000
    )

    mc_cutoff = np.quantile(simulated, alpha)

    mc_var = -mc_cutoff * INVESTMENT

    mc_tail = simulated[simulated <= mc_cutoff]

    mc_es = -mc_tail.mean() * INVESTMENT

    return {
        "Confidence": f"{confidence * 100:.0f}%",
        "Historical VaR (PKR)": historical_var,
        "Historical ES (PKR)": historical_es,
        "Parametric VaR (PKR)": parametric_var,
        "Parametric ES (PKR)": parametric_es,
        "Monte Carlo VaR (PKR)": mc_var,
        "Monte Carlo ES (PKR)": mc_es
    }


risk_rows = []

for confidence in CONFIDENCE_LEVELS:
    risk_rows.append(
        calculate_var_es(
            portfolio_returns,
            confidence
        )
    )

risk_table = pd.DataFrame(risk_rows)

risk_table.to_csv(
    DATA_DIR / "risk_metrics_summary.csv",
    index=False
)


# ============================================================
# 6. VAR BACKTESTING
# ============================================================

window = 120
confidence = 0.95
alpha = 1 - confidence

backtest_rows = []

for index in range(window, len(portfolio_returns)):

    history = portfolio_returns.iloc[
        index - window:index
    ]

    actual_return = portfolio_returns.iloc[index]

    historical_var = -history.quantile(alpha)

    parametric_var = -(
        history.mean()
        + norm.ppf(alpha) * history.std(ddof=1)
    )

    # Dynamic volatility estimate using EWMA.
    log_returns = np.log1p(history)

    ewma_variance = (
        log_returns.pow(2)
        .ewm(alpha=0.06, adjust=False)
        .mean()
        .iloc[-1]
    )

    dynamic_volatility = np.sqrt(ewma_variance)

    dynamic_drift = log_returns.tail(30).mean()

    dynamic_var = -(
        dynamic_drift
        + norm.ppf(alpha) * dynamic_volatility
    )

    backtest_rows.append({
        "Observation": index + 1,
        "Actual Return (%)": actual_return * 100,
        "Historical VaR (%)": historical_var * 100,
        "Parametric VaR (%)": parametric_var * 100,
        "Historical Breach": int(
            actual_return < -historical_var
        ),
        "Parametric Breach": int(
            actual_return < -parametric_var
        ),
        "Dynamic GBM VaR (%)": dynamic_var * 100,
        "Dynamic GBM Breach": int(
            actual_return < -dynamic_var
        )
    })

backtest = pd.DataFrame(backtest_rows)

backtest.to_csv(
    DATA_DIR / "var_backtest_observations.csv",
    index=False
)


# ============================================================
# 7. KUPIEC UNCONDITIONAL COVERAGE TEST
# ============================================================

def kupiec_test(breaches, observations, expected_probability):

    actual_probability = breaches / observations

    null_log_likelihood = (
        (observations - breaches)
        * np.log(1 - expected_probability)
        + breaches * np.log(expected_probability)
    )

    alternative_log_likelihood = (
        xlogy(
            observations - breaches,
            1 - actual_probability
        )
        + xlogy(
            breaches,
            actual_probability
        )
    )

    lr_statistic = max(
        0,
        -2 * (
            null_log_likelihood
            - alternative_log_likelihood
        )
    )

    p_value = chi2.sf(lr_statistic, df=1)

    return lr_statistic, p_value


def backtest_summary(model, confidence, breach_column):

    observations = len(backtest)

    breaches = int(
        backtest[breach_column].sum()
    )

    expected_probability = 1 - confidence

    expected_breaches = (
        observations * expected_probability
    )

    lr, p_value = kupiec_test(
        breaches,
        observations,
        expected_probability
    )

    return {
        "Model": model,
        "Confidence": f"{confidence * 100:.0f}%",
        "Test Observations": observations,
        "Expected Breaches": expected_breaches,
        "Actual Breaches": breaches,
        "Breach Rate (%)": breaches / observations * 100,
        "Kupiec LR": lr,
        "Kupiec P-value": p_value
    }


summary_rows = [
    backtest_summary(
        "Historical VaR",
        0.95,
        "Historical Breach"
    ),
    backtest_summary(
        "Parametric VaR",
        0.95,
        "Parametric Breach"
    )
]

summary_table = pd.DataFrame(summary_rows)

summary_table.to_csv(
    DATA_DIR / "var_backtest_summary.csv",
    index=False
)


# ============================================================
# 8. COMPARISON OF THREE VAR MODELS AT 95% AND 99%
# ============================================================

comparison_rows = []

for confidence in CONFIDENCE_LEVELS:

    alpha = 1 - confidence
    z_score = norm.ppf(alpha)

    historical_breaches = 0
    parametric_breaches = 0
    dynamic_breaches = 0

    for index in range(window, len(portfolio_returns)):

        history = portfolio_returns.iloc[
            index - window:index
        ]

        actual_return = portfolio_returns.iloc[index]

        # Historical VaR at the current confidence level
        historical_var = -history.quantile(alpha)

        # Parametric VaR at the current confidence level
        parametric_var = -(
            history.mean()
            + z_score * history.std(ddof=1)
        )

        # Dynamic GBM VaR at the current confidence level
        log_returns = np.log1p(history)

        ewma_variance = (
            log_returns.pow(2)
            .ewm(alpha=0.06, adjust=False)
            .mean()
            .iloc[-1]
        )

        dynamic_volatility = np.sqrt(ewma_variance)

        dynamic_drift = log_returns.tail(30).mean()

        dynamic_var = -np.expm1(
            dynamic_drift
            + z_score * dynamic_volatility
        )

        # Count breaches independently
        historical_breaches += int(
            actual_return < -historical_var
        )

        parametric_breaches += int(
            actual_return < -parametric_var
        )

        dynamic_breaches += int(
            actual_return < -dynamic_var
        )

    model_results = {
        "Historical VaR": historical_breaches,
        "Parametric VaR": parametric_breaches,
        "Dynamic GBM VaR": dynamic_breaches
    }

    observations = len(backtest)
    expected_breaches = observations * alpha

    for model_name, breaches in model_results.items():

        lr, p_value = kupiec_test(
            breaches,
            observations,
            alpha
        )

        comparison_rows.append({
            "Model": model_name,
            "Confidence": f"{confidence * 100:.0f}%",
            "Test Observations": observations,
            "Expected Breaches": expected_breaches,
            "Actual Breaches": breaches,
            "Breach Rate (%)": (
                breaches / observations * 100
            ),
            "Kupiec LR": lr,
            "Kupiec P-Value": p_value
        })

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    DATA_DIR / "all_var_models_comparison.csv",
    index=False
)



# ============================================================
# 9. SYNTHETIC BACKTESTING CHART
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    backtest["Observation"],
    backtest["Actual Return (%)"],
    label="Actual Return (%)"
)

plt.plot(
    backtest["Observation"],
    -backtest["Historical VaR (%)"],
    label="Historical VaR Threshold"
)

plt.plot(
    backtest["Observation"],
    -backtest["Parametric VaR (%)"],
    label="Parametric VaR Threshold"
)

plt.title(
    "Synthetic Data Demonstration: 95% VaR Backtesting"
)

plt.xlabel("Observation")
plt.ylabel("Daily Return / VaR Threshold (%)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "var_backtesting_chart.png",
    dpi=150
)

plt.close()


# ============================================================
# 10. VALIDATION AND COMPLETION
# ============================================================

required_files = [
    "closing_prices.csv",
    "total_return_portfolio.csv",
    "correlation_matrix.csv",
    "risk_metrics_summary.csv",
    "optimized_portfolio_weights.csv",
    "optimized_portfolio_metrics.csv",
    "var_backtest_observations.csv",
    "var_backtest_summary.csv",
    "all_var_models_comparison.csv"
]

print("\nSYNTHETIC DEMONSTRATION DATA GENERATED")
print("=" * 60)

print(f"Stocks: {number_of_stocks}")
print(f"Price observations: {len(prices)}")
print(f"Daily return observations: {len(returns)}")
print(f"Backtest observations: {len(backtest)}")

print("\nPortfolio metrics:")
print(metrics_table.round(4).to_string(index=False))

print("\nRisk metrics:")
print(risk_table.round(2).to_string(index=False))

print("\nVaR model comparison:")
print(comparison.round(4).to_string(index=False))

print("\nGenerated files:")

for filename in required_files:
    filepath = DATA_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    print(f"OK: {filename}")

chart_path = REPORT_DIR / "var_backtesting_chart.png"

if not chart_path.exists():
    raise FileNotFoundError(chart_path)

print("OK: var_backtesting_chart.png")

print("\nAll synthetic demonstration files generated successfully.")
