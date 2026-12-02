
# PSX Portfolio Risk and Value-at-Risk Simulator

## Project Overview

A Python-based portfolio analytics and risk measurement application using historical Pakistan Stock Exchange (PSX) data.

The application helps users examine portfolio performance, optimize asset allocation, estimate potential losses, and evaluate Value-at-Risk models through backtesting.

## Key Features

- Historical PSX market data analysis
- Portfolio return and volatility calculation
- Minimum Variance portfolio optimization
- Maximum Sharpe Ratio portfolio optimization
- Historical Value-at-Risk (VaR)
- Parametric VaR
- Monte Carlo VaR
- Dynamic Geometric Brownian Motion (GBM) VaR
- Expected Shortfall (ES)
- Time-varying drift and volatility estimation
- VaR backtesting and Kupiec Proportion of Failures test
- Interactive Streamlit dashboard
- Downloadable portfolio risk analysis report

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- SciPy
- Matplotlib
- ReportLab

## Project Structure

```text
portfolio-risk-simulator/
│
├── app.py
├── README.md
├── data/
│   └── processed/
├── reports/
│   ├── dynamic_drift_volatility.png
│   └── var_backtesting_chart.png
├── src/
│   ├── data/
│   └── risk/
└── .venv/
```

## Installation

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

## Run the Application

Start the Streamlit dashboard:

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, normally:

```text
http://localhost:8501
```

## Risk Methodology

### Historical VaR
Uses the empirical distribution of observed portfolio returns.

### Parametric VaR
Uses the normal distribution with the estimated sample mean and standard deviation.

### Monte Carlo VaR
Uses 30,000 simulated normally distributed daily returns.

### Dynamic GBM VaR
Uses a recent 30-day average log-return estimate and EWMA volatility to calculate a one-day lognormal risk forecast.

### Expected Shortfall
Measures the average loss beyond the corresponding VaR threshold.

## Backtesting

The application evaluates VaR forecasts against subsequent portfolio returns using a rolling estimation window and the Kupiec Proportion of Failures test.

## Data and Limitations

- Historical data covers a limited selection of PSX companies.
- Historical performance does not guarantee future results.
- Corporate-action adjustments may be incomplete.
- Survivorship bias may affect the results.
- The risk-free rate uses a zero-rate placeholder.
- Normality assumptions may not capture extreme market events.
- Data licensing and redistribution permissions must be verified before public or commercial use.
- The Dynamic GBM calculation is a one-day forecast, not a recursive multi-day volatility model.

## Disclaimer

This application is an educational and analytical project. Its outputs are not personalized investment advice or guarantees of future returns. Users should independently verify market data and assumptions before making investment decisions.

## Author

Developed as a portfolio risk analysis and quantitative finance project.
```
