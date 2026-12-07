import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from statistics import NormalDist


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PSX Portfolio Risk Simulator",
    page_icon="📈",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Professional finance UI — deep navy, emerald and bronze palette
st.markdown("""
<style>
:root { --navy:#0D1B30; --panel:#14263B; --panel2:#193740; --emerald:#1D8067; --teal:#368B82; --bronze:#B9825C; --ivory:#EDEDEA; --muted:#A9B9C7; --line:#294357; }
.stApp { background:linear-gradient(145deg,#0A1729 0%,#10283A 58%,#123B3A 100%); color:var(--ivory); }
[data-testid="stHeader"] { background:rgba(13,27,48,.96); }
[data-testid="stSidebar"] { background:#0B192C; border-right:1px solid #294357; }
[data-testid="stSidebar"] * { color:#EDEDEA !important; }
.block-container { max-width:1500px; padding-top:2rem; padding-bottom:3rem; }
h1,h2,h3,h4 { color:#EDEDEA !important; letter-spacing:-.018em; }
h1 { font-size:clamp(1.8rem,3vw,2.55rem) !important; font-weight:750 !important; }
h2,h3 { font-weight:680 !important; }
p,label,[data-testid="stCaptionContainer"] { color:#B9C8D2; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#172D43,#193740); border:1px solid #315264; border-top:3px solid #368B74; border-radius:12px; padding:16px 18px; box-shadow:0 8px 24px rgba(0,0,0,.18); }
[data-testid="stMetricLabel"] { color:#B9C8D2 !important; font-size:.84rem; font-weight:600; }
[data-testid="stMetricValue"] { color:#F4F1E9 !important; font-weight:750; }
[data-testid="stMetricDelta"] { color:#64C9A5 !important; }
[data-testid="stTabs"] [role="tablist"] { gap:7px; border-bottom:1px solid #294357; }
[data-testid="stTabs"] button[role="tab"] { color:#B9C8D2; border-radius:7px 7px 0 0; padding:11px 15px; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#F2C39B; border-bottom:3px solid #1D8067; background:#193740; font-weight:700; }
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stExpander"] { border-color:#294357 !important; border-radius:10px !important; }
/* Keep Streamlit notice/callout panels dark, with readable text and icons */
[data-testid="stAlert"] {
  background:#172D43 !important;
  border:1px solid #3A6570 !important;
  border-radius:9px !important;
  color:#EDEDEA !important;
}
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  color:#EDEDEA !important;
  opacity:1 !important;
}
[data-testid="stAlert"] svg { color:#70C6C0 !important; fill:currentColor; }

/* Number-input steppers and select controls: remove pale default button areas */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
  background:#172D43 !important;
  color:#F4F1E9 !important;
  border-color:#456174 !important;
  -webkit-text-fill-color:#F4F1E9 !important;
}
[data-testid="stNumberInput"] button {
  background:#193740 !important;
  color:#EDEDEA !important;
  border-color:#456174 !important;
}
[data-testid="stNumberInput"] button:hover {
  background:#24594F !important;
  color:#FFFFFF !important;
}
[data-testid="stNumberInput"] button svg,
[data-testid="stNumberInput"] button [data-testid="stIcon"] {
  color:#EDEDEA !important;
  fill:currentColor !important;
}
[data-baseweb="select"] > div {
  background:#172D43 !important;
  color:#F4F1E9 !important;
  border-color:#456174 !important;
}
[data-baseweb="select"] input,
[data-baseweb="select"] svg {
  color:#EDEDEA !important;
  fill:currentColor !important;
}
[data-baseweb="select"] [role="option"] {
  background:#172D43 !important;
  color:#EDEDEA !important;
}
[data-baseweb="select"] [aria-selected="true"] {
  background:#24594F !important;
  color:#FFFFFF !important;
}
.stButton>button,.stDownloadButton>button { border-radius:8px; border:1px solid #368B74; background:linear-gradient(110deg,#176B59,#239477); color:#fff !important; font-weight:650; transition:.18s ease; }
.stButton>button:hover,.stDownloadButton>button:hover { border-color:#58B99A; background:#1D8067; color:#fff !important; transform:translateY(-1px); }
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid #294357; border-radius:9px; overflow:hidden; }
[data-testid="stPlotlyChart"] { background:#111F33; border:1px solid #294357; border-radius:11px; padding:8px 8px 3px; }
hr { border-color:#294357 !important; }
input,textarea,[data-baseweb="select"]>div { background-color:#172D43 !important; color:#EDEDEA !important; border-color:#456174 !important; }
small { color:#A9B9C7; }
@media(max-width:768px) { .block-container { padding-left:1rem; padding-right:1rem; } [data-testid="stMetric"] { padding:12px; } }
</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = ["#36B88D", "#D6A078", "#70C6C0", "#AFC4D5", "#8E9FB8", "#EDEDEA"]

st.markdown(
    """
    <div style="padding: 4px 0 18px 0;">
      <div style="font-size:.78rem;letter-spacing:.18em;text-transform:uppercase;color:#70C6C0;font-weight:700;">
        QUANTITATIVE FINANCE • PAKISTAN STOCK EXCHANGE
      </div>
      <h1 style="margin:.35rem 0 .25rem 0;">PSX Portfolio Risk <span style="color:#D6A078;">&</span> VaR Simulator</h1>
      <div style="color:#B9C8D2;font-size:1rem;">Portfolio analytics · Risk measurement · Optimization · Model validation</div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    required_files = {
        "prices": "closing_prices.csv",
        "returns": "total_return_portfolio.csv",
        "correlation": "correlation_matrix.csv",
        "risk": "risk_metrics_summary.csv",
        "weights": "optimized_portfolio_weights.csv",
        "metrics": "optimized_portfolio_metrics.csv"
    }

    data = {}

    for key, filename in required_files.items():

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

        data[key] = pd.read_csv(path)

    return data


try:
    data = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ============================================================
# DATA PREPARATION
# ============================================================

prices = data["prices"].copy()
returns = data["returns"].copy()
correlation = data["correlation"].copy()
risk_data = data["risk"].copy()
weights_data = data["weights"].copy()
metrics_data = data["metrics"].copy()


def prepare_time_series(df):

    df = df.copy()

    first_column = df.columns[0]

    if first_column.lower() in ["date", "unnamed: 0"]:
        df = df.rename(columns={first_column: "date"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.set_index("date")

    else:
        df.index = pd.to_datetime(df.index, errors="coerce")

    df = df.sort_index()

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.dropna(how="all")


prices = prepare_time_series(prices)
returns = prepare_time_series(returns)

# Remove precomputed portfolio return.
# Portfolio returns will be recalculated from selected stock weights.
if "portfolio_return" in returns.columns:
    returns = returns.drop(columns=["portfolio_return"])

correlation = correlation.set_index(
    correlation.columns[0]
)

correlation = correlation.apply(
    pd.to_numeric, errors="coerce"
)

# Keep only complete stock-return observations
returns = returns.dropna()

stocks = returns.columns.tolist()

# Validate the return data
if len(stocks) != 10:
    raise ValueError(
        f"Expected 10 stock columns, found {len(stocks)}: {stocks}"
    )

if not np.isfinite(returns.to_numpy()).all():
    raise ValueError("Stock returns contain invalid numerical values.")

print("RETURN DATA VALIDATION")
print("Observations:", len(returns))
print("Stocks:", stocks)
print("Daily return columns:", returns.shape[1])


# ============================================================
# PORTFOLIO WEIGHTS
# ============================================================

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


def get_portfolio_weights(portfolio_name):

    column = portfolio_columns[portfolio_name]

    if column not in weights_data.columns:
        raise ValueError(
            f"Weight column not found: {column}"
        )

    selected = weights_data.set_index("stock")[column]

    selected = selected.reindex(stocks)

    selected = pd.to_numeric(
        selected, errors="coerce"
    ).fillna(0)

    # The optimization file stores weights as percentages.
    selected = selected / 100

    if selected.sum() <= 0:
        raise ValueError("Portfolio weights are invalid.")

    return selected / selected.sum()


# ============================================================
# PORTFOLIO METRICS
# ============================================================

def portfolio_performance(weights):

    portfolio_returns = returns @ weights

    daily_mean = portfolio_returns.mean()
    daily_std = portfolio_returns.std(ddof=1)

    annual_return = daily_mean * 252
    annual_volatility = daily_std * np.sqrt(252)

    sharpe = (
        annual_return / annual_volatility
        if annual_volatility > 0
        else 0
    )

    return (
        portfolio_returns,
        annual_return,
        annual_volatility,
        sharpe
    )



def calculate_risk(portfolio_returns, investment, confidence):

    # ==========================================
    # 1. HISTORICAL VaR AND ES
    # ==========================================

    cutoff = portfolio_returns.quantile(1 - confidence)

    historical_var = -cutoff * investment

    tail = portfolio_returns[
        portfolio_returns <= cutoff
    ]

    historical_es = -tail.mean() * investment

    # ==========================================
    # 2. PARAMETRIC VaR AND ES
    # ==========================================

    mean = portfolio_returns.mean()
    std = portfolio_returns.std(ddof=1)

    z = NormalDist().inv_cdf(1 - confidence)

    parametric_var = -(mean + z * std) * investment

    parametric_es = (
        std * np.exp(-0.5 * z**2)
        / ((1 - confidence) * np.sqrt(2 * np.pi))
        - mean
    ) * investment

    # ==========================================
    # 3. MONTE CARLO VaR AND ES
    # ==========================================

    rng = np.random.default_rng(42)

    simulated = rng.normal(
        mean,
        std,
        30000
    )

    mc_cutoff = np.quantile(
        simulated,
        1 - confidence
    )

    mc_var = -mc_cutoff * investment

    mc_tail = simulated[
        simulated <= mc_cutoff
    ]

    mc_es = -mc_tail.mean() * investment

    # ==========================================
    # 4. DYNAMIC GBM VaR AND ES
    # ==========================================

    if (portfolio_returns <= -1).any():
        raise ValueError(
            "Portfolio returns must be greater than -100%."
        )

    log_returns = np.log1p(portfolio_returns)

    # Dynamic drift: rolling 30-day mean
    dynamic_drift = log_returns.tail(30).mean()

    # Dynamic volatility: EWMA, lambda = 0.94
    dynamic_variance = (
        log_returns.pow(2)
        .ewm(
            alpha=0.06,
            adjust=False,
            min_periods=30
        )
        .mean()
        .iloc[-1]
    )

    dynamic_volatility = np.sqrt(dynamic_variance)

    if (
        not np.isfinite(dynamic_drift)
        or not np.isfinite(dynamic_volatility)
        or dynamic_volatility <= 0
    ):
        raise ValueError(
            "Dynamic drift or volatility estimation failed."
        )

    alpha = 1 - confidence

    # Lower-tail log-return quantile
    dynamic_log_quantile = (
        dynamic_drift
        + dynamic_volatility * z
    )

    # Convert log-return quantile to simple-return VaR
    dynamic_gbm_var = -investment * (
        np.exp(dynamic_log_quantile) - 1
    )

    # Expected Shortfall under the lognormal model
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
            ) / dynamic_volatility
        )
        / alpha
    )

    dynamic_gbm_es = investment * (
        1 - conditional_growth
    )

    return {
        "Historical VaR": historical_var,
        "Historical ES": historical_es,
        "Parametric VaR": parametric_var,
        "Parametric ES": parametric_es,
        "Monte Carlo VaR": mc_var,
        "Monte Carlo ES": mc_es,
        "Dynamic GBM VaR": dynamic_gbm_var,
        "Dynamic GBM ES": dynamic_gbm_es,
        "Dynamic Daily Drift": dynamic_drift,
        "Dynamic Daily Volatility": dynamic_volatility
    }

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Portfolio Configuration")

investment = st.sidebar.number_input(
    "Investment Amount (PKR)",
    min_value=1000,
    max_value=100000000,
    value=1000000,
    step=100000
)

selected_portfolio = st.sidebar.selectbox(
    "Select Portfolio",
    [
        "Equal Weight",
        "Minimum Variance",
        "Maximum Sharpe"
    ]
)

confidence = st.sidebar.selectbox(
    "VaR Confidence Level",
    [0.95, 0.99],
    format_func=lambda x: f"{x:.0%}"
)

try:
    selected_weights = get_portfolio_weights(
        selected_portfolio
    )

    (
        portfolio_returns,
        annual_return,
        annual_volatility,
        sharpe_ratio
    ) = portfolio_performance(selected_weights)

    risk_results = calculate_risk(
        portfolio_returns,
        investment,
        confidence
    )

except Exception as error:
    st.error(f"Portfolio calculation error: {error}")
    st.stop()


# ============================================================
# OVERVIEW
# ============================================================

st.subheader("Portfolio Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Investment",
    f"PKR {investment:,.0f}"
)

col2.metric(
    "Annualized Return",
    f"{annual_return:.2%}"
)

col3.metric(
    "Annualized Volatility",
    f"{annual_volatility:.2%}"
)

col4.metric(
    "Sharpe Ratio",
    f"{sharpe_ratio:.4f}"
)

st.info(
    f"Currently displaying the **{selected_portfolio}** portfolio. "
    "Risk measures below are recalculated using its selected weights "
    "and the investment amount entered in the sidebar."
)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Dashboard",
    "Risk Analysis",
    "Optimization",
    "Market Data",
    "VaR Backtesting",
    "Model Comparison"
])



# ============================================================
# TAB 1: DASHBOARD
# ============================================================

with tab1:

    st.subheader("Historical Stock Prices")

    if not prices.empty:

        available_prices = [
            stock for stock in stocks
            if stock in prices.columns
        ]

        selected_stocks = st.multiselect(
            "Select stocks to display",
            available_prices,
            default=available_prices[:5]
        )

        if selected_stocks:

            price_chart = px.line(
                prices[selected_stocks].reset_index(),
                x=prices.index.name or "date",
                y=selected_stocks,
                title="Historical Closing Prices",
                labels={
                    "value": "Closing Price (PKR)",
                    "variable": "Stock"
                }
            )

            st.plotly_chart(
                price_chart,
                use_container_width=True
            )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Portfolio Allocation")

        allocation = pd.DataFrame({
            "Stock": selected_weights.index,
            "Weight": selected_weights.values
        })

        allocation = allocation[
            allocation["Weight"] > 0
        ]

        pie_chart = px.pie(
            allocation,
            names="Stock",
            values="Weight",
            hole=0.45,
            title="Portfolio Weights"
        )

        st.plotly_chart(
            pie_chart,
            use_container_width=True
        )


    # 3D visual representation of sampled long-only portfolio combinations.
    st.markdown("#### 3D portfolio risk–return landscape")
    st.caption("Each point represents a reproducible sample of long-only allocations. Axes show annualized volatility, annualized return and Sharpe ratio; this is a visualization of the existing return history, not a new optimization result.")
    @st.cache_data
    def sampled_portfolio_surface(return_frame):
        matrix = return_frame.to_numpy(dtype=float)
        mean_vector = matrix.mean(axis=0)
        covariance_matrix = np.cov(matrix, rowvar=False)
        rng = np.random.default_rng(461)
        sampled_weights = rng.dirichlet(np.ones(matrix.shape[1]), size=650)
        annual_returns = sampled_weights @ mean_vector * 252
        annual_vols = np.sqrt(
            np.einsum("ij,jk,ik->i", sampled_weights, covariance_matrix, sampled_weights) * 252
        )
        sharpes = np.divide(
            annual_returns, annual_vols,
            out=np.zeros_like(annual_returns), where=annual_vols > 0
        )
        return pd.DataFrame({
            "Annualized Volatility (%)": annual_vols * 100,
            "Annualized Return (%)": annual_returns * 100,
            "Sharpe Ratio": sharpes
        })

    landscape = sampled_portfolio_surface(returns)
    selected_point = pd.DataFrame({
        "Annualized Volatility (%)": [annual_volatility * 100],
        "Annualized Return (%)": [annual_return * 100],
        "Sharpe Ratio": [sharpe_ratio]
    })
    landscape_fig = go.Figure()
    landscape_fig.add_trace(go.Scatter3d(
        x=landscape["Annualized Volatility (%)"],
        y=landscape["Annualized Return (%)"],
        z=landscape["Sharpe Ratio"],
        mode="markers",
        marker=dict(
            size=3, color=landscape["Sharpe Ratio"],
            colorscale=[[0, "#244B69"], [0.5, "#238B83"], [1, "#43C28E"]],
            opacity=.88, line=dict(color="#ffffff", width=0.35),
            colorbar=dict(title=dict(text="Sharpe", font=dict(color="#EDEDEA")), tickfont=dict(color="#EDEDEA"))
        ),
        name="Sampled allocations",
        hovertemplate="Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{z:.3f}<extra></extra>"
    ))
    landscape_fig.add_trace(go.Scatter3d(
        x=selected_point["Annualized Volatility (%)"],
        y=selected_point["Annualized Return (%)"],
        z=selected_point["Sharpe Ratio"],
        mode="markers+text",
        marker=dict(size=9, color="#D6A078", symbol="diamond", line=dict(color="#F2D1B5",width=2)),
        text=[selected_portfolio], textposition="top center", textfont=dict(color="#F4F1E9", size=12),
        name="Selected portfolio",
        hovertemplate="Selected: "+selected_portfolio+"<br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{z:.3f}<extra></extra>"
    ))
    landscape_fig.update_layout(
        template="plotly_dark", height=590,
        paper_bgcolor="#111F33", plot_bgcolor="#111F33",
        font=dict(family="Arial, sans-serif", color="#EDEDEA"),
        margin=dict(l=0,r=0,t=42,b=0),
        legend=dict(orientation="h", y=1.04, font=dict(color="#26384f")),
        scene=dict(
            bgcolor="#0D1B30",
            xaxis_title="Annualized volatility (%)",
            yaxis_title="Annualized return (%)",
            zaxis_title="Sharpe ratio",
            xaxis=dict(
                backgroundcolor="#193740", gridcolor="#45616D",
                linecolor="#708C91", zerolinecolor="#708C91",
                tickfont=dict(color="#26384f")
            ),
            yaxis=dict(
                backgroundcolor="#DCE5EF", gridcolor="#A9B8C9",
                linecolor="#8194AA", zerolinecolor="#91A2B5",
                tickfont=dict(color="#26384f")
            ),
            zaxis=dict(
                backgroundcolor="#DCE5EF", gridcolor="#A9B8C9",
                linecolor="#8194AA", zerolinecolor="#91A2B5",
                tickfont=dict(color="#26384f")
            ),
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15))
        )
    )
    st.plotly_chart(landscape_fig, use_container_width=True)

    with col2:

        st.subheader("Portfolio Return Distribution")

        return_chart = px.histogram(
            x=portfolio_returns * 100,
            nbins=40,
            title="Daily Portfolio Returns",
            labels={
                "x": "Daily Return (%)",
                "count": "Frequency"
            }
        )

        st.plotly_chart(
            return_chart,
            use_container_width=True
        )


# ============================================================
# TAB 2: RISK ANALYSIS
# ============================================================


with tab2:
    st.subheader("Value at Risk and Expected Shortfall")
    st.write(f"Confidence level: **{confidence:.0%}**")

    # VaR comparison
    st.subheader("Value at Risk (VaR)")
    risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)

    risk_col1.metric(
        "Historical VaR",
        f"PKR {risk_results['Historical VaR']:,.2f}"
    )
    risk_col2.metric(
        "Parametric VaR",
        f"PKR {risk_results['Parametric VaR']:,.2f}"
    )
    risk_col3.metric(
        "Monte Carlo VaR",
        f"PKR {risk_results['Monte Carlo VaR']:,.2f}"
    )
    risk_col4.metric(
        "Dynamic GBM VaR",
        f"PKR {risk_results['Dynamic GBM VaR']:,.2f}"
    )

    st.divider()

    # Expected Shortfall comparison
    st.subheader("Expected Shortfall (ES)")
    es_col1, es_col2, es_col3, es_col4 = st.columns(4)

    es_col1.metric(
        "Historical ES",
        f"PKR {risk_results['Historical ES']:,.2f}"
    )
    es_col2.metric(
        "Parametric ES",
        f"PKR {risk_results['Parametric ES']:,.2f}"
    )
    es_col3.metric(
        "Monte Carlo ES",
        f"PKR {risk_results['Monte Carlo ES']:,.2f}"
    )
    es_col4.metric(
        "Dynamic GBM ES",
        f"PKR {risk_results['Dynamic GBM ES']:,.2f}"
    )

    st.divider()

    # Dynamic parameters
    st.subheader("Time-Varying Market Parameters")

    dynamic_col1, dynamic_col2 = st.columns(2)

    dynamic_col1.metric(
        "Latest Daily Drift",
        f"{risk_results['Dynamic Daily Drift']:.4%}"
    )

    dynamic_col2.metric(
        "Latest Daily Volatility",
        f"{risk_results['Dynamic Daily Volatility']:.4%}"
    )

    # Complete risk comparison table
    st.subheader("Risk Calculation Results")

    risk_table = pd.DataFrame({
        "Risk Model": [
            "Historical",
            "Parametric",
            "Monte Carlo",
            "Dynamic GBM"
        ],
        "VaR (PKR)": [
            risk_results["Historical VaR"],
            risk_results["Parametric VaR"],
            risk_results["Monte Carlo VaR"],
            risk_results["Dynamic GBM VaR"]
        ],
        "Expected Shortfall (PKR)": [
            risk_results["Historical ES"],
            risk_results["Parametric ES"],
            risk_results["Monte Carlo ES"],
            risk_results["Dynamic GBM ES"]
        ]
    })

    st.dataframe(
        risk_table.style.format({
            "VaR (PKR)": "{:,.2f}",
            "Expected Shortfall (PKR)": "{:,.2f}"
        }),
        use_container_width=True,
        hide_index=True
    )


    st.markdown("#### Risk model comparison")
    risk_visual = pd.DataFrame({
        "Model": ["Historical", "Parametric", "Monte Carlo", "Dynamic GBM"],
        "VaR": [
            risk_results["Historical VaR"],
            risk_results["Parametric VaR"],
            risk_results["Monte Carlo VaR"],
            risk_results["Dynamic GBM VaR"]
        ],
        "Expected Shortfall": [
            risk_results["Historical ES"],
            risk_results["Parametric ES"],
            risk_results["Monte Carlo ES"],
            risk_results["Dynamic GBM ES"]
        ]
    }).melt(id_vars="Model", var_name="Measure", value_name="Loss (PKR)")
    risk_figure = px.bar(
        risk_visual, x="Loss (PKR)", y="Model", color="Measure",
        barmode="group", orientation="h",
        color_discrete_sequence=["#087f8c", "#6d5bd0"],
        title="One-day loss estimates by risk model",
        template="plotly_white"
    )
    risk_figure.update_layout(
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(color="#172b4d"), legend_title_text="",
        margin=dict(l=10,r=20,t=55,b=10), height=390
    )
    st.plotly_chart(risk_figure, use_container_width=True)

    st.warning(
        "VaR estimates a one-day loss threshold, not the maximum possible loss. "
        "Historical VaR uses observed portfolio returns. Parametric and Monte Carlo "
        "models assume normally distributed returns. Dynamic GBM uses the latest "
        "30-day average log return and EWMA volatility (lambda = 0.94) for a "
        "one-day lognormal forecast. It is not a recursive multi-day volatility model."
    )



# ============================================================
# TAB 3: OPTIMIZATION
# ============================================================

with tab3:

    st.subheader("Portfolio Optimization Comparison")

    display_metrics = metrics_data.copy()

    st.dataframe(
        display_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Portfolio Weight Comparison")

    comparison_weights = weights_data.copy()

    comparison_weights = comparison_weights.rename(
        columns={
            "stock": "Stock",
            "equalweight": "Equal Weight (%)",
            "minimumvariance": "Minimum Variance (%)",
            "maximumsharpe": "Maximum Sharpe (%)"
        }
    )

    st.dataframe(
        comparison_weights,
        use_container_width=True,
        hide_index=True
    )

    weight_columns = [
        "Equal Weight (%)",
        "Minimum Variance (%)",
        "Maximum Sharpe (%)"
    ]

    available_weight_columns = [
        column for column in weight_columns
        if column in comparison_weights.columns
    ]

    if available_weight_columns:

        chart_data = comparison_weights.melt(
            id_vars="Stock",
            value_vars=available_weight_columns,
            var_name="Portfolio",
            value_name="Weight (%)"
        )

        weight_chart = px.bar(
            chart_data,
            x="Stock",
            y="Weight (%)",
            color="Portfolio",
            barmode="group",
            title="Allocation Comparison"
        )

        st.plotly_chart(
            weight_chart,
            use_container_width=True
        )

    if selected_portfolio == "Maximum Sharpe":

        st.warning(
            "The maximum-Sharpe portfolio has a concentrated "
            "allocation. Review its stock-level exposure and "
            "out-of-sample performance before relying on it."
        )


# ============================================================
# TAB 4: MARKET DATA
# ============================================================

with tab4:

    st.subheader("Historical Data Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Companies",
        len(stocks)
    )

    col2.metric(
        "Trading Days",
        len(returns)
    )

    col3.metric(
        "Return Observations",
        len(returns)
    )

    st.subheader("Daily Returns")

    st.dataframe(
        returns.tail(20),
        use_container_width=True
    )

    st.subheader("Stock Correlation Matrix")

    if not correlation.empty:

        heatmap = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Between PSX Stocks"
        )

        st.plotly_chart(
            heatmap,
            use_container_width=True
        )

        st.markdown("#### 3D correlation surface")
        corr_values = correlation.to_numpy(dtype=float)
        corr_surface = go.Figure(data=[go.Surface(
            z=corr_values,
            x=np.arange(len(correlation.columns)),
            y=np.arange(len(correlation.index)),
            colorscale="RdBu_r",
            reversescale=False,
            cmin=-1, cmax=1,
            colorbar=dict(title="Correlation", tickfont=dict(color="#26384f")),
            lighting=dict(ambient=0.82, diffuse=0.9, specular=0.25, roughness=0.65, fresnel=0.08),
            lightposition=dict(x=100, y=200, z=300),
            contours=dict(z=dict(show=True, usecolormap=True, project_z=True, highlightcolor="#203b5d"))
        )])
        corr_surface.update_layout(
            template="plotly_white", height=590,
            paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
            font=dict(family="Arial, sans-serif", color="#26384f"),
            margin=dict(l=0,r=0,t=35,b=0),
            scene=dict(
                bgcolor="#EAF0F6",
                xaxis=dict(title="Company", tickmode="array", tickvals=list(range(len(correlation.columns))), ticktext=list(correlation.columns.astype(str)), backgroundcolor="#DCE5EF", gridcolor="#A9B8C9", linecolor="#8194AA", tickfont=dict(color="#26384f")),
                yaxis=dict(title="Company", tickmode="array", tickvals=list(range(len(correlation.index))), ticktext=list(correlation.index.astype(str)), backgroundcolor="#DCE5EF", gridcolor="#A9B8C9", linecolor="#8194AA", tickfont=dict(color="#26384f")),
                zaxis=dict(title="Correlation", range=[-1,1], backgroundcolor="#DCE5EF", gridcolor="#A9B8C9", linecolor="#8194AA", tickfont=dict(color="#26384f")),
                camera=dict(eye=dict(x=1.55, y=1.55, z=1.15))
            )
        )
        st.plotly_chart(corr_surface, use_container_width=True)


    st.subheader("Closing Prices")

    st.dataframe(
        prices.tail(20),
        use_container_width=True
    )

# ============================================================
# TAB 5: VAR BACKTESTING
# ============================================================

with tab5:

    st.subheader("Value at Risk (VaR) Backtesting")

    st.write(
        "This section evaluates how accurately the Historical "
        "and Parametric VaR models predicted portfolio losses "
        "over the out-of-sample testing period."
    )

    backtest_file = (
        "data/processed/var_backtest_observations.csv"
    )

    summary_file = (
        "data/processed/var_backtest_summary.csv"
    )

    chart_file = "reports/var_backtesting_chart.png"

    try:

        backtest_data = pd.read_csv(backtest_file)
        summary_data = pd.read_csv(summary_file)

        total_observations = len(backtest_data)
        expected_breaches = total_observations * 0.05

        st.subheader("Backtesting Overview")

        col1, col2 = st.columns(2)

        col1.metric(
            "Test Observations",
            total_observations
        )

        col2.metric(
            "Expected Breaches (95%)",
            f"{expected_breaches:.2f}"
        )

        st.subheader("VaR Model Performance")

        st.dataframe(
            summary_data,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("VaR Backtesting Visualization")

        st.image(
            chart_file,
            caption="95% VaR: Actual Returns vs. VaR Thresholds",
            use_container_width=True
        )

        st.subheader("Backtesting Observations")

        st.dataframe(
            backtest_data,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Interpretation: Both models recorded fewer breaches "
            "than the expected 5%. Their Kupiec P-values were "
            "below 0.05, so the unconditional coverage hypothesis "
            "is rejected at the 5% significance level. This result "
            "requires caution because the test sample contains "
            "only 127 observations."
        )

    except FileNotFoundError as error:

        st.error(
            f"Backtesting file not found: {error.filename}. "
            "Please run the VaR backtesting scripts first."
        )

# ============================================================
# MODEL COMPARISON
# ============================================================

with tab6:

    st.subheader("Comparison of VaR Models")

    st.write(
        "Out-of-sample comparison of Historical VaR, "
        "Parametric VaR, and Dynamic GBM VaR."
    )

    comparison_file = (
        Path(__file__).resolve().parent
        / "data" / "processed"
        / "all_var_models_comparison.csv"
    )

    if comparison_file.exists():

        comparison = pd.read_csv(comparison_file)

        # Display full comparison
        st.markdown("### Backtesting Results")

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        # Actual versus expected breaches
        st.markdown("### Expected vs Actual Breaches")

        breach_comparison = comparison[
            [
                "Model",
                "Confidence",
                "Expected Breaches",
                "Actual Breaches"
            ]
        ].copy()

        st.dataframe(
            breach_comparison.round(2),
            use_container_width=True,
            hide_index=True
        )

        # Breach-rate chart
        st.markdown("### VaR Breach Rate Comparison")

        breach_chart = comparison.pivot(
            index="Model",
            columns="Confidence",
            values="Breach Rate (%)"
        )

        breach_plot_data = (
            breach_chart.reset_index()
            .melt(
                id_vars="Model",
                var_name="Confidence",
                value_name="Breach Rate (%)"
            )
        )

        breach_figure = px.bar(
            breach_plot_data,
            x="Model",
            y="Breach Rate (%)",
            color="Confidence",
            barmode="group",
            text_auto=".2f",
            color_discrete_sequence=["#36B88D", "#D6A078"],
            template="plotly_dark"
        )

        breach_figure.update_layout(
            paper_bgcolor="#111F33",
            plot_bgcolor="#111F33",
            font=dict(
                family="Arial, sans-serif",
                color="#EDEDEA",
                size=13
            ),
            margin=dict(l=18, r=18, t=24, b=18),
            legend=dict(
                title="Confidence Level",
                bgcolor="#172D43",
                bordercolor="#45616D",
                borderwidth=1,
                font=dict(color="#EDEDEA")
            ),
            xaxis=dict(
                title="Risk Model",
                color="#EDEDEA",
                showgrid=False,
                zeroline=False,
                tickfont=dict(color="#EDEDEA")
            ),
            yaxis=dict(
                title="Breach Rate (%)",
                color="#EDEDEA",
                gridcolor="#385366",
                zerolinecolor="#607887",
                tickfont=dict(color="#EDEDEA")
            )
        )

        breach_figure.update_traces(
            textposition="outside",
            textfont=dict(color="#EDEDEA", size=11),
            marker_line_color="#DCE7E8",
            marker_line_width=0.5,
            cliponaxis=False
        )

        st.plotly_chart(
            breach_figure,
            use_container_width=True,
            config={"displayModeBar": True, "displaylogo": False}
        )

        # Kupiec test interpretation
        st.markdown("### Kupiec Coverage Test")

        st.write(
            "The null hypothesis is that the observed VaR "
            "breach frequency is consistent with the expected "
            "breach frequency."
        )

        st.write(
            "A p-value below 0.05 indicates rejection of "
            "unconditional coverage at the 5% significance level."
        )

        rejected = comparison[
            comparison["Kupiec P-Value"] < 0.05
        ]

        not_rejected = comparison[
            comparison["Kupiec P-Value"] >= 0.05
        ]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Coverage rejected (p < 0.05)**")

            if not rejected.empty:
                st.dataframe(
                    rejected[
                        ["Model", "Confidence", "Kupiec P-Value"]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success("No models rejected.")

        with col2:
            st.markdown("**Coverage not rejected (p ≥ 0.05)**")

            if not not_rejected.empty:
                st.dataframe(
                    not_rejected[
                        ["Model", "Confidence", "Kupiec P-Value"]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("All models rejected.")

        st.info(
            "A model passing the Kupiec test is not automatically "
            "the best model. This test evaluates unconditional "
            "coverage, not breach clustering or the size of losses."
        )

        # Download comparison results
        st.download_button(
            label="Download Model Comparison CSV",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="all_var_models_comparison.csv",
            mime="text/csv"
        )

    else:
        st.error(
            "Model comparison file not found. "
            "Run compare_all_var_backtests.py first."
        )


# ============================================================
# DOWNLOAD REPORT
# ============================================================

st.divider()

st.subheader("Download Portfolio Risk Report")


# ==========================================
# PORTFOLIO RISK REPORT GENERATION
# ==========================================

report = pd.DataFrame([
    {
        "Portfolio": selected_portfolio,
        "Investment (PKR)": investment,
        "Confidence Level": f"{confidence:.0%}",
        "Annualized Return (%)": annual_return * 100,
        "Annualized Volatility (%)": annual_volatility * 100,
        "Sharpe Ratio": sharpe_ratio,
        **risk_results
    }
])

# CSV DOWNLOAD
st.download_button(
    label="📥 Download Risk Report (CSV)",
    data=report.to_csv(index=False).encode("utf-8"),
    file_name="PSX_Portfolio_Risk_Report.csv",
    mime="text/csv"
)

# PDF GENERATION
pdf_buffer = io.BytesIO()

document = SimpleDocTemplate(
    pdf_buffer,
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=45,
    bottomMargin=45
)

styles = getSampleStyleSheet()
story = []

# Title
story.append(
    Paragraph(
        "PSX PORTFOLIO RISK ANALYSIS REPORT",
        styles["Title"]
    )
)

story.append(Spacer(1, 12))

story.append(
    Paragraph(
        "Portfolio Risk and Value-at-Risk Simulator",
        styles["Heading2"]
    )
)

story.append(Spacer(1, 15))

# Portfolio information
story.append(Paragraph("1. Portfolio Overview", styles["Heading2"]))

portfolio_data = [
    ["Parameter", "Value"],
    ["Portfolio Strategy", str(selected_portfolio)],
    ["Investment Amount", f"PKR {investment:,.2f}"],
    ["Confidence Level", f"{confidence:.0%}"],
    ["Annualized Return", f"{annual_return:.4%}"],
    ["Annualized Volatility", f"{annual_volatility:.4%}"],
    ["Sharpe Ratio", f"{sharpe_ratio:.4f}"]
]

portfolio_table = Table(portfolio_data, colWidths=[220, 230])

portfolio_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
]))


story.append(portfolio_table)
story.append(Spacer(1, 15))
# Get actual weights for the selected portfolio
weights = get_portfolio_weights(selected_portfolio)
# Portfolio Composition
story.append(
    Paragraph(
        "2. Portfolio Composition",
        styles["Heading2"]
    )
)

# Match selected portfolio weights with stock tickers
if isinstance(weights, pd.Series):
    weight_series = weights.reindex(returns.columns)
else:
    weight_series = pd.Series(
        np.asarray(weights).reshape(-1),
        index=returns.columns
    )

composition_data = [
    ["Company / Ticker", "Portfolio Weight (%)"]
]

for ticker, weight in weight_series.items():
    composition_data.append([
        str(ticker),
        f"{weight * 100:.2f}%"
    ])

composition_table = Table(
    composition_data,
    colWidths=[220, 230]
)

composition_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ALIGN", (1, 1), (1, -1), "RIGHT"),
]))

story.append(composition_table)
story.append(Spacer(1, 15))

# ============================================================
# 3. RISK ASSESSMENT RESULTS
# ============================================================

story.append(
    Paragraph(
        "3. Risk Assessment Results",
        styles["Heading2"]
    )
)

risk_data = [
    ["Risk Model", "VaR (PKR)", "Expected Shortfall (PKR)"],
    [
        "Historical",
        f"{risk_results['Historical VaR']:,.2f}",
        f"{risk_results['Historical ES']:,.2f}"
    ],
    [
        "Parametric",
        f"{risk_results['Parametric VaR']:,.2f}",
        f"{risk_results['Parametric ES']:,.2f}"
    ],
    [
        "Monte Carlo",
        f"{risk_results['Monte Carlo VaR']:,.2f}",
        f"{risk_results['Monte Carlo ES']:,.2f}"
    ],
    [
        "Dynamic GBM",
        f"{risk_results['Dynamic GBM VaR']:,.2f}",
        f"{risk_results['Dynamic GBM ES']:,.2f}"
    ]
]

risk_table = Table(
    risk_data,
    colWidths=[125, 145, 180]
)

risk_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 7),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
]))

story.append(risk_table)
story.append(Spacer(1, 20))


# Dynamic parameters
story.append(
    Paragraph(
        "4. Time-Varying Market Parameters",
        styles["Heading2"]
    )
)

dynamic_data = [
    ["Parameter", "Estimated Value"],
    [
        "Latest Daily Drift",
        f"{risk_results['Dynamic Daily Drift']:.4%}"
    ],
    [
        "Latest Daily Volatility",
        f"{risk_results['Dynamic Daily Volatility']:.4%}"
    ],
    ["EWMA Lambda", "0.94"],
    ["Drift Estimation Window", "30 trading days"]
]
dynamic_data = [
    ["Parameter", "Estimated Value"],
    [
        "Latest Daily Drift",
        f"{risk_results['Dynamic Daily Drift'] * 100:.4f}%"
    ],
    [
        "Latest Daily Volatility",
        f"{risk_results['Dynamic Daily Volatility'] * 100:.4f}%"
    ],
    ["EWMA Lambda", "0.94"],
    ["Drift Estimation Window", "30 trading days"]
]

dynamic_table = Table(
    dynamic_data,
    colWidths=[220, 230]
)

dynamic_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5E")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
]))

story.append(dynamic_table)
story.append(Spacer(1, 20))

# Methodology and assumptions
story.append(
    Paragraph(
        "5. Methodology and Assumptions",
        styles["Heading2"]
    )
)

methodology = [
    "<b>Historical VaR:</b> Estimated from the empirical distribution of observed portfolio returns.",
    "<b>Parametric VaR:</b> Estimated using the normal distribution and sample mean and standard deviation.",
    "<b>Monte Carlo VaR:</b> Estimated using 30,000 simulated normally distributed daily returns.",
    "<b>Dynamic GBM:</b> Uses the latest 30-day average log return and EWMA volatility to estimate a one-day lognormal loss distribution.",
    "<b>Expected Shortfall:</b> Estimates the average loss beyond the corresponding VaR threshold."
]

for item in methodology:
    story.append(Paragraph(item, styles["BodyText"]))
    story.append(Spacer(1, 6))

story.append(Spacer(1, 12))

# Limitations
story.append(
    Paragraph(
        "6. Important Limitations",
        styles["Heading2"]
    )
)

limitations = (
    "VaR is a loss threshold, not the maximum possible loss. "
    "The Dynamic GBM calculation is a one-day forecast using the latest "
    "estimated parameters; it is not a recursive multi-day volatility model. "
    "Normality assumptions may not capture extreme market events. "
    "Historical results do not guarantee future performance. "
    "Data quality, corporate actions, survivorship bias and data licensing "
    "should be considered before using the results for real investment decisions."
)

story.append(Paragraph(limitations, styles["BodyText"]))
story.append(Spacer(1, 15))

story.append(
    Paragraph(
        "Generated by PSX Portfolio Risk and VaR Simulator",
        styles["Italic"]
    )
)

# Build PDF
document.build(story)

pdf_data = pdf_buffer.getvalue()
pdf_buffer.close()

# PDF DOWNLOAD
st.download_button(
    label="📄 Download Portfolio Risk Report (PDF)",
    data=pdf_data,
    file_name="PSX_Portfolio_Risk_Report.pdf",
    mime="application/pdf"
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PSX Portfolio Risk & VaR Simulator | "
    "Educational and research decision-support tool. "
    "Not investment advice. Historical performance does not "
    "guarantee future results."
)
