import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go
from numpy import log, sqrt, exp

#######################
# Page configuration
st.set_page_config(
    page_title="Black-Scholes Option Pricing",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a refined UI
st.markdown("""
<style>
    /* Main title centering */
    h1 {
        text-align: center;
    }
    /* Sub-header styling */
    .st-emotion-cache-10trblm {
        text-align: center;
        font-family: 'monospace';
    }
    /* Metric container styling for Call/Put values */
    .metric-container {
        border: 1px solid #2e2e2e;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        transition: 0.3s;
    }
    .metric-container:hover {
        box-shadow: 0 8px 16px 0 rgba(0,0,0,0.2);
    }
    .metric-label {
        font-size: 1.1rem;
        font-weight: bold;
        color: #b0b0b0; /* Lighter text for the label */
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: bolder;
    }
    .metric-call {
        background-color: #0e3b22; /* Darker green */
        color: #90ee90; /* Light green text */
    }
    .metric-put {
        background-color: #4d1a1a; /* Darker red */
        color: #ffcccb; /* Light red text */
    }
    /* LinkedIn link styling in sidebar */
    .sidebar-footer {
        text-align: center;
        font-size: 0.9rem;
        color: #a0a0a0;
    }
    .sidebar-footer a {
        text-decoration: none;
        color: #4b8edb;
    }
    .sidebar-footer a:hover {
        text-decoration: underline;
    }
</style>
""", unsafe_allow_html=True)

# The core BlackScholes class remains unchanged.
class BlackScholes:
    def __init__(
        self,
        time_to_maturity: float,
        strike: float,
        current_price: float,
        volatility: float,
        interest_rate: float,
    ):
        self.time_to_maturity = time_to_maturity
        self.strike = strike
        self.current_price = current_price
        self.volatility = volatility
        self.interest_rate = interest_rate
        # Initialize prices and greeks to None
        self.call_price = None
        self.put_price = None
        self.call_delta = None
        self.put_delta = None
        self.call_gamma = None
        self.put_gamma = None

    def calculate_prices(self):
        d1 = (
            log(self.current_price / self.strike) +
            (self.interest_rate + 0.5 * self.volatility ** 2) * self.time_to_maturity
        ) / (
            self.volatility * sqrt(self.time_to_maturity)
        )
        d2 = d1 - self.volatility * sqrt(self.time_to_maturity)

        self.call_price = self.current_price * norm.cdf(d1) - (
            self.strike * exp(-(self.interest_rate * self.time_to_maturity)) * norm.cdf(d2)
        )
        self.put_price = (
            self.strike * exp(-(self.interest_rate * self.time_to_maturity)) * norm.cdf(-d2)
        ) - self.current_price * norm.cdf(-d1)

        # --- GREEKS ---
        # Delta
        self.call_delta = norm.cdf(d1)
        self.put_delta = norm.cdf(d1) - 1 # Correct formula for put delta

        # Gamma
        # Avoiding division by zero for T=0
        if self.time_to_maturity > 0:
            self.call_gamma = norm.pdf(d1) / (
                self.current_price * self.volatility * sqrt(self.time_to_maturity)
            )
            self.put_gamma = self.call_gamma
        else:
            self.call_gamma = np.inf # Gamma is infinite at expiry
            self.put_gamma = np.inf

        return self.call_price, self.put_price

# Function to generate INTERACTIVE heatmaps using Plotly
def plot_interactive_heatmap(bs_model, spot_range, vol_range, option_type='call'):
    prices = np.zeros((len(vol_range), len(spot_range)))

    for i, vol in enumerate(vol_range):
        for j, spot in enumerate(spot_range):
            bs_temp = BlackScholes(
                time_to_maturity=bs_model.time_to_maturity,
                strike=bs_model.strike,
                current_price=spot,
                volatility=vol,
                interest_rate=bs_model.interest_rate
            )
            bs_temp.calculate_prices()
            if option_type == 'call':
                prices[i, j] = bs_temp.call_price
            else:
                prices[i, j] = bs_temp.put_price

    fig = go.Figure(data=go.Heatmap(
        z=prices,
        x=np.round(spot_range, 2),
        y=np.round(vol_range, 2),
        colorscale='Viridis',
        hovertemplate='Spot: %{x}<br>Volatility: %{y}<br>Price: %{z:.2f}<extra></extra>'
    ))

    fig.update_layout(
        title=f'{option_type.capitalize()} Option Price Heatmap',
        xaxis_title='Spot Price',
        yaxis_title='Volatility',
        height=500,
        title_x=0.5,
    )
    return fig

# --- SIDEBAR FOR USER INPUTS ---
with st.sidebar:
    st.header("Model Parameters")
    
    current_price = st.number_input("Current Asset Price ($)", min_value=0.1, value=100.0, step=1.0)
    strike = st.number_input("Strike Price ($)", min_value=0.1, value=100.0, step=1.0)
    time_to_maturity = st.number_input("Time to Maturity (Years)", min_value=0.01, value=1.0, step=0.01)
    volatility = st.slider("Volatility (σ)", min_value=0.01, max_value=1.0, value=0.20, step=0.01)
    interest_rate = st.slider("Risk-Free Interest Rate (%)", min_value=0.0, max_value=20.0, value=5.0, step=0.1) / 100

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-footer">
        Created by <a href="https://www.linkedin.com/in/prateek-sharma-73b41525b/" target="_blank">Prateek Sharma</a>
    </div>
    """, unsafe_allow_html=True)


# --- MAIN PAGE FOR OUTPUT DISPLAY ---
st.title("Black-Scholes Option Pricer")
st.markdown("<p class='st-emotion-cache-10trblm'>An interactive dashboard to calculate option prices and visualize their sensitivity.</p>", unsafe_allow_html=True)
st.markdown("---")


# Initialize and calculate
bs_model = BlackScholes(time_to_maturity, strike, current_price, volatility, interest_rate)
call_price, put_price = bs_model.calculate_prices()

# Create tabs for organized output
tab1, tab2, tab3 = st.tabs(["📊 Option Prices", "📈 The Greeks", "🔥 Price Sensitivity Heatmaps"])

with tab1:
    st.header("Calculated Option Prices")
    
    # Display Call and Put Values in styled containers
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
            <div class="metric-container metric-call">
                <div class="metric-label">CALL VALUE</div>
                <div class="metric-value">${call_price:.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class="metric-container metric-put">
                <div class="metric-label">PUT VALUE</div>
                <div class="metric-value">${put_price:.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.header("Current Input Parameters")
    # Table of Inputs
    input_data = {
        "Parameter": ["Current Asset Price", "Strike Price", "Time to Maturity (Years)", "Volatility (σ)", "Risk-Free Interest Rate"],
        "Value": [f"${current_price}", f"${strike}", f"{time_to_maturity}", f"{volatility:.2f}", f"{interest_rate*100:.1f}%"]
    }
    input_df = pd.DataFrame(input_data)
    st.table(input_df.set_index("Parameter"))

with tab2:
    st.header("Option Greeks")
    st.markdown("Greeks measure the sensitivity of an option's price to changes in its underlying parameters.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Call Option Greeks")
        st.metric(label="Call Delta", value=f"{bs_model.call_delta:.4f}", help="Rate of change of the option price with respect to the asset's price.")
        st.metric(label="Call Gamma", value=f"{bs_model.call_gamma:.4f}", help="Rate of change of Delta with respect to the asset's price.")
    with col2:
        st.subheader("Put Option Greeks")
        st.metric(label="Put Delta", value=f"{bs_model.put_delta:.4f}", help="Rate of change of the option price with respect to the asset's price.")
        st.metric(label="Put Gamma", value=f"{bs_model.put_gamma:.4f}", help="Rate of change of Delta with respect to the asset's price.")

with tab3:
    st.header("Interactive Price Analysis")
    st.info("Explore how option prices change with varying Spot Prices and Volatility levels. Adjust the ranges below and see the heatmaps update instantly.")

    # Expander for heatmap parameters to keep the UI clean
    with st.expander("Adjust Heatmap Parameters", expanded=True):
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            spot_min = st.number_input('Min Spot Price', value=current_price*0.8, step=1.0)
            vol_min = st.slider('Min Volatility', min_value=0.01, max_value=1.0, value=volatility*0.5, step=0.01)
        with h_col2:
            spot_max = st.number_input('Max Spot Price', value=current_price*1.2, step=1.0)
            vol_max = st.slider('Max Volatility', min_value=0.01, max_value=1.5, value=volatility*1.5, step=0.01)

    spot_range = np.linspace(spot_min, spot_max, 20)
    vol_range = np.linspace(vol_min, vol_max, 20)

    # Display interactive heatmaps
    col1, col2 = st.columns(2)
    with col1:
        fig_call = plot_interactive_heatmap(bs_model, spot_range, vol_range, option_type='call')
        st.plotly_chart(fig_call, use_container_width=True)
    with col2:
        fig_put = plot_interactive_heatmap(bs_model, spot_range, vol_range, option_type='put')
        st.plotly_chart(fig_put, use_container_width=True)