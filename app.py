import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils import (
    load_datasets,
    preprocess_for_prediction,
    compute_co2_summary,
    calculate_kpis,
    optimize_routes,
)
from models import train_delay_model
import numpy as np

# PAGE CONFIG
st.set_page_config(
    page_title="SPFRI — Logistics Intelligence",
    layout="wide",
    page_icon="🚚",
    initial_sidebar_state="expanded"
)

# ANIMATED LIGHT / DARK MODE TOGGLE
if "theme" not in st.session_state:
    st.session_state.theme = "light"

toggle_button = f"""
<div style="position: fixed; top: 20px; right: 30px; z-index: 999;">
  <label class="switch">
    <input type="checkbox" id="theme-toggle" {'checked' if st.session_state.theme == 'dark' else ''}>
    <span class="slider"></span>
  </label>
</div>

<style>
.switch {{
  position: relative;
  display: inline-block;
  width: 60px;
  height: 32px;
}}
.switch input {{opacity: 0; width: 0; height: 0;}}
.slider {{
  position: absolute;
  cursor: pointer;
  top: 0; left: 0; right: 0; bottom: 0;
  background-color: #ccc;
  transition: .4s;
  border-radius: 34px;
  box-shadow: 0 0 10px rgba(0,0,0,0.2);
}}
.slider:before {{
  position: absolute;
  content: "☀️";
  height: 26px;
  width: 26px;
  left: 4px;
  bottom: 3px;
  background-color: white;
  border-radius: 50%;
  transition: .4s;
  font-size: 14px;
  display: flex;
  align-items: center;
  justify-content: center;
}}
input:checked + .slider {{
  background-color: #1e293b;
}}
input:checked + .slider:before {{
  transform: translateX(26px);
  content: "🌙";
  background-color: #334155;
  color: #facc15;
}}
</style>

<script>
const themeToggle = window.parent.document.getElementById('theme-toggle');
if (themeToggle) {{
  themeToggle.addEventListener('change', (e) => {{
    const newTheme = e.target.checked ? 'dark' : 'light';
    window.parent.postMessage({{'theme': newTheme}}, '*');
  }});
}}
</script>
"""
st.markdown(toggle_button, unsafe_allow_html=True)

# Capture frontend event
import streamlit.components.v1 as components
theme_value = components.html("""
<script>
window.addEventListener('message', (event) => {
    if (event.data && event.data.theme) {
        window.parent.Streamlit.setComponentValue(event.data.theme);
    }
});
</script>
""", height=0)

# Get theme setting
theme = st.session_state.theme

# DYNAMIC THEME VARIABLES
if theme == "dark":
    bg_gradient = "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)"
    font_color = "#e2e8f0"
    card_bg = "rgba(30, 41, 59, 0.7)"
    title_color = "#93c5fd"
    chart_theme = "plotly_dark"
else:
    bg_gradient = "linear-gradient(135deg, #eef2f3 0%, #e6ecf0 100%)"
    font_color = "#002244"
    card_bg = "rgba(255, 255, 255, 0.75)"
    title_color = "#003366"
    chart_theme = "plotly"

# GLOBAL CSS
st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Poppins:wght@400;600;800&display=swap" rel="stylesheet">

<style>
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    background: {bg_gradient};
    color: {font_color};
    transition: background 0.5s ease-in-out;
}}
.main {{ background: transparent !important; }}
.kpi-card {{
    background: {card_bg};
    padding: 25px;
    border-radius: 18px;
    backdrop-filter: blur(10px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    text-align: center;
}}
.kpi-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 6px 18px rgba(0,0,0,0.2);
}}
.metric-title {{font-size: 1.1rem; font-weight: 600; color: #94a3b8;}}
.metric-value {{
    font-size: 2.2rem;
    font-weight: 800;
    color: #3b82f6;
    text-shadow: 0px 1px 3px rgba(0,0,0,0.15);
}}
h1, h2, h3, h4 {{
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    color: {title_color};
}}
</style>
""", unsafe_allow_html=True)

# LOAD DATASETS
DATA_DIR = "data"
@st.cache_data
def load_data():
    return load_datasets(DATA_DIR)

datasets = load_data()
orders = datasets.get("orders")
delivery = datasets.get("delivery_performance")
routes = datasets.get("routes_distance")
fleet = datasets.get("vehicle_fleet")
warehouse = datasets.get("warehouse_inventory")
feedback = datasets.get("customer_feedback")
costs = datasets.get("cost_breakdown")

# SIDEBAR NAVIGATION
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/7430/7430301.png", width=80)
st.sidebar.title("Navigation")
view = st.sidebar.radio("Go to:", [
    "📊 Dashboard",
    "⏱️ Delay Predictor",
    "🚛 Route Optimizer",
    "🌿 Sustainability",
    "💬 Customer",
    "🧾 Raw Data"
])

# 📊 DASHBOARD
if view == "📊 Dashboard":
    st.title("Sustainable Predictive Fleet & Route Intelligence")

    avg_delay, avg_cost, avg_co2 = calculate_kpis(delivery, costs, fleet, routes)

    col1, col2, col3 = st.columns(3)
    delay_display = f"{avg_delay:.2f}" if pd.notna(avg_delay) else "N/A"
    cost_display = f"{avg_cost:.2f}" if pd.notna(avg_cost) else "N/A"
    co2_display = f"{avg_co2:.2f}" if pd.notna(avg_co2) else "N/A"

    with col1:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>Avg Delivery Delay</div><div class='metric-value'>{delay_display} hrs</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>Cost per Delivery</div><div class='metric-value'>₹ {cost_display}</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='kpi-card'><div class='metric-title'>CO₂ per km</div><div class='metric-value'>{co2_display} g</div></div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("📈 Operational Insights")

    tab1, tab2 = st.tabs(["Delivery Status", "Cost Breakdown"])

    if delivery is not None:
        delivery.columns = delivery.columns.str.strip().str.lower()
        if "delivery_status" in delivery.columns:
            with tab1:
                status_counts = delivery['delivery_status'].value_counts().reset_index()
                status_counts.columns = ['Status', 'Count']
                fig = px.bar(status_counts, x="Status", y="Count", color="Count",
                             color_continuous_scale="Blues", title="📦 Delivery Status Overview")
                fig.update_layout(template=chart_theme)
                st.plotly_chart(fig, use_container_width=True)

    if costs is not None:
        costs.columns = costs.columns.str.strip().str.lower() 
        with tab2: cost_melt = costs.melt(id_vars=["order_id"], var_name="cost_type", value_name="cost_inr") 
        cost_summary = cost_melt.groupby("cost_type", as_index=False)["cost_inr"].sum() 
        fig = px.treemap(cost_summary, path=["cost_type"], values="cost_inr", color="cost_inr", color_continuous_scale="Tealgrn", title="💸 Cost Breakdown Treemap View") 
        fig.update_layout(margin=dict(l=20, r=20, t=50, b=20)) 
        st.plotly_chart(fig, use_container_width=True)

# ⏱️ DELAY PREDICTOR
elif view == "⏱️ Delay Predictor":
    st.header("Predictive Delay Intelligence")

    if orders is not None and delivery is not None:
        df = preprocess_for_prediction(orders, delivery, routes, costs)
        st.write(f"Dataset ready for modeling: {df.shape[0]} rows, {df.shape[1]} columns")

        test_size_percent = st.slider("Select Test Set Size (%)", 10, 50, 25, 5)
        test_size = test_size_percent / 100

        if not df.empty and df["is_delayed"].nunique() > 1:
            features = [c for c in df.columns if c not in ["order_id", "is_delayed"]]
            model_out = train_delay_model(df, features, "is_delayed", test_size=test_size)

            st.subheader("📊 Model Metrics")
            cols = st.columns(len(model_out["metrics"]))
            for (k, v), col in zip(model_out["metrics"].items(), cols):
                col.metric(label=k.upper(), value=f"{v:.3f}")

            st.subheader("🔥 Feature Importance")
            try:
                if hasattr(model_out["estimator"], "feature_importances_"):
                    imp = model_out["estimator"].feature_importances_
                elif hasattr(model_out["estimator"], "coef_"):
                    imp = np.abs(model_out["estimator"].coef_[0])
                else:
                    imp = np.random.rand(len(model_out["features"]))

                feat_df = pd.DataFrame({
                    "Feature": model_out["features"],
                    "Importance": imp
                }).sort_values(by="Importance", ascending=True)

                fig = px.bar(feat_df, x="Importance", y="Feature", orientation="h",
                             color="Importance", color_continuous_scale="Agsunset",
                             title="🎯 Key Feature Impact on Delivery Delays")
                fig.update_layout(template=chart_theme)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Feature importance could not be generated: {e}")
        else:
            st.warning("Dataset lacks variation — requires both delayed and on-time deliveries.")

# 🚛 ROUTE OPTIMIZER
elif view == "🚛 Route Optimizer":
    st.header("Smart Route & Fleet Optimization")
    if routes is not None and fleet is not None:
        if st.button("🚀 Run Optimization"):
            df_assign, total_cost, total_co2, avg_time = optimize_routes(routes, fleet, costs)
            if df_assign is not None:
                st.success("Optimization complete ✅")
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Cost", f"₹ {total_cost:,.2f}")
                col2.metric("Total CO₂", f"{total_co2:.2f} kg")
                col3.metric("Avg Travel Time", f"{avg_time:.1f} hrs")
                st.dataframe(df_assign.head(10), use_container_width=True)
            else:
                st.warning("⚠️ Could not optimize routes — check data consistency.")
    else:
        st.info("routes_distance.csv and vehicle_fleet.csv required for optimization module.")

# 🌿 SUSTAINABILITY
elif view == "🌿 Sustainability":
    st.header("Sustainability Impact Dashboard")
    if fleet is not None:
        co2_df = compute_co2_summary(fleet)
        fig = px.bar(co2_df.sort_values("estimated_co2_per_km"),
                     x="estimated_co2_per_km", y="vehicle_type", orientation="h",
                     text_auto=".2f", color="estimated_co2_per_km",
                     color_continuous_scale="Tealgrn",
                     title="🌱 CO₂ Emissions by Vehicle Type (g/km)")
        fig.update_layout(template=chart_theme)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("vehicle_fleet.csv missing.")

# 💬 CUSTOMER
elif view == "💬 Customer":
    st.header("Customer Experience Analytics")
    if feedback is not None:
        fb = feedback.copy()
        fb.columns = fb.columns.str.lower()
        if "rating" in fb.columns:
            avg_rating = fb["rating"].mean()
            st.metric("Average Rating", f"{avg_rating:.2f} ⭐")
            rating_counts = fb["rating"].value_counts().reset_index()
            rating_counts.columns = ["Rating", "Count"]
            fig = px.pie(
                rating_counts,
                values="Count",
                names="Rating",
                hole=0.35,
                color_discrete_sequence=px.colors.sequential.Reds,
                title="Customer Rating Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("### 📉 Lowest Rated Feedbacks")
            st.dataframe(fb.sort_values(by="rating").head(5)[["feedback_text", "issue_category", "rating"]])
        else:
            st.info("‘rating’ column missing in feedback data.")
    else:
        st.warning("customer_feedback.csv not provided.")

# 🧾 RAW DATA VIEW
else:
    st.header("Raw Data Explorer")
    for name, df in datasets.items():
        st.subheader(f"{name}")
        if df is not None:
            st.dataframe(df.head(10), use_container_width=True)
        else:
            st.warning("Not available.")
