from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
METRICS_PATH = ROOT / "results" / "metrics.json"
COEFS_PATH = ROOT / "results" / "coefficients.csv"

st.set_page_config(
    page_title="HomeValue AI | House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 5% 5%, rgba(71,85,105,.22), transparent 32%),
          radial-gradient(circle at 95% 15%, rgba(30,64,175,.22), transparent 30%),
          linear-gradient(135deg, #07101f 0%, #0b1324 48%, #0f172a 100%);
        color: #f8fafc;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1324 0%, #111827 100%);
        border-right: 1px solid rgba(148,163,184,.14);
    }
    [data-testid="stSidebar"] * { color: #e5e7eb !important; }
    .block-container { padding-top: 1.9rem; padding-bottom: 3rem; max-width: 1250px; }
    .hero {
        padding: 34px 36px;
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(30,41,59,.92), rgba(15,23,42,.74));
        border: 1px solid rgba(148,163,184,.18);
        box-shadow: 0 25px 65px rgba(0,0,0,.28);
        position: relative;
        overflow: hidden;
        margin-bottom: 22px;
    }
    .hero:after {
        content: '';
        width: 280px; height: 280px;
        position: absolute; right: -95px; top: -105px;
        background: radial-gradient(circle, rgba(59,130,246,.35), rgba(59,130,246,0));
        border-radius: 50%;
    }
    .eyebrow { color:#93c5fd; text-transform:uppercase; letter-spacing:.18em; font-weight:700; font-size:.78rem; }
    .hero h1 { font-family:'Playfair Display', serif; font-size:3rem; line-height:1.03; margin:.35rem 0 .7rem; color:#fff; }
    .hero p { color:#cbd5e1; max-width:720px; font-size:1.03rem; margin:0; }
    .metric-card, .glass-card, .result-card {
        background: rgba(15,23,42,.76);
        border: 1px solid rgba(148,163,184,.17);
        border-radius: 22px;
        box-shadow: 0 16px 45px rgba(0,0,0,.18);
    }
    .metric-card { padding:18px 20px; min-height:108px; }
    .metric-label { color:#94a3b8; font-size:.76rem; text-transform:uppercase; letter-spacing:.12em; font-weight:700; }
    .metric-value { color:#fff; font-size:1.45rem; font-weight:800; margin-top:7px; }
    .glass-card { padding:22px; }
    .section-title { color:#f8fafc; font-size:1.28rem; font-weight:800; margin-bottom:4px; }
    .section-subtitle { color:#94a3b8; font-size:.9rem; margin-bottom:16px; }
    .result-card {
        padding:24px 26px;
        background: linear-gradient(135deg, rgba(30,64,175,.36), rgba(15,23,42,.84));
        border-color: rgba(96,165,250,.28);
    }
    .result-price { font-size:2.35rem; font-weight:800; color:#fff; margin:.25rem 0; }
    .result-caption { color:#bfdbfe; font-size:.9rem; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stNumberInput input {
        background-color: rgba(15,23,42,.86) !important;
        color:#f8fafc !important;
        border-color: rgba(148,163,184,.18) !important;
        border-radius:12px !important;
    }
    .stButton > button {
        width:100%; border:0; border-radius:14px; padding:.72rem 1rem;
        font-weight:800; color:#fff;
        background: linear-gradient(90deg,#2563eb,#7c3aed);
        box-shadow: 0 12px 28px rgba(37,99,235,.25);
        transition: all .2s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); filter:brightness(1.08); }
    .note {
        padding:14px 16px; border-radius:14px; color:#cbd5e1;
        background:rgba(30,41,59,.55); border:1px solid rgba(148,163,184,.12); font-size:.86rem;
    }
    hr { border-color:rgba(148,163,184,.12) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text())

@st.cache_data
def load_coefficients():
    return pd.read_csv(COEFS_PATH)

model = load_model()
df = load_data()
metrics = load_metrics()
coef_df = load_coefficients()

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine Learning • Linear Regression</div>
      <h1>HomeValue AI</h1>
      <p>Predict the median house price for a Texas housing market using a production-ready scikit-learn pipeline trained on real market data.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
for col, label, value in [
    (m1, "Model", "Linear Regression"),
    (m2, "R² Score", f"{metrics['R2']:.3f}"),
    (m3, "RMSE", f"${metrics['RMSE']:,.0f}"),
    (m4, "Training Rows", f"{metrics['train_rows']:,}"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.12, .88], gap="large")

cities = sorted(df["city"].dropna().unique().tolist())
num_defaults = {
    "year": int(df["year"].median()),
    "month": int(df["month"].median()),
    "sales": float(df["sales"].median()),
    "listings": float(df["listings"].median()),
    "inventory": float(df["inventory"].median()),
}

with left:
    st.markdown('<div class="section-title">Property Market Inputs</div><div class="section-subtitle">Adjust the market conditions below, then generate a prediction.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        city = st.selectbox("City / Market", cities, index=cities.index("Austin") if "Austin" in cities else 0)
        year = st.number_input("Year", min_value=int(df.year.min()), max_value=int(df.year.max()) + 10, value=num_defaults["year"], step=1)
        sales = st.number_input("Monthly Sales", min_value=0.0, value=round(num_defaults["sales"], 1), step=10.0)
    with c2:
        month = st.selectbox("Month", list(range(1, 13)), index=max(0, num_defaults["month"] - 1), format_func=lambda x: pd.Timestamp(2000, x, 1).strftime("%B"))
        listings = st.number_input("Active Listings", min_value=0.0, value=round(num_defaults["listings"], 1), step=50.0)
        inventory = st.number_input("Inventory (months)", min_value=0.0, value=round(num_defaults["inventory"], 1), step=0.1)

    predict_clicked = st.button("✨ Predict House Price", use_container_width=True)
    st.markdown('<div class="note">The model predicts the <b>median market house price</b>, not the sale price of a single property. Missing values in training data are handled automatically through imputation inside the pipeline.</div>', unsafe_allow_html=True)

with right:
    row = pd.DataFrame([{
        "city": city, "year": int(year), "month": int(month), "sales": float(sales),
        "listings": float(listings), "inventory": float(inventory)
    }])
    prediction = float(model.predict(row)[0])
    st.markdown('<div class="section-title">Prediction</div><div class="section-subtitle">Estimated median house price from the trained model.</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result-card"><div class="metric-label">Estimated Median Price</div><div class="result-price">${prediction:,.0f}</div><div class="result-caption">{city} • {pd.Timestamp(2000, int(month), 1).strftime("%B")} {int(year)}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    city_data = df[df.city == city].dropna(subset=["median"]).sort_values(["year", "month"]).copy()
    if not city_data.empty:
        city_data["period"] = pd.to_datetime(dict(year=city_data.year.astype(int), month=city_data.month.astype(int), day=1))
        st.caption(f"Historical median price trend — {city}")
        st.line_chart(city_data.set_index("period")["median"], height=270)

st.write("")
st.markdown('<div class="section-title">Model Explainability</div><div class="section-subtitle">Largest absolute Linear Regression coefficients. Numeric coefficients are based on standardized inputs; city coefficients are relative to the dropped reference city.</div>', unsafe_allow_html=True)
show_coef = coef_df.head(12).copy()
show_coef["feature"] = show_coef["feature"].str.replace("num__", "", regex=False).str.replace("cat__city_", "City: ", regex=False)
st.bar_chart(show_coef.set_index("feature")["coefficient"], height=340)

with st.sidebar:
    st.markdown("## 🏡 HomeValue AI")
    st.caption("House Price Prediction Project")
    st.divider()
    st.markdown("**Project requirements covered**")
    st.markdown("✓ Load real housing data\n\n✓ Clean & explore features\n\n✓ Feature selection\n\n✓ Train/test split\n\n✓ Linear Regression\n\n✓ RMSE + R² evaluation\n\n✓ Coefficient interpretation\n\n✓ Saved model\n\n✓ Example predictions\n\n✓ Stylish frontend")
    st.divider()
    st.caption("Built with Python • pandas • scikit-learn • Streamlit")
