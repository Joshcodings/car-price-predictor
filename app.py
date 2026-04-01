import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# ==========================================
# 1. Configuration & Styling
# ==========================================
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",          # 'centered' keeps it tight on mobile
    initial_sidebar_state="collapsed"  # Collapsed by default on mobile
)

# Comprehensive mobile-first CSS
st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* === GLOBAL === */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* === BACKGROUND === */
    .stApp {
        background: linear-gradient(135deg, #f0f4ff 0%, #fafafa 100%);
    }

    /* === BLOCK CONTAINER (controls max width & padding on mobile) === */
    .block-container {
        padding: 1.5rem 1rem 3rem 1rem !important;
        max-width: 860px !important;
    }

    /* === HERO HEADER === */
    .hero-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        border-radius: 20px;
        padding: 2rem 1.5rem;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.35);
    }
    .hero-header h1 {
        font-size: clamp(1.6rem, 5vw, 2.4rem);
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
        color: white !important;
    }
    .hero-header p {
        font-size: clamp(0.85rem, 2.5vw, 1rem);
        opacity: 0.88;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }

    /* === FORM CARD === */
    .form-card {
        background: white;
        border-radius: 16px;
        padding: 1.8rem 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
        margin-bottom: 1.5rem;
    }
    .section-label {
        font-size: 1rem;
        font-weight: 600;
        color: #1e293b;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }

    /* === INPUTS === */
    div[data-testid="stSelectbox"] > div,
    div[data-testid="stNumberInput"] > div {
        border-radius: 8px !important;
    }
    .stSelectbox select, .stNumberInput input {
        font-size: 1rem !important;
    }

    /* === SUBMIT BUTTON === */
    .stFormSubmitButton > button, .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        color: white !important;
        font-size: clamp(1rem, 3vw, 1.15rem) !important;
        font-weight: 600 !important;
        padding: 0.85rem 1.5rem !important;
        border-radius: 12px !important;
        border: none !important;
        width: 100% !important;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.45) !important;
        transition: all 0.2s ease !important;
        margin-top: 0.5rem !important;
    }
    .stFormSubmitButton > button:hover, .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 20px rgba(59, 130, 246, 0.55) !important;
    }

    /* === RESULT CARD === */
    .prediction-card {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        padding: clamp(1.2rem, 4vw, 2rem);
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.4);
        text-align: center;
        margin-top: 1.5rem;
        color: white;
        animation: slideUp 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    .price-label {
        font-size: clamp(0.85rem, 2.5vw, 1rem);
        opacity: 0.9;
        margin: 0 0 0.25rem 0;
        font-weight: 500;
    }
    .price-text {
        font-size: clamp(2.2rem, 8vw, 3.5rem);
        font-weight: 700;
        margin: 0.2rem 0;
        text-shadow: 0 2px 6px rgba(0,0,0,0.15);
        line-height: 1.1;
    }
    .price-sub {
        font-size: clamp(0.78rem, 2vw, 0.9rem);
        opacity: 0.82;
        margin-top: 0.4rem;
    }

    /* === SIDEBAR MOBILE FRIENDLY === */
    section[data-testid="stSidebar"] {
        background: #1e293b !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stInfo {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
    }

    /* === RADIO BUTTONS === */
    .stRadio > div {
        flex-direction: row !important;
        gap: 1rem !important;
    }

    /* === ANIMATIONS === */
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* === RESPONSIVE: Stack columns on small screens === */
    @media (max-width: 640px) {
        .form-card {
            padding: 1.2rem 1rem;
        }
        .hero-header {
            padding: 1.5rem 1rem;
            border-radius: 14px;
        }
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Load Compressed Model and Data
# ==========================================
@st.cache_resource
def load_model_and_columns():
    try:
        model = joblib.load('car_price_model.pkl.gz')
        with open('model_columns.json', 'r') as f:
            model_columns = json.load(f)
        return model, model_columns
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None, None

model, model_columns = load_model_and_columns()

if model is None or model_columns is None:
    st.error("Error loading model. Ensure 'car_price_model.pkl.gz' and 'model_columns.json' exist.")
    st.stop()

# Extract dropdown options dynamically from model columns
manufacturers  = sorted([c.replace("Manufacturer_", "") for c in model_columns if c.startswith("Manufacturer_")])
categories     = sorted([c.replace("Category_", "")     for c in model_columns if c.startswith("Category_")])
fuel_types     = sorted([c.replace("Fuel type_", "")    for c in model_columns if c.startswith("Fuel type_")])
gear_box_types = sorted([c.replace("Gear box type_", "") for c in model_columns if c.startswith("Gear box type_")])

# Handle reference (dropped) categories
if "Automatic"     not in gear_box_types: gear_box_types.insert(0, "Automatic")
if "CNG"           not in fuel_types:     fuel_types.insert(0, "CNG")
if "Cabriolet"     not in categories:     categories.insert(0, "Cabriolet")

wheel_col_names  = [c.replace("Wheel_", "") for c in model_columns if c.startswith("Wheel_")]
wheel_positions  = ["Left-hand drive", "Right-hand drive"] if "Left-hand drive" not in wheel_col_names else ["Right-hand drive", "Left-hand drive"]

# ==========================================
# 3. Sidebar
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3202/3202926.png", width=90)
    st.markdown("## 🚗 Car Price Predictor")
    st.info(
        "Enter your car's details on the main panel and click **Predict** "
        "to get an instant AI-powered market price estimate."
    )
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("- Powered by a trained **Random Forest** model")
    st.markdown("- Trained on thousands of real listings")
    st.markdown("- Returns price in **USD**")
    st.markdown("---")
    st.caption("✅ Deployed on Streamlit Community Cloud")

# ==========================================
# 4. Hero Header
# ==========================================
st.markdown("""
<div class="hero-header">
    <h1>🚗 Car Price Predictor</h1>
    <p>Get an instant AI-powered market price estimate for any vehicle</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 5. Input Form — 2-column layout (mobile stacks naturally)
# ==========================================
st.markdown('<div class="form-card">', unsafe_allow_html=True)
st.markdown('<p class="section-label">📋 Vehicle Details</p>', unsafe_allow_html=True)

with st.form("prediction_form"):
    # Row 1
    col1, col2 = st.columns(2)
    with col1:
        manufacturer = st.selectbox("Manufacturer", manufacturers, index=manufacturers.index("TOYOTA") if "TOYOTA" in manufacturers else 0)
    with col2:
        category = st.selectbox("Category", categories, index=categories.index("Sedan") if "Sedan" in categories else 0)

    # Row 2
    col3, col4 = st.columns(2)
    with col3:
        prod_year = st.number_input("Production Year", min_value=1990, max_value=2026, value=2015, step=1)
    with col4:
        fuel_type = st.selectbox("Fuel Type", fuel_types, index=fuel_types.index("Petrol") if "Petrol" in fuel_types else 0)

    # Row 3
    col5, col6 = st.columns(2)
    with col5:
        engine_volume = st.number_input("Engine Volume (L)", min_value=1.0, max_value=6.0, value=2.0, step=0.1, format="%.1f")
    with col6:
        cylinders = st.number_input("Cylinders", min_value=2, max_value=12, value=4, step=1)

    # Row 4
    col7, col8 = st.columns(2)
    with col7:
        mileage = st.number_input("Mileage (km)", min_value=0, value=100000, step=1000)
    with col8:
        airbags = st.number_input("Airbags", min_value=0, max_value=10, value=4, step=1)

    # Row 5
    col9, col10 = st.columns(2)
    with col9:
        gear_box_type = st.selectbox("Gear Box Type", gear_box_types)
    with col10:
        wheel_position = st.selectbox("Wheel Position", wheel_positions)

    # Full-width radio
    leather_interior = st.radio("Leather Interior", ["Yes", "No"], horizontal=True)

    # Submit
    submit_button = st.form_submit_button("🔮  Predict Market Price", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 6. Prediction Logic
# ==========================================
if submit_button:
    input_data = {
        "Prod. year":    prod_year,
        "Engine volume": engine_volume,
        "Mileage":       mileage,
        "Cylinders":     cylinders,
        "Airbags":       airbags,
    }

    for col_key, value in [
        (f"Manufacturer_{manufacturer}", 1),
        (f"Category_{category}",         1),
        (f"Fuel type_{fuel_type}",       1),
        (f"Gear box type_{gear_box_type}", 1),
        (f"Wheel_{wheel_position}",      1),
    ]:
        if col_key in model_columns:
            input_data[col_key] = value

    if leather_interior == "Yes" and "Leather interior_Yes" in model_columns:
        input_data["Leather interior_Yes"] = 1

    input_df = pd.DataFrame([input_data])
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model_columns]

    with st.spinner("Calculating estimated price..."):
        try:
            prediction = max(0, model.predict(input_df)[0])
            formatted  = f"${prediction:,.2f}"

            st.markdown(f"""
            <div class="prediction-card">
                <p class="price-label">Estimated Market Value</p>
                <p class="price-text">{formatted}</p>
                <p class="price-sub">
                    {prod_year} {manufacturer} &nbsp;•&nbsp; {mileage:,} km &nbsp;•&nbsp; {fuel_type}
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.balloons()

        except Exception as e:
            st.error(f"Prediction error: {e}")
