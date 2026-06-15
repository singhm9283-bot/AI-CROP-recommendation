import streamlit as st
import joblib
import numpy as np

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI Based Crop Recommendation System",
    page_icon="🌱",
    layout="wide"
)

# -------------------------------
# LOAD MODEL & ENCODER
# -------------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>

.title {
    text-align: center;
    color: #2E8B57;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}

.result-box {
    background-color: #d4edda;
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    font-size: 28px;
    color: #155724;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.markdown(
    '<p class="title">🌱 AI Crop Recommendation System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Smart Agriculture using Machine Learning</p>',
    unsafe_allow_html=True
)

st.divider()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("📌 Project Information")

st.sidebar.markdown("""
### Features

✅ AI-Based Crop Prediction

✅ Soil Analysis

✅ Weather-Based Recommendation

✅ Fast & Accurate Results

### Developed By
  MUSKAN SINGH
""")

# -------------------------------
# INPUT SECTION
# -------------------------------
st.subheader("📊 Enter Soil & Weather Parameters")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", min_value=0.0)
    P = st.number_input("Phosphorus (P)", min_value=0.0)
    K = st.number_input("Potassium (K)", min_value=0.0)
    temperature = st.number_input("Temperature (°C)", min_value=0.0)

with col2:
    humidity = st.number_input("Humidity (%)", min_value=0.0)
    ph = st.number_input("pH Value", min_value=0.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0)

st.divider()

# -------------------------------
# PREDICTION BUTTON
# -------------------------------
if st.button("🌾 Recommend Crop", use_container_width=True):

    input_data = np.array([
        [
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]
    ])
    input_data = scaler.transform(input_data)

    # Model Prediction
    prediction = model.predict(input_data)

    # Convert encoded value back to crop name
    crop_name = encoder.inverse_transform(
        prediction.reshape(-1, 1)
    )

    crop_name = crop_name[0][0]

    st.markdown(
        f"""
        <div class="result-box">
        🌾 Recommended Crop: {crop_name.upper()}
        </div>
        """,
        unsafe_allow_html=True
    )

# -------------------------------
# FOOTER
# -------------------------------
st.divider()

st.markdown(
    "<center>© 2026 AI Crop Recommendation System | Final Year Project</center>",
    unsafe_allow_html=True
)