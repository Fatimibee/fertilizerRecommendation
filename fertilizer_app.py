import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Page Setup
st.set_page_config(
    page_title="AgriSmart Fertilizer Guide", 
    page_icon="🌱", 
    layout="wide"
)

# 2. Optimized Model Loading
@st.cache_resource
def load_model_data():
    # Load the dictionary or model file
    data = joblib.load('fertilizer_model_v1.pkl')
    # Extract the model and the feature list to ensure correct column ordering
    if isinstance(data, dict):
        return data['model'], data.get('features', ['Soilcolor_enc', 'label_enc', 'Ph', 'Rain_Category', 'Soil_Health_Index'])
    return data, ['Soilcolor_enc', 'label_enc', 'Ph', 'Rain_Category', 'Soil_Health_Index']

model, feature_names = load_model_data()

# 3. Label Mapping (Matches your Training Encoders)
soil_color_map = {'Black': 0, 'Red': 1, 'Brown': 2, 'Reddish': 3}
crop_map = {'Maize': 0, 'Wheat': 1, 'Rice': 2, 'Teff': 3, 'Barley': 4}
rain_map = {'Low': 0, 'Medium': 1, 'High': 2}

# 4. Sidebar Branding & Stats
with st.sidebar:
    st.title("🌱 AgriSmart v1.0")
    st.markdown("---")
    st.write("**Model Accuracy:**")
    st.success("Urea: 98.6% R²")
    st.success("DAP: 91.8% R²")
    st.info("Validation: Robust Generalization")

# 5. Main UI
st.title("Precision Fertilizer Recommendation System")
st.write("Input your specific soil and environmental conditions to get optimized nutrient rates.")
st.divider()

# 6. Input Form
with st.container():
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.subheader("Field Details")
        selected_crop = st.selectbox("Crop Type", list(crop_map.keys()))
        selected_soil = st.selectbox("Soil Color", list(soil_color_map.keys()))
        
    with c2:
        st.subheader("Environment")
        ph_val = st.slider("Soil pH Level", 0.0, 14.0, 6.5)
        selected_rain = st.select_slider("Rainfall Level", options=list(rain_map.keys()), value='Medium')
        
    with c3:
        st.subheader("Soil Health")
        health_index = st.slider("Health Score (0-100)", 0, 100, 50)
        st.caption("100 = Nutrient Rich | 0 = Highly Depleted")

# 7. Prediction Execution
if st.button("Calculate Recommendation", type="primary"):
    # Convert to DataFrame with column names to SILENCE the UserWarning
    input_df = pd.DataFrame([[
        soil_color_map[selected_soil],
        crop_map[selected_crop],
        ph_val,
        rain_map[selected_rain],
        health_index
    ]], columns=feature_names)
    
    # Get Raw Prediction
    prediction = model.predict(input_df)
    
    # Clean output: Ensure positive numbers and round to 1 decimal
    urea = max(0, round(prediction[0][0], 1))
    dap = max(0, round(prediction[0][1], 1))
    mop = max(0, round(prediction[0][2], 1))
    
    # 8. Result Display
    st.divider()
    st.header("📋 Fertilizer Application Plan")
    
    res_1, res_2, res_3 = st.columns(3)
    
    with res_1:
        st.metric(label="Urea (Nitrogen)", value=f"{urea} kg/ha")
        st.write("🌿 *Best for foliage growth.*")
        
    with res_2:
        st.metric(label="DAP (Phosphorus)", value=f"{dap} kg/ha")
        st.write("⚓ *Best for root development.*")
        
    with res_3:
        st.metric(label="MOP (Potassium)", value=f"{mop} kg/ha")
        st.write("🛡️ *Best for plant immunity.*")

    # Smart Recommendation Feedback
    if mop < 1.0:
        st.success("✅ Your soil has naturally sufficient Potassium (K). No MOP required!")
    
    st.warning("⚠️ **Farmer's Note:** Recommendations are based on predictive modeling. Adjust slightly based on local weather changes.")