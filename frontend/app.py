# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib style
plt.style.use('seaborn-v0_8')

# Set page configuration
st.set_page_config(
    page_title="Sri Lanka Water Quality Predictor",
    page_icon="💧",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e8b57;
        margin-bottom: 1rem;
    }
    .safe {
        color: #2e8b57;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .unsafe {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">💧 Sri Lanka Dry Zone Water Quality Predictor</h1>', unsafe_allow_html=True)
st.markdown("""
This system predicts whether groundwater in Sri Lanka's dry zone is safe for drinking based on 7 key parameters.
Enter water quality parameters below to get a prediction.
""")

# Load model files
@st.cache_resource
def load_model_files():
    """Load the trained model, scaler, and feature names"""
    try:
        model = joblib.load("../model_files/water_quality_model.pkl")
        scaler = joblib.load("../model_files/scaler.pkl")
        feature_names = joblib.load("../model_files/feature_names.pkl")
        
        return {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names,
            'loaded': True
        }
    except Exception as e:
        st.error(f"Error loading model files: {str(e)}")
        return {'loaded': False}

# Function to prepare sample for prediction
def prepare_sample_for_prediction(sample_dict, training_cols, scaler_obj):
    """Prepare sample data to match training format"""
    sample_df = pd.DataFrame([sample_dict])
    sample_encoded = pd.get_dummies(sample_df, drop_first=True)
    
    for col in training_cols:
        if col not in sample_encoded.columns:
            sample_encoded[col] = 0
    
    sample_encoded = sample_encoded[training_cols]
    sample_scaled = scaler_obj.transform(sample_encoded)
    
    return sample_scaled

# Function to check parameter safety
def check_parameter_safety(sample):
    """Check which parameters are unsafe"""
    unsafe_params = []
    
    # Check each parameter
    if sample['pH'] < 6.5 or sample['pH'] > 8.5:
        unsafe_params.append(f"pH ({sample['pH']})")
    
    if sample['EC'] > 2000:
        unsafe_params.append(f"EC ({sample['EC']} μS/cm)")
    
    if sample['fluoride'] > 1.5:
        unsafe_params.append(f"Fluoride ({sample['fluoride']} mg/L)")
    
    if sample['nitrate'] > 50:
        unsafe_params.append(f"Nitrate ({sample['nitrate']} mg/L)")
    
    if sample['arsenic'] > 0.01:
        unsafe_params.append(f"Arsenic ({sample['arsenic']} mg/L)")
    
    if sample['lead'] > 0.01:
        unsafe_params.append(f"Lead ({sample['lead']} mg/L)")
    
    if sample['iron'] > 0.3:
        unsafe_params.append(f"Iron ({sample['iron']} mg/L)")
    
    return unsafe_params

# Main app - Single Prediction Only
st.markdown('<h2 class="sub-header">🧪 Single Water Sample Analysis</h2>', unsafe_allow_html=True)

# Load model files
model_data = load_model_files()

if not model_data['loaded']:
    st.error("Please ensure model files are in the 'model_files' folder:")
    st.code("""
    model_files/
    ├── water_quality_model.pkl
    ├── scaler.pkl
    └── feature_names.pkl
    """)
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Water Source Information")
    district = st.selectbox(
        "District",
        ["Anuradhapura", "Polonnaruwa", "Vavuniya", "Trincomalee", "Batticaloa"],
        index=2
    )
    season = st.selectbox(
        "Season",
        ["Dry", "Monsoon", "Post-Monsoon"],
        index=0
    )
    land_use = st.selectbox(
        "Land Use",
        ["Agriculture", "Residential", "Forest"],
        index=0
    )
    
    st.markdown("### Location Details")
    distance_to_coast = st.slider("Distance to Coast (km)", 10.0, 100.0, 35.0, 0.1)
    well_depth = st.slider("Well Depth (m)", 5.0, 50.0, 20.0, 0.1)
    population_density = st.slider("Population Density (people/sq km)", 50.0, 500.0, 200.0, 1.0)

with col2:
    st.markdown("### Water Quality Parameters")
    
    # Create tabs for different parameter groups
    tab1, tab2 = st.tabs(["Basic Parameters", "Heavy Metals & Others"])
    
    with tab1:
        pH = st.slider("pH Level", 5.0, 9.0, 7.2, 0.1)
        EC = st.number_input("Electrical Conductivity (μS/cm)", 0.0, 3000.0, 1500.0, 10.0)
        fluoride = st.number_input("Fluoride (mg/L)", 0.0, 3.0, 1.0, 0.1)
        nitrate = st.number_input("Nitrate (mg/L)", 0.0, 100.0, 40.0, 1.0)
        TDS = st.number_input("Total Dissolved Solids (mg/L)", 0.0, 2000.0, 650.0, 10.0)
        hardness = st.number_input("Hardness (mg/L)", 0.0, 800.0, 280.0, 10.0)
        iron = st.number_input("Iron (mg/L)", 0.0, 1.5, 0.2, 0.05)
        chloride = st.number_input("Chloride (mg/L)", 0.0, 600.0, 210.0, 10.0)
    
    with tab2:
        arsenic = st.number_input("Arsenic (mg/L)", 0.0, 0.03, 0.005, 0.001)
        lead = st.number_input("Lead (mg/L)", 0.0, 0.02, 0.005, 0.001)

# Quick safety check
st.markdown("### ⚡ Quick Safety Check")
sample_check = {
    'pH': pH, 'EC': EC, 'fluoride': fluoride, 'nitrate': nitrate,
    'arsenic': arsenic, 'lead': lead, 'iron': iron
}
unsafe_params = check_parameter_safety(sample_check)

if unsafe_params:
    st.warning(f"⚠️ **Parameters exceeding safe limits:** {', '.join(unsafe_params[:3])}")
    if len(unsafe_params) > 3:
        st.caption(f"And {len(unsafe_params)-3} more parameters...")
else:
    st.success("✅ All parameters are within safe limits")

# Predict button
if st.button("🔍 Predict Water Safety", type="primary", use_container_width=True):
    # Create sample dictionary
    sample = {
        'district': district,
        'season': season,
        'land_use': land_use,
        'pH': pH,
        'EC': EC,
        'fluoride': fluoride,
        'nitrate': nitrate,
        'TDS': TDS,
        'hardness': hardness,
        'iron': iron,
        'chloride': chloride,
        'arsenic': arsenic,
        'lead': lead,
        'distance_to_coast': distance_to_coast,
        'well_depth': well_depth,
        'population_density': population_density
    }
    
    # Prepare and predict
    sample_scaled = prepare_sample_for_prediction(
        sample, 
        model_data['feature_names'], 
        model_data['scaler']
    )
    prediction = model_data['model'].predict(sample_scaled)[0]
    probability = model_data['model'].predict_proba(sample_scaled)[0]
    
    # Display results
    st.markdown("---")
    st.markdown("## 📊 Prediction Results")
    
    if prediction == 0:
        st.success("### ✅ SAFE FOR DRINKING")
        st.markdown(f'<p class="safe">Confidence: {probability[0]*100:.1f}%</p>', unsafe_allow_html=True)
    else:
        st.error("### ⚠️ NOT SAFE FOR DRINKING")
        st.markdown(f'<p class="unsafe">Confidence: {probability[1]*100:.1f}%</p>', unsafe_allow_html=True)
    
    # Show unsafe parameters if any
    if unsafe_params:
        st.warning(f"**Unsafe parameters:** {', '.join(unsafe_params)}")
    
    # Show safety thresholds
    st.markdown("### Safety Thresholds")
    thresholds_df = pd.DataFrame({
        'Parameter': ['pH', 'EC', 'Fluoride', 'Nitrate', 'Arsenic', 'Lead', 'Iron'],
        'Safe Range/Threshold': ['6.5-8.5', '≤2000 μS/cm', '≤1.5 mg/L', '≤50 mg/L', 
                                '≤0.01 mg/L', '≤0.01 mg/L', '≤0.3 mg/L'],
        'Your Value': [pH, f"{EC} μS/cm", f"{fluoride} mg/L", f"{nitrate} mg/L", 
                      f"{arsenic} mg/L", f"{lead} mg/L", f"{iron} mg/L"]
    })
    st.table(thresholds_df)
    