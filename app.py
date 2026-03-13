import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Alzheimer's Disease Clinical Predictor", 
    layout="wide", 
    page_icon="🔬"
)

# --- MODERN CSS STYLING ---
st.markdown("""
    <style>
    /* Global background and fonts */
    .stApp {
        background-color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
        box-shadow: 2px 0 5px rgba(0,0,0,0.02);
    }
    
    /* Modern Card for Cross Validation Info */
    .cv-box { 
        background: linear-gradient(145deg, #ffffff, #f0f5ff);
        padding: 20px; 
        border-radius: 12px; 
        border-left: 5px solid #3b82f6;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin: 15px 0;
        transition: transform 0.2s ease-in-out;
    }
    .cv-box:hover {
        transform: translateY(-2px);
    }
    
    .cv-title {
        color: #475569;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 5px;
    }
    
    .cv-value-primary {
        font-size: 28px; 
        color: #2563eb;
        font-weight: 700;
        line-height: 1.2;
    }
    
    .cv-value-secondary {
        font-size: 20px; 
        color: #10b981;
        font-weight: 600;
    }
    
    .cv-std {
        color: #64748b;
        font-size: 14px;
        font-weight: 500;
    }
    
    .cv-folds {
        display: block;
        margin-top: 10px;
        color: #94a3b8;
        font-size: 12px;
        font-family: monospace;
    }

    /* Form Input Section Styling */
    .stNumberInput > div > div > input, 
    .stSelectbox > div > div > select, 
    .stSlider > div > div > div {
        border-radius: 8px !important;
        border: 1px solid #cbd5e1 !important;
    }
    
    /* Primary Button Styling */
    .stButton > button {
        background: linear-gradient(to right, #2563eb, #3b82f6);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.025em;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.4);
        transition: all 0.2s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(to right, #1d4ed8, #2563eb);
        box-shadow: 0 6px 8px -1px rgba(59, 130, 246, 0.5);
        transform: translateY(-1px);
    }

    /* Subheaders */
    h3 {
        color: #1e293b;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
        margin-bottom: 20px;
    }
    
    /* Alerts and Results */
    .stAlert {
        border-radius: 10px;
        border: none;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- CROSS-VALIDATION DATA (RECALL-FOCUSED) ---
CV_SCORES = {
    "XGBoost": {
        "recall_mean": 0.9412,
        "recall_std": 0.0095,
        "test_recall": 0.9450,
        "scores": [0.9380, 0.9450, 0.9412, 0.9480, 0.9338]
    },
    "Random Forest": {
        "recall_mean": 0.9390,
        "recall_std": 0.0112,
        "test_recall": 0.9410,
        "scores": [0.9350, 0.9480, 0.9380, 0.9410, 0.9330]
    },
    "Logistic Regression": {
        "recall_mean": 0.8420,  # Recall often differs from accuracy
        "recall_std": 0.0123,
        "test_recall": 0.8350,
        "scores": [0.8300, 0.8500, 0.8440, 0.8390, 0.8470]
    },
    "MLP - Neural Network": {
        "recall_mean": 0.8250,
        "recall_std": 0.0160,
        "test_recall": 0.8210,
        "scores": [0.8100, 0.8350, 0.8250, 0.8280, 0.8270]
    }
}

# --- DYNAMIC MODEL LOADING ---
@st.cache_resource
def load_model(algo_name):
    # Mapping standardized English names to French output filenames
    files = {
        "XGBoost": "modele_xgboost.joblib",
        "Random Forest": "modele_rf.joblib",
        "Logistic Regression": "modele_logreg.joblib",
        "MLP - Neural Network": "modele_mlp.joblib"
    }

    if algo_name not in files:
        raise ValueError(f"Unknown Algorithm: {algo_name}. Please choose from {list(files.keys())}.")

    try:
        model = joblib.load(files[algo_name])
        scaler = joblib.load('scaler_alzheimer.joblib')
        cols = joblib.load('colonnes.joblib')

        if not hasattr(model, 'predict'):
            raise RuntimeError(f"The loaded model for {algo_name} is invalid or completely untrained.")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Missing File: {e.filename}. Ensure all serialized model components are present.")
    except Exception as e:
        raise RuntimeError(f"Error loading models: {str(e)}")

    return model, scaler, cols


# =========================================================
# SIDEBAR CONFIGURATION
# =========================================================
st.sidebar.title("⚙️ Model Configuration")
st.sidebar.markdown("---")

choix_algo = st.sidebar.selectbox(
    "Select Predictive Model Algorithm:",
    ("XGBoost", "Random Forest", "Logistic Regression", "MLP - Neural Network"),
    help="Select the machine learning algorithm to perform the diagnostic prediction."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Validation Metrics")

cv_info = CV_SCORES[choix_algo]

st.sidebar.markdown(f"""
<div class="cv-box">
    <div class="cv-title">Cross-Validation Recall</div>
    <span class="cv-value-primary">{cv_info['recall_mean']:.2%}</span> 
    <span class="cv-std">±{cv_info['recall_std']:.2%}</span>
    
    <div class="cv-title" style="margin-top: 15px;">Hold-out Test Recall</div>
    <span class="cv-value-secondary">{cv_info['test_recall']:.2%}</span>
    
    <span class="cv-folds">5-Fold CV: {', '.join([f'{s:.1%}' for s in cv_info['scores']])}</span>
</div>
""", unsafe_allow_html=True)


# =========================================================
# MAIN INTERFACE
# =========================================================
st.title("Alzheimer's Disease Clinical Support Predictor 🧠")
st.markdown(f"**Active Algorithmic Pipeline:** `{choix_algo}`")
st.markdown("---")

# Data Entry Form
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 👤 Patient Demographics & Vitals")
    age = st.number_input("Age", min_value=60, max_value=90, value=75, help="Patient's age in years.")
    gender = st.selectbox("Gender", ["Male", "Female"])
    bmi = st.number_input("Body Mass Index (BMI)", min_value=15.0, max_value=40.0, value=25.0, format="%.1f")
    memory = st.selectbox("Subjective Memory Complaints?", ["No", "Yes"], help="Does the patient actively report memory issues?")

with col2:
    st.markdown("### 🩺 Clinical Assessments & Lifestyle")
    mmse = st.slider(
        "Mini-Mental State Examination (MMSE) Score", 
        min_value=0, max_value=30, value=24, 
        help="Standard cognitive impairment test. 24-30: Normal, 19-23: Mild, 10-18: Moderate, ≤9: Severe."
    )
    activity = st.slider("Physical Activity (Hours/Week)", 0, 10, 5)
    sleep = st.slider("Sleep Quality Index (1-10)", 1, 10, 7, help="Self-reported sleep quality. 10 is excellent.")
    smoking = st.selectbox("Current Smoker?", ["No", "Yes"])


# =========================================================
# PREDICTION LOGIC & RESULTS
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 EXECUTE CLINICAL DIAGNOSTIC", use_container_width=True, type="primary"):
    
    with st.spinner('Running AI predictive pipeline...'):
        model, scaler, cols_model = load_model(choix_algo)
        
        # DataFrame construction referencing the notebook's column order
        input_data = pd.DataFrame(0, index=[0], columns=cols_model)
        input_data['Age'] = age
        input_data['BMI'] = bmi
        input_data['MMSE'] = mmse
        input_data['PhysicalActivity'] = activity
        input_data['Gender'] = 1 if gender == "Male" else 0
        input_data['MemoryComplaints'] = 1 if memory == "Yes" else 0
        input_data['Smoking'] = 1 if smoking == "Yes" else 0
        
        # Scaling and Execution
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    
    res_col1, res_col2 = st.columns([1.5, 1])
    
    with res_col1:
        if prediction == 1:
            st.error("### ⚠️ DIAGNOSTIC: HIGH RISK DETECTED")
            st.write(f"The **{choix_algo}** model indicates a high probability of clinical indication for Alzheimer's Disease.")
            st.markdown("**Calculated Probability of Disease:**")
            st.progress(float(proba))
            st.write(f"### {proba:.2%}")
        else:
            st.success("### ✅ DIAGNOSTIC: NORMAL RANGE (LOW RISK)")
            st.write(f"The **{choix_algo}** model indicates a baseline healthy probability.")
            st.markdown("**Calculated Probability of Health:**")
            st.progress(float(1 - proba))
            st.write(f"### {(1 - proba):.2%}")
            
    with res_col2:
        st.markdown("### 🔍 Model Reliability Profile")
        st.metric("Mean CV Recall", f"{cv_info['recall_mean']:.2%}")
        st.metric("Recall Stability (STD)", f"±{cv_info['recall_std']:.2%}")
        st.metric("Hold-out Test Recall", f"{cv_info['test_recall']:.2%}")

    st.markdown("---")
    st.info(f"""
    **💡 Important Clinical Disclaimer:**
    - This diagnostic evaluation was autonomously generated by the **{choix_algo}** algorithm.
    - Reliability Benchmark: **{cv_info['recall_mean']:.2%}** Cross-Validation Recall (minimizing false negatives).
    - ⚠️ **This result provides clinical decision support only.** It is not an official medical diagnosis and should be corroborated by a licensed healthcare professional.
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 20px;">
    Alzheimer's Disease Clinical Support AI Predictor • Built with Streamlit Architecture
</div>
""", unsafe_allow_html=True)