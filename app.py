import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------ File paths ------------------
MODEL_PATH = "model.pkl"
ENCODER_PATH = "encoder.pkl"
SCALER_PATH = "scaler.pkl"
DATA_PATH = "dataset/Spotify_data.xlsx"

# ------------------ Check files ------------------
for file_path in [MODEL_PATH, ENCODER_PATH, SCALER_PATH, DATA_PATH]:
    if not os.path.exists(file_path):
        st.error(f"File not found: {file_path}")
        st.stop()

# ------------------ Load artifacts ------------------
try:
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
    sample_df = pd.read_excel(DATA_PATH)
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# ------------------ Input form ------------------
st.header("Enter User Details")
user_input = {}

# Detect numeric and categorical columns
numeric_cols = sample_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = [col for col in sample_df.columns if col not in numeric_cols + ["UserID", "churn"]]

# Input for categorical columns
for i, col in enumerate(categorical_cols):
    options = list(encoder.categories_[i])
    user_input[col] = st.selectbox(f"{col}", options)

# Input for numeric columns
for col in numeric_cols:
    user_input[col] = st.number_input(f"{col}", value=0)

# ------------------ Prepare input ------------------
def prepare_input(user_input):
    df = pd.DataFrame([user_input])

    # Encode categorical columns
    X_cat = encoder.transform(df[categorical_cols])

    # Scale numeric columns
    X_num_scaled = scaler.transform(df[numeric_cols])

    # Concatenate
    X = np.hstack([X_cat, X_num_scaled])

    return X


# ------------------ Prediction ------------------
if st.button("Predict Churn"):
    try:
        input_for_model = prepare_input(user_input)
        pred = model.predict(input_for_model)[0]
        if pred == 1:
            st.error("❌ User is Likely to Churn!")
        else:
            st.success("✅ User is NOT likely to Churn!")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
