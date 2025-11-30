import joblib
import pandas as pd
import numpy as np
from config import MODEL_PATH, ENCODER_PATH, SCALER_PATH

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)

def predict_single(input_dict):
    df = pd.DataFrame([input_dict])

    categorical_cols = encoder.feature_names_in_
    numeric_cols = scaler.feature_names_in_

    X_cat = encoder.transform(df[categorical_cols])
    X_num = scaler.transform(df[numeric_cols])

    X = np.hstack([X_cat, X_num])

    pred = model.predict(X)[0]
    return "Will Churn" if pred == 1 else "Will Not Churn"


