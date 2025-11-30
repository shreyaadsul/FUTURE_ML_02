import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
# Remove import from config for paths and define directly to avoid ImportError
DATA_PATH = "dataset/Spotify_data.xlsx"
ENCODER_PATH = "encoder.pkl"
SCALER_PATH = "scaler.pkl"

def load_data():
    df = pd.read_excel(DATA_PATH)
    return df

def create_churn_target(df):

    df["churn_risk"] = np.where(
        (df["spotify_subscription_plan"].str.lower() == "free") &
        (df["premium_sub_willingness"].str.lower() == "no"),
        1, 0
    )
    return df

def preprocess_data(df):

    target = "churn_risk"

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    if target in categorical_cols:
        categorical_cols.remove(target)

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)

    X = df[categorical_cols + numeric_cols]
    y = df[target]

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat = encoder.fit_transform(X[categorical_cols])

    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[numeric_cols])

    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)

    X_processed = np.hstack([X_cat, X_num])

    return X_processed, y

if __name__ == "__main__":
    df = load_data()
    df = create_churn_target(df)
    X, y = preprocess_data(df)
    print("Data preprocessing completed.")
