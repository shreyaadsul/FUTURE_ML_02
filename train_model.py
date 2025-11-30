import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from data_prep import load_data, create_churn_target, preprocess_data

MODEL_PATH = "model.pkl"

df = load_data()
df = create_churn_target(df)

X, y = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, class_weight="balanced")
model.fit(X_train, y_train)

abs_model_path = os.path.join(os.getcwd(), MODEL_PATH)
print(f"Saving model to absolute path: {abs_model_path}")
joblib.dump(model, abs_model_path)

print("Training completed.")
print("Model saved to:", abs_model_path)
