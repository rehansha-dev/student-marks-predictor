"""
train_model.py

Trains two regression models on the student dataset, compares them,
and saves the better-performing one (plus feature order metadata) to
model/model.pkl for the Flask app to load.
"""

import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

FEATURES = ["hours_studied", "attendance_percent", "previous_score", "sleep_hours"]
TARGET = "final_score"


def load_data(path="data/student_data.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "r2": round(r2_score(y_test, preds), 4),
        "mae": round(mean_absolute_error(y_test, preds), 2),
    }


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = evaluate(model, X_test, y_test)
        print(f"{name}: {results[name]}")

    # Pick the model with the higher R^2 on the held-out test set
    best_name = max(results, key=lambda k: results[k]["r2"])
    best_model = fitted[best_name]
    print(f"\nSelected model: {best_name} ({results[best_name]})")

    if best_name == "linear_regression":
        coefs = dict(zip(FEATURES, best_model.coef_.round(3).tolist()))
        print("Learned coefficients:", coefs)

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "features": FEATURES,
            "metrics": results[best_name],
        },
        "model/model.pkl",
    )

    with open("model/metrics.json", "w") as f:
        json.dump({"selected_model": best_name, "results": results}, f, indent=2)

    print("\nSaved model -> model/model.pkl")


if __name__ == "__main__":
    main()
