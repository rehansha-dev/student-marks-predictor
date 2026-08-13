"""
app.py

Flask web app for the Student Score Predictor.
Loads the trained model from model/model.pkl and serves a form where
a user enters study habits and gets back a predicted exam score.
"""

from flask import Flask, render_template, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.pkl")
bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
FEATURES = bundle["features"]
MODEL_NAME = bundle["model_name"]
METRICS = bundle["metrics"]

FIELD_META = {
    "hours_studied": {"label": "Hours studied per day", "min": 0, "max": 12, "step": 0.5},
    "attendance_percent": {"label": "Attendance (%)", "min": 0, "max": 100, "step": 1},
    "previous_score": {"label": "Previous exam score", "min": 0, "max": 100, "step": 1},
    "sleep_hours": {"label": "Average sleep (hours/night)", "min": 0, "max": 12, "step": 0.5},
}


def grade_letter(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    letter = None
    submitted_values = {}
    error = None

    if request.method == "POST":
        try:
            values = {}
            for feat in FEATURES:
                raw = request.form.get(feat, "")
                val = float(raw)
                submitted_values[feat] = val
                values[feat] = val

            row = pd.DataFrame([values], columns=FEATURES)
            pred = MODEL.predict(row)[0]
            pred = max(0, min(100, pred))  # clamp to a valid score range
            prediction = round(pred, 1)
            letter = grade_letter(prediction)
        except (TypeError, ValueError):
            error = "Please enter a valid number for every field."

    return render_template(
        "index.html",
        fields=FEATURES,
        field_meta=FIELD_META,
        prediction=prediction,
        letter=letter,
        submitted_values=submitted_values,
        error=error,
        model_name=MODEL_NAME,
        metrics=METRICS,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
