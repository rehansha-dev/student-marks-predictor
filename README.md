# Student Score Predictor

A small ML-powered web app that predicts a student's exam score from their
study habits — hours studied, attendance, previous score, and sleep — using
a regression model trained with scikit-learn, served through a Flask
front end.

## How it works

1. **Data (`data/generate_data.py`)** — Generates a synthetic dataset of 500
   students. Each student's final score is built from a known weighted
   combination of the four features plus random noise, then clipped to a
   0–100 range (just like real exam scores).
2. **Training (`model/train_model.py`)** — Splits the data 80/20, trains a
   `LinearRegression` model and a `RandomForestRegressor`, evaluates both
   on the held-out test set (R² and MAE), and saves whichever model performs
   better to `model/model.pkl`.
   - In this run, Linear Regression won with **R² ≈ 0.82, MAE ≈ 4.85**, and
     its learned coefficients came out close to the actual weights used to
     generate the data — a good sanity check that the model is recovering a
     real underlying relationship, not overfitting noise.
3. **App (`app.py`)** — Loads the saved model and serves a form. On submit,
   it builds a feature row, predicts a score, clamps it to 0–100, and maps
   it to a letter grade.

## Running locally

```bash
pip install -r requirements.txt

# (data/student_data.csv and model/model.pkl are already included,
#  but you can regenerate both from scratch if you want)
python3 data/generate_data.py
python3 model/train_model.py

python3 app.py
```

Then open `http://localhost:5000`.

## Deploying (e.g. on Render)

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`

## Project structure

```
student-score-predictor/
├── app.py                  # Flask app
├── requirements.txt
├── data/
│   ├── generate_data.py    # synthetic dataset generator
│   └── student_data.csv    # generated dataset
├── model/
│   ├── train_model.py      # trains + compares models, saves model.pkl
│   ├── model.pkl           # trained model + metadata
│   └── metrics.json        # test-set metrics for both candidate models
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Possible extensions

- Swap the synthetic dataset for a real one and retrain.
- Add feature scaling and compare against a regularized model (Ridge/Lasso).
- Add a confidence interval or prediction range instead of a single number.
- Log submitted inputs (with consent) to see how predictions perform over time.
