"""
generate_data.py

Creates a synthetic dataset of student study habits and exam scores.

Why synthetic instead of a downloaded Kaggle CSV?
- No external dependency / no risk of a broken or mislabeled source.
- We control (and can explain) exactly how each feature relates to the
  target, which makes the whole pipeline honest to describe in an interview
  or hackathon demo: "I generated data with a known underlying relationship,
  added realistic noise, then trained a model to recover that relationship."

Features:
    hours_studied        - average hours studied per day (0.5 - 10)
    attendance_percent    - class attendance percentage (50 - 100)
    previous_score        - score on the last exam (30 - 100)
    sleep_hours            - average hours of sleep per night (4 - 9)

Target:
    final_score - exam score (0 - 100), capped realistically at 100
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_STUDENTS = 500

def generate_dataset(n=N_STUDENTS, seed=RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    hours_studied = rng.uniform(0.5, 10, n)
    attendance_percent = rng.uniform(50, 100, n)
    previous_score = rng.uniform(30, 100, n)
    sleep_hours = rng.uniform(4, 9, n)

    noise = rng.normal(loc=0, scale=6, size=n)

    final_score = (
        10
        + 3.5 * hours_studied
        + 0.30 * attendance_percent
        + 0.35 * previous_score
        + 0.80 * sleep_hours
        + noise
    )

    # Real exam scores can't go below 0 or above 100
    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame({
        "hours_studied": hours_studied.round(2),
        "attendance_percent": attendance_percent.round(1),
        "previous_score": previous_score.round(1),
        "sleep_hours": sleep_hours.round(2),
        "final_score": final_score.round(1),
    })
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "data/student_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df.describe())
