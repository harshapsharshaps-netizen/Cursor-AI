"""
Machine learning pipeline for student placement prediction.
Loads data, preprocesses, trains a classifier, and persists model + preprocessor.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Paths
DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"
DATA_PATH = DATA_DIR / "student_placement.csv"
MODEL_PATH = MODEL_DIR / "placement_model.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

# Feature columns
NUMERIC_FEATURES = ["cgpa", "ssc_percentage", "hsc_percentage", "internships", "projects"]
CATEGORICAL_FEATURES = ["specialization", "gender", "work_experience"]
TARGET = "placed"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load student placement dataset."""
    df = pd.read_csv(path)
    return df


def build_preprocessor():
    """Build column transformer for numeric (scale) and categorical (one-hot) features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",
    )
    return preprocessor


def train_pipeline(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Train the full pipeline: preprocess + RandomForest.
    Returns fitted pipeline, X_test, y_test for optional evaluation.
    """
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor()
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("Train/test split evaluation:")
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=["Not Placed", "Placed"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return pipeline, X_test, y_test


def save_pipeline(pipeline: Pipeline):
    """Save fitted pipeline (includes preprocessor + model) to disk."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


def load_pipeline():
    """Load fitted pipeline from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_pipeline() and save_pipeline() first."
        )
    return joblib.load(MODEL_PATH)


def run_full_pipeline():
    """Load data, train, evaluate, and save the pipeline."""
    df = load_data()
    print(f"Loaded {len(df)} samples.")
    pipeline, X_test, y_test = train_pipeline(df)
    save_pipeline(pipeline)
    return pipeline


if __name__ == "__main__":
    run_full_pipeline()
