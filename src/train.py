from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
RESULTS = ROOT / "results"

FEATURES = ["city", "year", "month", "sales", "listings", "inventory"]
TARGET = "median"
NUMERIC = ["year", "month", "sales", "listings", "inventory"]
CATEGORICAL = ["city"]


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC),
        ("cat", categorical_pipeline, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])


def main():
    RESULTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    model_df = df[FEATURES + [TARGET]].dropna(subset=[TARGET]).copy()
    X, y = model_df[FEATURES], model_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "R2": float(r2_score(y_test, predictions)),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "dataset_rows": len(df),
        "model_rows": len(model_df),
    }
    joblib.dump(model, MODEL_PATH)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    examples = X_test.head(12).copy()
    examples["actual_median_price"] = y_test.head(12).values
    examples["predicted_median_price"] = predictions[:12]
    examples.to_csv(RESULTS / "example_predictions.csv", index=False)

    names = model.named_steps["preprocessor"].get_feature_names_out()
    coefs = model.named_steps["regressor"].coef_
    pd.DataFrame({"feature": names, "coefficient": coefs}) \
      .sort_values("coefficient", key=lambda s: s.abs(), ascending=False) \
      .to_csv(RESULTS / "coefficients.csv", index=False)

    print("Training complete")
    print(f"RMSE: ${metrics['RMSE']:,.2f}")
    print(f"MAE:  ${metrics['MAE']:,.2f}")
    print(f"R²:   {metrics['R2']:.4f}")
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
