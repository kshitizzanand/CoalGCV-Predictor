import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GroupKFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "processed" / "coal_gcv_clean.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

FEATURES = [
    "moisture",
    "ash",
    "volatile_matter",
    "fixed_carbon",
    "fuel_ratio",
    "ash_moisture_ratio",
    "vm_combustible",
]
TARGET = "gcv_mj_kg"


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE (MJ/kg)": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE (MJ/kg)": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE (%)": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def goutal_empirical_gcv(df: pd.DataFrame) -> np.ndarray:
    """Classic Goutal formula (kcal/kg -> MJ/kg) using volatile matter on dry-ash-free basis."""
    daf_denom = (100.0 - df["moisture"] - df["ash"]).replace(0, np.nan)
    vm_daf = ((df["volatile_matter"] / daf_denom) * 100.0).clip(5, 40)
    # Approximate Goutal 'a' coefficient interpolation across VM_daf
    a_coeff = np.interp(vm_daf, [5, 10, 15, 20, 25, 30, 35, 40], [145, 130, 117, 109, 103, 98, 94, 80])
    gcv_kcal = 82.0 * df["fixed_carbon"] + a_coeff * df["volatile_matter"]
    return (gcv_kcal * 0.004184).to_numpy()


def run_training_pipeline():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    # 80/20 Stratified split by coal rank
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.20, random_state=42, stratify=df["rank_clean"]
    )
    groups_train = df.loc[idx_train, "basin"]

    models = {
        "OLS Linear Regression": Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "Lasso Regression": Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=0.01, max_iter=5000))]),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
        ),
    }

    gkf = GroupKFold(n_splits=5)
    results = []

    # 1. Empirical Goutal benchmark on test set
    goutal_preds = goutal_empirical_gcv(df.loc[idx_test])
    goutal_scores = eval_metrics(y_test, goutal_preds)
    results.append({"Model": "Goutal Formula (Empirical)", "CV_RMSE": np.nan, "CV_R2": np.nan, **goutal_scores})

    # 2. Evaluate baseline & tree models
    fitted_models = {}
    for name, model in models.items():
        cv = cross_validate(
            model, X_train, y_train, cv=gkf, groups=groups_train,
            scoring=("neg_root_mean_squared_error", "r2"), n_jobs=-1
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        test_scores = eval_metrics(y_test, preds)
        results.append({
            "Model": name,
            "CV_RMSE": float(-cv["test_neg_root_mean_squared_error"].mean()),
            "CV_R2": float(cv["test_r2"].mean()),
            **test_scores,
        })
        fitted_models[name] = model

    # 3. Light hyperparameter tuning for best tree model (XGBoost)
    param_dist = {
        "n_estimators": [200, 300, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.08],
        "subsample": [0.75, 0.85, 1.0],
        "colsample_bytree": [0.75, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    search = RandomizedSearchCV(
        XGBRegressor(random_state=42),
        param_distributions=param_dist,
        n_iter=40,
        cv=gkf,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train, groups=groups_train)
    best_xgb = search.best_estimator_
    tuned_preds = best_xgb.predict(X_test)
    results.append({
        "Model": "XGBoost (Tuned)",
        "CV_RMSE": float(-search.best_score_),
        "CV_R2": np.nan,
        **eval_metrics(y_test, tuned_preds),
    })
    fitted_models["XGBoost (Tuned)"] = best_xgb

    results_df = pd.DataFrame(results).sort_values("RMSE (MJ/kg)")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Save best overall ML model + split indices for evaluation/SHAP
    best_ml_name = results_df[results_df["Model"] != "Goutal Formula (Empirical)"].iloc[0]["Model"]
    artifact = {
        "model": fitted_models[best_ml_name],
        "model_name": best_ml_name,
        "features": FEATURES,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_meta": df.loc[idx_test, ["country", "basin", "rank_clean"]],
    }
    joblib.dump(artifact, MODELS_DIR / "best_gcv_model.joblib")

    print("\n=== MODEL COMPARISON (Sorted by Hold-Out Test RMSE) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved best model ({best_ml_name}) to models/best_gcv_model.joblib")


if __name__ == "__main__":
    run_training_pipeline()