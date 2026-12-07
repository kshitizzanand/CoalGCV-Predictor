import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT_DIR / "models" / "best_gcv_model.joblib"
FIG_DIR = ROOT_DIR / "reports" / "figures"
REPORTS_DIR = ROOT_DIR / "reports"


def run_evaluation():
    sns.set_theme(style="whitegrid")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    art = joblib.load(ARTIFACT_PATH)
    model = art["model"]
    model_name = art["model_name"]
    X_test = art["X_test"]
    y_test = art["y_test"]
    meta = art["test_meta"].copy()

    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    # 1. Predicted vs Actual + Residual Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].scatter(y_test, y_pred, alpha=0.65, color="#1f4e78", edgecolor="k", linewidth=0.3)
    lims = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal 1:1 Fit")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_xlabel("Actual GCV (MJ/kg)")
    axes[0].set_ylabel("Predicted GCV (MJ/kg)")
    axes[0].set_title(f"{model_name}: Predicted vs. Actual GCV", fontweight="bold")
    axes[0].legend()

    sns.histplot(residuals, kde=True, bins=25, color="#2e75b6", ax=axes[1])
    axes[1].axvline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Residual (Actual - Predicted, MJ/kg)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Test Set Residual Distribution", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_predicted_vs_actual_residuals.png", dpi=300)
    plt.close()

    # 2. Error Analysis by Coal Rank
    meta["actual"] = y_test.values
    meta["pred"] = y_pred
    meta["abs_error"] = np.abs(residuals.values)
    rank_errors = (
        meta.groupby("rank_clean")
        .agg(samples=("actual", "count"), MAE_MJ_kg=("abs_error", "mean"), RMSE_MJ_kg=("abs_error", lambda e: np.sqrt(np.mean(e**2))))
        .sort_values("RMSE_MJ_kg")
    )
    rank_errors.to_csv(REPORTS_DIR / "error_by_rank.csv")
    print("\n=== HOLD-OUT ERROR BY COAL RANK ===")
    print(rank_errors.round(4))

    # 3. SHAP Feature Importance Summary Plot
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(9, 5.5))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title(f"SHAP Feature Impact on GCV ({model_name})", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\nSaved figures 05_predicted_vs_actual_residuals.png and 06_shap_summary.png to reports/figures/")


if __name__ == "__main__":
    run_evaluation()