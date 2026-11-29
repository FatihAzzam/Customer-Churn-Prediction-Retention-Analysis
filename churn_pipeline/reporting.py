"""Charts and Excel export."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve

from .modeling import CHAMPION, RAW_CHAMPION


def plot_summary(y_test, preds_proba, lift_df, baseline_rate, profit_curves, out_path, show=False):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1) Calibration curve: raw vs calibrated
    for name in [RAW_CHAMPION, CHAMPION]:
        p_true, p_pred = calibration_curve(y_test, preds_proba[name], n_bins=10, strategy="quantile")
        axes[0].plot(p_pred, p_true, marker="o", lw=2, label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect Calibration")
    axes[0].set_title("Probability Calibration Curve", fontweight="bold")
    axes[0].set_xlabel("Predicted Probability")
    axes[0].set_ylabel("Observed Churn Rate")
    axes[0].legend(fontsize=8.5)

    # 2) Decile lift
    axes[1].bar(lift_df["Decile"], lift_df["Actual_Churn_Rate_%"], color="#d9534f", alpha=0.85)
    axes[1].axhline(baseline_rate * 100, color="black", linestyle="--",
                    label=f"Baseline ({baseline_rate * 100:.1f}%)")
    axes[1].set_title("Churn Rate per Risk Decile (D1 = Highest)", fontweight="bold")
    axes[1].set_ylabel("Actual Churn Rate (%)")
    axes[1].legend()

    # 3) Cumulative net profit sensitivity
    for (label, d), col in zip(profit_curves.items(), ["#f0ad4e", "#2b5c8f", "#5cb85c"]):
        axes[2].plot(d["Targeted_%"], d["Cum_Net_Profit"], lw=2.2, color=col, label=label)
    axes[2].axhline(0, color="black", lw=1)
    axes[2].set_title("ROI Sensitivity: Cumulative Net Profit (Test Set)", fontweight="bold")
    axes[2].set_xlabel("% of Customers Targeted")
    axes[2].set_ylabel("Cumulative Net Profit ($)")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def export_excel(path, sheets: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
