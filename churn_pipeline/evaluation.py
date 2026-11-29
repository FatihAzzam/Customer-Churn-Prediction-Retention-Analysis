"""Decile lift / calibration table and score-stability (PSI) diagnostics."""
import numpy as np
import pandas as pd


def calculate_psi(expected, actual, buckets=10):
    """Population Stability Index between two score distributions."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    exp_pct = np.histogram(expected, breakpoints)[0] / len(expected)
    act_pct = np.histogram(actual, breakpoints)[0] / len(actual)
    exp_pct = np.where(exp_pct == 0, 1e-6, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-6, act_pct)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def decile_lift_table(customer_ids, y_true, y_prob):
    """D1 = highest-risk decile. Returns the proposal-ready lift table and baseline rate."""
    eval_df = pd.DataFrame({"Customer_ID": customer_ids, "y_true": y_true, "y_prob": y_prob})
    eval_df["Decile"] = pd.qcut(eval_df["y_prob"], q=10, labels=[f"D{i}" for i in range(10, 0, -1)])

    t = eval_df.groupby("Decile", observed=False).agg(
        Customers=("y_true", "count"),
        Actual_Churners=("y_true", "sum"),
        Actual_Churn_Rate=("y_true", "mean"),
        Predicted_Prob=("y_prob", "mean"),
    ).sort_index(ascending=False).reset_index()

    baseline = eval_df["y_true"].mean()
    t["Lift"] = (t["Actual_Churn_Rate"] / baseline).round(2)
    t["Cum_Churn_Captured_%"] = (t["Actual_Churners"].cumsum() / t["Actual_Churners"].sum() * 100).round(1)
    t["Actual_Churn_Rate_%"] = (t["Actual_Churn_Rate"] * 100).round(2)
    t["Predicted_Prob_%"] = (t["Predicted_Prob"] * 100).round(2)
    t["Calibration_Error_%"] = (t["Predicted_Prob_%"] - t["Actual_Churn_Rate_%"]).round(2)

    cols = ["Decile", "Customers", "Actual_Churners", "Actual_Churn_Rate_%",
            "Predicted_Prob_%", "Calibration_Error_%", "Lift", "Cum_Churn_Captured_%"]
    return t[cols], baseline
