"""Exploratory data analysis helpers."""
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import ALL_NUM, P1_NUM, TARGET


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature missingness, medians by outcome, univariate AUC and Mann-Whitney p-value."""
    rows = []
    for col in ALL_NUM:
        s0 = df[df[TARGET] == 0][col].dropna()
        s1 = df[df[TARGET] == 1][col].dropna()
        _, p_val = stats.mannwhitneyu(s0, s1)
        valid = df.dropna(subset=[col])
        auc = roc_auc_score(valid[TARGET], valid[col])
        auc = max(auc, 1 - auc)
        rows.append({
            "Feature": col,
            "Priority": "P1" if col in P1_NUM else "P2",
            "Missing_%": round(df[col].isnull().mean() * 100, 2),
            "Retain_Median": round(s0.median(), 2),
            "Churn_Median": round(s1.median(), 2),
            "Uni_AUC": round(auc, 4),
            "P_Value": f"{p_val:.2e}",
        })
    return pd.DataFrame(rows)
