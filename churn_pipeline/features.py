"""Critical-value discovery (train only) and deterministic feature engineering."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .config import (
    ALL_CAT, CRITICAL_CANDIDATES, RANDOM_STATE, TARGET,
    TREE_MAX_LEAF_NODES, TREE_MIN_SAMPLES_LEAF,
)


def discover_critical_thresholds(X_train, y_train, candidates=CRITICAL_CANDIDATES):
    """Learn churn 'turning points' with a shallow decision tree, TRAIN SET ONLY.

    Returns (thresholds: dict[col -> sorted list], summaries: dict[col -> DataFrame]).
    """
    thresholds, summaries = {}, {}
    base_rate = y_train.mean()
    for col in candidates:
        sub = pd.DataFrame({col: X_train[col], TARGET: y_train}).dropna()
        dt = DecisionTreeClassifier(
            max_leaf_nodes=TREE_MAX_LEAF_NODES,
            min_samples_leaf=TREE_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
        )
        dt.fit(sub[[col]], sub[TARGET])
        # threshold == -2 marks leaf nodes in sklearn's tree structure
        cuts = sorted(round(float(t), 2) for t in dt.tree_.threshold if t != -2)
        thresholds[col] = cuts

        bins = [-np.inf] + cuts + [np.inf]
        sub["Interval"] = pd.cut(sub[col], bins=bins)
        summary = sub.groupby("Interval", observed=False)[TARGET].agg(
            Customers="count", Churn_Rate="mean"
        )
        summary["Churn_Rate_%"] = (summary["Churn_Rate"] * 100).round(2)
        summary["Lift"] = (summary["Churn_Rate"] / base_rate).round(2)
        summaries[col] = summary[["Customers", "Churn_Rate_%", "Lift"]]
    return thresholds, summaries


def extract_policy_cutoffs(thresh_dict):
    """Turn learned thresholds into named policy cut-offs (with sensible fallbacks)."""
    eqp_t = thresh_dict.get("eqpdays", [182.5, 304.5, 360.5])
    eqp_low = eqp_t[1] if len(eqp_t) >= 2 else (eqp_t[0] if len(eqp_t) == 1 else 304.5)
    eqp_high = eqp_t[-1] if len(eqp_t) >= 2 else 360.5

    hnd_t = thresh_dict.get("hnd_price", [49.99, 69.99])
    hnd_low = hnd_t[0] if len(hnd_t) >= 1 else 49.99
    hnd_mid = hnd_t[1] if len(hnd_t) >= 2 else 69.99

    mrc_t = thresh_dict.get("totmrc_Mean", [34.98])
    mrc_low = mrc_t[0] if len(mrc_t) >= 1 else 34.98

    mou_t = thresh_dict.get("mou_Mean", [0.88, 67.62, 332.12])
    mou_dormant = mou_t[0] if len(mou_t) >= 1 else 0.88
    mou_low = mou_t[-1] if len(mou_t) >= 2 else 332.12

    chg_t = thresh_dict.get("change_mou", [-166.12, -0.42, 0.12])
    chg_drop = chg_t[0] if len(chg_t) >= 1 else -166.12
    chg_stag_low = chg_t[1] if len(chg_t) >= 2 else -0.42
    chg_stag_high = chg_t[-1] if len(chg_t) >= 3 else 0.12

    return {
        "eqp_low": eqp_low, "eqp_high": eqp_high,
        "hnd_low": hnd_low, "hnd_mid": hnd_mid,
        "mrc_low": mrc_low,
        "mou_dormant": mou_dormant, "mou_low": mou_low,
        "chg_drop": chg_drop, "chg_stag_low": chg_stag_low, "chg_stag_high": chg_stag_high,
    }


def build_features(df_in, thresh_dict):
    """Add critical-zone indicators and telecom ratio features (no fitting involved)."""
    X = df_in.copy()
    for c in ALL_CAT:
        X[c] = X[c].fillna("MISSING").astype(str)

    c = extract_policy_cutoffs(thresh_dict)

    X["crit_eqp_cliff"] = ((X["eqpdays"] >= c["eqp_low"]) & (X["eqpdays"] <= c["eqp_high"])).astype(int)
    X["crit_eqp_over"] = (X["eqpdays"] > c["eqp_low"]).astype(int)
    X["crit_tenure_1yr"] = ((X["months"] >= 11) & (X["months"] <= 12)).astype(int)
    X["crit_dormant_mou"] = (X["mou_Mean"] <= c["mou_dormant"]).astype(int)
    X["crit_stagnant_chg"] = ((X["change_mou"] >= c["chg_stag_low"]) & (X["change_mou"] <= c["chg_stag_high"])).astype(int)
    X["crit_severe_drop"] = (X["change_mou"] < c["chg_drop"]).astype(int)
    X["crit_low_hnd"] = (X["hnd_price"] < c["hnd_low"]).astype(int)
    X["crit_low_mrc"] = (X["totmrc_Mean"] < c["mrc_low"]).astype(int)
    X["crit_multi_sub"] = (X["uniqsubs"] >= 2).astype(int)

    X["eqp_to_months_ratio"] = X["eqpdays"] / (X["months"] * 30.4 + 1)
    X["rev_per_mou"] = X["totmrc_Mean"] / (X["mou_Mean"] + 1)
    X["rev_trend_6m"] = X["totmrc_Mean"] - X["avg6rev"]
    return X


def numeric_model_columns(columns):
    """Numeric (original + engineered) columns = everything that is not categorical."""
    return [c for c in columns if c not in ALL_CAT]
