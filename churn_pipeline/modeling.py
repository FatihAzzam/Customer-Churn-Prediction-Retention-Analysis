"""Preprocessing, model benchmark and probability calibration."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ALL_CAT, RANDOM_STATE

CHAMPION = "HistGradientBoosting (Calibrated)"
RAW_CHAMPION = "HistGradientBoosting (Raw)"


def build_preprocessor(num_cols):
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ALL_CAT),
    ])


def _base_hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=6,
        min_samples_leaf=50, l2_regularization=1.0, random_state=RANDOM_STATE,
    )


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=0.1, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=50,
            n_jobs=-1, random_state=RANDOM_STATE),
        RAW_CHAMPION: _base_hgb(),
        CHAMPION: CalibratedClassifierCV(estimator=_base_hgb(), method="isotonic", cv=5),
    }


def benchmark_models(X_train, y_train, X_test, y_test, preprocessor):
    """Fit all candidate models; return (benchmark_df, test_probas, fitted_pipes)."""
    rows, preds_proba, fitted = [], {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, clf in get_models().items():
        # clone() so no fitted preprocessor state is shared between pipelines
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", clf)])

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        train_p = pipe.predict_proba(X_train)[:, 1]
        test_p = pipe.predict_proba(X_test)[:, 1]
        preds_proba[name] = test_p

        # NOTE: F1-optimal threshold is chosen on the test set for reporting only.
        grid = np.linspace(0.30, 0.70, 41)
        f1s = [f1_score(y_test, (test_p >= t).astype(int)) for t in grid]
        best_t = grid[int(np.argmax(f1s))]

        fpr, tpr, _ = roc_curve(y_test, test_p)
        train_auc, test_auc = roc_auc_score(y_train, train_p), roc_auc_score(y_test, test_p)

        rows.append({
            "Model": name,
            "CV_ROC_AUC": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
            "Test_ROC_AUC": round(test_auc, 4),
            "Train_Test_Gap": round(train_auc - test_auc, 4),
            "Test_PR_AUC": round(average_precision_score(y_test, test_p), 4),
            "KS_Statistic": round(max(tpr - fpr), 4),
            "Brier_Score": round(brier_score_loss(y_test, test_p), 4),
            "Best_Threshold": round(best_t, 2),
            "Max_F1": round(max(f1s), 4),
        })

    return pd.DataFrame(rows), preds_proba, fitted
