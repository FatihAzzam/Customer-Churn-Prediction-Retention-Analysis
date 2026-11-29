#!/usr/bin/env python
"""End-to-end churn pipeline: EDA -> leakage-free critical values -> calibrated model
benchmark -> decile lift -> counterfactual ROI simulation -> exports.

Usage:
    python run_pipeline.py --data-dir data --output-dir outputs
"""
import argparse
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from churn_pipeline import config as cfg
from churn_pipeline.data import load_and_merge
from churn_pipeline.eda import numeric_summary
from churn_pipeline.evaluation import calculate_psi, decile_lift_table
from churn_pipeline.features import (
    build_features, discover_critical_thresholds, extract_policy_cutoffs,
    numeric_model_columns,
)
from churn_pipeline.modeling import CHAMPION, benchmark_models, build_preprocessor
from churn_pipeline.reporting import export_excel, plot_summary
from churn_pipeline.simulation import (
    build_simulation_frame, full_population_before_after, roi_sensitivity,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data", help="Folder containing Client.csv and Record.csv")
    p.add_argument("--output-dir", default="outputs", help="Folder for tables, charts and the model")
    p.add_argument("--test-size", type=float, default=cfg.TEST_SIZE)
    p.add_argument("--seed", type=int, default=cfg.RANDOM_STATE)
    p.add_argument("--show-plots", action="store_true", help="Display charts interactively")
    return p.parse_args()


def section(title):
    print(f"\n=== {title} ===")


def main():
    args = parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load & merge ---------------------------------------------------------
    df = load_and_merge(args.data_dir)
    print(f"Merged observations : {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"Baseline churn rate : {df[cfg.TARGET].mean() * 100:.2f}%")

    # 2. EDA ------------------------------------------------------------------
    eda_df = numeric_summary(df)
    section("NUMERIC SUMMARY (EDA)")
    print(eda_df.to_string(index=False))

    # 3. Strict train/test split (prevents leakage) --------------------------------
    X_raw, y, ids = df[cfg.ALL_FEATURES].copy(), df[cfg.TARGET].copy(), df[cfg.ID_COL].copy()
    X_train_raw, X_test_raw, y_train, y_test, id_train, id_test = train_test_split(
        X_raw, y, ids, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # 4. Critical value discovery - TRAIN ONLY -----------------------------------
    section("CRITICAL VALUE DISCOVERY (FIT ON TRAIN SET)")
    thresholds, summaries = discover_critical_thresholds(X_train_raw, y_train)
    for col, summary in summaries.items():
        print(f"\n[{col}] train turning points: {thresholds[col]}")
        print(summary)

    # 5. Feature engineering --------------------------------------------------
    X_train = build_features(X_train_raw, thresholds)
    X_test = build_features(X_test_raw, thresholds)
    num_cols = numeric_model_columns(X_train.columns)
    preprocessor = build_preprocessor(num_cols)

    # 6. Benchmark & calibration ---------------------------------------------
    benchmark_df, preds_proba, fitted = benchmark_models(X_train, y_train, X_test, y_test, preprocessor)
    section("TABLE 1: MODEL BENCHMARK & CALIBRATION SUMMARY (TEST SET)")
    print(benchmark_df.to_string(index=False))

    champion = fitted[CHAMPION]
    y_prob_cal = preds_proba[CHAMPION]

    # 7. Decile lift & PSI ----------------------------------------------------
    psi = calculate_psi(champion.predict_proba(X_train)[:, 1], y_prob_cal)
    print(f"\nScore PSI (train vs test): {psi:.4f} ({'Stable < 0.10' if psi < 0.10 else 'Monitor'})")

    lift_df, baseline_rate = decile_lift_table(id_test.values, y_test.values, y_prob_cal)
    section("TABLE 2: DECILE LIFT & CALIBRATION ACCURACY")
    print(lift_df.to_string(index=False))

    # 8. Counterfactual simulation & ROI sensitivity (test set) -------------------
    cutoffs = extract_policy_cutoffs(thresholds)
    sim_test = build_simulation_frame(champion, X_test, y_prob_cal, cutoffs, num_cols)
    scale = len(df) / len(X_test)  # test set -> full population
    sensitivity_df, profit_curves = roi_sensitivity(sim_test, cfg.SCENARIOS, scale)
    section("TABLE 3: ROI SENSITIVITY MATRIX (TEST SET & FULL-POPULATION PROJECTION)")
    print(sensitivity_df.to_string(index=False))

    # 9. Charts ---------------------------------------------------------------
    plot_summary(y_test, preds_proba, lift_df, baseline_rate, profit_curves,
                 out / "proposal_evaluation_charts.png", show=args.show_plots)

    # 10. Production model: refit on the whole dataset for operational CRM scoring
    X_full = build_features(X_raw, thresholds)
    champion.fit(X_full, y)
    joblib.dump(champion, out / "churn_champion_calibrated_model.pkl")

    # 11. Full-population before vs after --------------------------------------
    full_base_prob = champion.predict_proba(X_full)[:, 1]
    full_sim = build_simulation_frame(champion, X_full, full_base_prob, cutoffs, num_cols)
    before_after_df = full_population_before_after(full_sim, cfg.SCENARIOS)
    section("TABLE 4: CHURN RATE BEFORE VS AFTER (FULL POPULATION)")
    print(before_after_df.to_string(index=False))

    export_excel(out / "Proposal_Evaluation_Tables.xlsx", {
        "1_Model_Benchmark": benchmark_df,
        "2_Decile_Lift_Table": lift_df,
        "3_ROI_Sensitivity": sensitivity_df,
        "4_EDA_Summary": eda_df,
        "5_Before_After_100K": before_after_df,
    })

    action_list = pd.DataFrame({
        "Customer_ID": df[cfg.ID_COL].values,
        "Actual_Churn": y.values,
        "Base_Prob": full_sim["Base_Prob"],
        "Post_Prob_100pct": full_sim["Post_Prob"],
        "Delta_Prob": full_sim["Delta_Prob"],
        "Intervention_Cost": full_sim["Intervention_Cost"],
        "Customer_6M_LTV": full_sim["Customer_6M_LTV"],
    })
    action_list.to_csv(out / "CRM_100K_Retention_Action_List.csv", index=False)

    print(f"\n[DONE] All artefacts written to '{out.resolve()}'")


if __name__ == "__main__":
    main()
