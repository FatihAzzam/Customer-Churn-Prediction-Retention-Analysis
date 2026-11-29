"""Counterfactual retention-policy simulation and ROI sensitivity analysis.

The same intervention policy is used for the 20% test set and for the full
population, so both views stay synchronised with the thresholds learned on train.
"""
import numpy as np
import pandas as pd

from .config import (
    ALL_CAT, COST_DEVICE, COST_USAGE_CAP, DEFAULT_MRC, GROSS_MARGIN, HORIZON_MONTHS,
)


def apply_intervention_policy(X_feat, cutoffs, num_cols):
    """Apply 'what-if' interventions and return (X_policy, need_device, need_usage).

    1. Device trade-in : old / cheap handsets -> fresh, higher-spec handset.
    2. Usage re-activation + ASL : low / declining usage or low MRC -> restored usage & spending limit.
    """
    X = X_feat[num_cols + ALL_CAT].copy()

    need_device = (X["eqpdays"] >= cutoffs["eqp_low"]) | (X["hnd_price"] < cutoffs["hnd_mid"])
    need_usage = (
        (X["mou_Mean"] <= cutoffs["mou_low"])
        | (X["change_mou"] < cutoffs["chg_stag_high"])
        | (X["totmrc_Mean"] < cutoffs["mrc_low"])
        | (X["asl_flag"] == "N")
    )

    # Simulation 1: new-device trade-in
    X.loc[need_device, "eqpdays"] = 30.0
    X.loc[need_device, "hnd_price"] = 199.99
    X.loc[need_device, "hnd_webcap"] = "WCMB"
    X.loc[need_device, "refurb_new"] = "N"
    X.loc[need_device, ["crit_eqp_cliff", "crit_eqp_over", "crit_low_hnd"]] = 0
    X.loc[need_device, "eqp_to_months_ratio"] = (
        X.loc[need_device, "eqpdays"] / (X.loc[need_device, "months"] * 30.4 + 1)
    )

    # Simulation 2: usage re-activation & spending limit (ASL)
    X.loc[need_usage, "asl_flag"] = "Y"
    X.loc[need_usage, "mou_Mean"] = np.maximum(
        X.loc[need_usage, "mou_Mean"] * 1.25, cutoffs["mou_low"] + 20.0
    )
    X.loc[need_usage, "change_mou"] = 15.0
    X.loc[need_usage, "totmrc_Mean"] = np.maximum(
        X.loc[need_usage, "totmrc_Mean"], cutoffs["mrc_low"] + 10.0
    )
    X.loc[need_usage, ["crit_dormant_mou", "crit_stagnant_chg", "crit_severe_drop", "crit_low_mrc"]] = 0
    X.loc[need_usage, "rev_per_mou"] = (
        X.loc[need_usage, "totmrc_Mean"] / (X.loc[need_usage, "mou_Mean"] + 1)
    )
    return X, need_device, need_usage


def build_simulation_frame(model, X_feat, base_prob, cutoffs, num_cols):
    """Per-customer base/post-intervention probability, cost and 6M LTV."""
    X_policy, need_device, need_usage = apply_intervention_policy(X_feat, cutoffs, num_cols)
    sim = pd.DataFrame(index=X_feat.index)
    sim["Base_Prob"] = base_prob
    sim["Post_Prob"] = model.predict_proba(X_policy)[:, 1]
    sim["Delta_Prob"] = np.maximum(sim["Base_Prob"] - sim["Post_Prob"], 0.0)
    sim["Intervention_Cost"] = (
        need_device.astype(int) * COST_DEVICE + need_usage.astype(int) * COST_USAGE_CAP
    )
    sim["Customer_6M_LTV"] = X_feat["totmrc_Mean"].fillna(DEFAULT_MRC) * HORIZON_MONTHS * GROSS_MARGIN
    return sim.reset_index(drop=True)


def roi_sensitivity(sim, scenarios, scale_factor):
    """Profit-driven targeting under several campaign conversion rates (test-set view)."""
    rows, curves = [], {}
    for label, rate in scenarios:
        d = sim.copy()
        d["Saved_Customers"] = d["Delta_Prob"] * rate
        d["Saved_LTV"] = d["Saved_Customers"] * d["Customer_6M_LTV"]
        d["Net_Profit"] = d["Saved_LTV"] - d["Intervention_Cost"]

        d = d.sort_values("Net_Profit", ascending=False).reset_index(drop=True)
        d["Targeted_%"] = np.arange(1, len(d) + 1) / len(d) * 100
        d["Cum_Net_Profit"] = d["Net_Profit"].cumsum()
        d["Cum_Cost"] = d["Intervention_Cost"].cumsum()
        d["Cum_Saved_LTV"] = d["Saved_LTV"].cumsum()
        d["Cum_Saved_Cust"] = d["Saved_Customers"].cumsum()
        curves[label] = d

        opt = d["Cum_Net_Profit"].idxmax()
        max_profit = d.loc[opt, "Cum_Net_Profit"]
        if max_profit > 0:
            n = int(opt + 1)
            cost = d.loc[opt, "Cum_Cost"]
            vals = dict(
                pct=d.loc[opt, "Targeted_%"], n=n, cost=cost,
                ltv=d.loc[opt, "Cum_Saved_LTV"], profit=max_profit,
                roi=max_profit / cost * 100,
                drop=d.loc[opt, "Cum_Saved_Cust"] / n * 100,  # churn drop (pp) within targeted segment
            )
        else:
            vals = dict(pct=0.0, n=0, cost=0.0, ltv=0.0, profit=0.0, roi=0.0, drop=0.0)

        rows.append({
            "Scenario": label,
            "Optimal_Cutoff_%": round(vals["pct"], 1),
            "Test_Targets_n": vals["n"],
            "Target_Churn_Drop_pp": round(vals["drop"], 2),
            "Intervention_Cost_$": round(vals["cost"], 2),
            "Gross_Saved_LTV_$": round(vals["ltv"], 2),
            "Net_Profit_Test_$": round(vals["profit"], 2),
            "Projected_100K_Targets_n": int(round(vals["n"] * scale_factor)),
            "Projected_100K_Net_Profit_$": round(vals["profit"] * scale_factor, 2),
            "Net_ROI_%": round(vals["roi"], 1),
        })
    return pd.DataFrame(rows), curves


def full_population_before_after(full_sim, scenarios):
    """Global churn rate before vs after the optimal profit-driven campaign."""
    total_n = len(full_sim)
    base_sum = full_sim["Base_Prob"].sum()
    before_pct = full_sim["Base_Prob"].mean() * 100
    rows = []

    for label, rate in scenarios:
        d = full_sim.copy()
        d["Saved_Customers"] = d["Delta_Prob"] * rate
        d["Saved_LTV"] = d["Saved_Customers"] * d["Customer_6M_LTV"]
        d["Net_Profit"] = d["Saved_LTV"] - d["Intervention_Cost"]

        d = d.sort_values("Net_Profit", ascending=False).reset_index(drop=True)
        d["Cum_Net_Profit"] = d["Net_Profit"].cumsum()

        opt = d["Cum_Net_Profit"].idxmax()
        if d.loc[opt, "Cum_Net_Profit"] > 0:
            sl = d.iloc[: opt + 1]
            n_t, saved, cost, profit = len(sl), sl["Saved_Customers"].sum(), sl["Intervention_Cost"].sum(), sl["Net_Profit"].sum()
        else:
            n_t, saved, cost, profit = 0, 0.0, 0.0, 0.0

        after_pct = (base_sum - saved) / total_n * 100
        rows.append(_before_after_row(label, total_n, n_t, before_pct, after_pct, saved, cost, profit))

    # Technical ceiling: every at-risk customer accepts (100% conversion, all interventions)
    max_saved = full_sim["Delta_Prob"].sum()
    after_max = (base_sum - max_saved) / total_n * 100
    ceiling_profit = max_saved * full_sim["Customer_6M_LTV"].mean() - full_sim["Intervention_Cost"].sum()
    rows.append(_before_after_row(
        "Technical Ceiling (100% Acceptance)", total_n,
        int((full_sim["Intervention_Cost"] > 0).sum()), before_pct, after_max,
        max_saved, full_sim["Intervention_Cost"].sum(), ceiling_profit,
    ))
    return pd.DataFrame(rows)


def _before_after_row(label, total_n, n_targeted, before_pct, after_pct, saved, cost, profit):
    drop = before_pct - after_pct
    return {
        "Scenario": label,
        "Population_N": total_n,
        "Targeted_Customers": n_targeted,
        "Churn_Before_%": round(before_pct, 2),
        "Churn_After_%": round(after_pct, 2),
        "Abs_Reduction_pp": round(drop, 2),
        "Rel_Reduction_%": round(drop / before_pct * 100, 2),
        "Customers_Retained": int(round(saved)),
        "Total_Cost_$": round(cost, 2),
        "Net_Profit_$": round(profit, 2),
    }
