# Telecom Churn Reduction: Leakage-Free Modelling & Retention ROI Simulation

An end-to-end pipeline that **predicts which telecom customers are likely to churn, explains *where* churn risk concentrates, and estimates how much churn a targeted retention campaign could remove, and whether it pays off.**

The goal is practical: **lower the churn rate** while spending retention budget only where the expected net profit is positive.

## What the pipeline does

| Step | Module | Purpose |
|---|---|---|
| 1 | `data.py` | Load and merge `Client.csv` + `Record.csv` on `Customer_ID` |
| 2 | `eda.py` | Missingness, medians by outcome, univariate AUC, Mann-Whitney test |
| 3 | `run_pipeline.py` | Stratified 80/20 train/test split **before** anything is learned |
| 4 | `features.py` | **Critical-value discovery**: shallow decision trees find churn "turning points" (e.g. handset age, usage) on the **train set only** |
| 5 | `features.py` | Deterministic features: critical-zone flags + telecom ratios (applied identically to train/test) |
| 6 | `modeling.py` | Benchmark Logistic Regression, Random Forest, HistGradientBoosting (raw and **isotonic-calibrated**), 5-fold CV |
| 7 | `evaluation.py` | Decile lift, calibration error, PSI score stability |
| 8 | `simulation.py` | **Counterfactual policy simulation** (device trade-in, usage re-activation + spending limit) and ROI sensitivity across 15% / 25% / 35% campaign conversion |
| 9 | `reporting.py` | Charts + Excel tables for the business proposal |
| 10 | `run_pipeline.py` | Refit the champion on all data for CRM scoring; full-population before-vs-after churn table |

### Core logic (why it is built this way)

1. **No leakage.** The train/test split happens first; thresholds, imputers, scalers and encoders are fitted on train only.
2. **Calibrated probabilities.** ROI maths needs *real* probabilities, not just rankings, so the champion is an isotonic-calibrated gradient-boosting model.
3. **Policy = learned thresholds.** Intervention eligibility uses the same critical values discovered in step 4, so the model, the analysis and the campaign rules stay consistent.
4. **Profit-driven targeting.** Customers are ranked by expected net profit (`saved customers x 6-month LTV - intervention cost`) and the campaign is cut at the maximum of the cumulative profit curve, not at an arbitrary risk percentile.

## Repository structure

```
.
├── run_pipeline.py            # CLI entry point
├── churn_pipeline/
│   ├── config.py              # feature groups, ROI assumptions, scenarios
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── simulation.py
│   └── reporting.py
├── scripts/generate_sample_data.py   # synthetic data for smoke tests
├── data/                      # put Client.csv and Record.csv here (git-ignored)
├── outputs/                   # generated artefacts (git-ignored)
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/<your-username>/telecom-churn-reduction.git
cd telecom-churn-reduction
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# with your data
python run_pipeline.py --data-dir data --output-dir outputs

# or smoke-test with synthetic data first
python scripts/generate_sample_data.py --n 20000 --out data
python run_pipeline.py
```

Options: `--data-dir`, `--output-dir`, `--test-size` (default 0.20), `--seed` (default 42), `--show-plots`.

## Data

The dataset is **not included**. Place two files in `data/`:

- `Client.csv` and `Record.csv`, joinable on `Customer_ID`, together containing the binary target `churn` and these features:
  - numeric: `eqpdays, hnd_price, totmrc_Mean, mou_Mean, change_mou, models, uniqsubs, lor, months, avg6rev, unan_vce_Mean, ccrndmou_Mean`
  - categorical: `hnd_webcap, crclscod, dualband, refurb_new, asl_flag`

The synthetic generator only mimics column names and types; do not draw conclusions from its output.

## Outputs (in `outputs/`)

- `Proposal_Evaluation_Tables.xlsx`: benchmark, decile lift, ROI sensitivity, EDA summary, before-vs-after churn
- `proposal_evaluation_charts.png`: calibration curve, decile lift, cumulative profit curves
- `churn_champion_calibrated_model.pkl`: champion model refit on all data
- `CRM_100K_Retention_Action_List.csv`: per-customer risk, post-intervention risk, cost and LTV

## Configuring business assumptions

Edit `churn_pipeline/config.py`: `GROSS_MARGIN`, `HORIZON_MONTHS`, `COST_DEVICE`, `COST_USAGE_CAP`, and `SCENARIOS` (campaign conversion rates). Replace the defaults with your own economics before presenting any ROI figure.

## Limitations (read before using the numbers)

- **The simulation is model-based, not causal.** It edits feature values (e.g. handset age) and re-scores them. This estimates what the model *associates* with those features, not a proven treatment effect. Validate with an A/B or holdout campaign.
- **Conversion rates (15/25/35%) and costs are assumptions**, not measurements.
- **Full-population before/after is in-sample**: the production model is refit on all data and then scores the same customers, so it is optimistic. The test-set sensitivity table (Table 3) is the more honest view.
- **The F1-optimal threshold** in the benchmark is picked on the test set and is for reporting only; it is not used for targeting.
- **"Technical Ceiling"** assumes every eligible customer accepts every intervention; treat it as an upper bound, not a forecast.

## License

MIT, see [LICENSE](LICENSE). Replace `<YOUR NAME>` with your name.
