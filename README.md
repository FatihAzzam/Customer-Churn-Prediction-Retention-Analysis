# Customer Churn Prediction & Retention Analysis

An end-to-end pipeline that **predicts which telecom customers are likely to churn, shows where churn risk concentrates, and estimates how much churn a targeted retention campaign could remove, and whether it pays off.**

The goal is practical: **lower the churn rate** while spending retention budget only where expected net profit is positive.

> **Using this with your own data?** See the [User Guide](USER_GUIDE.md).

## Highlights

- **Leakage-free:** the train/test split happens first; thresholds, imputers, scalers and encoders are fitted on train only.
- **Calibrated probabilities:** isotonic-calibrated gradient boosting, so ROI maths uses real probabilities rather than just rankings.
- **Data-driven retention rules:** intervention eligibility reuses the critical values (churn "turning points") learned from the data.
- **Profit-driven targeting:** customers are ranked by expected net profit, and the campaign is cut where cumulative profit peaks.

## Results

![Evaluation charts](proposal_evaluation_charts.png)

| Metric | Value |
|---|---|
| Test ROC-AUC (HistGradientBoosting, raw and calibrated) | 0.6771 - 0.6784 |
| Top-decile lift (D1) | 1.54x |
| Simulated churn rate, before -> after (theoretical upper bound, 100% acceptance) | 49.56% -> 33.65% |

**Key takeaways**

- **Calibration is good.** Predicted probabilities track observed churn closely, so they are usable for expected-value calculations.
- **The model ranks risk usefully.** The highest-risk decile (D1) churns at about 1.5x the baseline rate (49.6%), and churn falls steadily across deciles.
- **The campaign does not pay off under the default cost assumptions.** Cumulative net profit is negative at almost every targeting level, even in the optimistic (35% conversion) scenario. The 33.65% figure is a technical ceiling that assumes every eligible customer accepts every intervention; it is not a forecast and it is not profitable at the default costs.
- **Implication:** the retention offers need to be cheaper or better targeted (see `churn_pipeline/config.py`) before a campaign can break even. The pipeline is built so these assumptions can be changed and re-run.

## Pipeline

| Step | Module | Purpose |
|---|---|---|
| 1 | `data.py` | Load and merge `Client.csv` + `Record.csv` on `Customer_ID` |
| 2 | `eda.py` | Missingness, medians by outcome, univariate AUC, Mann-Whitney test |
| 3 | `run_pipeline.py` | Stratified 80/20 train/test split before anything is learned |
| 4 | `features.py` | Critical-value discovery with shallow decision trees (train only) |
| 5 | `features.py` | Critical-zone flags and telecom ratio features |
| 6 | `modeling.py` | Logistic Regression, Random Forest, HistGradientBoosting (raw and calibrated), 5-fold CV |
| 7 | `evaluation.py` | Decile lift, calibration error, PSI stability |
| 8 | `simulation.py` | Counterfactual policy simulation (device trade-in, usage re-activation) and ROI sensitivity at 15/25/35% conversion |
| 9 | `reporting.py` | Charts and Excel tables |
| 10 | `run_pipeline.py` | Refit champion on all data for CRM scoring; full-population before/after table |

## Repository structure

```
.
├── run_pipeline.py
├── churn_pipeline/
│   ├── config.py        # feature groups, ROI assumptions, scenarios
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── simulation.py
│   └── reporting.py
├── scripts/generate_sample_data.py
├── data/                # Client.csv and Record.csv go here (git-ignored)
├── outputs/             # generated artefacts (git-ignored)
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/FatihAzzam/Customer-Churn-Prediction-Retention-Analysis.git
cd Customer-Churn-Prediction-Retention-Analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run with your own data:

```bash
python run_pipeline.py --data-dir data --output-dir outputs
```

Or smoke-test with synthetic data first (results are meaningless, it only checks that the pipeline runs):

```bash
python scripts/generate_sample_data.py --n 20000 --out data
python run_pipeline.py
```

Options: `--data-dir`, `--output-dir`, `--test-size` (default 0.20), `--seed` (default 42), `--show-plots`.

## Run in Google Colab (no local setup)

Open [Google Colab](https://colab.research.google.com), create a new notebook, and run each block below in its own cell (one after another).

**Cell 1: get the code**
```python
!git clone https://github.com/FatihAzzam/Customer-Churn-Prediction-Retention-Analysis.git
%cd Customer-Churn-Prediction-Retention-Analysis
```

**Cell 2: install dependencies**
```python
!pip install -r requirements.txt
```

**Cell 3: add your data** (choose ONE option)

*Option A: upload your own files.* Run this cell, click **Choose files**, and select both `Client.csv` and `Record.csv`:
```python
import os
from google.colab import files

os.makedirs("data", exist_ok=True)
uploaded = files.upload()          # select Client.csv and Record.csv
for name in uploaded:
    os.replace(name, f"data/{name}")
```

*Option B: generate synthetic data to test that everything runs* (results are meaningless):
```python
!python scripts/generate_sample_data.py --n 20000 --out data
```

**Cell 4: run the pipeline**
```python
!python run_pipeline.py
```

When you see `[DONE]`, the results are in the `outputs/` folder (open the folder icon on the left, right-click a file, then **Download**). Colab files are temporary and disappear when the session ends, so download what you need.

## Data

The dataset is **not included** in this repository. Use any telecom churn data that matches the columns below.

Place `Client.csv` and `Record.csv` in a `data/` folder. They must be joinable on `Customer_ID` and together contain the binary target `churn` plus:

- numeric: `eqpdays, hnd_price, totmrc_Mean, mou_Mean, change_mou, models, uniqsubs, lor, months, avg6rev, unan_vce_Mean, ccrndmou_Mean`
- categorical: `hnd_webcap, crclscod, dualband, refurb_new, asl_flag`

## Outputs (`outputs/`)

- `Proposal_Evaluation_Tables.xlsx`: benchmark, decile lift, ROI sensitivity, EDA summary, before/after churn
- `proposal_evaluation_charts.png`: calibration curve, decile lift, cumulative profit curves
- `churn_champion_calibrated_model.pkl`: champion model refit on all data
- `CRM_100K_Retention_Action_List.csv`: per-customer risk, post-intervention risk, cost and LTV

## Business assumptions

Edit `churn_pipeline/config.py`: `GROSS_MARGIN`, `HORIZON_MONTHS`, `COST_DEVICE`, `COST_USAGE_CAP`, `SCENARIOS`. Replace the defaults with your own economics before presenting any ROI figure.

## Limitations

- **The simulation is model-based, not causal.** It edits feature values and re-scores them, which shows what the model associates with those features, not a proven treatment effect. Validate with an A/B or holdout campaign.
- **Conversion rates and costs are assumptions**, not measurements.
- **The full-population before/after is in-sample** (the production model is refit on all data), so it is optimistic. The test-set sensitivity table is the more honest view.
- **The F1-optimal threshold** is chosen on the test set and used for reporting only, not for targeting.
- **"Technical Ceiling"** assumes every eligible customer accepts every intervention; treat it as an upper bound.

## Author

Fatih Azzam | [GitHub](https://github.com/FatihAzzam) | fatih.n.azzam@gmail.com

## License

MIT, see [LICENSE](LICENSE).
