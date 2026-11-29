# User Guide: Running the Pipeline on Your Own Data

This guide is for anyone who wants to run the churn pipeline on **their own customer data**. For a quick demo with synthetic data, see the [README](README.md).

This repository does **not** include a dataset. Follow these steps to run it on your own customer data.

## 1. Prepare two CSV files

- Name them exactly `Client.csv` and `Record.csv` (case-sensitive).
- Both files must contain a `Customer_ID` column. Rows are matched on it (inner join), so each customer should appear once per file.
- You can split the columns between the two files however you like. Do not repeat the same column (other than `Customer_ID`) in both files.
- **Only have one table?** Put all columns in `Record.csv`, and make `Client.csv` with just the single column `Customer_ID`.

## 2. Make sure these columns exist

Column names must match exactly. Rename them in your files if yours are different.

| Type | Columns |
|---|---|
| Target | `churn` (`1` = churned, `0` = stayed) |
| Numeric | `eqpdays`, `hnd_price`, `totmrc_Mean`, `mou_Mean`, `change_mou`, `models`, `uniqsubs`, `lor`, `months`, `avg6rev`, `unan_vce_Mean`, `ccrndmou_Mean` |
| Categorical (text) | `hnd_webcap`, `crclscod`, `dualband`, `refurb_new`, `asl_flag` |

Notes:

- Missing values are fine: numeric columns are filled with the median and categorical ones become `MISSING`.
- Columns the retention simulation relies on: `eqpdays` (handset age in days), `hnd_price`, `totmrc_Mean` (monthly charge), `mou_Mean` (monthly usage minutes), `change_mou` (usage change), `months` (tenure in months), `asl_flag` (`Y`/`N`).
- If a required column is missing, the pipeline stops and prints which columns are missing.
- The critical-value step needs enough customers per segment (`TREE_MIN_SAMPLES_LEAF = 1500` in `churn_pipeline/config.py`). Lower it if your dataset is small (a few thousand rows).
- The feature list and retention rules are **telecom-specific**. For other industries you will need to edit `churn_pipeline/config.py` and `churn_pipeline/simulation.py`.

## 3. Add the files and run

- **Google Colab:** open a new notebook at [colab.research.google.com](https://colab.research.google.com) and run the cells below one by one.
- **On your computer:** create a folder named `data` in the project, put both CSVs inside it, then run:

```bash
python run_pipeline.py --data-dir data --output-dir outputs
```

## 4. Set your own business assumptions

Open `churn_pipeline/config.py` and edit `GROSS_MARGIN`, `HORIZON_MONTHS`, `COST_DEVICE`, `COST_USAGE_CAP` and `SCENARIOS` (campaign conversion rates). The defaults are placeholders, so replace them with your real numbers before trusting any ROI figure.

## 5. Read the results

Everything is written to `outputs/` (see below). Keep customer data out of GitHub: `data/` and `outputs/` are already git-ignored.

### Google Colab cells

```python
# Cell 1: get the code
!git clone https://github.com/FatihAzzam/Customer-Churn-Prediction-Retention-Analysis.git
%cd Customer-Churn-Prediction-Retention-Analysis
```

```python
# Cell 2: install dependencies
!pip install -r requirements.txt
```

```python
# Cell 3: upload Client.csv and Record.csv
import os
from google.colab import files

os.makedirs("data", exist_ok=True)
uploaded = files.upload()          # click "Choose files", select both CSVs
for name in uploaded:
    os.replace(name, f"data/{name}")
```

```python
# Cell 4: run the pipeline
!python run_pipeline.py
```

Colab files are temporary. Download the results from `outputs/` before closing the session.

## What you get (`outputs/`)

- `Proposal_Evaluation_Tables.xlsx`: benchmark, decile lift, ROI sensitivity, EDA summary, before/after churn
- `proposal_evaluation_charts.png`: calibration curve, decile lift, cumulative profit curves
- `churn_champion_calibrated_model.pkl`: champion model refit on all data
- `CRM_100K_Retention_Action_List.csv`: per-customer risk, post-intervention risk, cost and LTV

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `Client.csv not found` | The files are not in the `data/` folder, or are misnamed. Check the exact names `Client.csv` and `Record.csv`. |
| `Merged data is missing required columns: [...]` | Rename or add the listed columns in your files. |
| Errors about `churn` values | `churn` must be numeric `0`/`1`. Convert `Yes`/`No` to `1`/`0` first. |
| `ModuleNotFoundError: churn_pipeline` | Run the command from the project's root folder (where `run_pipeline.py` is). |
| ROI is negative everywhere | Not a bug: the cost and conversion defaults are placeholders. Set your real numbers in `churn_pipeline/config.py`. |

## Important caveats

- The simulation is **model-based, not causal**. Validate any campaign with an A/B or holdout test before committing budget.
- Conversion rates and costs are **assumptions**, not measurements.
- The full-population before/after table is **in-sample** and therefore optimistic; the test-set sensitivity table is the more honest view.
