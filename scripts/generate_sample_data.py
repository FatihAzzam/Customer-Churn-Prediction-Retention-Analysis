"""Generate a SYNTHETIC Client.csv / Record.csv so the pipeline can be smoke-tested.

The data is random and only mimics the column names/types of the real telecom data;
results on it are meaningless for business conclusions.

    python scripts/generate_sample_data.py --n 20000 --out data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = a.n

    months = rng.integers(6, 60, n)
    eqpdays = np.clip(rng.normal(380, 220, n), 0, None).round()
    hnd_price = rng.choice([29.99, 49.99, 69.99, 99.99, 149.99, 199.99], n, p=[.1, .25, .25, .2, .12, .08])
    mou = np.clip(rng.gamma(2.0, 200, n), 0, None)
    change_mou = rng.normal(-10, 150, n)
    mrc = np.clip(rng.normal(46, 22, n), 5, None)

    logit = (-1.0 + 0.0015 * (eqpdays - 380) - 0.004 * (hnd_price - 90) / 10
             - 0.0008 * (mou - 400) - 0.0015 * change_mou - 0.01 * (mrc - 46))
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    ids = np.arange(1_000_000, 1_000_000 + n)
    client = pd.DataFrame({
        "Customer_ID": ids,
        "months": months,
        "uniqsubs": rng.integers(1, 5, n),
        "models": rng.integers(1, 6, n),
        "lor": rng.integers(0, 15, n).astype(float),
        "hnd_webcap": rng.choice(["WC", "WCMB", None], n, p=[.5, .4, .1]),
        "crclscod": rng.choice(list("ABCDEZ"), n),
        "dualband": rng.choice(["Y", "N", "T"], n, p=[.7, .25, .05]),
        "refurb_new": rng.choice(["N", "R"], n, p=[.85, .15]),
        "asl_flag": rng.choice(["Y", "N"], n, p=[.3, .7]),
    })
    record = pd.DataFrame({
        "Customer_ID": ids,
        "churn": churn,
        "eqpdays": eqpdays,
        "hnd_price": hnd_price,
        "totmrc_Mean": mrc,
        "mou_Mean": mou,
        "change_mou": change_mou,
        "avg6rev": np.clip(mrc + rng.normal(0, 8, n), 0, None),
        "unan_vce_Mean": rng.gamma(1.5, 6, n),
        "ccrndmou_Mean": rng.gamma(1.2, 20, n),
    })
    # sprinkle realistic missingness
    for col in ["hnd_price", "change_mou", "avg6rev"]:
        record.loc[rng.random(n) < 0.01, col] = np.nan

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    client.to_csv(out / "Client.csv", index=False)
    record.to_csv(out / "Record.csv", index=False)
    print(f"Wrote synthetic data ({n:,} rows) to {out}/")


if __name__ == "__main__":
    main()
