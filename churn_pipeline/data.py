"""Data loading and merging."""
from pathlib import Path

import pandas as pd

from .config import ALL_FEATURES, ID_COL, TARGET


def load_and_merge(data_dir) -> pd.DataFrame:
    """Load Client.csv and Record.csv and inner-join them on Customer_ID."""
    data_dir = Path(data_dir)
    client_path, record_path = data_dir / "Client.csv", data_dir / "Record.csv"
    for p in (client_path, record_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Put Client.csv and Record.csv in '{data_dir}' "
                "or pass --data-dir (see README, 'Data' section)."
            )

    df = pd.merge(pd.read_csv(client_path), pd.read_csv(record_path), on=ID_COL, how="inner")

    missing = [c for c in [ID_COL, TARGET] + ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Merged data is missing required columns: {missing}")
    return df
