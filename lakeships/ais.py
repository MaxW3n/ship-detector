"""AIS loading. Track handling (moving ships to the image second) belongs to matcher.py."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def load_ais(day):
    d = pd.read_parquet(ROOT / f"data/ais/{day}.parquet")
    d["t"] = pd.to_datetime(d.base_date_time, utc=True)
    d = d[d.mmsi.between(200_000_000, 799_999_999)]  # real ship IDs: drops buoys, base stations, aids
    d.loc[d.length <= 0, "length"] = np.nan
    return d.sort_values(["mmsi", "t"]).drop_duplicates(["mmsi", "t"]).reset_index(drop=True)
