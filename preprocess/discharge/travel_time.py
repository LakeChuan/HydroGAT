"""Travel time extraction utilities."""

from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
from typing import Dict

RAW_PATTERN = re.compile(r"(\d+)_data\.csv$")


def build_travel_time_map(raw_dir: Path, station_ids) -> Dict[str, int]:
    tt: Dict[str, int] = {}
    for p in raw_dir.glob("*.csv"):
        m = RAW_PATTERN.match(p.name)
        if not m:
            continue
        sid = m.group(1)
        if sid not in station_ids:
            continue
        df = pd.read_csv(p, usecols=["travel_time"])  # assumes column exists
        if not df.empty:
            tt[sid] = int(round(float(df["travel_time"].iat[0])))
    return tt
