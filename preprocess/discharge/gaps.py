"""Gap detection and interpolation utilities for discharge time series."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List
import numpy as np
import pandas as pd


@dataclass(slots=True)
class GapStats:
    station_id: str
    negative_count: int
    gap_frequencies: dict
    max_gap: int | None


def find_negative_gaps(values: Iterable[float]) -> List[int]:
    gaps: List[int] = []
    current = 0
    for v in values:
        if isinstance(v, (int, float)) and v < 0:
            current += 1
        else:
            if current > 0:
                gaps.append(current)
                current = 0
    if current > 0:
        gaps.append(current)
    return gaps


def summarize_negative(values: List[float], station_id: str) -> GapStats:
    neg_count = sum(1 for v in values if isinstance(v, (int, float)) and v < 0)
    gaps = find_negative_gaps(values)
    if gaps:
        counts = Counter(gaps)
        return GapStats(station_id, neg_count, dict(counts), max(gaps))
    return GapStats(station_id, neg_count, {}, None)


def interpolate_series(values: List[float]) -> List[float]:
    s = pd.Series(values).where(lambda x: x >= 0, np.nan)
    s = s.interpolate(method="linear", limit=3, limit_direction="both")
    s = s.interpolate(method="polynomial", order=2, limit=24, limit_direction="both")
    return s.fillna(s.mean()).tolist()


def fill_all(discharge_col: List[List[float]]) -> List[List[float]]:
    return [
        interpolate_series(lst) if isinstance(lst, list) and lst else lst
        for lst in discharge_col
    ]
