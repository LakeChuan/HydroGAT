"""I/O utilities for discharge processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import pandas as pd
import xarray as xr
import geopandas as gpd
from typing import Iterable, List


@dataclass(slots=True)
class PathConfig:
    basin_name: str
    target_node_file: Path
    discharge_dir: Path  # processed/filled discharge CSVs
    discharge_raw_dir: Path  # raw discharge CSVs with travel_time
    precip_dir: Path  # directory containing monthly precipitation NetCDFs
    output_dir: Path

    def ensure(self, create_output_dir: bool = True) -> None:
        """Validate required input paths. Optionally create output directory.

        Parameters
        ----------
        create_output_dir : bool, default True
            If False, do not create (or modify) the output directory. Useful for
            dry-run/testing where filesystem side-effects should be avoided.
        """
        if not self.target_node_file.is_file():
            raise FileNotFoundError(self.target_node_file)
        for d in [self.discharge_dir, self.discharge_raw_dir, self.precip_dir]:
            if not d.is_dir():
                raise FileNotFoundError(d)
        if create_output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)


DISCHARGE_FILLED_PATTERN = re.compile(r"filled_(\d+)_data.*\.csv$")
DISCHARGE_RAW_PATTERN = re.compile(r"(\d+)_data\.csv$")


def list_discharge_csvs(discharge_dir: Path) -> List[Path]:
    return sorted(
        p
        for p in discharge_dir.glob("*.csv")
        if DISCHARGE_FILLED_PATTERN.search(p.name)
    )


def load_discharge_csv(
    path: Path, years: Iterable[int], months: Iterable[int]
) -> pd.DataFrame:
    df = pd.read_csv(path)
    # unify datetime
    df["datetime"] = pd.to_datetime(
        df["datetime"]
        .astype(str)
        .str.strip()
        .str.replace(r"^(\d{4}-\d{2}-\d{2})$", r"\1 00:00:00", regex=True)
    )
    df = df[df["datetime"].dt.year.isin(years) & df["datetime"].dt.month.isin(months)]
    m = DISCHARGE_FILLED_PATTERN.search(path.name)
    df["ifc_ID"] = m.group(1) if m else None
    return df


def load_all_discharge(
    discharge_dir: Path, years: Iterable[int], months: Iterable[int]
) -> pd.DataFrame:
    frames = [
        load_discharge_csv(p, years, months) for p in list_discharge_csvs(discharge_dir)
    ]
    if not frames:
        return pd.DataFrame(columns=["datetime", "discharge", "ifc_ID"])
    return pd.concat(frames, ignore_index=True)


def load_precip_dataset(precip_dir: Path) -> xr.Dataset:
    first = next(iter(sorted(precip_dir.glob("*.nc"))))
    ds = xr.open_dataset(first)
    return ds


def load_target_nodes(path: Path) -> gpd.GeoDataFrame:
    return gpd.read_file(path)


def save_merged(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
