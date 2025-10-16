"""High-level pipeline orchestrating discharge + precipitation merging.

Replaces the monolithic DrainageDataProcessor with smaller composable pieces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import pandas as pd
import geopandas as gpd

from .io import (
    PathConfig,
    load_target_nodes,
    load_all_discharge,
    load_precip_dataset,
    save_merged,
)
from .mapping import GridMapping, attach_precip_cells
from .gaps import summarize_negative, fill_all
from .travel_time import build_travel_time_map


class DischargePipeline:
    def __init__(
        self,
        paths: PathConfig,
        years: Iterable[int],
        months: Iterable[int],
        dry_run: bool = False,
    ):
        """High-level discharge processing pipeline.

        Parameters
        ----------
        paths : PathConfig
            Path configuration.
        years, months : Iterable[int]
            Temporal filtering selections.
        dry_run : bool, default False
            If True, perform all computation in-memory without creating or
            writing any output files or directories (no side-effects).
        """
        self.paths = paths
        self.years = list(years)
        self.months = list(months)
        self.dry_run = dry_run
        # Validate inputs; optionally skip creating output dir in dry-run
        self.paths.ensure(create_output_dir=not dry_run)
        self.output_csv = (
            self.paths.output_dir
            / f"{paths.basin_name}_merged_discharge_{self.years[0]}_{self.years[-1]}_months_{self.months[0]}_{self.months[-1]}.csv"
        )

    def run(self) -> pd.DataFrame:
        if not self.dry_run and self.output_csv.exists():
            print(f"Output already exists: {self.output_csv}")
            return pd.read_csv(self.output_csv)

        print("Loading target nodes…")
        gdf = load_target_nodes(self.paths.target_node_file)

        print("Loading precipitation dataset…")
        ds = load_precip_dataset(self.paths.precip_dir)
        if "latitude" in ds and "longitude" in ds:
            lats = ds["latitude"].values
            lons = ds["longitude"].values
        elif "lat" in ds and "lon" in ds:
            lats = ds["lat"].values
            lons = ds["lon"].values
        else:
            raise KeyError("Could not find lat/lon coordinate variables in dataset")

        print("Mapping gauges to precip grid…")
        grid = GridMapping(latitudes=lats, longitudes=lons)
        gdf = attach_precip_cells(gdf, grid)

        print("Loading discharge files…")
        discharge = load_all_discharge(
            self.paths.discharge_dir, self.years, self.months
        )

        # collapse discharge per station
        collapsed = discharge.groupby("ifc_ID")["discharge"].apply(list).reset_index()

        print("Extracting travel times…")
        tt_map = build_travel_time_map(
            self.paths.discharge_raw_dir, set(collapsed["ifc_ID"].astype(str))
        )
        collapsed["travel_time"] = (
            collapsed["ifc_ID"].astype(str).map(tt_map).astype("Int64")
        )

        print("Gap statistics before filling:")
        for _, row in collapsed.iterrows():
            stats = summarize_negative(row.discharge, row.ifc_ID)
            print(
                f"Station {stats.station_id}: negatives={stats.negative_count}, max_gap={stats.max_gap}, freq={stats.gap_frequencies}"
            )

        print("Filling gaps…")
        collapsed["discharge_filled"] = fill_all(collapsed["discharge"].tolist())
        collapsed.drop(columns=["discharge"], inplace=True)
        collapsed.rename(columns={"discharge_filled": "discharge"}, inplace=True)

        print("Merging attributes with spatial data…")
        gdf["ifc_ID"] = gdf["ifc_ID"].astype(str)
        merged = gdf.merge(collapsed, on="ifc_ID", how="left")

        if self.dry_run:
            print("[dry-run] Skipping save of merged CSV.")
        else:
            print("Saving CSV…")
            save_merged(merged, self.output_csv)
            print(f"Saved: {self.output_csv}")
        return merged
