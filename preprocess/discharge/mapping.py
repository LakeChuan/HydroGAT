"""Spatial mapping utilities: map gauge locations to precipitation grid cells uniquely."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List
import numpy as np
import geopandas as gpd
from . import io


@dataclass
class GridMapping:
    latitudes: np.ndarray
    longitudes: np.ndarray

    def closest_unique(
        self, lat: float, lon: float, used: set
    ) -> Tuple[float, float, int, int]:
        lat_grid, lon_grid = np.meshgrid(self.latitudes, self.longitudes, indexing="ij")
        diffsq = (lat_grid - lat) ** 2 + (lon_grid - lon) ** 2
        order = np.argsort(diffsq.ravel())
        for idx in order:
            y, x = np.unravel_index(idx, diffsq.shape)
            if (y, x) not in used:
                used.add((y, x))
                return lat_grid[y, x], lon_grid[y, x], y, x
        # fallback
        y, x = np.unravel_index(order[0], diffsq.shape)
        return lat_grid[y, x], lon_grid[y, x], y, x


def attach_precip_cells(gdf: gpd.GeoDataFrame, grid: GridMapping) -> gpd.GeoDataFrame:
    used: set = set()
    lons: List[float] = []
    lats: List[float] = []
    grid_y: List[int] = []
    grid_x: List[int] = []
    for _, row in gdf.iterrows():
        lat, lon = row["LatitudeMe"], row["LongitudeM"]
        lat_p, lon_p, y, x = grid.closest_unique(lat, lon, used)
        lons.append(lon_p)
        lats.append(lat_p)
        grid_y.append(y)
        grid_x.append(x)
    gdf = gdf.copy()
    gdf["lon_prec"], gdf["lat_prec"], gdf["grid_y"], gdf["grid_x"] = (
        lons,
        lats,
        grid_y,
        grid_x,
    )
    return gdf
