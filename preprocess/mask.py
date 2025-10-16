import xarray as xr
import rioxarray
import matplotlib.pyplot as plt
import numpy as np
import os

class MaskProcessor:
    def __init__(self, flow_dir_file):
        ext = os.path.splitext(flow_dir_file)[1].lower()
        if ext in ['.nc', '.netcdf']:
            with xr.open_dataset(flow_dir_file) as ds:
                # Suppose the variable name is 'Band1'
                self.flow_data = ds['Band1']
                print("Opened NetCDF flow file.")
        elif ext in ['.tif', '.tiff']:
            with rioxarray.open_rasterio(flow_dir_file) as ds:
                # Typically dims: ('band', 'y', 'x')
                self.flow_data = ds.isel(band=0)
                print("Opened TIFF flow file with rioxarray.open_rasterio.")
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        # Diagnostics
        non_nan_count = int((~xr.ufuncs.isnan(self.flow_data)).sum().values)
        zero_count = int((self.flow_data == 0).sum().values)
        count_255 = int((self.flow_data == 255).sum().values)
        print(f"Number of non-NaN values in flow_data: {non_nan_count}")
        print(f"Number of 0 values in flow_data: {zero_count}")
        print(f"Number of 255 values in flow_data: {count_255}")
        print(f"Number of >0 values in flow_data: {int((self.flow_data > 0).sum().values)}")

    def clip(self, prec_input):
        """ Apply the mask to the specified precipitation data. """
        if isinstance(prec_input, str):
            with xr.open_dataset(prec_input) as prec_ds:
                return self._clip_dataset(prec_ds)
        elif isinstance(prec_input, xr.Dataset):
            return self._clip_dataset(prec_input)
        else:
            raise ValueError("prec_input must be a file path (str) or xarray.Dataset")

    def _clip_dataset(self, prec_ds):
        """
        1) Rename flow_data dims -> (lat, lon)
        2) Expand to match precipitation time dimension
        3) Plot actual flow direction for debug
        4) Create boolean mask from flow_data > 0
        5) Mask precipitation
        """
        print("=== Precipitation Dataset ===")
        print(prec_ds)

        print("=== Flow Data (original) ===")
        print(self.flow_data)

        # 1) Rename dims to match precipitation's lat/lon
        #    Typically, flow_data has dims ('y', 'x'), rename to ('lat', 'lon').
        flow_data_renamed = self.flow_data.rename({"y": "lat", "x": "lon"})
        
        # 2) Expand dims to match precipitation's time dimension -> shape (time, lat, lon)
        flow_data_3d = flow_data_renamed.expand_dims(time=prec_ds["time"])

        print("=== Flow Data (after rename & expand) ===")
        print(flow_data_3d)

        # 3) Debug plot the actual flow directions
        self.plot_debug(prec_ds, flow_data_3d)

        # 4) Create a boolean mask from flow_data_3d > 0
        flow_mask_3d = flow_data_3d > 0

        # 5) Apply the mask to precipitation: fill precip NaNs w/ 0, then keep only True cells
        masked_prec = (
            prec_ds["precipitation"]
            .fillna(0)
            .where(flow_mask_3d)
        )

        lat = masked_prec["lat"].values
        lon = masked_prec["lon"].values
        return masked_prec, lon, lat

    def plot_debug(self, prec_ds, flow_ds_3d, time_idx=0):
        """
        Plots a single time slice of precipitation and flow-direction data 
        using xarray's built-in plotting (pcolormesh under the hood).
        """
        # 1) Select the precipitation variable & slice by time
        if "precipitation" in prec_ds:
            prec_var = "precipitation"
        else:
            raise KeyError("Precipitation variable not found in prec_ds.")

        prec_slice = prec_ds[prec_var].isel(time=time_idx)

        # 2) If flow_ds_3d has time dimension, slice it; otherwise, just use it as is
        if "time" in flow_ds_3d.dims:
            flow_slice = flow_ds_3d.isel(time=time_idx)
        else:
            flow_slice = flow_ds_3d

        # 3) Create subplots
        fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

        # 4) Plot precipitation with xarray's .plot()
        #    x='lon', y='lat' ensures it uses those coords on the axes
        prec_slice.plot(x='lon', y='lat', cmap='viridis', ax=ax1)
        ax1.set_title(f"Precipitation at time={time_idx}")
        ax1.set_aspect('equal')  # optional, for a square-ish map aspect

        # 5) Plot flow direction
        flow_slice.plot(x='lon', y='lat', cmap='gray', ax=ax2)
        ax2.set_title(f"Flow Direction at time={time_idx}")
        ax2.set_aspect('equal')

        plt.tight_layout()
        plt.savefig("flow_debug.png", dpi=300)
