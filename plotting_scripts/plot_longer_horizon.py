#!/usr/bin/env python3
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

def load_nse(csv_path):
    """Load hour→NSE series from a CSV with columns `hour,nse`."""
    df = pd.read_csv(csv_path)
    if 'hour' not in df.columns or 'nse' not in df.columns:
        raise ValueError(f"{csv_path} must contain 'hour' and 'nse' columns")
    return df['hour'].values, df['nse'].values

def main():
    parser = argparse.ArgumentParser(
        description="Plot NSE vs. forecast lead hour for two basins from CSVs"
    )
    parser.add_argument(
        '--csv',
        nargs=2,
        metavar=('CSV1','CSV2'),
        required=True,
        help='Paths to the two CSV files'
    )
    parser.add_argument(
        '--labels',
        nargs=2,
        metavar=('LABEL1','LABEL2'),
        help='Optional labels for each curve'
    )
    parser.add_argument(
        '--output',
        default='nse_vs_hour.png',
        help='Filename for the saved figure'
    )
    args = parser.parse_args()

    # derive labels from filenames if not provided
    if args.labels:
        lab1, lab2 = args.labels
    else:
        lab1 = os.path.splitext(os.path.basename(args.csv[0]))[0]
        lab2 = os.path.splitext(os.path.basename(args.csv[1]))[0]

    # load both series
    hrs1, nse1 = load_nse(args.csv[0])
    hrs2, nse2 = load_nse(args.csv[1])

    # plot
    plt.figure(figsize=(8,4))
    plt.plot(hrs1, nse1, linestyle='-', label=lab1)
    plt.plot(hrs2, nse2, linestyle='-', label=lab2)

    plt.xlabel("Forecast lead (hours)")
    plt.ylabel("NSE")
    plt.title("NSE vs. Forecast Lead Time")
    plt.grid(which='both', linestyle='--', alpha=0.5)

    # format y‐axis to two decimals
    ax = plt.gca()
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.2f'))

    plt.legend(title="Basin")
    plt.tight_layout()
    plt.savefig(args.output, dpi=500)
    print(f"Saved plot to {args.output}")
    plt.show()

if __name__ == "__main__":
    main()
