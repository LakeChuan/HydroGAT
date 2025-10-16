import os
import re
import matplotlib.pyplot as plt

def parse_overall_metrics(file_path):
    """
    Parse the 'Overall metrics (stitched)' block and return a dict of metrics.
    """
    metrics = {}
    pattern = re.compile(r'^\s*(NSE|NRMSE|NMAE|MAPE%|KGE|PBIAS%?)\s*:\s*([-\d\.]+)')
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip().startswith("=== Overall metrics"):
                for _ in range(6):
                    metric_line = next(f, "")
                    m = pattern.match(metric_line.strip())
                    if m:
                        key = m.group(1).rstrip('%')
                        metrics[key] = float(m.group(2))
                break
    return metrics

def parse_eval_nse(file_path):
    with open(file_path) as f:
        text = f.read()
    # accept an optional leading − or +
    m = re.search(r"Best Test NSE:\s*([-+]?[0-9]+\.[0-9]+)", text)
    return float(m.group(1)) if m else None


def extract_noise_from_filename(filename):
    """
    Extract noise standard deviation from filename via 'noiseX.Y' pattern.
    """
    m = re.search(r'noise[_-]?(\d+(\.\d+)?)', filename)
    return float(m.group(1)) if m else None

def main():
    # ─── Configuration ──────────────────────────────────────────────
    input_dir = "/global/homes/s/sark777/HydroGNN/job/sensitivity_analysis"
    basins    = ["cedar-river-basin", "desmoines-river-basin"]
    metrics   = ["NSE", "KGE", "NMAE", "MAPE"]

    # Create subplots: 2 rows (one per basin), 1 column
    fig, axes = plt.subplots(1, len(basins), figsize=(10, 4), sharex=True)

    for ax, basin in zip(axes, basins):
        records = []
        # Collect records: (noise, stitched_metrics, eval_nse)
        for fname in sorted(os.listdir(input_dir)):
            if not fname.endswith(".out") or basin not in fname:
                continue
            noise = extract_noise_from_filename(fname)
            if noise is None or noise == 0:
                continue
            path      = os.path.join(input_dir, fname)
            stitched  = parse_overall_metrics(path)
            eval_nse  = parse_eval_nse(path)
            if stitched and eval_nse is not None:
                records.append((noise, stitched, eval_nse))

        # Sort by Best Test NSE (eval_nse) descending
        records.sort(key=lambda x: x[2], reverse=True)
        print(f"Found {len(records)} records for basin '{basin}'.")
        for r in records:
            print(f"{r[0]}: {r[1]}, Eval NSE: {r[2]}")

        # Extract x & y for plotting
        noises = [r[0] for r in records]
        for m in metrics:
            values = [r[1].get(m, float('nan')) for r in records]
            ax.plot(noises, values, marker='o', label=m)

        ax.set_title(basin.replace('-', ' ').title())
        ax.set_ylabel("Metric Value")
        ax.grid(True)
        ax.legend(loc="upper left")

    axes[0].set_xlabel("Noise Standard Deviation")
    axes[1].set_xlabel("Noise Standard Deviation")
    plt.tight_layout()

    # Save the figure
    out_dir = "sensitivity_plots"
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, "sensitivity_plot.png"), dpi=500, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()

