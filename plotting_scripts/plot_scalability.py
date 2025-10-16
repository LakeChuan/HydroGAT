import matplotlib.pyplot as plt
import os
import numpy as np

# Data
nodes = [1, 2, 4, 8, 16]
gpus = [n * 4 for n in nodes]
times = [22723.90, 11652.74, 5781.97, 2957.69, 1507]

# Plot
plt.figure(figsize=(6, 2))
x_positions = np.arange(len(gpus))
bars = plt.bar(x_positions, times, width=0.4)

# Baseline time for improvement calculation
baseline = times[0]
# Annotate with speedup starting from the second bar
for i, (bar, t) in enumerate(zip(bars, times)):
    if i == 0:
        continue
    speedup = baseline / t
    plt.text(bar.get_x() + bar.get_width() / 2, t * 1.1, f"{speedup:.1f}×", ha='center', va='bottom')

# Labeling
plt.xlabel('Number of GPUs')
plt.ylabel('Training Time (seconds)')
plt.title('Scalability of Training with Increasing GPUs')
plt.xticks(x_positions, gpus)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.yscale('log')
plt.ylim(bottom=1e2)
plt.minorticks_off()
# create directory if it doesn't exist
dir_name = "scalability_plots"

if not os.path.exists(dir_name):
    os.makedirs(dir_name)

plt.savefig(os.path.join(dir_name, 'scalability_plot.png'), dpi=500, bbox_inches='tight')
