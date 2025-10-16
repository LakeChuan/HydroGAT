#!/usr/bin/env python3
import argparse
import dgl
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def load_graph(graph_file):
    graphs, _ = dgl.load_graphs(graph_file)
    return graphs[0]


def compute_event_corr(p, q, maxlag, thresh=1e-3):
    """
    Compute event‐based cross‐correlation:
      for each lag tau=0…maxlag compute Pearson r between
      {p[t] : p[t]>thresh and t+tau in range} and q[t+tau].
    p, q: 1D arrays of equal length
    """
    N = len(p)
    r = np.zeros(maxlag+1, dtype=float)
    for tau in range(maxlag+1):
        # only use indices t where event at p[t] > thresh AND t+tau < N
        valid = np.where((p > thresh) & (np.arange(N)+tau < N))[0]
        if len(valid) < 5:
            r[tau] = np.nan
            continue
        pt = p[valid]
        qt = q[valid + tau]
        # compute Pearson r:
        r[tau] = np.corrcoef(pt, qt)[0,1]
    return r


def process_basin(graph_file, max_lag, thresh):
    g = load_graph(graph_file)
    # precipitation in ndata['features'], discharge in ndata['labels']
    precip = g.ndata['features'].cpu().numpy()
    labels = g.ndata['labels'].cpu().numpy()

    # basin‐mean series
    p_bar = np.nanmean(precip, axis=0)
    valid = np.any(labels != -1, axis=1)
    q_bar = np.nanmean(np.where(labels == -1, np.nan, labels)[valid], axis=0)

    # standardize
    p_bar = (p_bar - p_bar.mean()) / (p_bar.std() + 1e-8)
    q_bar = (q_bar - q_bar.mean()) / (q_bar.std() + 1e-8)

    return compute_event_corr(p_bar, q_bar, max_lag, thresh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cedar", required=True)
    p.add_argument("--dsm",   required=True)
    p.add_argument("--max_lag", type=int, default=72)
    p.add_argument("--thresh", type=float, default=0.1,
                   help="Threshold on (standardized) p to count as an event")
    args = p.parse_args()

    plt.figure(figsize=(8,4))
    for label,path in [("Cedar",args.cedar),("Des Moines",args.dsm)]:
        r = process_basin(path, args.max_lag, args.thresh)
        lags = np.arange(len(r))
        plt.plot(lags, r*100, marker="o", label=label)   # *100 → %
    plt.xlabel("Lag (hours)")
    plt.ylabel("Event‐based $r$ (%)")
    plt.title("Precipitation triggered Discharge Correlation")
    ax = plt.gca()
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f%%'))
    plt.legend()
    plt.grid(linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("event_based_precip_qcorr.png", dpi=300)
    plt.show()


if __name__=="__main__":
    main()
