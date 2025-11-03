from plot_evaluation import plot_horizon_nse, plot_horizon_nse_per_target, plot_scatter_stitched, plot_seasonal_timeseries_grid, barplot_per_year_nse
from optim import make_criterion, make_optimizer, make_scheduler
from models.build_model import build_model
from dataloader import compute_season_boundaries_from_filename, initialize_dataloader, initialize_eval_dataloader
from dist_utils import init_distributed
from config import build_arg_parser, args_to_params
import csv
import pandas as pd
from preprocess import utils
import torch
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os
import sys
import math
import time
from torch.cuda.amp import autocast, GradScaler

# Add parent directory to path so imports work when oss is the repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train(graph_file, checkpoint_path, args, params, device, rank, world_size, local_rank):
    """Train the model using distributed training."""
    if rank == 0:
        print("Loading graph...")

    train_loader, val_loader, test_loader, graph, target_node_indices, train_sampler, discharge_min, discharge_max, _, _ = initialize_dataloader(
        graph_file, params, args)  # graph is now standardized

    if rank == 0:
        print(f"Initializing model on device {device}...")

    model = build_model(params["model"], params, device,
                        graph, args.use_distance, target_node_indices, args)

    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available(
    ) else None, find_unused_parameters=True)

    optimizer = make_optimizer(params, model)
    scheduler = make_scheduler(params, optimizer, total_train_steps)
    criterion = make_criterion(params["criterion"])

    best_val_loss = float('inf')

    if rank == 0:
        print("Starting training loop...")

    # Start timing
    start_time = time.time()
    scaler = GradScaler()
    for epoch in range(params["epochs"]):
        train_sampler.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.train()

        for batch_inputs, batch_future_precip, batch_labels in train_loader:
            # (batch_size, n_channels, input_steps, num_nodes)
            batch_inputs = batch_inputs.permute(
                0, 3, 1, 2).to(device, non_blocking=True)
            batch_future_precip = batch_future_precip.permute(
                0, 3, 1, 2).to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast():
                if params["model"] == "hydrogat":
                    predictions = model(batch_inputs, batch_future_precip)
                else:
                    predictions = model(
                        batch_inputs, batch_future_precip, graph)
                predictions = predictions[:, :,
                                          target_node_indices].permute(0, 2, 1)
                if params["criterion"].lower() == "weighted_mse":
                    loss = utils.weighted_mse_loss(predictions, batch_labels)
                else:
                    loss = criterion(predictions, batch_labels)

            # Backward pass using GradScaler for mixed precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if params["scheduler"].lower() == "cosine":
                scheduler.step()

        # Validate model
        val_loss, val_nse, val_pbias = evaluate(
            model, graph, val_loader, target_node_indices, device)

        # Save best model
        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.module.state_dict(), checkpoint_path)
            print(
                f"Rank {rank}: New Best Model Saved at Epoch {epoch+1} with Validation Loss: {val_loss:.4f} and NSE: {val_nse:.4f}")

        if params["scheduler"].lower() == "plateau":
            scheduler.step(val_loss)

        print(
            f"Rank {rank}: Epoch {epoch+1}/{params['epochs']} - Train Loss: {loss.item():.4f}, Validation Loss: {val_loss:.4f}, NSE: {val_nse:.4f}, PBIAS: {val_pbias:.2f}%")

    # End timing
    total_time = time.time() - start_time
    total_time_minutes = total_time / 60

    dist.destroy_process_group()
    return total_time, total_time_minutes, best_val_loss


def investigate_low_skill_targets(low_skill, label_cont, pred_cont, threshold=0.5):
    """Prints extra info or plots for low-skill targets."""
    print(f"\n--- Investigating Targets with NSE < {threshold} ---")
    for t, station_id, nse, pb in low_skill:
        obs = label_cont[t]
        pred = pred_cont[t]
        mean_obs = np.mean(obs)
        mean_pred = np.mean(pred)
        std_obs = np.std(obs)
        std_pred = np.std(pred)
        print(f"Target {t} [Station ID {station_id}]: Mean(obs)={mean_obs:.2f}, Mean(pred)={mean_pred:.2f}, Std(obs)={std_obs:.2f}, Std(pred)={std_pred:.2f}, NSE={nse:.3f}, PBIAS={pb:.2f}%")


def load_best_model(checkpoint_path, params, device, graph, target_node_indices, args):
    """Build model and load a checkpoint (handles DDP 'module.' prefix)."""
    model = build_model(params["model"], params, device,
                        graph, args.use_distance, target_node_indices, args)
    print(f"[Eval] Loading checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def generate_preds(model, test_loader, graph, target_node_indices, device, params, discharge_min, discharge_max):
    """
    Forward pass over test_loader, returns:
      all_preds, all_labels (both torch.Tensors on CPU): shape (N_samples, #targets, O)
      avg_loss_on_original_scale (float)
    """
    # choose criterion on original scale
    criterion = make_criterion(params["criterion"])

    all_preds, all_labels = [], []
    total_loss, total_count = 0.0, 0

    for batch_inputs, batch_future_precip, batch_labels in test_loader:
        batch_inputs = batch_inputs.permute(
            0, 3, 1, 2).to(device, non_blocking=True)
        batch_future_precip = batch_future_precip.permute(
            0, 3, 1, 2).to(device, non_blocking=True)
        batch_labels = batch_labels.to(
            device, non_blocking=True)  # (B, O, #targets)

        if params["model"] == "hydrogat":
            preds = model(batch_inputs, batch_future_precip)  # (B, O, N_all)
        else:
            preds = model(batch_inputs, batch_future_precip,
                          graph)  # (B, O, N_all)

        # keep only targets and reorder -> (B, #targets, O)
        preds = preds[:, :, target_node_indices].permute(0, 2, 1)

        # invert normalization to original scale
        preds_orig = utils.invert_min_max_normalize(
            preds, discharge_min, discharge_max, log_transform=True)
        labels_orig = utils.invert_min_max_normalize(
            batch_labels, discharge_min, discharge_max, log_transform=True)

        # loss on original scale
        batch_loss = criterion(preds_orig, labels_orig)
        batch_loss_val = batch_loss.mean().item()
        bs = batch_labels.size(0)
        total_loss += batch_loss_val * bs
        total_count += bs

        all_preds.append(preds_orig.cpu())
        all_labels.append(labels_orig.cpu())

    all_preds = torch.cat(all_preds,  dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    avg_loss = total_loss / total_count if total_count > 0 else 0.0
    return all_preds, all_labels, avg_loss


def evalute_metrics_on_unstitched_data(all_preds, all_labels):
    """Return overall metrics on the unstitched arrays (original scale)."""
    p = all_preds.reshape(-1).numpy()
    y = all_labels.reshape(-1).numpy()
    return {
        "nse": utils.compute_nse(y, p),
        "rmse": utils.compute_nrmse(y, p),
        "mae": utils.compute_nmae(y, p),
        "mape": utils.compute_mape(y, p),
        "kge": utils.compute_kge(y, p),
        "pbias": utils.compute_pbias(y, p),
    }


def derive_test_bounds(graph_file, params, args, graph):
    """Get season boundaries and split out the test-seasons bounds."""
    total_timesteps = int(graph.ndata["features"].shape[1])
    all_bounds = compute_season_boundaries_from_filename(
        graph_file, total_timesteps, args)
    train_count = int(params["train_seasons"])
    val_count = int(params["val_seasons"])
    test_bounds = all_bounds[train_count + val_count:]
    return all_bounds, test_bounds


def stitch_windows(all_preds, all_labels, I, O, test_bounds):
    """
    Stitch sliding-window forecasts into continuous series per target.

    Returns:
      pred_cont  : (n_targets, T_total)
      label_cont : (n_targets, T_total)
      label_len_lst: list of label lengths per test season (for plotting)
    """
    # compute lengths
    # raw hours per season
    L_list = [end - start for (start, end) in test_bounds]
    # num windows per season
    Nw_list = [L - I - O + 1 for L in L_list]
    # hours with labels per season
    label_len_lst = [L - I for L in L_list]

    # sanity
    N_total = int(all_preds.shape[0])
    assert sum(
        Nw_list) == N_total, f"Window count mismatch: got {N_total}, expected {sum(Nw_list)}"

    n_targets = int(all_preds.shape[1])
    T_total = int(sum(label_len_lst))

    pred_cont = np.zeros((n_targets, T_total), dtype=float)
    label_cont = np.zeros((n_targets, T_total), dtype=float)
    count_arr = np.zeros(T_total, dtype=float)

    P = all_preds.cpu().numpy()   # (N_total, n_targets, O)
    Y = all_labels.cpu().numpy()

    sample_cursor = 0
    time_cursor = 0
    for Nw, T_s in zip(Nw_list, label_len_lst):
        for i in range(Nw):
            for j in range(O):
                t = time_cursor + i + j
                pred_cont[:,  t] += P[sample_cursor + i, :, j]
                label_cont[:, t] += Y[sample_cursor + i, :, j]
                count_arr[t] += 1
        sample_cursor += Nw
        time_cursor += T_s

    valid = count_arr > 0
    pred_cont[:,  valid] /= count_arr[valid]
    label_cont[:, valid] /= count_arr[valid]
    return pred_cont, label_cont, label_len_lst


def write_station_csvs(checkpoint_path, pred_cont, label_cont, target_node_indices, node_to_station, params, args, label_len_lst, test_seasons):
    """Write per-station CSVs on original time axis (optional)."""
    input_h = int(params["input_steps"])
    first_test_year = int(params["year_end"]) - test_seasons + 1

    # build full DatetimeIndex for stitched labels
    dt_ranges = []
    for s, T_s in enumerate(label_len_lst):
        year = first_test_year + s
        start_utc = pd.Timestamp(year=year, month=int(
            params['month_start']), day=1, tz="UTC") + pd.Timedelta(hours=input_h)
        dt_ranges.append(pd.date_range(
            start=start_utc, periods=T_s, freq="h", tz="UTC"))
    dt_index = pd.DatetimeIndex(np.concatenate(
        [r.tz_convert("UTC").to_numpy(dtype="datetime64[ns]") for r in dt_ranges]))
    assert len(dt_index) == pred_cont.shape[1]

    base_ckpt, _ = os.path.splitext(checkpoint_path)
    out_dir = base_ckpt + "_station_csvs"
    os.makedirs(out_dir, exist_ok=True)

    station_ids_ordered = [int(node_to_station[int(nid)])
                           for nid in target_node_indices.cpu().numpy()]
    for idx, sid in enumerate(station_ids_ordered):
        df = pd.DataFrame({
            "datetime": dt_index,
            "discharge": pred_cont[idx, :].astype(float),
            "obs": label_cont[idx, :].astype(float)
        })[["datetime", "discharge", "obs"]]
        df[["discharge", "obs"]] = df[["discharge", "obs"]].round(2)
        df.to_csv(os.path.join(
            out_dir, f"{sid}.csv"), index=False, float_format="%.2f")

    print(
        f"[Eval] Wrote per-station CSVs ({len(station_ids_ordered)} files) to: {out_dir}")


def save_per_target_metrics_csv(checkpoint_path: str, per_target_metrics: list):
    """
    per_target_metrics items: (node_id, station_id, nse, rmse, mae, mape, kge, pbias)
    """
    base, _ = os.path.splitext(checkpoint_path)
    csv_path = base + "_per_target_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "station_id", "nse", "rmse",
                        "mae", "mape", "kge", "pbias_percent"])
        writer.writerows(per_target_metrics)
    print(f"[Eval] Saved per-target metrics to {csv_path}")
    return csv_path


def save_seasonal_csv(checkpoint_path: str, seasonal_records: list):
    base, _ = os.path.splitext(checkpoint_path)
    seasonal_csv = base + "_seasonal_nse.csv"
    pd.DataFrame(seasonal_records).to_csv(seasonal_csv, index=False)
    print(f"[Eval] Saved seasonal NSE per station to {seasonal_csv!r}")


def evaluate_best_model(graph_file, checkpoint_path, params, device, args):
    """Load the best model and evaluate on the test set (rank 0 only) on the original scale.
       Also plots observed (PBS) vs. predicted discharge for each target node.
    """
    # 1) Initialize data and get discharge scaling parameters.
    # Modify initialize_dataloader to return discharge_min and discharge_max.
    test_loader, graph, target_node_indices, discharge_min, discharge_max, node_to_station = initialize_eval_dataloader(
        graph_file, params, args, device, rank=0)
    model = load_best_model(checkpoint_path, params,
                            device, graph, target_node_indices, args)
    criterion = make_criterion(params["criterion"])

    # generate predictions on test set
    all_preds, all_labels, avg_loss = generate_preds(
        model, test_loader, graph, target_node_indices, device,
        params, discharge_min, discharge_max
    )

    # compute overall metrics on unstitched data
    m = evalute_metrics_on_unstitched_data(all_preds, all_labels)
    print(f"[Eval] Test Loss (orig scale): {avg_loss:.4f}")
    print("[Eval] Un-stitched overall metrics (orig scale): "
          f"NSE={m['nse']:.3f}, RMSE={m['rmse']:.3f}, MAE={m['mae']:.3f}, "
          f"MAPE={m['mape']:.2f}%, KGE={m['kge']:.3f}, PBIAS={m['pbias']:.2f}%")

    # plot hourly nse
    plot_horizon_nse(
        all_preds, all_labels,
        save_fig=checkpoint_path.replace(".pt", "_horizon_nse.png"),
        save_data=checkpoint_path.replace(".pt", "_horizon_nse.csv"),
    )

    # plot horizon per target nse
    station_labels = [str(node_to_station[int(nid)])
                      for nid in target_node_indices.cpu().numpy()]
    plot_horizon_nse_per_target(
        all_preds, all_labels, station_labels,
        save_fig=checkpoint_path.replace(".pt", "_horizon_per_target_nse.png"),
        save_data=checkpoint_path.replace(
            ".pt", "_horizon_per_target_nse.csv"),
    )

    # # --- Stitch the sliding-window predictions into a continuous series ---
    I = int(params["input_steps"])
    O = int(params["output_steps"])

    # Get season boundaries from the graph file and actual time length
    total_timesteps = int(graph.ndata["features"].shape[1])
    _, test_bounds = derive_test_bounds(graph_file, params, args, graph)
    pred_cont, label_cont, label_len_lst = stitch_windows(
        all_preds, all_labels, I, O, test_bounds)

    test_seasons = len(test_bounds)

    # Write per-station CSVs (optional)
    if getattr(args, "write_test_station_csvs", False):
        write_station_csvs(checkpoint_path, pred_cont, label_cont, target_node_indices, node_to_station,
                           params, args, label_len_lst, test_seasons)

    # Overall NSE on stitched series ---
    flat_obs = label_cont.ravel()
    flat_pred = pred_cont.ravel()
    nse_all = utils.compute_nse(flat_obs, flat_pred)
    rmse_all = utils.compute_nrmse(flat_obs, flat_pred)
    mae_all = utils.compute_nmae(flat_obs, flat_pred)
    mape_all = utils.compute_mape(flat_obs, flat_pred)
    kge_all = utils.compute_kge(flat_obs, flat_pred)
    pbias_all = utils.compute_pbias(flat_obs, flat_pred)

    print("\n=== Overall metrics (stitched) ===")
    print(f"NSE   : {nse_all:.3f}")
    print(f"NRMSE  : {rmse_all:.3f}%")
    print(f"NMAE   : {mae_all:.3f}%")
    print(f"MAPE% : {mape_all:.2f}%")
    print(f"KGE   : {kge_all:.3f}")
    print(f"PBIAS%: {pbias_all:.2f}%")

    # Compute metrics on the stitched series per target
    per_target_metrics = []   # (node_id, station_id, nse, pbias)
    low_skill = []            # same, but only for nse<0.5
    for idx, node_id in enumerate(target_node_indices):
        sid = node_to_station[int(node_id)]
        obs = label_cont[idx, :]
        pred = pred_cont[idx, :]

        nse_i = utils.compute_nse(obs, pred)
        rmse_i = utils.compute_nrmse(obs, pred)
        mae_i = utils.compute_nmae(obs, pred)
        mape_i = utils.compute_mape(obs, pred)
        kge_i = utils.compute_kge(obs, pred)
        pbias_i = utils.compute_pbias(obs, pred)

        per_target_metrics.append((
            node_id.item(), sid,
            nse_i, rmse_i, mae_i, mape_i, kge_i, pbias_i
        ))

        if nse_i < 0.5:
            low_skill.append((node_id.item(), sid, nse_i, pbias_i))

    print("\n=== Per-target metrics (stitched series) ===")
    print(f"{'Station':>8s} {'Node':>6s} {'NSE':>6s} {'RMSE':>6s} {'MAE':>6s} {'MAPE%':>7s} {'KGE':>6s} {'PBIAS%':>7s}")
    for (node_id, sid, nse_i, rmse_i, mae_i, mape_i, kge_i, pbias_i) in per_target_metrics:
        print(f"{sid:8d} {node_id:6d} {nse_i:6.3f} {rmse_i:6.3f} {mae_i:6.3f} {mape_i:7.2f} {kge_i:6.3f} {pbias_i:7.2f}")

    if low_skill:
        print("\nLow-skill stations (NSE < 0.5):")
        for node_id, sid, nse_i, pbias_i in low_skill:
            print(f"  Station {sid}: NSE={nse_i:.3f}, PBIAS={pbias_i:.2f}%, Node ID={node_id}, RMSE={rmse_i:.3f}, MAE={mae_i:.3f}, MAPE%={mape_i:.2f}%, KGE={kge_i:.3f}")

    # investigate_low_skill_targets(low_skill, label_cont, pred_cont)

    # write per-target metrics to CSV
    csv_path = save_per_target_metrics_csv(checkpoint_path, per_target_metrics)

    # create a scatter plot using the stitched data
    scatter_png = csv_path.replace(
        "_per_target_metrics.csv", "_scatter_stitched.png")
    plot_scatter_stitched(per_target_metrics, label_cont,
                          pred_cont, scatter_png)

    # Seasonal time-series: one panel per station
    seasonal_nses, seasonal_records = plot_seasonal_timeseries_grid(
        checkpoint_path, per_target_metrics,
        label_cont, pred_cont, label_len_lst, I, params, test_seasons
    )

    barplot_per_year_nse(checkpoint_path, seasonal_nses,
                         per_target_metrics, test_seasons, args)

    save_seasonal_csv(checkpoint_path, seasonal_records)
    return avg_loss, nse_all


def evaluate(model, graph, loader, target_node_indices, device):
    model.eval()

    # ------ FIRST PASS: gather all labels to compute their global mean for NSE ------
    all_targets = []
    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            # shape [batch, output_steps, #targets]
            all_targets.append(batch_labels.to(device))

    all_targets = torch.cat(all_targets, dim=0).reshape(-1)
    global_sum = all_targets.sum()
    global_count = torch.tensor(
        all_targets.numel(), device=device, dtype=torch.float)

    dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
    global_mean = global_sum / global_count

    # ------ SECOND PASS: compute SSE, SST, and also track total MSE ------
    sse = torch.tensor(0.0, device=device)
    sst = torch.tensor(0.0, device=device)
    # Sum of (observed - predicted) for PBIAS
    sum_diff = torch.tensor(0.0, device=device)
    # count how many elements we processed
    count_agg = torch.tensor(0.0, device=device)

    with torch.no_grad():
        for batch_inputs, batch_future_precip, batch_labels in loader:
            batch_inputs = batch_inputs.permute(0, 3, 1, 2).to(device)
            batch_future_precip = batch_future_precip.permute(
                0, 3, 1, 2).to(device)
            batch_labels = batch_labels.to(device)

            # forward pass
            if params["model"] == "hydrogat":
                preds = model(batch_inputs, batch_future_precip)
            else:
                preds = model(batch_inputs, batch_future_precip, graph)
            preds = preds[:, :, target_node_indices].permute(0, 2, 1)
            # => shape [batch, #targets, output_steps]

            # flatten predictions and labels
            preds_flat = preds.reshape(-1)
            labels_flat = batch_labels.reshape(-1)

            # SSE for MSE
            diff = labels_flat - preds_flat
            # sum of squared errors for this batch
            sse_batch = (diff * diff).sum()
            sse += sse_batch

            # For PBIAS calculation: sum of differences
            sum_diff += diff.sum()

            # also accumulate how many elements we have in this batch
            count_agg += preds_flat.shape[0]

            # for NSE
            diff_mean = labels_flat - global_mean
            sst_batch = (diff_mean * diff_mean).sum()
            sst += sst_batch

    # reduce across ranks
    dist.all_reduce(sse, op=dist.ReduceOp.SUM)
    dist.all_reduce(sst, op=dist.ReduceOp.SUM)
    dist.all_reduce(count_agg, op=dist.ReduceOp.SUM)
    # Reduce the sum of differences
    dist.all_reduce(sum_diff, op=dist.ReduceOp.SUM)

    # ------ Compute average MSE (val_loss) ------
    if count_agg > 0:
        val_loss = sse / count_agg  # MSE
    else:
        val_loss = torch.tensor(float('nan'), device=device)

    # ------ Compute global NSE ------
    nse_global = 1.0 - sse / \
        sst if sst > 0 else torch.tensor(float('nan'), device=device)

    # ------ Compute PBIAS ------
    pbias_global = 100.0 * sum_diff / \
        global_sum if global_sum > 0 else torch.tensor(
            float('nan'), device=device)

    return val_loss.item(), nse_global.item(), pbias_global.item()


if __name__ == "__main__":
    print("Starting the main in dist_train.py")
    args = build_arg_parser().parse_args()
    params = args_to_params(args)

    rank, world_size, device, local_rank = init_distributed(args.launcher)
    if rank == 0:
        print("\n##################\nHyperparameters:")
        for key, value in params.items():
            print(f"{key}: {value}")
        print("##################\n")

    # decide which sub-folder and suffix
    if args.target_only:
        suffix = "_catchment_edges_target_only"
    elif args.catchment_relationship:
        suffix = "_catchment_edges"
    elif args.use_distance:
        suffix = "_distance"
    elif args.catchment_relationship and args.use_distance:
        suffix = "_catchment_edges_distance"
    else:
        suffix = ""
    suffix += "_coordinates"  # to use the new graph with x and y coordinates
    # build the graph filename
    basename = (
        f"{params['basin_name']}_graph_"
        f"{params['year_start']}_{params['year_end']}_months_"
        f"{params['month_start']}-{params['month_end']}{suffix}.dgl"
    )
    graph_file = os.path.join(args.graph_dir, basename)

    # Set random seed for reproducibility
    utils.set_seed(42)

    if args.mode == "train":
        # create checkpoint directory if it doesn't exist
        os.makedirs(args.checkpoint_dir, exist_ok=True)

        # start with the common bits
        filename = f"{params['basin_name']}_{args.model}"

        # now add the rest
        filename += (
            f"_epoch{params['epochs']}"
            f"_lr{params['learning_rate']}"
            f"_patience{params['lr_scheduler_patience']}"
            f"_input{params['input_steps']}"
            f"_output{params['output_steps']}"
            f"_batch{params['batch_size']}"
            f"_control{params['control_str']}"
            f"_y{params['year_start']}_{params['year_end']}"
            f"_m{params['month_start']}-{params['month_end']}.pt"
        )

        checkpoint_path = os.path.join(args.checkpoint_dir, filename)

        print(f"Training model")
        total_time, total_time_minutes, best_val_loss = train(
            graph_file, checkpoint_path, args, params, device=device, rank=rank, world_size=world_size, local_rank=local_rank)
        print(f"Evaluating model at {checkpoint_path}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(
                graph_file, checkpoint_path, params, device, args)
            print(f"\n========== Training Summary ==========")
            print(
                f"Total Training Time: {total_time:.2f} seconds ({total_time_minutes:.2f} minutes)")
            print(f"Final Validation Loss: {best_val_loss:.4f}")
            print(f"Checkpoint saved at: {checkpoint_path}")
            print(f"\n========== Evaluation Summary ==========")
            print(
                f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
    elif args.mode == "evaluate":
        print(f"Evaluating model at {args.checkpoint}")
        if rank == 0:
            best_loss, best_nse = evaluate_best_model(
                graph_file, args.checkpoint, params, device, args)
            print(f"\n========== Evaluation Summary ==========")
            print(
                f"Best Test Loss: {best_loss:.4f}, Best Test NSE: {best_nse:.4f}")
            print("======================================\n")
