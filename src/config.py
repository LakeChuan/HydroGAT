import argparse

def build_arg_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--graph_dir", type=str, help="Path to the graph file")
    p.add_argument("--checkpoint_dir", type=str, help="Path to save the checkpoint")
    p.add_argument("--launcher", type=str, required=True, choices=["slurm", "pbs"])
    p.add_argument("--mode", type=str, required=True, choices=["train", "evaluate"])
    p.add_argument("--checkpoint", type=str, required=False)
    p.add_argument("--catchment_relationship", action="store_true")
    p.add_argument("--target_only", action="store_true")
    p.add_argument("--use_distance", action="store_true")
    p.add_argument("--model", choices=["gcrnn","stgcnwave","hydrogat","rgcn","dcrnn","graphwavenet"], default="hydrogat")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--tgcn_hidden_size", type=int, default=32)
    p.add_argument("--cluster_attention", action="store_true")
    p.add_argument("--n_clusters", type=int, default=3)
    p.add_argument("--sensitivity_analysis", action="store_true")
    p.add_argument("--noise_std", type=float, default=0.1)
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--conv_type", type=str, default="gat", choices=["gcn","cheb","gat"])
    p.add_argument("--input_steps", type=int, default=72)
    p.add_argument("--hops", type=int, default=1)
    p.add_argument("--output_steps", type=int, default=12)
    p.add_argument("--control_str", type=str, default="TTSS")
    p.add_argument("--optimizer", type=str, default="adamw")
    p.add_argument("--scheduler", type=str, default="plateau")
    p.add_argument("--lr_weight_decay", type=float, default=1e-4)
    p.add_argument("--lr_scheduler_patience", type=int, default=5)
    p.add_argument("--lr_scheduler_factor", type=float, default=0.5)
    p.add_argument("--rmsprop_step_size", type=float, default=0.5)
    p.add_argument("--rmsprop_gamma", type=float, default=0.7)
    p.add_argument("--hidden_channels", type=int, nargs="+", default=[2,16,32,32,16,32])
    p.add_argument("--train_seasons", type=int, default=4)
    p.add_argument("--val_seasons", type=int, default=1)
    p.add_argument("--test_seasons", type=int, default=2)
    p.add_argument("--criterion", type=str, default="mse")
    p.add_argument("--year_start", type=int, default=2012)
    p.add_argument("--year_end", type=int, default=2018)
    p.add_argument("--month_start", type=int, default=5)
    p.add_argument("--month_end", type=int, default=9)
    p.add_argument("--s_heads", type=int, default=2)
    p.add_argument("--t_heads", type=int, default=2)
    p.add_argument("--basin_name", type=str, default="cedar-river-basin")
    p.add_argument("--write_test_station_csvs", action="store_true")
    return p

def args_to_params(args):

    if args.model == "hydrogat":
        args.learning_rate = 0.01

    return {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "input_steps": args.input_steps,
        "output_steps": args.output_steps,
        "control_str": args.control_str,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "lr_weight_decay": args.lr_weight_decay,
        "lr_scheduler_patience": args.lr_scheduler_patience,
        "lr_scheduler_factor": args.lr_scheduler_factor,
        "rmsprop_step_size": args.rmsprop_step_size,
        "rmsprop_gamma": args.rmsprop_gamma,
        "hidden_channels": args.hidden_channels,
        "train_seasons": args.train_seasons,
        "val_seasons": args.val_seasons,
        "test_seasons": args.test_seasons,
        "criterion": args.criterion,
        "year_start": args.year_start,
        "year_end": args.year_end,
        "month_start": args.month_start,
        "month_end": args.month_end,
        "spatial_heads": args.s_heads,
        "temporal_heads": args.t_heads,
        "basin_name": args.basin_name,
        "tgcn_hidden_size": args.tgcn_hidden_size,
        "hops": args.hops,
        "conv_type": args.conv_type,
    }
