import os, torch, torch.distributed as dist

def init_distributed(scheduler):
    """Initialize the distributed environment and set the device accordingly."""
    if scheduler.lower() == "slurm":
        rank = int(os.environ.get("SLURM_PROCID", 0))  # Global rank
        local_rank = int(os.environ.get("SLURM_LOCALID", 0))  # Local rank on node
    elif scheduler.lower() == "pbs":
        rank = int(os.environ.get("PMI_RANK", 0))  # Global rank
        local_rank = int(os.environ.get("PMI_LOCAL_RANK", 0))  # Local rank
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler}")

    world_size = int(os.environ.get("WORLD_SIZE", 1))  # Default to single process

    # Detect if CUDA is available
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        print(f"Debug: local_rank={local_rank}, Available GPUs={torch.cuda.device_count()}")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")  

    # Initialize process group only if running distributed
    if world_size > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", init_method="env://", world_size=world_size, rank=rank)
    
    print(f"Rank {rank} initialized with world size {world_size} on device {device} (CUDA: {use_cuda}).")

    return rank, world_size, device, local_rank
