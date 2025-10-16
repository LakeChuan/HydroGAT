import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

def make_criterion(name: str):
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae": 
        return nn.L1Loss()
    if name == "l1": 
        return nn.L1Loss(reduction="mean")
    raise ValueError(f"Unsupported criterion: {name}")

def make_optimizer(params, model):
    opt = params["optimizer"].lower()
    lr = params["learning_rate"]; wd = params["lr_weight_decay"]
    if opt == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "sgd":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=lr, alpha=params["rmsprop_step_size"], eps=params["rmsprop_gamma"])
    raise ValueError(f"Unsupported optimizer: {opt}")

def make_scheduler(params, optimizer, total_train_steps: int):
    sch = params["scheduler"].lower()
    if sch == "cosine":
        return CosineAnnealingLR(optimizer, T_max=total_train_steps, eta_min=0.0)
    if sch == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=params["lr_scheduler_factor"],
            patience=params["lr_scheduler_patience"], verbose=True)
    raise ValueError(f"Unsupported scheduler: {sch}")
