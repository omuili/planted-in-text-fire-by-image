import yaml
import random
import numpy as np
import torch
import logging
from pathlib import Path

def load_config(path) -> dict:
    with open(path,'r') as f:
        config = yaml.safe_load(f)

    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name, log_file):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    console_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(log_file, mode="w")
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def run_dirs(config, run):
    """Checkpoint and results dirs for one run: run is an int training seed, or "unmodified"."""
    name = run if run == "unmodified" else f"seed{run}"
    ckpt = Path(config["paths"]["checkpoints"]) / name
    results = Path(config["paths"]["results"]) / name
    results.mkdir(parents=True, exist_ok=True)
    return ckpt, results
