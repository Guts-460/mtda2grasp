import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from utlis import extract_cvae_features, load_config, train_cmapping, train_cvae


def main():
    parser = argparse.ArgumentParser(description="Train the GRASP CVAE and cmapping models")
    parser.add_argument("--config", type=Path, default=Path("config/train.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-cvae", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--skip-cmapping", action="store_true")
    args = parser.parse_args()
    cfg, run, device = load_config(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    if any(not isinstance(cfg[key], int) or cfg[key] < 1 for key in (
        "chunk_size", "cvae_epochs", "cmapping_epochs", "train_size_per_seq",
        "val_size_per_seq", "cvae_batch_size", "cmapping_batch_size",
    )) or not 0 < cfg["validation_fraction"] < 1:
        raise ValueError("Batch sizes, epoch counts, pair limits and validation fraction must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; output: {run}", flush=True)
    if not args.skip_cvae:
        train_cvae(cfg, run, device)
    if not args.skip_extract:
        extract_cvae_features(cfg, run, device)
    if not args.skip_cmapping:
        train_cmapping(cfg, run, device, seed)
    (run / "run-config.json").write_text(json.dumps(dict(cfg, seed=seed), indent=2) + "\n")


if __name__ == "__main__":
    main()
