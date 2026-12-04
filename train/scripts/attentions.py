import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from att_utlis import residue_attention
from utlis import ProteinTransformer, load_config


def main():
    parser = argparse.ArgumentParser(description="Extract mean per-residue cmapping attention")
    parser.add_argument("--config", type=Path, default=Path("config/train.json"))
    args = parser.parse_args()
    cfg, run, device = load_config(args.config)
    checkpoint = torch.load(run / "cmapping.pt", map_location="cpu", weights_only=True)
    model = ProteinTransformer(SimpleNamespace(**checkpoint["model_config"])).to(device).eval()
    splits = ("train", "val") if cfg["attention_split"] == "all" else (cfg["attention_split"],)
    if any(split not in ("train", "val") for split in splits):
        raise ValueError("attention_split must be train, val or all")
    batch_size = cfg["attention_batch_size"]
    if batch_size < 1:
        raise ValueError("attention_batch_size must be positive")
    model.load_state_dict(checkpoint["model_state"])
    layout = model.config_cmap
    sums = torch.zeros(layout.seq_token_len, dtype=torch.float64)
    count = 0
    with torch.inference_mode():
        for split in splits:
            with np.load(run / f"cmapping-{split}-pairs.npz", allow_pickle=False) as data:
                inputs = data["inputs"]
            if inputs.shape[1] != layout.seq_token_len + 2 + layout.output_token_len:
                raise ValueError("Saved pair inputs do not match the checkpoint")
            for start in range(0, len(inputs), batch_size):
                x = torch.from_numpy(inputs[start:start+batch_size]).to(device)
                sums += residue_attention(model, x).cpu().double().sum(dim=0)
                count += len(x)
    if not count or not torch.isfinite(sums).all() or sums.sum() <= 0:
        raise ValueError("No valid attention weights")
    average = sums.numpy() / count
    pd.DataFrame({
        "position": np.arange(1, len(average) + 1), "mean_attention": average,
        "normalized_attention": average / average.sum(), "pairs": count,
    }).to_csv(run / "residue-attention.csv", index=False)


if __name__ == "__main__":
    main()
