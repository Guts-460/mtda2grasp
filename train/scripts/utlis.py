import csv
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import mdtraj as md
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

AA_MAP = {aa: (i + 1) / 20 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    name = cfg["run_name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("run_name must be a single safe directory name")
    output_root = (Path(__file__).resolve().parents[2] / "outputs" / "train").resolve()
    run = (output_root / name).resolve()
    if run.parent != output_root:
        raise ValueError("Run directory must be inside grasp/outputs/train")
    device = torch.device(cfg["device"] if cfg["device"] != "auto"
                          else "cuda:0" if torch.cuda.is_available() else "cpu")
    return cfg, run, device


def read_library(path):
    entries = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        fields = line.partition("#")[0].replace(",", " ").split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(f"{path}:{number}: expected code and sequence")
        code, sequence = fields
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", code) or code in entries or set(sequence) - AA_MAP.keys():
            raise ValueError(f"{path}:{number}: invalid or duplicate code/sequence")
        entries[code] = sequence
    if not entries or len({len(seq) for seq in entries.values()}) != 1:
        raise ValueError("Expected a nonempty library of equal-length sequences")
    return entries


def trajectory_chunks(cfg):
    for code, sequence in sorted(read_library(cfg["mutation_library"]).items()):
        folder = Path(cfg["dataset_outputs"]) / code
        topology = md.load_topology(str(folder / "topol.pdb"))
        residues = list(topology.residues)
        if topology.n_chains != 1 or "".join(res.code or "?" for res in residues) != sequence:
            raise ValueError(f"{code}: one chain matching mutations.txt is required")
        backbone = []
        for residue in residues:
            atoms = {atom.name: atom.index for atom in residue.atoms}
            if not {"N", "CA", "C", "O"} <= atoms.keys():
                raise ValueError(f"{code}: missing backbone atoms in {residue}")
            backbone.extend(atoms[name] for name in ("N", "CA", "C", "O"))
        heavy = np.array([a.index for a in topology.atoms if a.element.symbol != "H"])
        frame = 0
        for chunk in md.iterload(str(folder / "traj.xtc"), top=topology, chunk=cfg["chunk_size"]):
            coords = chunk.xyz[:, backbone] * 10  # nm to Å
            if not np.isfinite(chunk.xyz).all():
                raise ValueError(f"{code}: non-finite coordinates at frame {frame}")
            yield code, sequence, frame, chunk, coords, heavy
            frame += chunk.n_frames
        if frame == 0:
            raise ValueError(f"{code}: empty trajectory")


def condition(sequence):
    return np.asarray([AA_MAP[aa] for aa in sequence], dtype=np.float32)


def save_history(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_scale(values, axis=0):
    low = values.min(axis=axis)
    width = values.max(axis=axis) - low
    return low, np.where(width == 0, 1, width)


def train_cvae(cfg, run, device):
    coords, conditions = [], []
    for _, sequence, _, _, xyz, _ in trajectory_chunks(cfg):
        coords.append(xyz)
        conditions.append(np.repeat(condition(sequence)[None], len(xyz), axis=0))
    xyz = np.concatenate(coords)
    cond = np.concatenate(conditions)
    low, width = fit_scale(xyz.reshape(-1, 3))
    coords = ((xyz - low) / width).reshape(len(xyz), -1)
    if len(coords) < 2 or cfg["cvae_batch_size"] < 2:
        raise ValueError("CVAE BatchNorm requires at least two frames and batch size >= 2")
    batch = min(len(coords), cfg["cvae_batch_size"])
    loader = DataLoader(TensorDataset(torch.from_numpy(coords), torch.from_numpy(cond)),
                        batch_size=batch, shuffle=True, drop_last=len(coords) % batch == 1)
    model = CVAE(coords.shape[1], cond.shape[1], cfg["hidden_sizes"], cfg["latent_size"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["cvae_learning_rate"], weight_decay=1e-5)
    rows = []
    for epoch in range(1, cfg["cvae_epochs"] + 1):
        totals = np.zeros(3)
        count = 0
        for x, c in loader:
            x, c = x.to(device), c.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(x, c)
            mse, kl, loss = vae_loss(reconstruction, x, mu, logvar, cfg["beta"])
            (loss / len(x)).backward()
            optimizer.step()
            totals += [loss.item(), mse.item(), kl.item()]
            count += len(x)
        rows.append(dict(zip(("epoch", "loss", "mse", "kl"), [epoch, *(totals / count)])))
        save_history(run / "cvae-loss.csv", rows)
    torch.save({"model_state": model.state_dict(), "coordinate_min": torch.from_numpy(low),
                "coordinate_range": torch.from_numpy(width), "sequence_length": cond.shape[1],
                "hidden_sizes": cfg["hidden_sizes"], "latent_size": cfg["latent_size"]}, run / "cvae.pt")


def extract_cvae_features(cfg, run, device):
    checkpoint = torch.load(run / "cvae.pt", map_location="cpu", weights_only=True)
    length = checkpoint["sequence_length"]
    model = CVAE(length * 12, length, checkpoint["hidden_sizes"], checkpoint["latent_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    low = checkpoint["coordinate_min"].numpy()
    width = checkpoint["coordinate_range"].numpy()
    rows = {key: [] for key in ("code", "frame", "sequence", "mu", "logvar", "rg", "sasa")}
    with torch.inference_mode():
        for code, sequence, start, chunk, coords, heavy in trajectory_chunks(cfg):
            if len(sequence) != length:
                raise ValueError(f"{code}: sequence length differs from CVAE checkpoint")
            ca = coords[:, 1::4]
            rg = np.sqrt(((ca - ca.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1))
            sasa = md.shrake_rupley(chunk.atom_slice(heavy), probe_radius=0.14).sum(axis=1) * 100
            x = torch.from_numpy(((coords - low) / width).reshape(len(coords), -1)).to(device)
            c = torch.from_numpy(condition(sequence)).to(device).expand(len(coords), -1)
            mu, logvar = model.encoder(x, c)
            rows["code"].extend([code] * len(coords))
            rows["frame"].extend(range(start, start + len(coords)))
            rows["sequence"].extend([sequence] * len(coords))
            for key, values in (("mu", mu.cpu().numpy()), ("logvar", logvar.cpu().numpy()), ("rg", rg), ("sasa", sasa)):
                rows[key].extend(values)
    np.savez_compressed(run / "latent-features.npz", **{key: np.asarray(values) for key, values in rows.items()})


def mapping_pairs(features, cfg, seed):
    rng = np.random.default_rng(seed)
    latent = np.concatenate([features["mu"], features["logvar"]], axis=1)
    rg = features["rg"]
    sasa = np.sqrt(features["sasa"])
    codes = features["code"]
    datasets = [[], []]
    for code in np.unique(codes):
        rows = rng.permutation(np.flatnonzero(codes == code))
        if len(rows) < 2:
            raise ValueError(f"{code}: cmapping requires at least two frames")
        cut = min(len(rows) - 1, max(1, int(len(rows) * (1 - cfg["validation_fraction"]))))
        for groups, pool, cap in zip(datasets, (rows[:cut], rows[cut:]),
                                     (cfg["train_size_per_seq"], cfg["val_size_per_seq"])):
            # Sample distinct ordered pair IDs without rejection loops.
            total = len(pool) ** 2
            pairs = rng.choice(total, min(cap, total), replace=False)
            i, j = pool[pairs // len(pool)], pool[pairs % len(pool)]
            seq = condition(features["sequence"][rows[0]])
            x = np.column_stack((np.broadcast_to(seq, (len(i), len(seq))),
                                 sasa[j] - sasa[i], rg[j] - rg[i], latent[i])).astype(np.float32)
            groups.append((x, latent[j], codes[i], features["frame"][i], features["frame"][j]))
    return [tuple(np.concatenate(values) for values in zip(*groups)) for groups in datasets]


def mapping_config(cfg, seq_len, out_len):
    return SimpleNamespace(**{name: cfg[name] for name in (
        "d_model", "nhead", "num_encoder_layers", "dim_feedforward", "dropout", "d_proj", "d_h_head"
    )}, seq_token_len=seq_len, output_token_len=out_len)


def mmd_rbf(pred, target):
    if len(pred) < 2:
        return pred.new_zeros(())
    distance = torch.cdist(torch.cat((pred, target)), torch.cat((pred, target))).square()
    positive = distance.detach()[distance.detach() > 0]
    bandwidth = positive.median() if positive.numel() else distance.new_tensor(1)
    kernel = torch.exp(-distance / bandwidth.clamp_min(1e-12))
    n = len(pred)
    pp, tt = kernel[:n, :n], kernel[n:, n:]
    return (((pp.sum() - pp.trace() + tt.sum() - tt.trace()) / (n * (n - 1)))
            - 2 * kernel[:n, n:].mean()).clamp_min(0)


def train_cmapping(cfg, run, device, seed):
    with np.load(run / "latent-features.npz", allow_pickle=False) as features:
        train, val = mapping_pairs(features, cfg, seed)
    x_low, x_width = fit_scale(train[0])
    y_low, y_width = fit_scale(train[1])
    for name, (x, y, codes, source_frames, target_frames) in zip(("train", "val"), (train, val)):
        np.savez_compressed(run / f"cmapping-{name}-pairs.npz", inputs=(x-x_low)/x_width,
                            targets=(y-y_low)/y_width, code=codes,
                            source_frame=source_frames, target_frame=target_frames)
    def loader(data, shuffle):
        x, y = data[:2]
        ds = TensorDataset(torch.from_numpy((x-x_low)/x_width), torch.from_numpy((y-y_low)/y_width))
        return DataLoader(ds, batch_size=cfg["cmapping_batch_size"], shuffle=shuffle)

    train_loader, val_loader = loader(train, True), loader(val, False)
    out_len = train[1].shape[1]
    model_cfg = mapping_config(cfg, train[0].shape[1] - out_len - 2, out_len)
    model = ProteinTransformer(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["cmapping_learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    steps = len(train_loader) * cfg["cmapping_epochs"]
    warmup = min(cfg["warmup_steps"], steps - 1)
    scale = torch.from_numpy(y_width).to(device)
    thresholds = torch.arange(1, 6, device=device) / 10
    history = []
    best = float("inf")
    step = 0
    for epoch in range(1, cfg["cmapping_epochs"] + 1):
        row = {"epoch": epoch}
        for prefix, batches, training in (("train", train_loader, True), ("val", val_loader, False)):
            model.train(training)
            totals = np.zeros(8)
            count = 0
            with torch.set_grad_enabled(training):
                for x, y in batches:
                    x, y = x.to(device), y.to(device)
                    prediction = model(x)
                    mse = F.mse_loss(prediction, y)
                    mmd = mmd_rbf(prediction, y)
                    loss = mse + cfg["mmd_weight"] * mmd
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                        factor = ((step + 1) / warmup if step < warmup else
                                  0.5 * (1 + math.cos(math.pi * (step-warmup)/(steps-warmup))))
                        optimizer.param_groups[0]["lr"] = cfg["cmapping_learning_rate"] * factor
                        optimizer.step()
                        step += 1
                    error = ((prediction-y) * scale).abs()
                    accuracy = (error[..., None] < thresholds).float().mean(dim=(0, 1))
                    totals += len(x) * np.array([loss.item(), mse.item(), mmd.item(), *accuracy.tolist()])
                    count += len(x)
            keys = ("loss", "mse", "mmd", "acc_01", "acc_02", "acc_03", "acc_04", "acc_05")
            row.update({f"{prefix}_{k}": v / count for k, v in zip(keys, totals)})
        history.append(row)
        save_history(run / "cmapping-loss.csv", history)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({"model_state": model.state_dict(), "model_config": vars(model_cfg),
                        "input_min": torch.from_numpy(x_low), "input_range": torch.from_numpy(x_width),
                        "output_min": torch.from_numpy(y_low), "output_range": torch.from_numpy(y_width)},
                       run / "cmapping.pt")


class BN_Layer(nn.Module):
    def __init__(self, dim_z, tau, mu=True):

        super().__init__()
        self.tau = tau
        self.theta = nn.Parameter(torch.tensor(0.5))
        self.bn = nn.BatchNorm1d(dim_z, affine=False)
        self.mu = mu

    def forward(self, x):

        x = self.bn(x)
        if self.mu:
            gamma = torch.sqrt(self.tau + (1-self.tau)*torch.sigmoid(self.theta))
        else:
            gamma = torch.sqrt((1-self.tau)*torch.sigmoid(-self.theta))

        return gamma * x


class CVAEEncoder(nn.Module):

    def __init__(self, input_size, cond_size, hidden_sizes, latent_size, tau):

        super().__init__()
        self.fc1 = nn.Linear(input_size+cond_size, hidden_sizes[0])
        self.bn1 = nn.BatchNorm1d(hidden_sizes[0])

        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.bn2 = nn.BatchNorm1d(hidden_sizes[1])

        self.fc3 = nn.Linear(hidden_sizes[1], hidden_sizes[2])
        self.bn3 = nn.BatchNorm1d(hidden_sizes[2])

        self.fc4 = nn.Linear(hidden_sizes[2], hidden_sizes[3])
        self.bn4 = nn.BatchNorm1d(hidden_sizes[3])

        self.fc5 = nn.Linear(hidden_sizes[3], latent_size*2)

        self.bn_mu = BN_Layer(latent_size, tau, mu=True)
        self.bn_log = BN_Layer(latent_size, tau, mu=False)


    def forward(self, x, c):

        h = torch.cat([x,c], dim=1)
        h = F.leaky_relu(self.bn1(self.fc1(h)),0.1)
        h = F.leaky_relu(self.bn2(self.fc2(h)),0.1)
        h = F.leaky_relu(self.bn3(self.fc3(h)),0.1)
        h = F.leaky_relu(self.bn4(self.fc4(h)),0.1)

        mu, logv = self.fc5(h).chunk(2, dim=1)
        return self.bn_mu(mu), self.bn_log(logv)


class CVAEDecoder(nn.Module):

    def __init__(self, latent_size, cond_size, hidden_sizes, output_size):

        super().__init__()

        self.fc1 = nn.Linear(latent_size+cond_size, hidden_sizes[3])
        self.bn1 = nn.BatchNorm1d(hidden_sizes[3])

        self.fc2 = nn.Linear(hidden_sizes[3], hidden_sizes[2])
        self.bn2 = nn.BatchNorm1d(hidden_sizes[2])

        self.fc3 = nn.Linear(hidden_sizes[2], hidden_sizes[1])
        self.bn3 = nn.BatchNorm1d(hidden_sizes[1])

        self.fc4 = nn.Linear(hidden_sizes[1], hidden_sizes[0])
        self.bn4 = nn.BatchNorm1d(hidden_sizes[0])

        self.fc5 = nn.Linear(hidden_sizes[0], output_size)


    def forward(self, z, c):

        h = torch.cat([z,c], dim=1)
        h = F.leaky_relu(self.bn1(self.fc1(h)),0.1)
        h = F.leaky_relu(self.bn2(self.fc2(h)),0.1)
        h = F.leaky_relu(self.bn3(self.fc3(h)),0.1)
        h = F.leaky_relu(self.bn4(self.fc4(h)),0.1)

        return torch.sigmoid(self.fc5(h))#(torch.tanh(self.fc5(h)) + 1)/2


class CVAE(nn.Module):

    def __init__(self,input_size,cond_size,hidden_sizes,latent_size,tau=0.5):

        super().__init__()

        self.encoder = CVAEEncoder(input_size,cond_size,hidden_sizes,latent_size,tau)
        self.decoder = CVAEDecoder(latent_size,cond_size,hidden_sizes,input_size)

    def forward(self, x, c):

        mu, logv = self.encoder(x,c)
        z = mu + torch.exp(0.5*logv)*torch.randn_like(mu)
        recon = self.decoder(z,c)
        return recon, mu, logv


def vae_loss(recon, x, mu, logv, beta):

    mse = F.mse_loss(recon, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logv - mu.pow(2) - logv.exp())
    return mse, kld, mse + beta*kld


class ProteinTransformer(nn.Module):
    def __init__(self, config_cmap):
        super().__init__()
        self.config_cmap = config_cmap
        self.seq_proj = nn.Sequential(
            nn.Linear(1, config_cmap.d_proj),
            nn.LayerNorm(config_cmap.d_proj),
            nn.GELU(),
            nn.Dropout(config_cmap.dropout)
        )
        
        self.h_proj = nn.Sequential(
            nn.Linear(1, config_cmap.d_proj),
            nn.LayerNorm(config_cmap.d_proj),
            nn.GELU(),
            nn.Dropout(config_cmap.dropout)
        )
        self.condition_proj = nn.Sequential(
            nn.Linear(1, config_cmap.d_proj),
            nn.LayerNorm(config_cmap.d_proj),
            nn.GELU(),
            nn.Dropout(config_cmap.dropout)
        )

        self.joint_proj = nn.Linear(config_cmap.d_proj, config_cmap.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config_cmap.d_model,
            nhead=config_cmap.nhead,
            dim_feedforward=config_cmap.dim_feedforward,
            dropout=config_cmap.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config_cmap.num_encoder_layers
        )

        self.h_head = nn.Sequential(
            nn.LayerNorm(config_cmap.d_model),
            nn.Linear(config_cmap.d_model, config_cmap.d_model),
            nn.GELU(),
            nn.Dropout(config_cmap.dropout),
            nn.Linear(config_cmap.d_model, config_cmap.d_h_head),
            nn.GELU(),
            nn.Linear(config_cmap.d_h_head, 1)
        )

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        seq_len = self.config_cmap.seq_token_len
        output_token_len = self.config_cmap.output_token_len
        seq_feats = src[:, :seq_len]
        delta_sasa = src[:, seq_len:seq_len+1]
        delta_rg = src[:, seq_len+1:seq_len+2]
        h_feats = src[:, seq_len+2:]

        tokens = torch.cat((
            self.seq_proj(seq_feats[..., None]),
            self.condition_proj(torch.cat((delta_sasa, delta_rg), dim=1)[..., None]),
            self.h_proj(h_feats[..., None]),
        ), dim=1)
        encoded = self.transformer(self.joint_proj(tokens))
        return self.h_head(encoded[:, -output_token_len:, :]).squeeze(-1)
