import os
import json
import time
import math
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from Bio.PDB import PDBParser
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast

from openmm.app import *
from openmm import *
from openmm.unit import *
from pdbfixer import PDBFixer

import MDAnalysis as mda
from MDAnalysis.analysis import rms, align
import freesasa



# torch.manual_seed(42)
# torch.cuda.manual_seed_all(42)
# np.random.seed(42)

####################################
######### Training CVAE ############
####################################

AA_MAP = {
 'A':1/20,'C':2/20,'D':3/20,'E':4/20,'F':5/20,'G':6/20,'H':7/20,'I':8/20,'K':9/20,'L':10/20,
 'M':11/20,'N':12/20,'P':13/20,'Q':14/20,'R':15/20,'S':16/20,'T':17/20,'V':18/20,'W':19/20,'Y':1
}


def load_sequence_map(seq_file):
    seq_map = {}
    with open(seq_file) as f:
        for line in f:
            pdb, seq = line.strip().split(",")
            seq_map[pdb] = torch.tensor([AA_MAP[a] for a in seq],dtype=torch.float32)
    return seq_map


class ProteinDataset(Dataset):
    def __init__(self, pdb_dir, seq_file, scaler_path=None):

        self.pdb_dir = pdb_dir
        self.seq_map = load_sequence_map(seq_file)
        self.scaler_path = scaler_path

        self.pdbcodes = sorted(self.seq_map.keys())
        self.pdb_paths = []

        for pdbcode in self.pdbcodes:
            subdir = os.path.join(pdb_dir, pdbcode)
            if not os.path.isdir(subdir):
                continue

            for f in os.listdir(subdir):
                if f.endswith(".pdb"):
                    self.pdb_paths.append((pdbcode, os.path.join(subdir, f)))

        print(f"Found {len(self.pdb_paths)} PDB files")

        scaler_loaded = False
        if scaler_path and os.path.exists(scaler_path):
            print(f"Loading scaler from: {scaler_path}")

            try:
                self.scaler = joblib.load(scaler_path)
                scaler_loaded = True

            except Exception as e:
                print(f"Scaler loading failed: {e}")

        if not scaler_loaded:
            self.all_coords = []
            for pdbcode, pdb_path in tqdm(self.pdb_paths, desc="Collecting coordinates"):
                coords = self._load_pdb_coords(pdb_path)
                if coords is not None:
                    self.all_coords.append(coords)

            if len(self.all_coords) == 0:
                raise ValueError("No valid coordinates found!")

            self.scaler = MinMaxScaler()
            print("Fitting scaler...")
            self.scaler.fit(np.concatenate(self.all_coords, axis=0))

            if scaler_path:
                os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
                joblib.dump(self.scaler, scaler_path)
                print(f"Scaler saved to: {scaler_path}")

        self.data = []
        self.conds = []

        for pdbcode, pdb_path in tqdm(self.pdb_paths, desc="Loading & normalizing"):

            coords = self._load_pdb_coords(pdb_path)
            if coords is None:
                continue
            self.data.append(self.scaler.transform(coords).flatten())
            self.conds.append(self.seq_map[pdbcode])

        self.data = torch.tensor(np.array(self.data),dtype=torch.float32)
        self.conds = torch.stack(self.conds)
        print(f"Loaded {len(self.data)} samples")


    def _load_pdb_coords(self, pdb_path):
        parser = PDBParser(QUIET=True)
        try:
            structure = parser.get_structure('protein', pdb_path)
            coords = []
            for model in structure:
                for chain in model:
                    residues = list(chain)
                    for residue in residues:
                        atoms = {}
                        for atom in residue:
                            name = atom.get_name().strip()
                            if name in ("N","CA","C","O"):
                                atoms[name] = atom.coord
    
                        if all(k in atoms for k in ["N", "CA", "C", "O"]):
                            coords.append(atoms["N"])
                            coords.append(atoms["CA"])
                            coords.append(atoms["C"])
                            coords.append(atoms["O"])
            return np.asarray(coords, dtype=np.float32)
        except Exception as e:
            print(f"Error loading {pdb_path}: {e}")
            return None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.conds[idx]

    def get_scaler(self):
        return self.scaler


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

def train_cvae(config_path):

    with open(config_path, "r") as f:
        config = json.load(f)

    device = torch.device(config["gpu"])
    dataset = ProteinDataset(config["pdb_dir"], config["seq_file"], scaler_path=config["cvae_scaler_path"])

    loader = DataLoader(dataset, batch_size=config["cvae_batch_size"], shuffle=True)

    x,c = next(iter(loader))
    x_size = x.shape[1]
    c_size = c.shape[1]

    model = CVAE(x_size, c_size, config["hidden_sizes"], config["latent_size"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["cvae_learning_rate"], weight_decay=1e-5)

    os.makedirs(os.path.dirname(config["cvae_save_path"]), exist_ok=True)
    os.makedirs(os.path.dirname(config["cvae_loss_save_path"]), exist_ok=True)

    with open(config["cvae_loss_save_path"], "w") as f:
        f.write("Epoch\tRecon\tKLD\tTotal\n")

    model.train()

    for epoch in range(config["cvae_epochs"]):

        rec = 0.0
        kld = 0.0
        tot = 0.0

        for x,c in loader:

            x = x.to(device)
            c = c.to(device)

            optimizer.zero_grad()
            recon, mu, logv = model(x,c)

            mse, kl, loss = vae_loss(recon, x, mu, logv, config["beta"])

            loss.backward()
            optimizer.step()

            rec += mse.item()
            kld += kl.item()
            tot += loss.item()

        rec /= len(loader.dataset)
        kld /= len(loader.dataset)
        tot /= len(loader.dataset)

        print(
            f"Epoch {epoch+1}: "
            f"Recon={rec:.4f} "
            f"KLD={kld:.4f} "
            f"Total={tot:.4f}"
        )

        with open(config["cvae_loss_save_path"], "a") as f:
            f.write(
                f"{epoch+1}\t"
                f"{rec:.6f}\t"
                f"{kld:.6f}\t"
                f"{tot:.6f}\n"
            )

    torch.save(model.state_dict(), config["cvae_save_path"])
    print("Block 1: Training CVAE finished.")
    

####################################
##### Low-dimensional features #####
####################################

def load_pdb_coords(pdb_path):
    parser = PDBParser(QUIET=True)

    try:
        structure = parser.get_structure("protein", pdb_path)
        coords = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    atoms = {}

                    for atom in residue:
                        name = atom.get_name().strip()
                        if name in ("N", "CA", "C", "O"):
                            atoms[name] = atom.coord

                    if all(k in atoms for k in ["N", "CA", "C", "O"]):
                        coords.append(atoms["N"])
                        coords.append(atoms["CA"])
                        coords.append(atoms["C"])
                        coords.append(atoms["O"])

        return np.asarray(coords, dtype=np.float32)

    except Exception:
        return None


def extract_cvae_features(config_path):
    # ======================================================
    # Load Config
    # ======================================================
    with open(config_path, "r") as f:
        config = json.load(f)

    CSV_FILE = config["csv_file"]
    PDB_DIR = config["pdb_dir"]
    SEQ_FILE = config["seq_file"]

    MODEL_PATH = config["cvae_save_path"]
    SCALER_PATH = config["cvae_scaler_path"]

    # OUTPUT_JSON_PATH = config["data_pre_pairwise"]

    hidden_sizes = config["hidden_sizes"]
    latent_size = config["latent_size"]
    
    device = torch.device(config["gpu"])

    df = pd.read_csv(CSV_FILE)
    required_cols = ["PDB_Code", "Structure_ID", "Rg", "SASA"]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df[required_cols]

    print(f"Loaded {len(df)} structures")

    # ======================================================
    # Sequence map
    # ======================================================
    print("Loading sequences...")
    seq_map = load_sequence_map(SEQ_FILE)

    # ======================================================
    # Scaler
    # ======================================================
    print("Loading scaler...")
    scaler = joblib.load(SCALER_PATH)

    # ======================================================
    # Infer model input size
    # ======================================================
    print("Detecting input size...")

    x_size = None
    c_size = None

    for _, row in df.iterrows():
        code = row["PDB_Code"]
        sid = row["Structure_ID"]
        pdb_path = os.path.join(PDB_DIR, code, f"{sid}_aligned.pdb")

        if not os.path.exists(pdb_path):
            continue
        coords = load_pdb_coords(pdb_path)
        
        if coords is not None:
            x_size = coords.size
            c_size = len(seq_map[code])
            break

    if x_size is None:
        raise RuntimeError("Could not determine x_size from dataset.")

    print(f"Detected x_size = {x_size}")
    print(f"Detected c_size = {c_size}")

    # ======================================================
    # Load Model
    # ======================================================
    print("Initializing CVAE model...")
    model = CVAE(input_size=x_size, cond_size=c_size, hidden_sizes=hidden_sizes, latent_size=latent_size).to(device)

    print("Loading trained weights...")
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)

    model.load_state_dict(state_dict)
    model.eval()

    # ======================================================
    # Main Loop
    # ======================================================
    print("Encoding structures...")
    results = {}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Encoding structures"):

        code = row["PDB_Code"]
        sid = row["Structure_ID"]
        Rg = float(row["Rg"])
        SASA = float(row["SASA"])
        pdb_path = os.path.join(PDB_DIR, code, f"{sid}_aligned.pdb")

        if not os.path.exists(pdb_path):
            continue
        coords = load_pdb_coords(pdb_path)

        if coords is None:
            continue

        if code not in seq_map:
            continue

        # ==================================
        # Normalize coordinates
        # ==================================
        coords_norm = scaler.transform(coords).flatten()

        x = torch.tensor(coords_norm, dtype=torch.float32).unsqueeze(0).to(device)
        c = seq_map[code].unsqueeze(0).to(device)

        # ==================================
        # Encode
        # ==================================
        with torch.no_grad():
            mu, logv = model.encoder(x, c)

        # ==================================
        # Save
        # ==================================
        results[f"{code}_{sid}"] = {
            "code": code,
            "data": {
                "sequence": seq_map[code].squeeze(0).cpu().numpy().tolist(),
                "ID": sid,
                "SASA": SASA,
                "Rg": Rg,
                "Mu": mu.squeeze(0).cpu().numpy().tolist(),
                "Logvar": logv.squeeze(0).cpu().numpy().tolist()
            }
        }

    # ======================================================
    # Save JSON
    # ======================================================
    # os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)

    # with open(OUTPUT_JSON_PATH, "w") as f:
    #    json.dump(results, f, indent=2)

    #print(
    #    f"\nSaved {len(results)} entries "
    #    f"to {OUTPUT_JSON_PATH}"
    #)
    

####################################
######### Training cmapping ########
####################################

# =========================================================
# Transformer Encoder (unchanged)
# =========================================================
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

        tokens = []
        for i in range(seq_feats.shape[1]):
            tokens.append(self.seq_proj(seq_feats[:, i:i+1]))
        tokens.append(self.condition_proj(delta_sasa))
        tokens.append(self.condition_proj(delta_rg))
        for i in range(h_feats.shape[1]):
            tokens.append(self.h_proj(h_feats[:, i:i+1]))

        x = self.joint_proj(torch.stack(tokens, dim=1))
        encoded = self.transformer(x)

        h_tokens = encoded[:, -output_token_len:, :]
        
        return self.h_head(h_tokens).squeeze(-1)
    
        # h_pred = self.h_head(h_tokens).squeeze(-1)
        # final_pred = h_feats + h_pred
        # return final_pred

# =========================================================
# MMD Helper Functions
# =========================================================
def rbf_kernel(X, Y, sigma=None):
    XX = (X ** 2).sum(dim=1, keepdim=True)
    YY = (Y ** 2).sum(dim=1, keepdim=True)
    XY = X @ Y.T
    dist_sq = XX - 2 * XY + YY.T

    if sigma is None:
        pairwise_dists = dist_sq[dist_sq > 0]
        if pairwise_dists.numel() == 0:
            sigma = 1.0
        else:
            median_dist = torch.median(pairwise_dists)
            sigma = torch.sqrt(median_dist / 2.0).detach()
    
    K = torch.exp(-dist_sq / (2 * sigma ** 2))
    return K


def mmd_rbf(pred, target, sigma=None):
    B = pred.size(0)
    if B < 2:
        return torch.tensor(0.0, device=pred.device)

    K_XX = rbf_kernel(pred, pred, sigma)
    K_YY = rbf_kernel(target, target, sigma)
    K_XY = rbf_kernel(pred, target, sigma)

    mmd_sq = (
        (K_XX.sum() - K_XX.trace()) / (B * (B - 1)) +
        (K_YY.sum() - K_YY.trace()) / (B * (B - 1)) -
        2 * K_XY.sum() / (B * B)
        )
    return torch.clamp(mmd_sq, min=0.0)

def config_cmap_pre(config_path):
    
    with open(config_path, "r") as f:
        config = json.load(f)

    # =========================================================
    # Configurations
    # =========================================================
    class Config_cmap:
        d_model = config["d_model"]
        nhead = config["nhead"]
        num_encoder_layers = config["num_encoder_layers"]
        dim_feedforward = config["dim_feedforward"]
        dropout = config["dropout"]
        d_proj = config["d_proj"]
        d_h_head = config["d_h_head"]
        batch_size = config["cmapping_batch_size"]
        num_epochs = config["cmapping_epochs"]
        learning_rate = config["cmapping_learning_rate"]
        weight_decay = config["weight_decay"]
        grad_clip = config["grad_clip"]
        warmup_steps = config["warmup_steps"]
        
        # mmd_weight = config["mmd_weight"]

        # dataset_path = config["data_pre_pairwise"]
        # model_save_path = config["cmapping_save_path"]
        # loss_save_path = config["cmapping_loss_save_path"]

        input_token_len = None
        seq_token_len = None
        output_token_len = config["latent_size"] * 2

        # train_size_per_seq = config["train_size_per_seq"]
        # val_size_per_seq = config["val_size_per_seq"]
        
        device_cmap = config["gpu"]
        
    return Config_cmap(), config

def train_cmapping(config_path):

    config_cmap, config = config_cmap_pre(config_path)
    device = torch.device(config_cmap.device_cmap if torch.cuda.is_available() else "cpu")

    print(f"train size for each code: {config_cmap.train_size_per_seq}, & val size: {config_cmap.val_size_per_seq}")

    # =========================================================
    # Dataset
    # =========================================================
    class MappingProteinDataset(Dataset):
        def __init__(self, path, train_size_per_seq, val_size_per_seq):
            with open(path, "r") as f:
                raw = json.load(f)

            # =====================================================
            # Group by code
            # =====================================================
            code_groups = {}
            for key, record in raw.items():
                code = record["code"]

                if code not in code_groups:
                    code_groups[code] = []

                code_groups[code].append({
                    "sequence": np.array(record["data"]["sequence"], dtype=np.float32),
                    "SASA": record["data"]["SASA"],
                    "Rg": record["data"]["Rg"],
                    "Mu": record["data"]["Mu"],
                    "Logvar": record["data"]["Logvar"]
                })

            # =====================================================
            # Auto detect dimensions
            # =====================================================
            first_record = next(iter(raw.values()))

            seq_len = len(first_record["data"]["sequence"])
            latent_dim = len(first_record["data"]["Mu"])

            assert len(first_record["data"]["Logvar"]) == latent_dim

            config_cmap.seq_token_len = seq_len
            config_cmap.input_token_len = seq_len + 2 + 2 * latent_dim
            config_cmap.output_token_len = 2 * latent_dim

            print(f"Detected sequence length: {seq_len}, latent dimension: {latent_dim}")

            print(f"Input token length: {config_cmap.input_token_len}, Output token length: {config_cmap.output_token_len}")

            # =====================================================
            # Containers
            # =====================================================
            train_inputs = []
            train_outputs = []

            val_inputs = []
            val_outputs = []

            # =====================================================
            # Per-code split
            # =====================================================
            for code, records in code_groups.items():

                n_records = len(records)
                if n_records < 2:
                    print(f"[Warning] Skip {code}: only {n_records} structures")
                    continue

                # -----------------------------------------------
                # Structure-level split (80/20)
                # -----------------------------------------------
                indices = np.random.permutation(n_records)
                split_idx = max(1, int(0.8 * n_records))

                train_idx = indices[:split_idx]
                val_idx = indices[split_idx:]

                # 防止 val 为空
                if len(val_idx) == 0:
                    val_idx = train_idx[-1:]
                    train_idx = train_idx[:-1]

                # =====================================================
                # Train pair sampling (without replacement)
                # =====================================================
                max_train_pairs = len(train_idx) * len(train_idx)
                n_train_pairs = min(train_size_per_seq, max_train_pairs)

                train_pairs = []
                used_train_pairs = set()

                while len(train_pairs) < n_train_pairs:

                    i = np.random.choice(train_idx)
                    j = np.random.choice(train_idx)

                    pair = (int(i), int(j))
                    if pair in used_train_pairs:
                        continue

                    used_train_pairs.add(pair)
                    train_pairs.append(pair)

                # =====================================================
                # Val pair sampling (without replacement)
                # =====================================================
                max_val_pairs = len(val_idx) * len(val_idx)

                n_val_pairs = min(val_size_per_seq, max_val_pairs)
                val_pairs = []
                used_val_pairs = set()
                while len(val_pairs) < n_val_pairs:

                    i = np.random.choice(val_idx)
                    j = np.random.choice(val_idx)
                    pair = (int(i), int(j))

                    if pair in used_val_pairs:
                        continue

                    used_val_pairs.add(pair)
                    val_pairs.append(pair)

                print(
                    f"{code}: "
                    f"{len(train_idx)} train structures, "
                    f"{len(val_idx)} val structures | "
                    f"{len(train_pairs)} train pairs, "
                    f"{len(val_pairs)} val pairs"
                )

                # -----------------------------------------------
                # Process train pairs
                # -----------------------------------------------
                for i, j in train_pairs:
                    self._process_pair(records, i, j, train_inputs, train_outputs)

                # -----------------------------------------------
                # Process val pairs
                # -----------------------------------------------
                for i, j in val_pairs:
                    self._process_pair(records, i, j, val_inputs, val_outputs)

            # =====================================================
            # Convert to numpy
            # =====================================================
            train_inputs = np.array(train_inputs, dtype=np.float32) if train_inputs else np.empty((0, config_cmap.input_token_len), dtype=np.float32)
            train_outputs = np.array(train_outputs, dtype=np.float32) if train_outputs else np.empty((0, config_cmap.output_token_len), dtype=np.float32)
        
            val_inputs = np.array(val_inputs, dtype=np.float32)if val_inputs else np.empty((0,config_cmap.input_token_len), dtype=np.float32)
            val_outputs = np.array(val_outputs, dtype=np.float32) if val_outputs else np.empty((0, config_cmap.output_token_len), dtype=np.float32)

            # =====================================================
            # Merge train + val
            # =====================================================
            self.inputs = np.concatenate([train_inputs, val_inputs], axis=0) if len(val_inputs) > 0 else train_inputs
            self.outputs = np.concatenate([train_outputs, val_outputs], axis=0) if len(val_outputs) > 0 else train_outputs
            
            self.train_size = len(train_inputs)
            self.val_size = len(val_inputs)
            self.N = self.train_size + self.val_size

            print(f"\nFinal dataset:")
            print(f"Train pairs: {self.train_size}")
            print(f"Val pairs: {self.val_size}")

            # =====================================================
            # Fit scaler ONLY on training data
            # =====================================================
            if self.train_size > 0:
                self.input_scaler = self._fit_minmax(train_inputs)
                self.output_scaler = self._fit_minmax(train_outputs)
                
            else:
                dummy_input = np.zeros((1, config_cmap.input_token_len), dtype=np.float32)
                dummy_output = np.zeros((1, config_cmap.output_token_len), dtype=np.float32)
                
                self.input_scaler = self._fit_minmax(dummy_input)
                self.output_scaler = self._fit_minmax(dummy_output)
                
            # =====================================================
            # GPU scaler
            # =====================================================
            self.input_scaler_gpu = (
                torch.tensor(self.input_scaler[0], dtype=torch.float32, device=device),
                torch.tensor(self.input_scaler[1], dtype=torch.float32, device=device),
            )

            self.output_scaler_gpu = (
                torch.tensor(self.output_scaler[0], dtype=torch.float32, device=device),
                torch.tensor(self.output_scaler[1], dtype=torch.float32, device=device),
            )

        def _process_pair(self, records, i, j, input_list, output_list):
            
            seq_i = records[i]["sequence"]
            
            sasa_i = records[i]["SASA"]
            rg_i = records[i]["Rg"]
            mu_i = records[i]["Mu"]
            logvar_i = records[i]["Logvar"]

            sasa_j = records[j]["SASA"]
            rg_j = records[j]["Rg"]
            mu_j = records[j]["Mu"]
            logvar_j = records[j]["Logvar"]

            delta_sasa = np.sqrt(sasa_j) - np.sqrt(sasa_i)
            delta_rg = rg_j - rg_i

            h_i = mu_i + logvar_i
            input_vec = np.concatenate([
                seq_i,
                np.array([delta_sasa, delta_rg], dtype=np.float32),
                np.array(h_i, dtype=np.float32)
            ])

            output_vec = np.array(mu_j + logvar_j, dtype=np.float32)

            input_list.append(input_vec)
            output_list.append(output_vec)

        @staticmethod
        def _fit_minmax(arr):
            min_v = arr.min(axis=0)
            range_v = arr.max(axis=0) - min_v
            range_v[range_v == 0] = 1.0
            return min_v, range_v

        def scale(self, x, scaler):
            min_v, range_v = scaler
            return (x - min_v) / range_v

        def inverse_scale_gpu(self, x, scaler_gpu):
            min_v, range_v = scaler_gpu
            return x * range_v + min_v

        def __getitem__(self, idx):
            x = self.scale(self.inputs[idx], self.input_scaler)
            y = self.scale(self.outputs[idx], self.output_scaler)

            return (
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32),
            )

        def __len__(self):
            return self.N


    # =========================================================
    # Loss Function: MSE + λ * MMD
    # =========================================================
    class EnhancedLoss(nn.Module):
        def __init__(self, mmd_weight=config_cmap.mmd_weight):
            super().__init__()
            self.mmd_weight = mmd_weight

        def forward(self, pred, target):
            mse_loss = F.mse_loss(pred, target)
            mmd_loss = mmd_rbf(pred, target)
            total_loss = mse_loss + self.mmd_weight * mmd_loss
            return total_loss, mse_loss.item(), mmd_loss.item()


    # =========================================================
    # Accuracy Metric (unchanged)
    # =========================================================
    def compute_accuracy(pred, target, dataset):
        pred_inv = dataset.inverse_scale_gpu(pred, dataset.output_scaler_gpu)
        tgt_inv  = dataset.inverse_scale_gpu(target, dataset.output_scaler_gpu)

        abs_error = (pred_inv - tgt_inv).abs()

        acc_1 = (abs_error < 0.1).float().mean().item()
        acc_2 = (abs_error < 0.2).float().mean().item()
        acc_3 = (abs_error < 0.3).float().mean().item()
        acc_4 = (abs_error < 0.4).float().mean().item()
        acc_5 = (abs_error < 0.5).float().mean().item()
        return [acc_1, acc_2, acc_3, acc_4, acc_5]


    # =========================================================
    # Scheduler (unchanged)
    # =========================================================
    class WarmupCosineScheduler:
        def __init__(self, optimizer, warmup_steps, total_steps, max_lr):
            self.optimizer = optimizer
            self.warmup_steps = warmup_steps
            self.total_steps = total_steps
            self.max_lr = max_lr
            self.step_count = 0
            self.warmup_steps = min(warmup_steps, total_steps - 1)

        def step(self):
            self.step_count += 1
            if self.step_count < self.warmup_steps:
                lr = self.max_lr * self.step_count / self.warmup_steps
            else:
                p = (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                lr = 0.5 * self.max_lr * (1 + math.cos(math.pi * p))
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            return lr


    # =========================================================
    # Train / Val Loop: 支持记录 total, mse, mmd
    # =========================================================
    def run_epoch(model, loader, optimizer, criterion, scheduler, scaler, dataset, train=True):
        model.train() if train else model.eval()
        total_loss = total_mse = total_mmd = 0
        total_acc_1 = total_acc_2 = total_acc_3 = total_acc_4 = total_acc_5 = 0
        
        with torch.set_grad_enabled(train):
            for src, tgt in tqdm(loader, desc="Train" if train else "Val"):
                src, tgt = src.to(device), tgt.to(device)

                if train:
                    optimizer.zero_grad()

                with autocast('cuda'):
                    pred = model(src)
                    loss, mse, mmd = criterion(pred, tgt)

                if train:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config_cmap.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()

                total_loss += loss.item()
                total_mse += mse
                total_mmd += mmd
                acc_lis = compute_accuracy(pred, tgt, dataset)
                total_acc_1 += acc_lis[0]
                total_acc_2 += acc_lis[1]
                total_acc_3 += acc_lis[2]
                total_acc_4 += acc_lis[3]
                total_acc_5 += acc_lis[4]

        n = len(loader)
        return total_loss/n, total_mse/n, total_mmd/n, [total_acc_1/n, total_acc_2/n, total_acc_3/n, total_acc_4/n, total_acc_5/n]

    dataset = MappingProteinDataset(config_cmap.dataset_path, config_cmap.train_size_per_seq, config_cmap.val_size_per_seq)

    train_indices = list(range(dataset.train_size))
    val_indices = list(range(dataset.train_size, dataset.train_size + dataset.val_size))
    
    train_loader = DataLoader(
        dataset, 
        batch_size=config_cmap.batch_size, 
        sampler=torch.utils.data.SubsetRandomSampler(train_indices),
        num_workers=4, 
        pin_memory=True
    )
    
    val_loader = DataLoader(
        dataset, 
        batch_size=config_cmap.batch_size, 
        sampler=torch.utils.data.SubsetRandomSampler(val_indices),
        num_workers=4, 
        pin_memory=True
    )

    model = ProteinTransformer(config_cmap).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config_cmap.learning_rate, weight_decay=config_cmap.weight_decay)
    criterion = EnhancedLoss()
    scaler = GradScaler('cuda')

    total_steps = len(train_loader) * config_cmap.num_epochs
    scheduler = WarmupCosineScheduler(optimizer, config_cmap.warmup_steps, total_steps, config_cmap.learning_rate)

    model_dir = os.path.dirname(config_cmap.model_save_path)
    loss_dir = os.path.dirname(config_cmap.loss_save_path)

    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    if loss_dir:
        os.makedirs(loss_dir, exist_ok=True)

    with open(config_cmap.loss_save_path, "w") as f:
        f.write("Epoch,TL,TMSE,TMMD,TA1,TA2,TA3,TA4,TA5,VL,VMSE,VMMD,VA1,VA2,VA3,VA4,VA5,Time\n")

    best_val = float("inf")

    for epoch in range(config_cmap.num_epochs):
        t0 = time.time()
        tr_total, tr_mse, tr_mmd, tr_acc = run_epoch(model, train_loader, optimizer, criterion, scheduler, scaler, dataset, True)
        va_total, va_mse, va_mmd, va_acc = run_epoch(model, val_loader, optimizer, criterion, scheduler, scaler, dataset, False)
        dt = time.time() - t0

        # >>> 写入：TL, TMSE, TMMD, ..., VL, VMSE, VMMD, ... <<<
        with open(config_cmap.loss_save_path, "a") as f:
            f.write(f"{epoch+1},{tr_total:.6f},{tr_mse:.6f},{tr_mmd:.6f},{tr_acc[0]:.6f},{tr_acc[1]:.6f},{tr_acc[2]:.6f},{tr_acc[3]:.6f},{tr_acc[4]:.6f},"
                    f"{va_total:.6f},{va_mse:.6f},{va_mmd:.6f},{va_acc[0]:.6f},{va_acc[1]:.6f},{va_acc[2]:.6f},{va_acc[3]:.6f},{va_acc[4]:.6f},{dt:.2f}\n")

        print(f"\nEpoch {epoch+1}/{config_cmap.num_epochs} | Time {dt:.1f}s")
        print(f"Train: TL={tr_total:.4f}, TMSE={tr_mse:.4f}, TMMD={tr_mmd:.4f}, "
            f"acc1 {tr_acc[0]:.2%}, acc2 {tr_acc[1]:.2%}, acc3 {tr_acc[2]:.2%}, acc4 {tr_acc[3]:.2%}, acc5 {tr_acc[4]:.2%}")
        print(f"Val  : VL={va_total:.4f}, VMSE={va_mse:.4f}, VMMD={va_mmd:.4f}, "
            f"acc1 {va_acc[0]:.2%}, acc2 {va_acc[1]:.2%}, acc3 {va_acc[2]:.2%}, acc4 {va_acc[3]:.2%}, acc5 {va_acc[4]:.2%}\n")

        if va_total < best_val:
            best_val = va_total
            checkpoint = {
                "model_state": model.state_dict(),
                "input_scaler": {
                    "min": dataset.input_scaler[0],
                    "range": dataset.input_scaler[1],
                },
                "output_scaler": {
                    "min": dataset.output_scaler[0],
                    "range": dataset.output_scaler[1],
                },
                "config_cmap": config
            }
            torch.save(checkpoint, config_cmap.model_save_path)
            print("✅ Saved best model\n")



# =========================================================
# Configurations for Sampling
# =========================================================
def load_pdb_coords(pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("p", pdb_path)
        coords = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    atoms = {}
                    for atom in residue:
                        name = atom.get_name().strip()
                        if name in ("N","CA","C","O"):
                            atoms[name] = atom.coord
                    coords.append(atoms["N"])
                    coords.append(atoms["CA"])
                    coords.append(atoms["C"])
                    coords.append(atoms["O"])
        return np.asarray(coords, dtype=np.float32)
    except:
        return None
    
def get_template_atoms(structure, is_source=False):
    atoms = []
    residues = list(structure.iterResidues())
    for i, res in enumerate(residues):
        oxygen_name = 'O' if is_source and i == len(residues)-1 else 'O'
        for atom in res:
            if atom.getName() in ['N', 'CA', 'C', oxygen_name]:
                atoms.append(atom)
    return atoms

def cluster_protein_structures(matrix_list, n_clusters=1): #找到最中心的结构，设定一个类即可，因为我们多次对同一个h进行的正态分布重构，隐含了同类
    reference = matrix_list[0]
    rmsd_values = []
    for matrix in matrix_list:
        squared_diff = np.sum((matrix - reference)**2, axis=1)
        rmsd = np.sqrt(np.mean(squared_diff))
        rmsd_values.append(rmsd)
 
    X = np.array(rmsd_values).reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=3)
    kmeans.fit(X)
    
    cluster_labels = kmeans.labels_
    cluster_counts = Counter(cluster_labels)
    largest_cluster = cluster_counts.most_common(1)[0][0]

    cluster_indices = np.where(cluster_labels == largest_cluster)[0]
    cluster_rmsds = X[cluster_indices].flatten()
    
    cluster_mean = np.mean(cluster_rmsds)
    closest_idx = cluster_indices[np.argmin(np.abs(cluster_rmsds - cluster_mean))]
    
    return matrix_list[closest_idx]

def run_minim(step, rep_id, input_pdb, output_pdb, pH=7.0, maxIter = 2000):
    print(f"Processing step {step}, direction {rep_id}")
    
    os.makedirs(os.path.dirname(output_pdb), exist_ok=True)
    
    try:
        # =========================
        # 1. PDBFixer 修复结构
        # =========================
        fixer = PDBFixer(filename=input_pdb)
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.addMissingHydrogens(pH=pH)
        
        # =========================
        # 2. 创建 GBSA 隐式溶剂系统
        # =========================
        forcefield = ForceField("amber14-all.xml", "implicit/gbn2.xml")
        system = forcefield.createSystem(fixer.topology,nonbondedMethod=NoCutoff,constraints=HBonds,rigidWater=True,hydrogenMass=1.5*amu)
        # A platform can be registered even when no compatible device is available.
        for platform_name in ("CUDA", "OpenCL", "CPU"):
            try:
                platform = Platform.getPlatformByName(platform_name)
                simulation = Simulation(
                    fixer.topology, system, VerletIntegrator(0.001 * picoseconds), platform
                )
                break
            except OpenMMException as error:
                print(f"{platform_name} unavailable for minimization: {error}")
        else:
            raise RuntimeError("No OpenMM platform could create a minimization context")
        simulation.context.setPositions(fixer.positions)

        # =========================
        # 3. 能量最小化
        # =========================
        simulation.minimizeEnergy(tolerance=10*kilojoule_per_mole/nanometer, maxIterations = maxIter)
        
        # =========================
        # 4. 报告能量和力
        # =========================
        state = simulation.context.getState(getEnergy=True, getForces=True)
        final_energy = state.getPotentialEnergy()
        forces = state.getForces()
        max_force = max([(f[0]**2 + f[1]**2 + f[2]**2).value_in_unit((kilojoule_per_mole/nanometer)**2)**0.5 for f in forces]) * kilojoule_per_mole/nanometer

        # =========================
        # 5. 保存优化后的结构
        # =========================
        state = simulation.context.getState(getPositions=True)
        with open(output_pdb, "w") as f:
            PDBFile.writeFile(simulation.topology, state.getPositions(), f, keepIds=True)
        
        Final_energy = float(str(final_energy).split()[0])
        MaxForce = float(str(max_force).split()[0])
                
        return True, Final_energy, MaxForce
        
    except Exception as e:
        print(f"Error processing {input_pdb}: {e}")
        return False, None, None

# 计算CVS
def calculate_structures_properties(step, rep, ref_pdb, rep_pdb, ener, force, logfile):
    ref = mda.Universe(ref_pdb)
    ref_ca = ref.select_atoms('name CA')
    
    rep_mobile = mda.Universe(rep_pdb)
    rep_mobile_ca = rep_mobile.select_atoms('name CA')
    align.alignto(rep_mobile, ref, select='name CA')

    rmsd_val = rms.rmsd(rep_mobile_ca.positions, ref_ca.positions)
    rg_val = rep_mobile_ca.radius_of_gyration()

    rep_structure = freesasa.Structure(rep_pdb)
    result_sasa = freesasa.calc(rep_structure)
    sasa_val = result_sasa.totalArea()
    sqrt_sasa_val = np.sqrt(sasa_val)

    with open(logfile, "a") as f:
        f.write(f"{step},{rep},{rmsd_val}, {rg_val}, {sasa_val}, {ener}, {force}\n")
        
    return sqrt_sasa_val, rg_val

# 计算CVS梯度
def calculate_gradients_distance(repid_lis_step, CVs_lis_step, Energy_lis_step, CVs_target, CVs_last_step, Energy_last_step, step):
    data_grad_distance_step = {
        'step': step,
    }
    
    distance_last_step_to_target = math.sqrt(sum([(a - b) ** 2 for a, b in zip(CVs_last_step, CVs_target)]))
    
    lis_rep_cvs = dict(zip(repid_lis_step, CVs_lis_step))
    lis_rep_eners = dict(zip(repid_lis_step, Energy_lis_step))
    
    for repi, CVs_repi in lis_rep_cvs.items():
        Energy_repi = lis_rep_eners[repi]
        delta_Energy_repi = Energy_repi - Energy_last_step
        distance_to_last_step_repi = math.sqrt(sum([(a - b) ** 2 for a, b in zip(CVs_repi, CVs_last_step)]))
        distance_to_target_repi = math.sqrt(sum([(a - b) ** 2 for a, b in zip(CVs_repi, CVs_target)]))
        
        data_grad_repi = delta_Energy_repi / distance_to_last_step_repi if distance_to_last_step_repi != 0 else 1e-6
        
        data_grad_distance_step[repi] = {
            'CVs':CVs_repi,
            'delta_energy':delta_Energy_repi,
            'energy':Energy_repi,
            'grad': data_grad_repi,
            'distance_last_step_to_target':distance_last_step_to_target,
            'distance_to_last_step': distance_to_last_step_repi,
            'distance_to_target': distance_to_target_repi
        }
    
    return data_grad_distance_step


########### 梯度选择规则 ##############
def find_min_cvs_grad(data_grad_distance_step, step, cvs_ori, cvs_target, initial_relax=0.0, mesh_relax=10):

    distance_ori_to_end = math.sqrt(sum([(a - b) ** 2 for a, b in zip(cvs_ori, cvs_target)]))
    relax_step = distance_ori_to_end / mesh_relax
    
    relax_cof = initial_relax
    candidates = {}
    while relax_cof <= distance_ori_to_end:
        for struct_id, data in data_grad_distance_step.items():
            if struct_id == "step":
                continue
            
            # 筛选满足distance条件的条目
            if data["distance_to_target"] < data["distance_last_step_to_target"] + relax_cof + 1e-9:
                candidates[struct_id] = {
                    "CVs": data["CVs"],
                    "Grad": data["grad"],
                    "Energy": data["energy"],
                    "distance_to_target": data["distance_to_target"]
                }
        if candidates or relax_step <= 0:
            break
        relax_cof += relax_step
    
    if not candidates:
        for struct_id, data in data_grad_distance_step.items():         # 回退策略,直接选择梯度最优秀的
            if struct_id == "step":
                continue
            candidates[struct_id] = {
                  "CVs": data["CVs"],
                    "Grad": data["grad"],
                    "Energy": data["energy"],
                    "distance_to_target": data["distance_to_target"]
                }

    min_id = min(candidates.keys(), key=lambda x: candidates[x]["Grad"])
    return {
        "Step":step,
        "optimal_direction": min_id,
        "CVs": candidates[min_id]["CVs"], 
        "Energy":candidates[min_id]["Energy"],
        "distance_to_target": candidates[min_id]["distance_to_target"],
        "Grad":candidates[min_id]["Grad"],
    }


