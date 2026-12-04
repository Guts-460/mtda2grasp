import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import mdtraj as md
import json
import torch
import joblib
import prody as pd
import numpy as np
import math
import argparse

from utlis import CVAE, load_sequence_map
from utlis import ProteinTransformer 
from utlis import config_cmap_pre

from utlis import load_pdb_coords
from utlis import get_template_atoms
from utlis import cluster_protein_structures
from utlis import run_minim
from utlis import calculate_structures_properties
from utlis import calculate_gradients_distance
from utlis import find_min_cvs_grad

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# usage: python inference.py --Tconf configs/config-train.json --Sconf configs/config-inference.json
# nohup python inference.py --Tconf ../configs/config-train.json --Sconf ../configs/config-inference.json > inference_2.log 2>&1 &
def parse_args():
    parser = argparse.ArgumentParser(description="MT-GRASP Sampling Script")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "models/configs/inference.json")
    parser.add_argument("--pdb-code", default="1AKI", help="Target code in the sequence library")
    parser.add_argument("--pH", type=float, default=7.0, help="pH for adding hydrogens")
    parser.add_argument("--check-inputs", action="store_true", help="Validate files without sampling")
    args = parser.parse_args()
    return args

def load_config(config_path):
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def load_cvae(device, x_size, c_size, Tconfig, Sconfig):
    cvae_model = CVAE(x_size, c_size, Tconfig['hidden_sizes'], Tconfig['latent_size']).to(device)
    cvae_model.load_state_dict(torch.load(Sconfig['cvae_save_path'], map_location=device))
    cvae_model.eval()
    return cvae_model


def load_cmapping_scaler(device, mapping_and_scaler, config_cmap):
    """加载 cmapping 模型，现在需要 config_cmap 参数"""
    cmapping_model = ProteinTransformer(config_cmap).to(device)
    cmapping_model.load_state_dict(mapping_and_scaler["model_state"])
    cmapping_model.eval()
    return cmapping_model


def minmax_scale(x, x_min, x_rng):
    return (x - x_min) / x_rng


def minmax_inverse(y, y_min, y_rng):
    return y * y_rng + y_min


def h_mapping_ij(delta_cvs, coords, seq, device, cvae_scc, cvae_scaler, cmapping, config,
                 cmapping_seq_in_min, cmapping_seq_in_rng,
                 cmapping_h_in_min, cmapping_h_in_rng,
                 cmapping_out_min, cmapping_out_rng):
    
    coords_norm = cvae_scaler.transform(coords).flatten()
    x = torch.tensor(coords_norm, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        mu_i, logvar_i = cvae_scc.encoder(x, seq.unsqueeze(0))
    
    delta_cvs_tensor = torch.as_tensor(delta_cvs, dtype=torch.float32).to(device)

    seq_i_norm = minmax_scale(seq, cmapping_seq_in_min, cmapping_seq_in_rng)
    h_i = torch.cat([mu_i, logvar_i], dim=1)
    h_i_norm = minmax_scale(h_i, cmapping_h_in_min, cmapping_h_in_rng)

    seq_flat = seq_i_norm.view(-1)
    delta_flat = delta_cvs_tensor.view(-1)
    h_flat = h_i_norm.view(-1)

    combined = torch.cat([seq_flat, delta_flat, h_flat], dim=0)
    cmapping_in_norm = combined.unsqueeze(0)

    with torch.no_grad():
        h_j_flat = cmapping(cmapping_in_norm)

    hj = minmax_inverse(h_j_flat, cmapping_out_min, cmapping_out_rng)

    mu_j = hj[:, :config['latent_size']]
    logvar_j = hj[:, config['latent_size']:config['latent_size']*2]
    return mu_i, logvar_i, mu_j, logvar_j


def cvae_backbones_decoded(seq, delta_cvs, coords, direct_id, device, cvae_scc, cvae_scaler, cmapping, Sconfig, Tconfig,
                           cmapping_seq_in_min, cmapping_seq_in_rng,
                           cmapping_h_in_min, cmapping_h_in_rng,
                           cmapping_out_min, cmapping_out_rng, t=1):
    n_latent = Sconfig['cvae_recon_num']  # 潜空间重构数
    mu_i, logvar_i, mu_j, logvar_j = h_mapping_ij(delta_cvs, coords, seq, device, cvae_scc, cvae_scaler, cmapping, Tconfig,
                                                   cmapping_seq_in_min, cmapping_seq_in_rng,
                                                   cmapping_h_in_min, cmapping_h_in_rng,
                                                   cmapping_out_min, cmapping_out_rng)
    latent_space = {
        'Step': t,
        'Direction': direct_id + 1,
        'Input': {
            'delta_cv': delta_cvs.tolist(),
            'mu': mu_i.cpu().numpy().tolist(),
            'logvar': logvar_i.cpu().numpy().tolist()
        },
        'Output': {
            'mu': mu_j.cpu().numpy().tolist(),
            'logvar': logvar_j.cpu().numpy().tolist(),
        }
    }

    backbone_coords_decoded = []
    for _ in range(n_latent):
        with torch.no_grad():
            z = mu_j + torch.randn_like(mu_j) * torch.exp(0.5 * logvar_j)
            decoded = cvae_scc.decoder(z, seq.unsqueeze(0)).cpu().numpy()
        
        backbone_coords = cvae_scaler.inverse_transform(decoded.reshape(-1, 3))
        backbone_coords_decoded.append(backbone_coords)
    return latent_space, backbone_coords_decoded


def ori_infor(run_mode, config):
    if run_mode == 'u2f':
        ori_pdb = config['ori_unfolded']
        ori_cvs = config['ori_unfolded_cvs']
        ori_energy = config['ori_unfolded_energy']
        target_cvs = config['target_cvs_u2f']
    else:
        ori_pdb = config['ori_folded']
        ori_cvs = config['ori_folded_cvs']
        ori_energy = config['ori_folded_energy']
        target_cvs = config['target_cvs_f2u']
    return ori_pdb, ori_cvs, ori_energy, target_cvs   

def sampling_inputs(args):
    cfg = load_config(args.config)
    code = args.pdb_code.upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]*", code):
        raise SystemExit("Invalid PDB code")
    if not 0 <= args.pH <= 14:
        raise SystemExit("pH must be between 0 and 14")
    cfg["pH"] = args.pH
    cfg["template_pdb"] = cfg["template_pdb"].format(pdbcode=code)
    for key in ("Replic_NUM", "cvae_recon_num", "MaxIter"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise SystemExit(f"{key} must be a positive integer")
    for key in ("Tot_step_u2f", "Tot_step_f2u"):
        if not isinstance(cfg[key], int) or cfg[key] < 0:
            raise SystemExit(f"{key} must be a nonnegative integer")
    if cfg["Tot_step_u2f"] + cfg["Tot_step_f2u"] == 0:
        raise SystemExit("At least one sampling step is required")
    for key in ("template_pdb", "condition_seq", "ori_unfolded", "ori_folded", "ref_pdb",
                "cvae_save_path", "cvae_scaler_path", "cmapping_save_path"):
        if not Path(cfg[key]).is_file():
            raise SystemExit(f"Missing inference input {key}: {cfg[key]}")
    sequence_map = load_sequence_map(cfg["condition_seq"])
    if code not in sequence_map:
        raise SystemExit(f"PDB code {code} is absent from the sequence library")
    return cfg, code, sequence_map[code]


def atom_layout(topology):
    return [(a.residue.chain.index, a.residue.index, a.residue.name, a.name, a.element.symbol)
            for a in topology.atoms]


def sample(args, Sample_config, seq_condition, work, writer):
    Train_config = Sample_config

    device = torch.device(Sample_config['device'] if torch.cuda.is_available() else "cpu")

    ori_coords_size = load_pdb_coords(Sample_config['ori_unfolded'])
    x_size = ori_coords_size.size

    seq_condition = seq_condition.to(device)
    c_size = len(seq_condition)
    print("Detected x_size:", x_size, "c_size:", c_size)

    cvae_scc = load_cvae(device, x_size, c_size, Train_config, Sample_config)
    cvae_scaler = joblib.load(Sample_config['cvae_scaler_path'])

    mapping_and_scaler = torch.load(Sample_config['cmapping_save_path'], map_location=device)

    cmapping_seq_in_min  = torch.tensor(mapping_and_scaler["input_scaler"]["min"][:c_size], dtype=torch.float32, device=device)
    cmapping_seq_in_rng  = torch.tensor(mapping_and_scaler["input_scaler"]["range"][:c_size], dtype=torch.float32, device=device)

    # cmapping_delta_cvs_in_min  = torch.tensor(mapping_and_scaler["input_scaler"]["min"][129:131], dtype=torch.float32, device=device)
    # cmapping_delta_cvs_in_rng  = torch.tensor(mapping_and_scaler["input_scaler"]["range"][129:131], dtype=torch.float32, device=device)

    cmapping_h_in_min  = torch.tensor(mapping_and_scaler["input_scaler"]["min"][c_size + 2:], dtype=torch.float32, device=device)
    cmapping_h_in_rng  = torch.tensor(mapping_and_scaler["input_scaler"]["range"][c_size + 2:], dtype=torch.float32, device=device)

    cmapping_out_min = torch.tensor(mapping_and_scaler["output_scaler"]["min"], dtype=torch.float32, device=device)
    cmapping_out_rng = torch.tensor(mapping_and_scaler["output_scaler"]["range"], dtype=torch.float32, device=device)
    
    # 创建 config_cmap 对象并加载 cmapping 模型
    config_cmap, Train_config_copy = config_cmap_pre(args.config)
    config_cmap.seq_token_len = c_size
    config_cmap.output_token_len = 2 * Train_config['latent_size']
    
    cmapping = load_cmapping_scaler(device, mapping_and_scaler, config_cmap)

    # 初始化数据容器
    All_latent_data = []
    All_grad_distance = []
    Optimal_cvs_path = []
    metadata_dir = work / "metadata"
    metadata_dir.mkdir()
    json_dir = metadata_dir / "json"
    json_dir.mkdir()

    template = pd.parsePDB(Sample_config['template_pdb'], QUIET=True)
    if template is None:
        raise ValueError("Could not load the backbone template")
    atom_order = ("N", "CA", "C", "O")
    template_atoms = []
    for residue in template.iterResidues():
        by_name = {atom.getName(): atom for atom in residue}
        if not set(atom_order) <= by_name.keys():
            raise ValueError(f"Missing backbone atom in template residue {residue}")
        template_atoms.extend(by_name[name] for name in atom_order)
    if len(template_atoms) != c_size * 4 or x_size != c_size * 12:
        raise ValueError("Sequence, template and unfolded backbone dimensions differ")

    Tot_step_u2f = Sample_config['Tot_step_u2f']
    Tot_step_f2u = Sample_config['Tot_step_f2u']

    stepsize = Sample_config['stepsize']

    ######## 梯度搜索参数设置 ##########
    initial_relax = 0
    mesh_relax = 10
    ###################################
    
    log_file = metadata_dir / "edr.csv"
    with open(log_file, "w") as f:
        f.write("Step,RepId,RMSD,Rg,SASA,Final_Energy,Max_Force\n")
    
    # 创建一个辅助函数来简化 cvae_backbones_decoded 的调用
    def decode_backbones(seq, delta_cvs, coords, direct_id, t):
        return cvae_backbones_decoded(
            seq, delta_cvs, coords, direct_id, device, cvae_scc, cvae_scaler, cmapping, Sample_config, Train_config,
            cmapping_seq_in_min, cmapping_seq_in_rng,
            cmapping_h_in_min, cmapping_h_in_rng,
            cmapping_out_min, cmapping_out_rng, t=t
        )

    backbone_file = work / "backbone.pdb"
    minimized_file = work / "minimized.pdb"
    topol_path = metadata_dir / "topol.pdb"
    reference_layout = None
    frame_count = 0

    def optimize_step(step, phase, centers):
        nonlocal reference_layout, frame_count
        replicas, energies, cvs, coords_by_rep = [], [], [], {}
        for rep, center in enumerate(centers, 1):
            for atom, xyz in zip(template_atoms, center, strict=True):
                atom.setCoords(xyz)
            pd.writePDB(str(backbone_file), template)
            ok, energy, max_force = run_minim(
                step, rep, str(backbone_file), str(minimized_file),
                Sample_config["pH"], Sample_config["MaxIter"],
            )
            if not ok:
                continue
            try:
                structure = md.load_pdb(str(minimized_file))
                layout = atom_layout(structure.topology)
                backbone = load_pdb_coords(str(minimized_file))
                if (structure.n_frames != 1 or backbone is None or backbone.size != x_size
                        or not np.isfinite(structure.xyz).all() or not np.isfinite(backbone).all()
                        or not np.isfinite([energy, max_force]).all()):
                    raise ValueError("Invalid minimized coordinates, backbone or energy")
                if reference_layout is not None and layout != reference_layout:
                    raise ValueError("Atom order or protonation differs from topol.pdb")
                sqrt_sasa, rg = calculate_structures_properties(
                    step, rep, Sample_config["ref_pdb"], str(minimized_file),
                    energy, max_force, log_file,
                )
                if not np.isfinite([sqrt_sasa, rg]).all():
                    raise ValueError("Invalid structural metrics")
            except (ValueError, RuntimeError, OSError, AttributeError) as error:
                print(f"Skipping step {step}, direction {rep}: {error}")
                continue
            if reference_layout is None:
                shutil.copyfile(minimized_file, topol_path)
                reference_layout = layout
            writer.write(structure.xyz, step=np.array([step], dtype=np.int32),
                         time=np.array([frame_count], dtype=np.float32))
            with (metadata_dir / "frames.csv").open("a") as handle:
                handle.write(f"{frame_count},{phase},{step},{rep}\n")
            frame_count += 1
            replicas.append(rep)
            energies.append(energy)
            cvs.append([sqrt_sasa, rg])
            coords_by_rep[rep] = backbone
        return replicas, energies, cvs, coords_by_rep

    (metadata_dir / "frames.csv").write_text("frame,phase,step,direction\n")

    # ========== Phase 1: u2f ==========
    run_mode = 'u2f'
    ori_pdb, CVs_last_step, Energy_last_step, Target_cvs = ori_infor(run_mode, Sample_config)
    ori_coords = load_pdb_coords(ori_pdb)
    ori_cvs = CVs_last_step
    
    base_angles = np.linspace(0, 2 * np.pi, num=Sample_config['Replic_NUM'], endpoint=False)
    
    distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
    stay = 0
    
    for step in range(1, Tot_step_u2f+1): 
        
        if stepsize > Sample_config['MaxStepsize']:
            stepsize = Sample_config['stepsize']
        
        weight = 1
        
        random_offset = np.random.uniform(0, 2 * np.pi)
        angles_vectors = (base_angles + random_offset) % (2 * np.pi)
        
        NORMOLIZED_DIRECTION_VECTORS = [[np.cos(theta), np.sin(theta) * weight] for theta in angles_vectors]
        normalized_delta_cvs_lis = [np.array(v) * stepsize for v in NORMOLIZED_DIRECTION_VECTORS]
        
        # 1. 构象转移
        cluster_center_backbones_lis = []
        for direction_id, delt_cvs in enumerate(normalized_delta_cvs_lis):
            Latent_space, backbone_coords_decoded = decode_backbones(seq_condition, delt_cvs, ori_coords, direction_id, step)
            All_latent_data.append(Latent_space) 
            cluster_center_backbone = cluster_protein_structures(backbone_coords_decoded) 
            cluster_center_backbones_lis.append(cluster_center_backbone)

        repid_lis_step, energy_lis_step, cvs_lis_step, coords_by_rep = optimize_step(
            step, "u2f", cluster_center_backbones_lis,
        )
        if not repid_lis_step:
            print(f"Step {step}: all directions failed; retaining the previous structure")
            continue

        # 3. 梯度选择
        data_grad_distance_json = calculate_gradients_distance(repid_lis_step, cvs_lis_step, energy_lis_step, Target_cvs, CVs_last_step, Energy_last_step, step)
        All_grad_distance.append(data_grad_distance_json)
        
        optimal_repi_step = find_min_cvs_grad(data_grad_distance_json, step, ori_cvs, Target_cvs, initial_relax, mesh_relax)
        Optimal_cvs_path.append(optimal_repi_step)
        
        # 状态更新
        Optimal_repi = optimal_repi_step["optimal_direction"]
        CVs_last_step = optimal_repi_step["CVs"]
        Energy_last_step = optimal_repi_step["Energy"]
        
        ori_coords = coords_by_rep[Optimal_repi]
        
        # 4. 收敛判定
        distance_to_target = optimal_repi_step["distance_to_target"]
        
        if stay > Sample_config['NUM_stay'] and run_mode == 'u2f':
            ori_cvs = CVs_last_step
            Target_cvs = Sample_config['target_cvs_f2u']
            distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
            run_mode = 'f2u'
            stay = 0
            
        elif stay > Sample_config['NUM_stay'] and run_mode == 'f2u':
            ori_cvs = CVs_last_step
            Target_cvs = Sample_config['target_cvs_u2f']
            distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
            run_mode = 'u2f'
            stay = 0
        else:
            if distance_to_target <= distance_to_target_min:
                stay = 0
                stepsize = Sample_config['stepsize']
                distance_to_target_min = distance_to_target
            else:
                stay += 1
                stepsize += Sample_config['Dstep']
    

    # ========== Phase 2: f2u ==========
    run_mode = 'f2u'
    ori_pdb, CVs_last_step, Energy_last_step, Target_cvs = ori_infor(run_mode, Sample_config)
    ori_coords = load_pdb_coords(ori_pdb)
    ori_cvs = CVs_last_step
    
    distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
    stay = 0
    stepsize = Sample_config['stepsize']

    for step in range(Tot_step_u2f+1, Tot_step_f2u+Tot_step_u2f+1): 
        
        if stepsize > Sample_config['MaxStepsize']:
            stepsize = Sample_config['stepsize']
            
        weight = 1
        
        random_offset = np.random.uniform(0, 2 * np.pi)
        angles_vectors = (base_angles + random_offset) % (2 * np.pi)
        NORMOLIZED_DIRECTION_VECTORS = [[np.cos(theta), np.sin(theta) * weight] for theta in angles_vectors]
        
        normalized_delta_cvs_lis = [np.array(v) * stepsize for v in NORMOLIZED_DIRECTION_VECTORS]
        
        # 1. 构象转移
        cluster_center_backbones_lis = []
        for direction_id, delt_cvs in enumerate(normalized_delta_cvs_lis):
            Latent_space, backbone_coords_decoded = decode_backbones(seq_condition, delt_cvs, ori_coords, direction_id, step)
            All_latent_data.append(Latent_space) 
            cluster_center_backbone = cluster_protein_structures(backbone_coords_decoded) 
            cluster_center_backbones_lis.append(cluster_center_backbone)

        repid_lis_step, energy_lis_step, cvs_lis_step, coords_by_rep = optimize_step(
            step, "f2u", cluster_center_backbones_lis,
        )
        if not repid_lis_step:
            print(f"Step {step}: all directions failed; retaining the previous structure")
            continue

        # 3. 梯度选择
        data_grad_distance_json = calculate_gradients_distance(repid_lis_step, cvs_lis_step, energy_lis_step, Target_cvs, CVs_last_step, Energy_last_step, step)
        All_grad_distance.append(data_grad_distance_json)
        
        optimal_repi_step = find_min_cvs_grad(data_grad_distance_json, step, ori_cvs, Target_cvs, initial_relax, mesh_relax)
        Optimal_cvs_path.append(optimal_repi_step)
        
        # 状态更新
        Optimal_repi = optimal_repi_step["optimal_direction"]
        CVs_last_step = optimal_repi_step["CVs"]
        Energy_last_step = optimal_repi_step["Energy"]
        
        ori_coords = coords_by_rep[Optimal_repi]
        
        # 4. 收敛判定
        distance_to_target = optimal_repi_step["distance_to_target"]
        
        if stay > Sample_config['NUM_stay'] and run_mode == 'u2f':
            ori_cvs = CVs_last_step
            Target_cvs = Sample_config['target_cvs_f2u']
            distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
            run_mode = 'f2u'
            stay = 0
            
        elif stay > Sample_config['NUM_stay'] and run_mode == 'f2u':
            ori_cvs = CVs_last_step
            Target_cvs = Sample_config['target_cvs_u2f']
            distance_to_target_min = math.sqrt(sum([(a - b) ** 2 for a, b in zip(ori_cvs, Target_cvs)]))
            run_mode = 'u2f'
            stay = 0
        else:
            if distance_to_target <= distance_to_target_min:
                stay = 0
                stepsize = Sample_config['stepsize']
                distance_to_target_min = distance_to_target
            else:
                stay += 1
                stepsize += Sample_config['Dstep']
                
    # 保存结果
    Latent_transition_pathways = os.path.join(json_dir, "latent_transition_space.json")
    with open(Latent_transition_pathways, 'w') as f:
        json.dump(All_latent_data, f, indent=4)

    Grad_distance_all = os.path.join(json_dir, "Grad_distance_all.json")
    with open(Grad_distance_all, 'w') as f:
        json.dump(All_grad_distance, f, indent=4)

    Optimal_evo_path = os.path.join(json_dir, f"Grad_distance_optimal.json")
    with open(Optimal_evo_path, 'w') as f:
        json.dump(Optimal_cvs_path, f, indent=4)


    return frame_count


def main():
    args = parse_args()
    config, code, sequence = sampling_inputs(args)
    output = Path(__file__).resolve().parents[2] / "outputs" / "inference" / f"{args.pH:g}"
    trajectory = output / f"{code}.xtc"
    metadata = output / code
    print(f"Trajectory: {trajectory}")
    print(f"Topology: {metadata / 'topol.pdb'}")
    if args.check_inputs:
        print("All required inference files exist.")
        return
    if trajectory.exists() or metadata.exists():
        raise SystemExit(f"Refusing to overwrite existing results for {code} at pH {args.pH:g}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{code}-", dir=output) as tmp:
        work = Path(tmp)
        staged_xtc = work / "trajectory.xtc"
        with md.formats.XTCTrajectoryFile(str(staged_xtc), "w") as writer:
            count = sample(args, config, sequence, work, writer)
        attempts = config["Replic_NUM"] * (config["Tot_step_u2f"] + config["Tot_step_f2u"])
        if not count:
            raise SystemExit(f"No valid structures after {attempts} attempts; no trajectory written")
        staged_metadata = work / "metadata"
        staged_metadata.rename(metadata)
        try:
            staged_xtc.rename(trajectory)
        except OSError:
            metadata.rename(staged_metadata)
            raise
        print(f"Saved {count}/{attempts} structures to {trajectory}")


if __name__ == "__main__":
    main()
