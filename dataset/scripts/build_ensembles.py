"""Generate aligned all-atom conformer ensembles from single-chain crystal structures."""
import argparse
import json
import re
import tempfile
from pathlib import Path

import mdtraj as md
import numpy as np
from openmm import LocalEnergyMinimizer, Platform, VerletIntegrator, Context, unit
from openmm.app import ForceField, NoCutoff, PDBFile, Topology, element
from pdbfixer import PDBFixer

AA = dict(zip("ACDEFGHIKLMNPQRSTVWY", (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
).split()))
NM = unit.nanometer
BACKBONE = ("N", "CA", "C", "O")
ROOT = Path(__file__).resolve().parent


def safe_code(code):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", code):
        raise ValueError(f"Invalid PDB code: {code!r}")
    return code


def read_library(path):
    entries = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.partition("#")[0].replace(",", " ").split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(f"{path}:{number}: expected PDB code and sequence")
        code, sequence = safe_code(fields[0]), fields[1]
        if code in entries or set(sequence) - AA.keys():
            raise ValueError(f"{path}:{number}: duplicate code or invalid sequence")
        entries[code] = sequence
    if not entries:
        raise ValueError(f"No entries in {path}")
    return entries


def load_crystal(path):
    # Accept a prepared protein-only PDB; reject ambiguous coordinates and heterogens.
    records = path.read_text().splitlines()
    if sum(line.startswith("MODEL ") for line in records) > 1:
        raise ValueError(f"{path}: expected one crystal model")
    if any(line.startswith("HETATM") or
           (line.startswith("ATOM  ") and line[16] != " ") for line in records):
        raise ValueError(f"{path}: remove heterogens and resolve alternate locations first")
    pdb = PDBFile(str(path))
    residues = list(pdb.topology.residues())
    if pdb.topology.getNumChains() != 1 or not residues:
        raise ValueError(f"{path}: expected exactly one protein chain")
    reverse = {name: key for key, name in AA.items()}
    xyz = pdb.getPositions(asNumpy=True).value_in_unit(NM)
    index = []
    for residue in residues:
        atoms = list(residue.atoms())
        by_name = {atom.name: atom.index for atom in atoms}
        if (residue.name not in reverse or len(by_name) != len(atoms)
                or any(atom.element is None or atom.element.symbol not in {"C", "N", "O", "S", "H"}
                       for atom in atoms)
                or not set(BACKBONE) <= by_name.keys()):
            raise ValueError(f"{path}: invalid or incomplete backbone at {residue}")
        index.append([by_name[name] for name in BACKBONE])
    bb = np.asarray(xyz)[index]
    if not np.isfinite(bb).all() or np.any(np.linalg.norm(bb[:-1, 2] - bb[1:, 0], axis=1) > 0.18):
        raise ValueError(f"{path}: non-finite coordinates or peptide-chain break")
    return "".join(reverse[r.name] for r in residues), bb


def superpose(xyz, mobile_ca, reference_ca):
    mobile_center = mobile_ca.mean(axis=0)
    reference_center = reference_ca.mean(axis=0)
    covariance = (mobile_ca - mobile_center).T @ (reference_ca - reference_center)
    left, _, right = np.linalg.svd(covariance)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return (xyz - mobile_center) @ (left @ right) + reference_center


def twist(backbone, rng, sigma, max_torsions):
    xyz = backbone.copy()
    count = len(xyz)
    # Exclude terminal undefined torsions. Rotation axes are N–CA and CA–C.
    choices = rng.choice(2 * (count - 1), rng.integers(1, max_torsions + 1), replace=False)
    for choice in choices:
        residue, psi = divmod(int(choice), 2)
        if psi:
            origin, endpoint = xyz[residue, 1:3]
            downstream = xyz[residue:].reshape(-1, 3)[3:]
        else:
            residue += 1
            origin, endpoint = xyz[residue, :2]
            downstream = xyz[residue:].reshape(-1, 3)[2:]
        axis = endpoint - origin
        axis /= np.linalg.norm(axis)
        delta = downstream - origin
        angle = rng.normal(0, sigma)
        downstream[:] = (origin + delta * np.cos(angle) + np.cross(axis, delta) * np.sin(angle)
                         + np.outer(delta @ axis, axis) * (1 - np.cos(angle)))
    return xyz


def complete_crystal(fixer, ph, seed, disulfides=None):
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=seed)
    if disulfides is not None:
        sulfur = {a.residue.index: a for a in fixer.topology.atoms() if a.name == "SG"}
        current = disulfide_pairs(fixer.topology)
        if current - disulfides:
            raise ValueError("Sample contains a disulfide absent from the native crystal")
        for i, j in sorted(disulfides - current):
            fixer.topology.addBond(sulfur[i], sulfur[j])
    fixer.addMissingHydrogens(pH=ph)
    return fixer.topology, np.asarray(fixer.positions.value_in_unit(NM), dtype=float)


def disulfide_pairs(topology):
    return {tuple(sorted((a.residue.index, b.residue.index)))
            for a, b in topology.bonds() if a.name == b.name == "SG"}


def atom_layout(topology):
    return [
        (residue.index, residue.name, atom.name)
        for residue in topology.residues() for atom in residue.atoms()
    ]


def atom_indices(topology, name):
    return [atom.index for atom in topology.atoms() if atom.name == name]


def backbone_pdb(seed, sequence, path):
    topology = Topology()
    chain = topology.addChain("A")
    for letter in sequence:
        residue = topology.addResidue(AA[letter], chain)
        for name in BACKBONE:
            topology.addAtom(name, element.get_by_symbol(name[0]), residue)
    with path.open("w") as handle:
        PDBFile.writeFile(topology, seed.reshape(-1, 3) * NM, handle)


def build_ensemble(code, sequence, crystal, seeds, reference_ca, cfg, forcefield, output):
    target = output / code
    if target.exists():
        raise FileExistsError(f"Output already exists: {target}")
    with tempfile.TemporaryDirectory(prefix=f".{code}-", dir=output) as location:
        stage = Path(location)
        pdb_seed = stage / "seed.pdb"
        native_fixer = PDBFixer(filename=str(crystal))
        native_top, native_xyz = complete_crystal(native_fixer, cfg["ph"], cfg["seed"])
        native_layout = atom_layout(native_top)
        disulfides = disulfide_pairs(native_top)
        native_ca = atom_indices(native_top, "CA")
        native_xyz = superpose(native_xyz, native_xyz[native_ca], reference_ca)
        with (stage / "topol.pdb").open("w") as handle:
            PDBFile.writeFile(native_top, native_xyz * NM, handle, keepIds=True)

        # Reuse a single all-atom topology and OpenMM context for the conformers of this sequence.
        system = forcefield.createSystem(native_top, nonbondedMethod=NoCutoff)
        integrator = VerletIntegrator(0.001 * unit.picoseconds)
        context = Context(system, integrator, Platform.getPlatformByName(cfg["platform"]))
        try:
            with md.formats.XTCTrajectoryFile(str(stage / "traj.xtc"), "w") as writer:
                for frame_id, seed in enumerate(seeds):
                    try:
                        backbone_pdb(seed, sequence, pdb_seed)
                        fixer = PDBFixer(filename=str(pdb_seed))
                        sample_top, xyz = complete_crystal(fixer, cfg["ph"], cfg["seed"] + frame_id, disulfides)
                        indices = {key: i for i, key in enumerate(atom_layout(sample_top))}
                        if len(indices) != len(native_layout) or set(indices) != set(native_layout):
                            raise ValueError("sample atoms differ from the completed native crystal")
                        # The native force field also supplies the native disulfide connectivity.
                        reordered = xyz[[indices[key] for key in native_layout]]
                        context.setPositions(reordered * NM)
                        LocalEnergyMinimizer.minimize(context, cfg["tolerance"], cfg["max_iterations"])
                        state = context.getState(getPositions=True, getEnergy=True)
                        xyz = state.getPositions(asNumpy=True).value_in_unit(NM)
                        if not np.isfinite(xyz).all() or not np.isfinite(
                            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                        ):
                            raise ValueError("minimization produced non-finite values")
                        aligned = superpose(xyz, xyz[native_ca], reference_ca)
                        writer.write(aligned[None].astype(np.float32),
                                     step=np.array([frame_id], dtype=np.int32))
                    except Exception as error:
                        raise RuntimeError(f"{code}: failed to generate frame {frame_id}") from error
        finally:
            del context
        pdb_seed.unlink()
        first = md.load_frame(str(stage / "traj.xtc"), 0, top=str(stage / "topol.pdb"))
        if first.n_atoms != len(native_layout):
            raise ValueError(f"{code}: XTC/PDB atom count mismatch")
        stage.rename(target)
    print(f"{code}: {len(seeds)} frames in {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "ensemble.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    wild_type = safe_code(cfg["wild_type"])
    raw = ROOT / cfg["raw_pdb_dir"]
    output = ROOT.parent / "outputs"
    entries = read_library(ROOT / cfg["mutation_library"])
    wt_sequence, backbone = load_crystal(raw / f"{wild_type}.pdb")
    if len(backbone) < 3 or not 1 <= cfg["max_torsions"] <= 2 * (len(backbone) - 1):
        raise ValueError("Need at least three residues and a valid max_torsions")
    if (cfg["samples"] < 1 or cfg["max_iterations"] < 1 or cfg["sigma_deg"] <= 0
            or cfg["tolerance"] <= 0 or not 0 <= cfg["ph"] <= 14 or cfg["seed"] < 0):
        raise ValueError("Invalid sampling, minimization, or protonation settings")
    for code, sequence in entries.items():
        if len(sequence) != len(wt_sequence):
            raise ValueError(f"{code}: only position-matched substitutions are supported")
        if load_crystal(raw / f"{code}.pdb")[0] != sequence:
            raise ValueError(f"{code}: crystal sequence differs from mutation library")
        if (output / code).exists():
            raise FileExistsError(output / code)
    rng = np.random.default_rng(cfg["seed"])
    seeds = [twist(backbone, rng, np.deg2rad(cfg["sigma_deg"]), cfg["max_torsions"])
             for _ in range(cfg["samples"])]
    forcefield = ForceField(*cfg["forcefield_xml"])
    output.mkdir(parents=True, exist_ok=True)
    for code, sequence in entries.items():
        build_ensemble(code, sequence, raw / f"{code}.pdb", seeds, backbone[:, 1],
                       cfg, forcefield, output)


if __name__ == "__main__":
    main()
