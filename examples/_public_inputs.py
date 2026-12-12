"""Qualify and align two explicitly identified, atom-matched public structures."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from _demo_io import digest, pose_for_export, write_json
from rdkit import Chem
from scipy.spatial.distance import cdist

from ensemble_molecular_design.inputs import Receptor
from ensemble_molecular_design.qc import GeometryTargets, geometry_targets

STANDARD = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
Key = tuple[int, str, str, str, str]


@dataclass(frozen=True)
class Atom:
    label: Key
    xyz: np.ndarray
    pdb: str


def protein(path: Path, chain: str) -> dict[Key, Atom]:
    sites, preferences = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM  ") or line[21] != chain or line[17:20] not in STANDARD:
            continue
        element = line[76:78].strip().upper()
        if not element or element in {"H", "D"}:
            continue
        key = (int(line[22:26]), line[26], line[17:20], line[12:16].strip(), element)
        preference = (line[16] == " ", float(line[54:60]), line[16] == "A", -ord(line[16]))
        if key in preferences and preference <= preferences[key]:
            continue
        value = np.array([float(line[i : i + 8]) for i in (30, 38, 46)])
        sites[key] = Atom(key, value, line)
        preferences[key] = preference
    if not sites or not np.isfinite([a.xyz for a in sites.values()]).all():
        raise ValueError("No finite standard-amino-acid heavy-atom records")
    return sites


def _matrix(atoms: dict[Key, Atom], keys: list[Key]) -> np.ndarray:
    return np.stack([atoms[k].xyz for k in keys])


def _rmsd(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.square(x - y).sum(1).mean()))


def _fit(mobile: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = mobile.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((mobile - x).T @ (fixed - y))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    return rotation, y - x @ rotation


def _write_protein(path: Path, atoms: dict[Key, Atom], keys: list[Key], xyz: np.ndarray) -> None:
    rows = []
    for i, (key, row) in enumerate(zip(keys, xyz, strict=True), 1):
        line = atoms[key].pdb
        rows.append(
            f"ATOM  {i:5}{line[11:16]} {line[17:30]}"
            + "".join(f"{v:8.3f}" for v in row)
            + "  1.00  0.00          "
            + f"{key[-1]:>2}"
        )
    path.write_text("\n".join(rows + ["TER", "END", ""]), encoding="ascii")


def scaffold(mol: Chem.Mol, xyz: np.ndarray) -> tuple[int, ...]:
    # A ring with two distinct substituent-bearing atoms is compatible with the two-junction docker.
    candidates = sorted(tuple(sorted(r)) for r in mol.GetRingInfo().AtomRings() if len(r) == 6)
    for ring in candidates:
        core = set(ring)
        crossings = [
            (a.GetIdx(), n.GetIdx())
            for a in mol.GetAtoms()
            if a.GetIdx() in core
            for n in a.GetNeighbors()
            if n.GetIdx() not in core
        ]
        if len(crossings) == 2 and crossings[0][0] != crossings[1][0]:
            if np.linalg.matrix_rank(xyz[list(ring)] - xyz[list(ring)].mean(0), tol=1e-6) >= 2:
                return ring
    raise ValueError("No suitable public ligand ring with two distinct scaffold junctions")


@dataclass(frozen=True)
class PublicInputs:
    paths: tuple[Path, Path]
    ligand_path: Path
    target: GeometryTargets
    core_angstrom: np.ndarray
    origin: np.ndarray
    evaluator: Receptor
    pocket_angstrom: tuple[np.ndarray, np.ndarray]
    receipt: dict


def asset_digest(path: Path, kind: str) -> str:
    if kind == "file":
        return digest(path)
    if kind != "sdf_ctab":
        raise ValueError(f"Unsupported asset hash kind: {kind}")
    # RCSB appends request identifiers and timings outside the molecular block.
    lines = path.read_bytes().splitlines()
    if lines.count(b"M  END") != 1 or lines.count(b"$$$$") != 1:
        raise ValueError("Expected one complete SDF record")
    end, terminator = lines.index(b"M  END"), lines.index(b"$$$$")
    if not 3 < end < terminator or any(line.strip() for line in lines[terminator + 1 :]):
        raise ValueError("Invalid SDF block boundaries")
    return sha256(b"\n".join(lines[3 : end + 1]) + b"\n").hexdigest()


def prepare(config: dict, directory: Path, out: Path) -> PublicInputs:
    for name, asset in config["assets"].items():
        if asset_digest(directory / name, asset["hash_kind"]) != asset["sha256"]:
            raise ValueError(f"Public asset revision mismatch: {name}")

    ids = config["reference_accession"], config["other_accession"]
    chain = config["chain"]
    first, other = (protein(directory / f"{accession}.pdb", chain) for accession in ids)
    original = Chem.SDMolSupplier(str(directory / "8C7Y-TXV.sdf"))[0]
    if original is None or len(Chem.GetMolFrags(original)) != 1 or original.GetNumConformers() != 1:
        raise ValueError("Public bound ligand is not one sanitizable molecule with coordinates")
    smiles = Chem.MolToSmiles(original, canonical=True, isomericSmiles=True)
    order = list(map(int, original.GetProp("_smilesAtomOutputOrder").strip("[]").split(",")))
    coords = original.GetConformer().GetPositions()[order]
    mol = Chem.MolFromSmiles(smiles)
    if sum(a.GetAtomicNum() == 1 for a in mol.GetAtoms()) or not np.isfinite(coords).all():
        raise ValueError("Nonfinite or non-heavy public ligand input")
    core = scaffold(mol, coords)
    t = geometry_targets(smiles, core)
    anchor = coords[list(core)]
    # Verify the bound SDF uses the deposited Cartesian frame, not a library conformer.
    ligand_xyz = np.array(
        [
            [float(line[i : i + 8]) for i in (30, 38, 46)]
            for line in (directory / "8C7Y.pdb").read_text().splitlines()
            if line.startswith("HETATM")
            and line[17:20] == "TXV"
            and line[21] == chain
            and line[22:26].strip() == "819"
            and line[76:78].strip() not in {"H", "D"}
            and line[16] in " A"
        ]
    )
    if ligand_xyz.shape != coords.shape or float(cdist(coords, ligand_xyz).min(1).max()) > 0.02:
        raise ValueError("Public ligand coordinates do not correspond to its deposited PDB instance")

    common = sorted(first.keys() & other.keys())
    ca = [k for k in common if k[3] == "CA" and k[4] == "C"]
    if len(ca) < config["min_fit_ca_atoms"]:
        raise ValueError("Too few chemically matched backbone anchors")
    fixed, moving = _matrix(first, ca), _matrix(other, ca)
    rotation, shift = _fit(moving, fixed)
    before, after = _rmsd(fixed, moving), _rmsd(fixed, moving @ rotation + shift)
    if after > config["max_alignment_rmsd_angstrom"] or np.linalg.det(rotation) <= 0:
        raise ValueError("Public receptor pair failed proper-rotation alignment")

    full = sorted(first)
    full_xyz = _matrix(first, full)
    near = {
        k[:3]
        for k, row in zip(full, full_xyz, strict=True)
        if np.linalg.norm(coords - row, axis=1).min() <= config["crop_ligand_contact_angstrom"]
    }
    first_atoms, other_atoms = {}, {}
    for bank, store in ((first, first_atoms), (other, other_atoms)):
        for key in bank:
            store.setdefault(key[:3], set()).add(key[3:])
    residues = {r for r in near if first_atoms[r] == other_atoms.get(r)}
    keys = [k for k in common if k[:3] in residues]
    x, y = _matrix(first, keys), _matrix(other, keys) @ rotation + shift
    distance = _rmsd(x, y)
    if len(keys) < config["min_pocket_atoms"] or distance < config["min_member_rmsd_angstrom"]:
        raise ValueError("Common pocket is too small or members are not distinct")
    out.mkdir()
    paths = (out / f"{ids[0]}-matched.pdb", out / f"{ids[1]}-matched.pdb")
    for path, bank, xyz in zip(paths, (first, other), (x, y), strict=True):
        _write_protein(path, bank, keys, xyz)
        if list(protein(path, chain)) != keys:
            raise RuntimeError("Serialized public conditioning atom order changed")
    ligand = out / "public-reference.sdf"
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(pose_for_export(smiles, coords, "public_8C7Y_TXV", "reference"))
    center = coords.mean(0)
    pocket = tuple(i for i, k in enumerate(full) if k[:3] in residues)
    evaluator = Receptor(
        ids[0],
        tuple(":".join(map(str, k)) for k in full),
        tuple(Chem.GetPeriodicTable().GetAtomicNumber(k[-1].title()) for k in full),
        full_xyz,
        pocket,
    )
    note = {
        "pdb_ids": list(ids),
        "ligand_instance": config["reference_ligand"],
        "chain": chain,
        "fit_ca_atoms": len(ca),
        "ca_rmsd_before_angstrom": before,
        "ca_rmsd_after_angstrom": after,
        "common_pocket_atoms": len(keys),
        "common_pocket_residues": len(residues),
        "excluded_reference_near_residues_without_identical_atom_inventory": len(near - residues),
        "pocket_rmsd_between_members_angstrom": distance,
        "reference_full_heavy_atoms": len(full),
        "origin_angstrom": center.tolist(),
        "ligand_heavy_atoms": len(coords),
        "anchor_count": len(core),
        "anchor_rank": int(np.linalg.matrix_rank(anchor - anchor.mean(0), tol=1e-6)),
        "core_atom_indices": list(core),
        "licensing": "wwPDB archive CC0; see the source accessions",
        "serialized_hashes": {path.name: digest(path) for path in (*paths, ligand)},
    }
    write_json(out / "preparation.json", note)
    # Reload the rounded coordinates used by the native featurizer.
    pair = tuple(_matrix(protein(path, chain), keys) for path in paths)
    return PublicInputs(paths, ligand, t, anchor, center, evaluator, pair, note)
