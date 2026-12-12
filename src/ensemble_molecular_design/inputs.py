"""Ordered graph features and caller-supplied Cartesian inputs, in Angstroms."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler
from torch import Tensor

ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53)


HYBRID = ("SP", "SP2", "SP3", "SP3D", "SP3D2")


RESIDUES = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)


ATOM_NAMES = (
    "N",
    "CA",
    "C",
    "O",
    "OXT",
    "CB",
    "CG",
    "CG1",
    "CG2",
    "CD",
    "CD1",
    "CD2",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "CZ",
    "CZ2",
    "CZ3",
    "CH2",
    "ND1",
    "ND2",
    "NE",
    "NE1",
    "NE2",
    "NH1",
    "NH2",
    "NZ",
    "OD1",
    "OD2",
    "OE1",
    "OE2",
    "OG",
    "OG1",
    "OH",
    "SD",
    "SG",
)


BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")


LIGAND_FEATURES = len(ELEMENTS) + len(HYBRID) + 6


POCKET_FEATURES = len(ELEMENTS) + len(RESIDUES) + len(ATOM_NAMES) + 4


EDGE_TYPES = 1 + 3 * len(BOND_TYPES)


def _one_hot(value, vocabulary: tuple) -> list[float]:
    return [float(value == key) for key in vocabulary] + [float(value not in vocabulary)]


@dataclass(frozen=True)
class LigandGraph:
    features: Tensor  # [L, F_l]
    bonds: Tensor  # [L, L]; nonbonded = 0
    stereo_neighbors: Tensor  # [L, 4], ordered by the RDKit tetrahedral tag
    stereo_sign: Tensor  # [L]; 0 if no specified tetrahedron


def ligand_graph(smiles: str, metadata: dict | None = None) -> LigandGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid source isomeric SMILES")
    size = mol.GetNumAtoms()
    if metadata is not None and (len(metadata["nodes"]) != size or len(metadata["bonds"]) != mol.GetNumBonds()):
        raise ValueError("SMILES and stored graph sizes differ")
    # CIP assignment normalizes E/Z to trans/cis enums.
    rdCIPLabeler.AssignCIPLabels(mol)
    features, quadruplets, signs = [], [], []
    for i, atom in enumerate(mol.GetAtoms()):
        z, charge, nh = atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetTotalNumHs()
        hybrid, tag, aromatic = str(atom.GetHybridization()), str(atom.GetChiralTag()), atom.GetIsAromatic()
        if metadata is not None:
            row = metadata["nodes"][i]
            keys = ("atomic_number", "formal_charge", "total_hydrogens", "hybridization", "chiral_tag", "aromatic")
            cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None
            if tuple(row[key] for key in keys) != (z, charge, nh, hybrid, tag, aromatic) or row["cip"] != cip:
                raise ValueError("SMILES parse order does not match the stored canonical atom order")
        stereo = {"CHI_TETRAHEDRAL_CCW": 1.0, "CHI_TETRAHEDRAL_CW": -1.0, "CHI_UNSPECIFIED": 0.0}
        sign = stereo[tag]
        order = [neighbor.GetIdx() for neighbor in atom.GetNeighbors()]
        if sign and len(order) == 3 and nh == 1:
            order.append(i)  # The implicit H is last; the center supplies its geometric reference.
        if sign and len(order) != 4:
            raise ValueError("Unsupported specified tetrahedral center")
        quadruplets.append(order if sign else [i] * 4)
        signs.append(sign)
        features.append(
            _one_hot(z, ELEMENTS) + [float(charge), nh / 4.0, float(aromatic), abs(sign)] + _one_hot(hybrid, HYBRID)
        )
    bonds = torch.zeros(size, size, dtype=torch.long)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        kind, stereo = str(b.GetBondType()), str(b.GetStereo())
        if metadata is not None:
            row = metadata["bonds"][b.GetIdx()]
            cip = b.GetProp("_CIPCode") if b.HasProp("_CIPCode") else None
            if (row["atoms"], row["bond_type"], row["stereo"], row["stereo_atoms"], row["cip"]) != (
                [i, j],
                kind,
                stereo,
                list(b.GetStereoAtoms()),
                cip,
            ):
                raise ValueError("SMILES and stored ordered bonds differ")
        code = {"STEREONONE": 0, "STEREOE": 1, "STEREOTRANS": 1, "STEREOZ": 2, "STEREOCIS": 2}[stereo]
        bonds[i, j] = bonds[j, i] = 1 + 3 * BOND_TYPES.index(kind) + code
    return LigandGraph(
        torch.tensor(features, dtype=torch.float32),
        bonds,
        torch.tensor(quadruplets),
        torch.tensor(signs, dtype=torch.float32),
    )


def encode_pocket(atoms: Sequence[dict]) -> Tensor:
    return torch.tensor(
        [
            _one_hot(a["atomic_number"], ELEMENTS)
            + _one_hot(a["residue_name"], RESIDUES)
            + _one_hot(a["atom_name"], ATOM_NAMES)
            + [float(a["backbone"])]
            for a in atoms
        ],
        dtype=torch.float32,
    )


@dataclass(frozen=True)
class Condition:
    """Only graph and receptor information: no clean ligand poses or affinity labels."""

    ligand_features: Tensor  # [B, L, F_l]
    ligand_mask: Tensor  # [B, L]
    bonds: Tensor  # [B, L, L]
    stereo_neighbors: Tensor  # [B, L, 4]
    stereo_sign: Tensor  # [B, L]
    pocket_features: Tensor  # [B, P, F_p]
    pocket_angstrom: Tensor  # [B, P, 3], the exact supplied coordinates
    pocket_atom_id: Tensor  # [B, P], stable tie-breaking identifier
    scale_angstrom: float

    @property
    def origin_angstrom(self) -> Tensor:
        return self.pocket_angstrom.float().mean(dim=1, keepdim=True)

    @property
    def pocket(self) -> Tensor:
        return (self.pocket_angstrom.float() - self.origin_angstrom) / self.scale_angstrom

    def normalize(self, ligand: Tensor) -> Tensor:
        return ((ligand.float() - self.origin_angstrom) / self.scale_angstrom).masked_fill(
            ~self.ligand_mask[..., None], 0.0
        )

    def recover_angstrom(self, ligand: Tensor) -> Tensor:
        return (ligand.float() * self.scale_angstrom + self.origin_angstrom).masked_fill(
            ~self.ligand_mask[..., None], 0.0
        )

    def to(self, device: torch.device | str) -> "Condition":
        return Condition(*(getattr(self, f.name).to(device) for f in fields(self)[:-1]), self.scale_angstrom)


@dataclass(frozen=True)
class Pair:
    graph: LigandGraph
    ligand_angstrom: Tensor
    pocket_angstrom: Tensor


def collate_pairs(rows: Sequence[Pair], pocket_features: Tensor, scale_angstrom: float) -> tuple[Condition, Tensor]:
    if (
        not rows
        or pocket_features.ndim != 2
        or pocket_features.shape[1] != POCKET_FEATURES
        or not len(pocket_features)
        or not bool(torch.isfinite(pocket_features).all())
        or not math.isfinite(scale_angstrom)
        or scale_angstrom <= 0
    ):
        raise ValueError("A nonempty batch and pocket and positive finite coordinate scale are required")
    batch, size = len(rows), max(len(r.graph.features) for r in rows)
    ligand = torch.zeros(batch, size, 3)
    features = torch.zeros(batch, size, LIGAND_FEATURES)
    mask = torch.zeros(batch, size, dtype=torch.bool)
    bonds = torch.zeros(batch, size, size, dtype=torch.long)
    stereo = torch.zeros(batch, size, 4, dtype=torch.long)
    signs = torch.zeros(batch, size)
    for i, row in enumerate(rows):
        graph = row.graph
        n = len(graph.features)
        if row.ligand_angstrom.shape != (n, 3) or row.pocket_angstrom.shape != (len(pocket_features), 3):
            raise ValueError("Pair dimensions do not match its atom records")
        if not bool(torch.isfinite(row.ligand_angstrom).all() and torch.isfinite(row.pocket_angstrom).all()):
            raise ValueError("Training coordinates must be finite")
        ligand[i, :n], features[i, :n], mask[i, :n] = row.ligand_angstrom, graph.features, True
        bonds[i, :n, :n], stereo[i, :n], signs[i, :n] = graph.bonds, graph.stereo_neighbors, graph.stereo_sign
    pocket = torch.stack([row.pocket_angstrom for row in rows])
    condition = Condition(
        features,
        mask,
        bonds,
        stereo,
        signs,
        pocket_features.expand(batch, -1, -1),
        pocket,
        torch.arange(pocket.shape[1]).expand(batch, -1),
        scale_angstrom,
    )
    return condition, ligand


@dataclass(frozen=True)
class Receptor:
    """Heavy atoms in a caller-defined common Cartesian frame."""

    id: str
    atom_ids: tuple[str, ...]
    atomic_numbers: tuple[int, ...]
    xyz_angstrom: np.ndarray
    pocket_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        xyz = np.array(self.xyz_angstrom, dtype=float, copy=True)
        n = len(self.atom_ids)
        if (
            not self.id
            or not n
            or len(set(self.atom_ids)) != n
            or any(not k for k in self.atom_ids)
            or len(self.atomic_numbers) != n
            or any(not 2 <= z <= 118 for z in self.atomic_numbers)
            or xyz.shape != (n, 3)
            or not np.isfinite(xyz).all()
            or not self.pocket_indices
            or len(set(self.pocket_indices)) != len(self.pocket_indices)
            or any(i < 0 or i >= n for i in self.pocket_indices)
        ):
            raise ValueError("Invalid receptor atom order, geometry or pocket indices")
        xyz.flags.writeable = False
        object.__setattr__(self, "xyz_angstrom", xyz)

    @property
    def pocket(self) -> np.ndarray:
        return self.xyz_angstrom[list(self.pocket_indices)]

    @property
    def vdw(self) -> np.ndarray:
        periodic = Chem.GetPeriodicTable()
        return np.array([periodic.GetRvdw(z) for z in self.atomic_numbers])


@dataclass(frozen=True)
class ReceptorEnsemble:
    members: tuple[Receptor, ...]

    def __post_init__(self) -> None:
        if not self.members or len({r.id for r in self.members}) != len(self.members):
            raise ValueError("An ensemble needs nonempty, distinct receptor identifiers")
        first = self.members[0]
        layout = (first.atom_ids, first.atomic_numbers, first.pocket_indices)
        if any((r.atom_ids, r.atomic_numbers, r.pocket_indices) != layout for r in self.members):
            raise ValueError("Receptor members must already have the same atom order and pocket indexing")


def condition_graph(
    graph: LigandGraph, pocket_angstrom: Tensor, pocket_features: Tensor, *, count: int, scale_angstrom: float
) -> Condition:
    """Build the same feature layout as training; no pose is accessed at inference."""
    if (
        count <= 0
        or pocket_angstrom.ndim != 2
        or pocket_angstrom.shape[1] != 3
        or pocket_features.shape != (len(pocket_angstrom), POCKET_FEATURES)
        or not len(pocket_angstrom)
        or not torch.isfinite(pocket_angstrom).all()
        or not torch.isfinite(pocket_features).all()
        or not math.isfinite(scale_angstrom)
        or scale_angstrom <= 0
    ):
        raise ValueError("Invalid inference graph/pocket conditioning")
    n = len(graph.features)
    return Condition(
        graph.features.expand(count, -1, -1),
        torch.ones(count, n, dtype=torch.bool),
        graph.bonds.expand(count, -1, -1),
        graph.stereo_neighbors.expand(count, -1, -1),
        graph.stereo_sign.expand(count, -1),
        pocket_features.expand(count, -1, -1),
        pocket_angstrom.expand(count, -1, -1),
        torch.arange(len(pocket_angstrom)).expand(count, -1),
        scale_angstrom,
    )
