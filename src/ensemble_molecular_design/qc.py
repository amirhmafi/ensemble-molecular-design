"""Geometry targets and auditable, receptor-frame quality control in Angstroms."""

from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler
from scipy.spatial.distance import cdist

from .inputs import Receptor
from .macrocycle import TerminalResult


def _cip(mol: Chem.Mol) -> dict[tuple[str, int], str]:
    return {
        (kind, item.GetIdx()): item.GetProp("_CIPCode")
        for kind, sequence in (("atom", mol.GetAtoms()), ("bond", mol.GetBonds()))
        for item in sequence
        if item.HasProp("_CIPCode")
    }


def stereo_from_coords(mol: Chem.Mol, xyz: np.ndarray) -> dict[tuple[str, int], str]:
    copy = Chem.Mol(mol)
    copy.RemoveAllConformers()
    conf = Chem.Conformer(len(xyz))
    conf.Set3D(True)
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, tuple(map(float, point)))
    copy.AddConformer(conf)
    Chem.RemoveStereochemistry(copy)
    for kind, index in _cip(copy):
        item = copy.GetAtomWithIdx(index) if kind == "atom" else copy.GetBondWithIdx(index)
        item.ClearProp("_CIPCode")
    Chem.AssignStereochemistryFrom3D(copy, replaceExistingTags=True)
    rdCIPLabeler.AssignCIPLabels(copy)
    return _cip(copy)


def overlap(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
    return xv[:, None] + yv[None, :] - cdist(x, y)


@dataclass(frozen=True)
class GeometryTargets:
    smiles: str
    mol: Chem.Mol
    core: tuple[int, ...]
    core_maps: np.ndarray
    bonds: np.ndarray
    bond_eq: np.ndarray
    ring_bonds: tuple[int, ...]
    junction_bonds: tuple[int, ...]
    angles: np.ndarray
    angle_eq: np.ndarray
    ligand_vdw: np.ndarray
    internal_pairs: np.ndarray
    specified_stereo: dict[tuple[str, int], str]

    @classmethod
    def from_terminal(cls, terminal: TerminalResult, core_atom_maps: tuple[int, ...]) -> "GeometryTargets":
        if not terminal.smiles or terminal.cycles is None or terminal.cycles.shortest_qualifying is None:
            raise ValueError("Expected a certified, closed macrocycle")
        maps = terminal.atom_maps_in_smiles_order
        ring = dict(terminal.cycles.witnesses)[terminal.cycles.shortest_qualifying]
        return geometry_targets(
            terminal.smiles, tuple(maps.index(i) for i in core_atom_maps), tuple(maps.index(i) for i in ring)
        )


def geometry_targets(
    smiles: str,
    core: tuple[int, ...] = (),
    ring: tuple[int, ...] = (),
    *,
    max_symmetries: int = 1000,
) -> GeometryTargets:
    mol = Chem.MolFromSmiles(smiles)
    if (
        mol is None
        or not mol.GetNumBonds()
        or len(Chem.GetMolFrags(mol)) != 1
        or any(a.GetAtomicNum() <= 1 or a.GetAtomMapNum() for a in mol.GetAtoms())
    ):
        raise ValueError("Expected an unmapped, connected, bonded heavy-atom graph")
    n = mol.GetNumAtoms()
    if (
        len(set(core)) != len(core)
        or len(set(ring)) != len(ring)
        or not set(core + ring) <= set(range(n))
        or (ring and len(ring) < 3)
        or max_symmetries < 1
    ):
        raise ValueError("Invalid core/ring indices or symmetry cap")
    rdCIPLabeler.AssignCIPLabels(mol)
    heavy = Chem.AddHs(mol)
    props = AllChem.MMFFGetMoleculeProperties(heavy, mmffVariant="MMFF94s")
    if props is None:
        raise ValueError("Missing MMFF94s parameters")
    edges = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()])
    ordered = {tuple(sorted(edge)): i for i, edge in enumerate(edges.tolist())}
    try:
        ring_bonds = tuple(ordered[tuple(sorted(edge))] for edge in zip(ring, ring[1:] + ring[:1], strict=True))
    except KeyError as exc:
        raise ValueError("Ring witness does not follow actual graph bonds") from exc
    inside = set(core)
    cuts = {edge for edge in ordered if (edge[0] in inside) != (edge[1] in inside)}
    lengths = []
    for a, b in edges:
        if (p := props.GetMMFFBondStretchParams(heavy, int(a), int(b))) is None:
            raise ValueError("Missing MMFF94s bond equilibrium")
        lengths.append(p[2])

    covered, triplets, angles = set(), [], []
    for atom in mol.GetAtoms():
        j = atom.GetIdx()
        nbrs = sorted(a.GetIdx() for a in atom.GetNeighbors())
        for t, i in enumerate(nbrs):
            for k in nbrs[t + 1 :]:
                touch = cuts & {tuple(sorted((i, j))), tuple(sorted((j, k)))}
                if not touch:
                    continue
                if (p := props.GetMMFFAngleBendParams(heavy, i, j, k)) is None:
                    raise ValueError("Missing MMFF94s junction angle")
                covered.update(touch)
                triplets.append((i, j, k))
                angles.append(p[2])
    if covered != cuts or not np.isfinite(lengths + angles).all() or not all(x > 0 for x in lengths):
        raise ValueError("Incomplete or nonfinite equilibrium geometry")
    if core:
        sym = sorted(
            set(mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=max_symmetries + 1))
        )
        if not 0 < len(sym) <= max_symmetries:
            raise ValueError("Graph symmetry search exceeded its cap")
        core_maps = np.unique(np.asarray(sym)[:, list(core)], axis=0)
    else:
        core_maps = np.empty((1, 0), dtype=int)
    periodic = Chem.GetPeriodicTable()
    return GeometryTargets(
        smiles,
        mol,
        core,
        core_maps,
        edges,
        np.array(lengths),
        ring_bonds,
        tuple(ordered[edge] for edge in sorted(cuts)),
        np.array(triplets, dtype=int).reshape(-1, 3),
        np.array(angles),
        np.array([periodic.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()]),
        Chem.GetDistanceMatrix(mol) > 3,
        _cip(mol),
    )


@dataclass(frozen=True)
class QCLimits:
    bond_rmse: float = 0.15
    ring_bond: float = 0.30
    junction_bond: float = 0.20
    junction_angle_deg: float = 25.0
    internal_overlap: float = 0.80
    receptor_overlap: float = 1.0
    core_rmsd: float = 1.0
    pocket_contact: float = 4.0

    def __post_init__(self) -> None:
        limits = tuple(vars(self).values())
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError("Quality limits must be positive and finite")


@dataclass(frozen=True)
class QCResult:
    failures: tuple[str, ...]
    metrics: dict[str, float | None]

    @property
    def passed(self) -> bool:
        return not self.failures


def evaluate_pose(
    xyz_angstrom: np.ndarray,
    targets: GeometryTargets,
    receptor: Receptor,
    *,
    reference_core: np.ndarray | None = None,
    limits: QCLimits = QCLimits(),
) -> QCResult:
    """Check geometry in place, with no rigid ligand fit during QC."""
    x = np.asarray(xyz_angstrom, dtype=float)
    if x.shape != (targets.mol.GetNumAtoms(), 3):
        raise ValueError("Pose rows must follow the graph atom order")
    if targets.core and (
        reference_core is None
        or np.shape(reference_core) != (len(targets.core), 3)
        or not np.isfinite(reference_core).all()
    ):
        raise ValueError("Reference core coordinates are required in the specified order")
    if not np.isfinite(x).all():
        return QCResult(("nonfinite",), {})
    a, b = targets.bonds.T
    error = np.abs(np.linalg.norm(x[a] - x[b], axis=1) - targets.bond_eq)
    ring, junction = error[list(targets.ring_bonds)], error[list(targets.junction_bonds)]
    a, b, c = targets.angles.T
    u, v = x[a] - x[b], x[c] - x[b]
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        angle = np.abs(np.degrees(np.arccos(np.clip(cosine, -1, 1))) - targets.angle_eq)
    internal = overlap(x, x, targets.ligand_vdw, targets.ligand_vdw)[targets.internal_pairs]
    core_rmsd = (
        float(np.sqrt(np.sum((x[targets.core_maps] - reference_core) ** 2, axis=-1).mean(axis=1)).min())
        if reference_core is not None and targets.core
        else None
    )
    metrics = {
        "bond_rmse": float(np.sqrt(np.mean(error**2))),
        "ring_bond": float(ring.max()) if ring.size else None,
        "junction_bond": float(junction.max()) if junction.size else None,
        "junction_angle_deg": float(angle.max()) if angle.size and np.isfinite(angle).all() else None,
        "internal_overlap": float(internal.max()) if internal.size else None,
        "receptor_overlap": float(overlap(x, receptor.xyz_angstrom, targets.ligand_vdw, receptor.vdw).max()),
        "core_rmsd": core_rmsd,
        "pocket_contact": float(cdist(x, receptor.pocket).min()),
    }
    failures = [
        k
        for k, value in metrics.items()
        if value is not None and (value >= limits.core_rmsd if k == "core_rmsd" else value > getattr(limits, k))
    ]
    if angle.size and not np.isfinite(angle).all():
        failures.append("invalid_junction_angle")
    if targets.specified_stereo:
        actual = stereo_from_coords(targets.mol, x)
        if any(actual.get(k) != v for k, v in targets.specified_stereo.items()):
            failures.append("stereochemistry")
    return QCResult(tuple(failures), metrics)
