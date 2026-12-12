"""Deterministic ligand-only rewards and structural feedback."""

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from math import exp, isfinite
from statistics import mean
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import QED, AllChem
from rdkit.Contrib.SA_Score import sascorer

EMBEDDING = {"requested": 8, "max_iterations": 100, "num_threads": 1}


DUPLICATE_RMSD = 0.25


WEIGHTS = (0.50, 0.25, 0.25)


BETA = 4


FLOOR = 1e-6


Coordinates = NDArray[np.float64]


@dataclass
class Conformer:
    id: int
    mmff_status: int
    energy_kcal_mol: float | None
    coordinates_finite: bool
    duplicate_of: int | None = None
    usable: bool = False


@dataclass
class RewardResult:
    seed: int
    status: str = "invalid_terminal_input"
    detail: str | None = None
    requested: int = EMBEDDING["requested"]
    returned: int = 0
    conformers: list[Conformer] = field(default_factory=list)
    dispersion_angstrom: float | None = None
    conformational: float | None = None
    sa_raw: float | None = None
    accessibility: float | None = None
    qed: float | None = None
    weighted_sum: float | None = None
    reward: float = FLOOR
    wall_seconds: float = 0.0

    @property
    def usable(self) -> int:
        return sum(c.usable for c in self.conformers)

    @property
    def evaluable(self) -> bool:
        return self.status == "evaluated"


def molecule_seed(smiles: str) -> int:
    return 1 + int.from_bytes(sha256(smiles.encode()).digest()[:8], "big") % (2**31 - 2)


def exterior_rmsd(
    moving: Coordinates,
    fixed: Coordinates,
    core: tuple[int, ...],
    exterior: tuple[int, ...],
) -> float:
    """Unweighted exterior RMSD after a proper rigid fit on the core indices."""
    i, j = list(core), list(exterior)
    a, b = moving - moving[i].mean(axis=0), fixed - fixed[i].mean(axis=0)
    left, _, right = np.linalg.svd(a[i].T @ b[i])
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rmsd = float(np.sqrt(np.mean(np.sum((a[j] @ (left @ right) - b[j]) ** 2, axis=1))))
    if not isfinite(rmsd):
        raise ValueError("Non-finite core-aligned exterior RMSD")
    return rmsd


def _embed(mol: Chem.Mol, seed: int) -> tuple[int, ...]:
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = EMBEDDING["num_threads"]
    params.maxIterations = EMBEDDING["max_iterations"]
    params.useMacrocycleTorsions = params.useMacrocycle14config = params.useRandomCoords = True
    params.enforceChirality = True
    params.pruneRmsThresh = -1.0
    params.timeout = 0
    return tuple(AllChem.EmbedMultipleConfs(mol, EMBEDDING["requested"], params))


def _objectives(result: RewardResult, mol: Chem.Mol, dispersion: float) -> None:
    conformation = exp(-dispersion)
    sa = sascorer.calculateScore(mol)
    qed = QED.qed(mol)
    if not isfinite(sa) or not isfinite(qed) or not 0 <= qed <= 1:
        raise ValueError("Non-finite or invalid SA/QED objective")
    accessibility = max(0.0, min(1.0, (10.0 - sa) / 9.0))
    combined = sum(w * score for w, score in zip(WEIGHTS, (conformation, accessibility, qed), strict=True))
    result.dispersion_angstrom, result.conformational = dispersion, conformation
    result.sa_raw, result.accessibility, result.qed = sa, accessibility, qed
    result.weighted_sum = combined
    result.reward = max(FLOOR, combined**BETA)
    result.status = "evaluated"


MAX_ITERATIONS = 1000


def evaluate_chemical(smiles: str, atom_maps: tuple[int, ...], core_atom_maps: tuple[int, ...]) -> RewardResult:
    start = perf_counter()
    result = RewardResult(seed=molecule_seed(smiles))
    try:
        core_set = set(core_atom_maps)
        mol = Chem.MolFromSmiles(smiles)
        if (
            mol is None
            or not core_set
            or len(core_set) != len(core_atom_maps)
            or not core_set < set(atom_maps)
            or len(atom_maps) != mol.GetNumAtoms()
            or set(atom_maps) != set(range(1, mol.GetNumAtoms() + 1))
            or any(atom.GetAtomicNum() <= 1 or atom.GetAtomMapNum() for atom in mol.GetAtoms())
        ):
            raise ValueError("Expected a validated, map-free heavy-atom graph with a complete core correspondence")
        core = tuple(atom_maps.index(m) for m in core_atom_maps)
        exterior = tuple(i for i, m in enumerate(atom_maps) if m not in core_set)

        result.status = "embedding_failed"
        with_h = Chem.AddHs(mol)
        ids = _embed(with_h, result.seed)
        result.returned = len(ids)
        if not ids:
            result.status = "embedding_no_conformers"
            return result
        result.status = "mmff_parameterization_failed"
        if not AllChem.MMFFHasAllMoleculeParams(with_h):
            return result
        result.status = "mmff_optimization_failed"
        optimized = AllChem.MMFFOptimizeMoleculeConfs(
            with_h,
            numThreads=EMBEDDING["num_threads"],
            maxIters=MAX_ITERATIONS,
            mmffVariant="MMFF94s",
        )
        conformers = {
            conf.GetId(): (conf, status, energy)
            for conf, (status, energy) in zip(with_h.GetConformers(), optimized, strict=True)
        }
        if set(ids) != conformers.keys():
            raise ValueError("MMFF optimization did not account for the embedded conformers")
        kept: list[tuple[int, Coordinates]] = []
        result.status = "core_alignment_failed"
        for embed_id in ids:
            conf, status, energy = conformers[embed_id]
            xyz = conf.GetPositions()
            finite = bool(np.isfinite(xyz).all())
            entry = Conformer(conf.GetId(), status, energy if isfinite(energy) else None, finite)
            result.conformers.append(entry)
            if status != 0 or entry.energy_kcal_mol is None or not finite:
                continue
            heavy = xyz[: mol.GetNumAtoms()]
            entry.duplicate_of = next(
                (i for i, earlier in kept if exterior_rmsd(heavy, earlier, core, exterior) <= DUPLICATE_RMSD),
                None,
            )
            if entry.duplicate_of is None:
                entry.usable = True
                kept.append((entry.id, heavy))
        if len(kept) < 2:
            result.status = "insufficient_usable_conformers"
            return result
        dispersion = mean(exterior_rmsd(a, b, core, exterior) for (_, a), (_, b) in combinations(kept, 2))
        result.status = "objective_failed"
        _objectives(result, mol, dispersion)
        return result
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        result.detail = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        result.wall_seconds = perf_counter() - start


def structural_reward(r_v2: float, passes: int, attempts: int, delta: float = 0.10) -> float:
    if not (isfinite(r_v2) and r_v2 >= FLOOR and 0 <= passes <= attempts and attempts > 0 and 0 < delta <= 1):
        raise ValueError("Invalid reward or attempted-structure denominator")
    return float(r_v2 * (delta + (1 - delta) * passes / attempts))
