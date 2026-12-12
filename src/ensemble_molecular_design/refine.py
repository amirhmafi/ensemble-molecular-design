"""Scaffold-restrained, receptor-aware ligand refinement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .inputs import Receptor
from .qc import GeometryTargets, stereo_from_coords


def explicit_hydrogens(mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    if coords.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        raise ValueError("Invalid heavy-atom coordinates for MMFF94s")
    structure = Chem.Mol(mol)
    structure.RemoveAllConformers()
    conf = Chem.Conformer(len(coords))
    for i, p in enumerate(coords):
        conf.SetAtomPosition(i, p.tolist())
    structure.AddConformer(conf)
    all_atoms = Chem.AddHs(structure, addCoords=True)
    np.testing.assert_array_equal(all_atoms.GetConformer().GetPositions()[: len(coords)], coords)
    return all_atoms


def steric_repulsion(ligand: np.ndarray, receptor: np.ndarray, limit: np.ndarray, k: float) -> tuple[float, np.ndarray]:
    distance = cdist(ligand, receptor)
    i, j = np.nonzero(distance < limit)
    d = distance[i, j]
    diff = limit[i, j] - d
    vec = ligand[i] - receptor[j]
    force = -k * (diff / np.maximum(d, 1e-12))[:, None] * vec
    return float(0.5 * k * (diff @ diff)), np.stack(
        [np.bincount(i, weights=f, minlength=len(ligand)) for f in force.T], axis=1
    )


class PhysicalObjective:
    """Single receptor, fixed molecular graph, energies in kcal/mol."""

    def __init__(
        self, targets, core: tuple[int, ...], start: np.ndarray, stereo_start: np.ndarray, receptor, settings: dict
    ):
        self.n = len(start)
        self.core = np.array(core, dtype=np.intp)
        self.reference = receptor.core
        self.receptor = receptor.full
        self.steric_limit = targets.ligand_vdw[:, None] + receptor.vdw[None, :] - settings["radius_softening_angstrom"]
        self.k_core = settings["core_k_kcal_mol_a2"]
        self.k_rep = settings["repulsion_k_kcal_mol_a2"]
        self.k_stereo = settings["stereo_k_kcal_mol"]
        mol = explicit_hydrogens(targets.mol, start)
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            raise ValueError("Unavailable MMFF94s parameters")
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        self.ff = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0)
        self.ff_stereo = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0)
        volume_specs = []
        width = settings["stereo_ez_halfwidth_deg"]
        heavy = targets.mol
        for kind, idx in targets.specified_stereo:
            if kind == "bond":
                b = heavy.GetBondWithIdx(idx)
                a, d = b.GetStereoAtoms()
                u, axis, v = stereo_start[[a, b.GetEndAtomIdx(), d]] - stereo_start[b.GetBeginAtomIdx()]
                axis = axis / np.linalg.norm(axis)
                u -= (u @ axis) * axis
                v -= (v @ axis) * axis
                # Stereo atom order need not match CIP priority. Preserve the verified starting isomer.
                angle = 180.0 if u @ v < 0 else 0.0
                self.ff_stereo.MMFFAddTorsionConstraint(
                    a, b.GetBeginAtomIdx(), b.GetEndAtomIdx(), d, False, angle - width, angle + width, self.k_stereo
                )
            else:
                # The sign of an ordered triple of heavy neighbors is pinned to the valid aligned start.
                a, b, c = sorted(at.GetIdx() for at in heavy.GetAtomWithIdx(idx).GetNeighbors())[:3]
                volume = np.linalg.det(stereo_start[[a, b, c]] - stereo_start[idx])
                if abs(volume) < 1e-4:
                    raise ValueError("Degenerate input tetrahedron at a specified stereocenter")
                volume_specs.append((idx, a, b, c, volume))
        self.volumes = volume_specs
        self.ff.Initialize()
        self.ff_stereo.Initialize()
        self.x0 = mol.GetConformer().GetPositions().ravel()
        nbrs = [sorted(a.GetIdx() for a in atom.GetNeighbors()) for atom in heavy.GetAtoms()]
        angles, eq = [], []
        for i, ns in enumerate(nbrs):
            for j, a in enumerate(ns):
                for b in ns[j + 1 :]:
                    params = props.GetMMFFAngleBendParams(mol, a, i, b)
                    if params is not None:
                        angles.append((a, i, b))
                        eq.append(params[2])
        self.angles = np.asarray(angles).reshape(-1, 3)
        self.angle_eq = np.array(eq)

    def evaluate(self, y: np.ndarray, *, gradient: bool = True):
        xx = y.reshape(-1, 3)
        x = xx[: self.n]
        coords = tuple(y)
        intra = float(self.ff.CalcEnergy(coords))
        constrained = float(self.ff_stereo.CalcEnergy(coords))
        g = np.array(self.ff_stereo.CalcGrad(coords)).reshape(-1, 3) if gradient else None
        delta = x[self.core] - self.reference
        core = 0.5 * self.k_core * float(np.sum(delta**2))
        external, external_grad = steric_repulsion(x, self.receptor, self.steric_limit, self.k_rep)
        if g is not None:
            g[self.core] += self.k_core * delta
            g[: self.n] += external_grad
        stereo = constrained - intra
        for center, a, b, c, reference in self.volumes:
            u, v, w = x[[a, b, c]] - x[center]
            value = np.dot(u, np.cross(v, w)) / reference
            gap = max(0, 0.35 - value)
            stereo += 0.5 * self.k_stereo * gap**2
            if g is not None and gap > 0:
                g_a = -self.k_stereo * gap * np.cross(v, w) / reference
                g_b = -self.k_stereo * gap * np.cross(w, u) / reference
                g_c = -self.k_stereo * gap * np.cross(u, v) / reference
                g[[a, b, c]] += np.stack((g_a, g_b, g_c))
                g[center] -= g_a + g_b + g_c
        return {
            "intra_kcal_mol": intra,
            "core_restraint_kcal_mol": core,
            "repulsion_kcal_mol": external,
            "stereo_restraint_kcal_mol": stereo,
            "objective_kcal_mol": intra + core + external + stereo,
        }, g

    def angle_rmse(self, x: np.ndarray) -> float | None:
        if not len(self.angles):
            return None
        a, b, c = x[self.angles].transpose(1, 0, 2)
        u, v = a - b, c - b
        denom = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
        if np.any(denom == 0):
            return None
        angles = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", u, v) / denom, -1, 1)))
        return float(np.sqrt(np.mean((angles - self.angle_eq) ** 2)))


@dataclass(frozen=True)
class OptResult:
    heavy: np.ndarray
    frames: list[tuple[int, int, float, np.ndarray, dict]]
    iterations: int
    evaluations: int
    seconds: float
    status: str
    energy: dict


class BudgetStop(Exception):
    """Only invoked by the explicit objective/deadline gates."""


def optimize(problem: PhysicalObjective, settings: dict, deadline: float | None = None) -> OptResult:
    tick = perf_counter()
    n_eval, n_iter = 0, 0
    accepted = problem.x0.copy()
    last = accepted.copy()
    initial, _ = problem.evaluate(accepted, gradient=False)
    accepted_energy = initial
    energy = initial
    frames = [(0, 0, perf_counter() - tick, accepted[: 3 * problem.n].reshape(-1, 3).copy(), initial)]

    def objective(y):
        nonlocal n_eval, last, energy
        if deadline is not None and perf_counter() >= deadline:
            raise BudgetStop("wall_budget")
        if n_eval >= settings["max_objective_evaluations"]:
            raise BudgetStop("evaluation_budget")
        energy, grad = problem.evaluate(y)
        n_eval += 1
        if not np.isfinite(energy["objective_kcal_mol"]) or not np.isfinite(grad).all():
            raise BudgetStop("nonfinite_objective")
        last = y.copy()
        return energy["objective_kcal_mol"], grad.ravel()

    def callback(x):
        nonlocal accepted, n_iter, accepted_energy
        n_iter += 1
        accepted = x.copy()
        accepted_energy = energy if np.array_equal(last, x) else problem.evaluate(x, gradient=False)[0]
        if n_iter % settings["record_every"] == 0:
            frames.append(
                (
                    n_iter,
                    n_eval,
                    perf_counter() - tick,
                    accepted[: 3 * problem.n].reshape(-1, 3).copy(),
                    accepted_energy,
                )
            )

    try:
        result = minimize(
            objective,
            accepted,
            jac=True,
            method="L-BFGS-B",
            callback=callback,
            options={
                "maxiter": settings["max_iterations"],
                "maxls": 30,
                "ftol": settings["relative_function_tolerance"],
                "gtol": settings["gradient_tolerance"],
            },
        )
        status = "converged" if result.success else str(result.message).strip()
    except BudgetStop as interrupt:
        status = str(interrupt)
    stop = perf_counter() - tick
    heavy = accepted[: 3 * problem.n].reshape(-1, 3)
    if not np.array_equal(frames[-1][3], heavy):
        frames.append((n_iter, n_eval, stop, heavy.copy(), accepted_energy))
    return OptResult(heavy, frames, n_iter, n_eval, stop, status, accepted_energy)


@dataclass(frozen=True)
class RefinementSettings:
    max_iterations: int = 250
    max_objective_evaluations: int = 1000
    record_every: int = 10
    relative_function_tolerance: float = 1e-9
    gradient_tolerance: float = 1e-4
    radius_softening_angstrom: float = 0.35
    core_k_kcal_mol_a2: float = 25.0
    repulsion_k_kcal_mol_a2: float = 30.0
    stereo_k_kcal_mol: float = 40.0
    stereo_ez_halfwidth_deg: float = 30.0

    def __post_init__(self) -> None:
        values = asdict(self)
        if not np.isfinite(list(values.values())).all() or min(values.values()) <= 0:
            raise ValueError("Refinement budgets, tolerances and strengths must be positive and finite")


@dataclass(frozen=True)
class _RefinementContext:
    core: np.ndarray
    full: np.ndarray
    vdw: np.ndarray


def refine_pose(
    xyz: np.ndarray,
    targets: GeometryTargets,
    receptor: Receptor,
    reference_core: np.ndarray,
    *,
    settings: RefinementSettings = RefinementSettings(),
    stereo_start: np.ndarray | None = None,
) -> OptResult:
    """Optimize ligand coordinates with fixed receptor atoms."""
    x = np.asarray(xyz, dtype=float)
    original = x if stereo_start is None else np.asarray(stereo_start, dtype=float)
    core = np.asarray(reference_core, dtype=float)
    if (
        core.shape != (len(targets.core), 3)
        or not np.isfinite(core).all()
        or original.shape != x.shape
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid restraint or starting coordinates")
    p = asdict(settings)
    context = _RefinementContext(core, receptor.xyz_angstrom, receptor.vdw)
    return optimize(PhysicalObjective(targets, targets.core, x, original, context, p), p)


def embed_aligned(
    targets: GeometryTargets,
    reference_core: np.ndarray,
    seed: int,
    *,
    max_iterations: int = 40,
) -> tuple[np.ndarray | None, str]:
    """One ETKDGv3 start, fitted by a proper rotation to the ordered reference core."""
    mol = targets.mol
    core = np.asarray(reference_core, dtype=float)
    if (
        not targets.core
        or core.shape != (len(targets.core), 3)
        or not np.isfinite(core).all()
        or not 1 <= seed < 2**31
        or max_iterations < 1
    ):
        raise ValueError("Require a mapped reference core and a positive signed-32-bit seed")
    h = Chem.AddHs(mol)

    def signature(m):
        return [(a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope()) for a in m.GetAtoms()]

    if signature(h)[: mol.GetNumAtoms()] != signature(mol):
        raise ValueError("Explicit hydrogens changed heavy-atom order")
    p = AllChem.ETKDGv3()
    p.useMacrocycleTorsions = p.useMacrocycle14config = p.useRandomCoords = True
    p.enforceChirality = True
    p.numThreads = 1
    p.maxIterations = max_iterations
    p.randomSeed = seed
    cid = AllChem.EmbedMolecule(h, p)
    if cid < 0:
        return None, "embedding_failed"
    xyz = h.GetConformer(cid).GetPositions()[: mol.GetNumAtoms()]
    x = xyz[list(targets.core)]
    if not np.isfinite(xyz).all():
        return None, "nonfinite_start"
    origin, offset = x.mean(axis=0), core.mean(axis=0)
    left, _, right = np.linalg.svd((x - origin).T @ (core - offset))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    placed = (xyz - origin) @ (left @ right) + offset
    if targets.specified_stereo:
        actual = stereo_from_coords(mol, placed)
        if any(actual.get(k) != v for k, v in targets.specified_stereo.items()):
            return None, "embedding_stereochemistry"
    return placed.astype(np.float32), "embedded"
