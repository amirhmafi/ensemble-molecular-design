"""Graph-keyed structural feedback and matched proposal accounting."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .inputs import Receptor, ReceptorEnsemble
from .macrocycle import TerminalResult
from .qc import GeometryTargets, QCLimits, QCResult, evaluate_pose
from .refine import RefinementSettings, embed_aligned, refine_pose
from .rewards import evaluate_chemical, structural_reward


def seed_for(protocol: str, seed: int, domain: str, identity: str, draw: int = 0) -> int:
    data = f"{protocol}|{seed}|{domain}|{identity}|{draw}".encode()
    return 1 + int.from_bytes(sha256(data).digest()[:8], "big") % (2**31 - 1)


@dataclass(frozen=True)
class StructuralAttempt:
    draw: int
    receptor_id: str
    seed: int
    status: str
    qc: QCResult | None
    technical_failure: bool

    @property
    def passed(self) -> bool:
        return not self.technical_failure and self.qc is not None and self.qc.passed


@dataclass(frozen=True)
class StructuralScore:
    identity: str
    attempts: tuple[StructuralAttempt, ...]

    @property
    def passes(self) -> int:
        return sum(a.passed for a in self.attempts)


def receptor_schedule(
    bank: ReceptorEnsemble,
    quantiles: np.ndarray,
    *,
    static_index: int | None = None,
) -> tuple[Receptor, ...]:
    """Uniform independent draws with replacement, or one fixed receptor for every draw."""
    quantiles = np.asarray(quantiles, dtype=float)
    if quantiles.ndim != 1 or not quantiles.size or not np.all((quantiles >= 0) & (quantiles < 1)):
        raise ValueError("Expected one quantile in [0, 1) per structural draw")
    if static_index is not None:
        if not 0 <= static_index < len(bank.members):
            raise ValueError("Static receptor index is out of range")
        return (bank.members[static_index],) * len(quantiles)
    n = len(bank.members)
    cdf = np.cumsum(np.full(n, 1.0 / n))
    cdf[-1] = 1.0
    return tuple(bank.members[i] for i in np.searchsorted(cdf, quantiles, side="right"))


class StructuralScorer:
    """One immutable receptor condition and phase per cache.

    Scorers with identical protocol, phase and seed share the draw streams even
    when their receptor conditions differ.
    """

    def __init__(
        self,
        bank: ReceptorEnsemble,
        core_atom_maps: tuple[int, ...],
        reference_core: np.ndarray,
        *,
        protocol: str,
        phase: str,
        seed: int,
        attempts: int,
        static_index: int | None = None,
        limits: QCLimits = QCLimits(),
        refinement: RefinementSettings = RefinementSettings(),
    ) -> None:
        reference = np.array(reference_core, dtype=float, copy=True)
        if (
            attempts < 1
            or not protocol
            or not phase
            or not core_atom_maps
            or len(set(core_atom_maps)) != len(core_atom_maps)
            or reference.shape != (len(core_atom_maps), 3)
            or not np.isfinite(reference).all()
            or (static_index is not None and not 0 <= static_index < len(bank.members))
        ):
            raise ValueError("Invalid structural scoring settings")
        reference.flags.writeable = False
        self._bank, self._core_atom_maps, self._reference_core = bank, core_atom_maps, reference
        self._protocol, self._phase, self._seed = protocol, phase, seed
        self._attempts, self._static_index = attempts, static_index
        self._limits, self._refinement = limits, refinement
        self._cache: dict[str, tuple[TerminalResult, StructuralScore]] = {}
        self._chemical_cache: dict[str, float] = {}

    def _seed_for(self, purpose: str, identity: str, draw: int = 0) -> int:
        return seed_for(self._protocol, self._seed, f"{self._phase}:{purpose}", identity, draw)

    def score(self, terminal: TerminalResult) -> StructuralScore:
        if not terminal.molecule_id or not terminal.smiles:
            raise ValueError("Only certified successful constructions can be scored")
        key = terminal.molecule_id
        if key in self._cache:
            recipe, score = self._cache[key]
            if recipe != terminal:
                raise ValueError("Same graph supplied with inconsistent maps; use the certified representative")
            return score
        quantiles = np.random.default_rng(self._seed_for("receptor", key)).random(self._attempts)
        receptors = receptor_schedule(self._bank, quantiles, static_index=self._static_index)
        seeds = [self._seed_for("ETKDGv3", key, i) for i in range(self._attempts)]
        try:
            targets = GeometryTargets.from_terminal(terminal, self._core_atom_maps)
        except ValueError as exc:
            out = tuple(
                StructuralAttempt(i, r.id, s, f"unsupported_geometry:{exc}", None, True)
                for i, (r, s) in enumerate(zip(receptors, seeds, strict=True))
            )
        else:
            out = tuple(
                self._one_attempt(i, r, s, targets) for i, (r, s) in enumerate(zip(receptors, seeds, strict=True))
            )
        result = StructuralScore(key, out)
        self._cache[key] = terminal, result
        return result

    def _one_attempt(self, draw: int, receptor: Receptor, seed: int, targets: GeometryTargets) -> StructuralAttempt:
        try:
            xyz, status = embed_aligned(targets, self._reference_core, seed)
            if xyz is None:
                return StructuralAttempt(draw, receptor.id, seed, status, None, True)
            fit = refine_pose(xyz, targets, receptor, self._reference_core, settings=self._refinement)
            if fit.status == "nonfinite_objective" or not np.isfinite(fit.heavy).all():
                return StructuralAttempt(draw, receptor.id, seed, "nonfinite_refinement", None, True)
            qc = evaluate_pose(fit.heavy, targets, receptor, reference_core=self._reference_core, limits=self._limits)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return StructuralAttempt(
                draw, receptor.id, seed, f"geometry_failure:{type(exc).__name__}:{exc}", None, True
            )
        return StructuralAttempt(draw, receptor.id, seed, fit.status, qc, False)

    def reward(self, terminal: TerminalResult) -> float:
        score = self.score(terminal)
        if score.identity not in self._chemical_cache:
            assert terminal.smiles is not None
            self._chemical_cache[score.identity] = evaluate_chemical(
                terminal.smiles,
                terminal.atom_maps_in_smiles_order,
                self._core_atom_maps,
            ).reward
        return structural_reward(self._chemical_cache[score.identity], score.passes, len(score.attempts))


@dataclass(frozen=True)
class EvaluationTally:
    proposals: int
    valid_proposals: int
    distinct_valid_graphs: int
    distinct_new_feasible_graphs: int
    structural_attempts: int
    structural_passes: int
    structural_failures: int


def evaluate_proposals(
    proposals: Sequence[TerminalResult | None],
    scorer: StructuralScorer,
    *,
    exclusions: frozenset[str] = frozenset(),
) -> EvaluationTally:
    """Keep raw failures and repeats in the denominator. Exclusions are canonical SMILES."""
    valid = [t for t in proposals if t is not None and t.smiles is not None]
    unique: dict[str, TerminalResult] = {}
    for t in valid:
        if t.molecule_id is None:
            raise ValueError("A valid proposal is missing its canonical graph identity")
        if unique.setdefault(t.molecule_id, t) != t:
            raise ValueError("Duplicate graph with ambiguous core correspondence")
    scores = [scorer.score(t) for t in unique.values() if t.smiles not in exclusions]
    return EvaluationTally(
        len(proposals),
        len(valid),
        len(unique),
        sum(s.passes > 0 for s in scores),
        sum(len(s.attempts) for s in scores),
        sum(s.passes for s in scores),
        sum(a.technical_failure for s in scores for a in s.attempts),
    )


def compare_proposals(
    arms: Mapping[str, Sequence[TerminalResult | None]],
    evaluator: StructuralScorer,
    *,
    exclusions: frozenset[str] = frozenset(),
) -> dict[str, EvaluationTally]:
    """Apply one common evaluator and equal raw budgets to every policy arm."""
    budgets = {len(proposals) for proposals in arms.values()}
    if len(arms) < 2 or len(budgets) != 1 or 0 in budgets:
        raise ValueError("A matched comparison requires equal nonzero raw budgets in at least two arms")
    return {arm: evaluate_proposals(proposals, evaluator, exclusions=exclusions) for arm, proposals in arms.items()}
