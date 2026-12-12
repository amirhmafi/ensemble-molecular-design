"""Sequential graph generation, fixed-graph pose generation and evaluation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .ddpm import CoordinateScore, GaussianDiffusion, NoiseModel, randn_like
from .evaluation import seed_for
from .gflownet import GraphScorer, OnlinePolicy, rollout
from .guidance import sample_guided_ddpm
from .inputs import Receptor, condition_graph, ligand_graph
from .macrocycle import LinkerEnvironment, TerminalResult
from .projection import BondProjector, project_clean_ddpm
from .qc import GeometryTargets, QCLimits, QCResult, evaluate_pose
from .refine import embed_aligned

PoseSampler = Callable[[GeometryTargets, np.ndarray, int], np.ndarray]


@dataclass(frozen=True)
class PhysicsGuidance:
    score: CoordinateScore
    strength: float
    last_steps: int
    cap_angstrom: float


@dataclass(frozen=True)
class CoordinatePoseSampler:
    """Use the actual fixed-graph DDPM and one optional inference intervention."""

    model: NoiseModel
    diffusion: GaussianDiffusion
    pocket_angstrom: torch.Tensor
    pocket_features: torch.Tensor
    scale_angstrom: float
    guidance: PhysicsGuidance | None = None
    projection_steps: int = 0
    projection_iterations: int = 20
    anchored_partial_step: int = 0

    def __call__(self, graph: GeometryTargets, reference: np.ndarray, seed: int) -> np.ndarray:
        modes = (self.guidance is not None, self.projection_steps > 0, self.anchored_partial_step > 0)
        if (
            sum(modes) > 1
            or not 0 <= self.anchored_partial_step <= self.diffusion.steps
            or not 0 <= self.projection_steps <= self.diffusion.steps
            or self.projection_iterations < 1
        ):
            raise ValueError("Select at most one supported inference intervention")
        c = condition_graph(
            ligand_graph(graph.smiles),
            self.pocket_angstrom,
            self.pocket_features,
            count=1,
            scale_angstrom=self.scale_angstrom,
        )
        device = self.diffusion.abar.device
        c = c.to(device)
        rng = torch.Generator(device=device).manual_seed(seed)
        projector = None
        if self.projection_steps or self.anchored_partial_step:
            projector = BondProjector.build(
                torch.as_tensor(graph.bonds, dtype=torch.long, device=device),
                torch.as_tensor(graph.bond_eq / c.scale_angstrom, dtype=torch.float32, device=device),
                graph.mol.GetNumAtoms(),
            )
        if self.guidance is not None:
            g = self.guidance
            xyz, _ = sample_guided_ddpm(
                self.diffusion,
                self.model,
                c,
                rng=rng,
                score=g.score,
                strength=g.strength,
                max_t=g.last_steps,
                cap_angstrom=g.cap_angstrom,
            )
        elif self.anchored_partial_step:
            start, status = embed_aligned(graph, reference, seed)
            if start is None:
                raise ValueError(status)
            assert projector is not None
            xyz = self._anchored(c, torch.as_tensor(start, device=device)[None], graph.core, projector, rng)
        elif self.projection_steps:
            assert projector is not None
            result = project_clean_ddpm(
                self.diffusion, self.model, c, projector, self.projection_steps, self.projection_iterations, rng
            )
            if not bool(result.finite_history.all()):
                raise FloatingPointError("Nonfinite projected trajectory")
            xyz = result.angstrom
        else:
            xyz = self.diffusion.sample(self.model, c, rng=rng)
        return xyz[0].detach().cpu().numpy()

    @torch.no_grad()
    def _anchored(self, condition, start, core, projector, rng):
        if not core:
            raise ValueError("Partial anchored diffusion requires mapped core atoms")
        pinned = torch.zeros_like(condition.ligand_mask[..., None])
        pinned[:, list(core)] = True
        clean = condition.normalize(start)
        step = self.anchored_partial_step
        x = self.diffusion.q_sample(
            clean, torch.full((len(clean),), step, dtype=torch.long, device=clean.device), randn_like(clean, rng)
        )
        for t in range(step, 0, -1):
            ts = torch.full((len(clean),), t, dtype=torch.long, device=clean.device)
            eps = self.diffusion.predict_epsilon(self.model, x, ts, condition)
            estimate = self.diffusion.predict_x0(x, ts, eps)
            projected = projector.project(estimate, condition.ligand_mask, self.projection_iterations).coordinates
            mean = self.diffusion.posterior_x0[t] * torch.where(pinned, clean, projected)
            x = mean + self.diffusion.posterior_xt[t] * x
            if t > 1:
                x += self.diffusion.posterior_variance[t].sqrt() * randn_like(x, rng)
            if not bool(torch.isfinite(x).all()):
                raise FloatingPointError("Nonfinite anchored trajectory")
        return torch.where(pinned, start, condition.recover_angstrom(x))


@dataclass(frozen=True)
class PoseProposal:
    proposal_index: int
    draw: int
    terminal: TerminalResult | None
    seed: int | None
    xyz_angstrom: np.ndarray | None
    qc: QCResult | None
    status: str


@torch.no_grad()
def sample_graphs(
    environment: LinkerEnvironment,
    policy: OnlinePolicy,
    scorer: GraphScorer,
    *,
    count: int,
    seed: int,
) -> tuple[TerminalResult | None, ...]:
    samples = rollout(environment, policy, count, np.random.default_rng(seed), exploration=0.0)
    return tuple(scorer.score(s)[0] if s.status == "terminal" else None for s in samples.states)


def pose_proposals(
    graphs: Sequence[TerminalResult | None],
    sampler: PoseSampler,
    *,
    core_atom_maps: tuple[int, ...],
    reference_core: np.ndarray,
    evaluator: Receptor,
    seed: int,
    phase: str,
    draws: int,
    limits: QCLimits = QCLimits(),
) -> tuple[PoseProposal, ...]:
    """Score every proposal; repeat graphs share fixed draws but do not vanish from the raw ledger."""
    if draws < 1 or not phase:
        raise ValueError("A nonempty seed phase and positive pose budget are required")
    results = []
    cache: dict[str, tuple[TerminalResult, list[PoseProposal]]] = {}
    for index, terminal in enumerate(graphs):
        if terminal is None or terminal.smiles is None:
            results.append(PoseProposal(index, -1, terminal, None, None, None, "construction_failed"))
            continue
        key = terminal.molecule_id
        if key is None:
            raise ValueError("A successful graph needs a canonical identity")
        if key not in cache:
            attempts = []
            try:
                targets = GeometryTargets.from_terminal(terminal, core_atom_maps)
            except ValueError as exc:
                attempts = [
                    PoseProposal(index, j, terminal, None, None, None, f"unsupported_geometry:{exc}")
                    for j in range(draws)
                ]
            else:
                for j in range(draws):
                    s = seed_for("pose", seed, phase, key, j)
                    try:
                        xyz = np.array(sampler(targets, reference_core, s), dtype=float, copy=True)
                        qc = evaluate_pose(xyz, targets, evaluator, reference_core=reference_core, limits=limits)
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        attempts.append(
                            PoseProposal(index, j, terminal, s, None, None, f"pose_failure:{type(exc).__name__}:{exc}")
                        )
                    else:
                        xyz.flags.writeable = False
                        attempts.append(
                            PoseProposal(index, j, terminal, s, xyz, qc, "pass" if qc.passed else "qc_rejected")
                        )
            cache[key] = terminal, attempts
        recipe, scored = cache[key]
        if recipe != terminal:
            raise ValueError("Duplicate graph supplied with inconsistent mapped representatives")
        results.extend(PoseProposal(index, a.draw, a.terminal, a.seed, a.xyz_angstrom, a.qc, a.status) for a in scored)
    return tuple(results)
