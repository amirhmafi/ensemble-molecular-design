"""Late, bounded physical score guidance for the unchanged ligand-only DDPM."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .ddpm import (
    CoordinateScore,
    GaussianDiffusion,
    NoiseModel,
    randn_like,
)
from .inputs import Condition


@dataclass(frozen=True)
class HarmonicBonds:
    """Canonical heavy-atom endpoints [E,2] and caller-supplied parameters [E]."""

    atoms: Tensor
    equilibrium_nm: Tensor
    stiffness_kj_mol_nm2: Tensor


@dataclass(frozen=True)
class PhysicalScore:
    """Higher is better; all complexes in the batch share one ligand graph."""

    radii_sum_angstrom: Tensor  # [L,P]
    overlap_slack_angstrom: float
    distance_epsilon_angstrom: float
    bond_scale_kj_mol: float
    bonds: HarmonicBonds | None = None

    def __call__(self, _xt: Tensor, x0: Tensor, _t: Tensor, condition: Condition) -> Tensor:
        x = condition.recover_angstrom(x0)
        mask = condition.ligand_mask
        dx = x[:, :, None, :] - condition.pocket_angstrom[:, None, :, :]
        d = (dx.square().sum(-1) + self.distance_epsilon_angstrom**2).sqrt()
        overlap = (self.radii_sum_angstrom - d - self.overlap_slack_angstrom).clamp_min(0)
        # Numerical lengths are in Angstrom; the repulsion divides by (1 Angstrom)^2.
        energy = overlap.square().masked_fill(~mask[..., None], 0).sum((1, 2)) / mask.sum(1)
        if self.bonds is not None:
            i, j = self.bonds.atoms.unbind(-1)
            active = mask[:, i] & mask[:, j]
            lengths_nm = torch.linalg.vector_norm(x[:, i] - x[:, j], dim=-1) / 10
            dr = lengths_nm - self.bonds.equilibrium_nm
            strain = (0.5 * self.bonds.stiffness_kj_mol_nm2 * dr.square()).masked_fill(~active, 0)
            energy = energy + strain.sum(1) / (self.bond_scale_kj_mol * active.sum(1).clamp_min(1))
        return -energy


def _guided_epsilon(
    diffusion: GaussianDiffusion,
    model: NoiseModel,
    x: Tensor,
    t: Tensor,
    condition: Condition,
    score: CoordinateScore,
    strength: float,
    cap_angstrom: float,
) -> tuple[Tensor, Tensor, Tensor]:
    with torch.enable_grad():
        xt = x.detach().requires_grad_()
        eps = diffusion.predict_epsilon(model, xt, t, condition)
        values = score(xt, diffusion.predict_x0(xt, t, eps), t, condition)
        if values.shape != (len(x),):
            raise ValueError("Physical guidance requires one score per complex")
        (gradient,) = torch.autograd.grad(values.sum(), xt)

    mask = condition.ligand_mask[..., None]
    sigma = diffusion._at("noise", t)
    delta = (strength * sigma * gradient).masked_fill(~mask, 0)
    # eps' = eps - delta; the DDPM mean moves by posterior_x0 * sigma/signal * delta.
    angstrom_per_epsilon = (
        condition.scale_angstrom * diffusion._at("posterior_x0", t) * (sigma / diffusion._at("signal", t))
    )
    proposed = torch.linalg.vector_norm(angstrom_per_epsilon * delta, dim=-1).amax(1)
    scale = cap_angstrom / proposed.clamp_min(cap_angstrom)
    valid = torch.isfinite(values) & torch.isfinite(proposed)
    # Keep failed trajectories at their original indices. No unguided rescue or repair.
    guided = (eps.detach() - delta * scale[:, None, None]).masked_fill(~valid[:, None, None], torch.nan)
    return guided.masked_fill(~mask, 0), proposed, (proposed * scale).masked_fill(~valid, torch.nan)


@torch.no_grad()
def sample_guided_ddpm(
    diffusion: GaussianDiffusion,
    model: NoiseModel,
    condition: Condition,
    *,
    rng: torch.Generator,
    score: CoordinateScore | None,
    strength: float,
    max_t: int,
    cap_angstrom: float,
) -> tuple[Tensor, Tensor]:
    """Return all final Å coordinates and [active steps, batch, 2] proposed/applied max mean shifts."""
    if not math.isfinite(strength) or strength < 0 or (strength > 0 and score is None):
        raise ValueError("Invalid physical guidance strength or missing score")
    if not 1 <= max_t <= diffusion.steps or not math.isfinite(cap_angstrom) or cap_angstrom <= 0:
        raise ValueError("A valid late timestep window and positive cap are required")

    mask = condition.ligand_mask[..., None]
    times = torch.arange(diffusion.steps, 0, -1, device=mask.device)
    x = torch.randn((*mask.shape[:2], 3), device=mask.device, generator=rng, dtype=torch.float32)
    x = x.masked_fill(~mask, 0)
    corrections = []
    for step, time in zip(range(diffusion.steps, 0, -1), times, strict=True):
        t = time.expand(len(x))
        if score is not None and strength > 0 and step <= max_t:
            eps, proposed, applied = _guided_epsilon(diffusion, model, x, t, condition, score, strength, cap_angstrom)
            corrections.append(torch.stack((proposed, applied), dim=-1))
        else:
            eps = diffusion.predict_epsilon(model, x, t, condition)
        z = randn_like(x, rng) if step > 1 else torch.zeros_like(x)
        x = diffusion.ddpm_step(x, t, eps, z).masked_fill(~mask, 0)
    trace = torch.stack(corrections) if corrections else x.new_empty((0, len(x), 2))
    return condition.recover_angstrom(x), trace
