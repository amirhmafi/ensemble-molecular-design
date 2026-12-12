"""Parameter-free symmetric bond projection and a matched DDPM intervention."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from .ddpm import GaussianDiffusion, NoiseModel, randn_like
from .inputs import Condition


class Projection(NamedTuple):
    coordinates: Tensor
    bond_rms: Tensor
    bond_max: Tensor
    any_undefined_direction: Tensor


@dataclass(frozen=True)
class BondProjector:
    first: Tensor
    second: Tensor
    target: Tensor
    incidence: Tensor

    @classmethod
    def build(cls, edges: Tensor, target: Tensor, atoms: int) -> "BondProjector":
        if (
            edges.ndim != 2
            or edges.shape[1] != 2
            or not len(edges)
            or edges.dtype != torch.long
            or target.shape != (len(edges),)
            or not target.is_floating_point()
            or edges.device != target.device
            or bool(((edges < 0) | (edges >= atoms)).any())
            or bool((edges[:, 0] == edges[:, 1]).any())
            or len(edges.sort(dim=1).values.unique(dim=0)) != len(edges)
            or not bool(torch.isfinite(target).all())
            or bool((target <= 0).any())
        ):
            raise ValueError("Invalid undirected bond graph or equilibrium lengths")
        first, second = edges.T
        incidence = target.new_zeros((atoms, len(edges)))
        column = torch.arange(len(edges), device=edges.device)
        incidence[first, column] = 1
        incidence[second, column] = -1
        return cls(first, second, target, incidence)

    def project(self, x: Tensor, mask: Tensor, iterations: int) -> Projection:
        if (
            x.ndim != 3
            or x.shape[-2:] != (self.incidence.shape[0], 3)
            or mask.shape != x.shape[:2]
            or mask.dtype != torch.bool
            or iterations < 0
            or x.dtype != self.target.dtype
            or x.device != self.target.device
        ):
            raise ValueError("Coordinates must be [batch, atom, 3] with a compatible atom mask")
        active = mask[:, self.first] & mask[:, self.second]
        # The maximum active degree bounds the simultaneous normalized bond correction.
        degree = (active.to(x.dtype) @ self.incidence.abs().T).amax(dim=1).clamp_min(1)
        step = (0.5 / degree)[:, None, None]
        undefined = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for i in range(iterations + 1):
            delta = (x[:, self.first] - x[:, self.second]).masked_fill(~active[..., None], 0)
            distance = torch.linalg.vector_norm(delta, dim=-1)
            residual = (distance - self.target).masked_fill(~active, 0)
            # A coincident pair has no equivariant choice of a bond direction.
            nondegenerate = distance > torch.finfo(x.dtype).eps * self.target
            undefined = undefined | (active & ~nondegenerate).any(dim=1)
            if i == iterations:
                break
            divisor = torch.where(nondegenerate, distance, 1)
            direction = delta / divisor[..., None]
            correction = direction * (residual * nondegenerate)[..., None]
            x = x - step * (self.incidence @ correction)
        rms = torch.linalg.vector_norm(residual, dim=1) / active.sum(dim=1).clamp_min(1).sqrt()
        return Projection(x, rms, residual.abs().amax(dim=1), undefined)


class ReverseProjection(NamedTuple):
    angstrom: Tensor
    finite_history: Tensor
    final_bond_max_angstrom: Tensor
    worst_clean_bond_max_angstrom: Tensor
    mean_clean_displacement_angstrom: Tensor
    any_undefined_direction: Tensor


@torch.no_grad()
def project_clean_ddpm(
    diffusion: GaussianDiffusion,
    model: NoiseModel,
    condition: Condition,
    projector: BondProjector,
    last_steps: int,
    iterations: int,
    rng: torch.Generator,
) -> ReverseProjection:
    """Project clean estimates only. The projector operates in normalized units."""
    if not 0 <= last_steps <= diffusion.steps or (last_steps and iterations < 1):
        raise ValueError("Invalid DDPM projection window or iteration budget")
    mask = condition.ligand_mask
    x = torch.randn((*mask.shape, 3), device=mask.device, dtype=torch.float32, generator=rng)
    x = x.masked_fill(~mask[..., None], 0.0)
    kept = torch.isfinite(x).all(dim=(1, 2))
    undefined = torch.zeros_like(kept)
    worst, displacement = (x.new_zeros(len(x)) for _ in range(2))
    times = torch.arange(diffusion.steps + 1, device=x.device)
    for step in range(diffusion.steps, 0, -1):
        t = times[step].expand(len(x))
        eps = diffusion.predict_epsilon(model, x, t, condition)
        z = randn_like(x, rng) if step > 1 else torch.zeros_like(x)
        if step <= last_steps:
            x0 = diffusion.predict_x0(x, t, eps)
            projected = projector.project(x0, mask, iterations)
            delta = (projected.coordinates - x0).masked_fill(~mask[..., None], 0)
            displacement += (delta.square().sum(dim=(1, 2)) / mask.sum(1).clamp_min(1)).sqrt()
            worst = torch.maximum(worst, projected.bond_max)
            undefined |= projected.any_undefined_direction
            x = (
                diffusion._at("posterior_x0", t) * projected.coordinates
                + diffusion._at("posterior_xt", t) * x
                + diffusion._at("posterior_variance", t).sqrt() * z
            )
        else:
            x = diffusion.ddpm_step(x, t, eps, z)
        x = x.masked_fill(~mask[..., None], 0.0)
        kept &= torch.isfinite(x).all(dim=(1, 2))
    scale = condition.scale_angstrom
    final = projector.project(x, mask, 0)
    return ReverseProjection(
        condition.recover_angstrom(x),
        kept,
        final.bond_max * scale,
        worst * scale,
        displacement * scale / max(last_steps, 1),
        undefined,
    )
