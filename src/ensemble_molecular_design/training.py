"""Train the coordinate denoiser on caller-supplied graph/pocket/pose batches."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from .ddpm import GaussianDiffusion
from .denoiser import Denoiser
from .inputs import Condition


@dataclass(frozen=True)
class DiffusionUpdate:
    loss: float
    gradient_norm: float


def train_ddpm_step(
    model: Denoiser,
    diffusion: GaussianDiffusion,
    condition: Condition,
    ligand_angstrom: Tensor,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    *,
    bf16: bool = False,
) -> DiffusionUpdate:
    """One noise-prediction update, with an explicit noise RNG and finite-gradient gate."""
    if (
        ligand_angstrom.shape != (*condition.ligand_mask.shape, 3)
        or not torch.isfinite(ligand_angstrom).all()
        or not condition.ligand_mask.any(dim=1).all()
        or (bf16 and ligand_angstrom.device.type != "cuda")
    ):
        raise ValueError("Invalid training batch or mixed-precision device")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x0 = condition.normalize(ligand_angstrom)
    with torch.autocast(device_type=ligand_angstrom.device.type, dtype=torch.bfloat16, enabled=bf16):
        loss = diffusion.loss(model, x0, condition, generator)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if not gradients or any(g is None for g in gradients):
        raise RuntimeError("A trainable denoiser parameter did not receive a gradient")
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients if g is not None]))
    if not bool(torch.isfinite(loss.detach()) & torch.isfinite(norm)):
        raise FloatingPointError("Nonfinite loss or gradient; optimizer step not taken")
    optimizer.step()
    return DiffusionUpdate(float(loss.detach()), float(norm))


def train_ddpm(
    model: Denoiser,
    diffusion: GaussianDiffusion,
    batches: Iterable[tuple[Condition, Tensor]],
    *,
    steps: int,
    seed: int,
    learning_rate: float,
    bf16: bool = False,
) -> list[DiffusionUpdate]:
    """Train for a fixed number of updates without loading datasets or writing checkpoints."""
    if steps < 1 or not learning_rate > 0:
        raise ValueError("Require a positive update budget and learning rate")
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=device.type == "cuda")
    diffusion.to(device=device)
    diagnostics = []
    stream = iter(batches)
    for _ in range(steps):
        try:
            condition, x = next(stream)
        except StopIteration as exc:
            raise ValueError("Input batch stream ended before the requested updates") from exc
        diagnostics.append(
            train_ddpm_step(model, diffusion, condition.to(device), x.to(device), optimizer, generator, bf16=bf16)
        )
    return diagnostics
