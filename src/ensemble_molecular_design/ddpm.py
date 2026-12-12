"""Ligand-only Gaussian diffusion in pocket-relative, dimensionless coordinates."""

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from .inputs import Condition

NoiseModel = Callable[[Tensor, Tensor, Condition, Tensor, Tensor], Tensor]
# Higher is preferred; scores are per complex. x_t and x0_hat are in normalized units.
CoordinateScore = Callable[[Tensor, Tensor, Tensor, Condition], Tensor]


def randn_like(x: Tensor, rng: torch.Generator | None) -> Tensor:
    return torch.randn(x.shape, device=x.device, dtype=torch.float32, generator=rng)


def masked_noise_mse(predicted: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    delta = (predicted.float() - target.float()).masked_fill(~mask[..., None], 0.0)
    return (delta.square().mean(dim=-1).sum(dim=-1) / mask.sum(dim=-1)).mean()


class GaussianDiffusion(nn.Module):
    """t=0 is data; t=1,...,T are noisy. Quantities are accumulated in FP64, used in FP32."""

    def __init__(self, steps: int, beta_start: float, beta_end: float):
        super().__init__()
        if steps < 2 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Invalid discrete diffusion schedule")
        self.steps = steps
        beta = torch.cat(
            (torch.zeros(1, dtype=torch.float64), torch.linspace(beta_start, beta_end, steps, dtype=torch.float64))
        )
        alpha = 1 - beta
        abar = alpha.cumprod(dim=0)
        if abar[-1] < torch.finfo(torch.float32).tiny or abar[1].float() == 1:
            raise ValueError("Schedule cannot be represented in FP32")
        back = abar[:-1]
        zero = beta[:1]
        tables = {
            "abar": abar,
            "signal": abar.sqrt(),
            "noise": (1 - abar).sqrt(),
            "posterior_variance": torch.cat((zero, beta[1:] * (1 - back) / (1 - abar[1:]))),
            "posterior_x0": torch.cat((zero, beta[1:] * back.sqrt() / (1 - abar[1:]))),
            "posterior_xt": torch.cat((zero, alpha[1:].sqrt() * (1 - back) / (1 - abar[1:]))),
        }
        for key, value in tables.items():
            self.register_buffer(key, value.float())

    def _at(self, name: str, t: Tensor) -> Tensor:
        return getattr(self, name).gather(0, t).view(-1, 1, 1)

    def q_sample(self, x0: Tensor, t: Tensor, epsilon: Tensor) -> Tensor:
        return self._at("signal", t) * x0.float() + self._at("noise", t) * epsilon.float()

    def predict_epsilon(self, model: NoiseModel, xt: Tensor, t: Tensor, condition: Condition) -> Tensor:
        return (
            model(xt, t, condition, self._at("signal", t), self._at("noise", t))
            .float()
            .masked_fill(~condition.ligand_mask[..., None], 0.0)
        )

    def predict_x0(self, xt: Tensor, t: Tensor, epsilon: Tensor) -> Tensor:
        return (xt.float() - self._at("noise", t) * epsilon.float()) / self._at("signal", t)

    def loss(
        self,
        model: NoiseModel,
        x0: Tensor,
        condition: Condition,
        rng: torch.Generator | None = None,
    ) -> Tensor:
        t = torch.randint(1, self.steps + 1, (x0.shape[0],), device=x0.device, generator=rng)
        epsilon = randn_like(x0, rng).masked_fill(~condition.ligand_mask[..., None], 0.0)
        xt = self.q_sample(x0, t, epsilon)
        return masked_noise_mse(self.predict_epsilon(model, xt, t, condition), epsilon, condition.ligand_mask)

    def ddpm_step(self, xt: Tensor, t: Tensor, epsilon: Tensor, z: Tensor) -> Tensor:
        x0 = self.predict_x0(xt, t, epsilon)
        mean = self._at("posterior_x0", t) * x0 + self._at("posterior_xt", t) * xt.float()
        return mean + self._at("posterior_variance", t).sqrt() * z.float()

    def ddim_step(
        self,
        xt: Tensor,
        t: Tensor,
        previous: Tensor,
        epsilon: Tensor,
        z: Tensor,
        eta: float = 0.0,
    ) -> Tensor:
        at, ap = self._at("abar", t), self._at("abar", previous)
        variance = eta**2 * (1 - ap) / (1 - at) * (1 - at / ap)
        return (
            self._at("signal", previous) * self.predict_x0(xt, t, epsilon)
            + (1 - ap - variance).clamp_min(0.0).sqrt() * epsilon.float()
            + variance.sqrt() * z.float()
        )

    def sampling_grid(self, steps: int | None) -> list[int]:
        if steps is None:
            return list(range(self.steps, -1, -1))
        if not 1 <= steps <= self.steps:
            raise ValueError("Invalid number of DDIM steps")
        if steps == 1:
            return [self.steps, 0]
        return [self.steps - (i * (self.steps - 1)) // (steps - 1) for i in range(steps)] + [0]

    def _epsilon(
        self,
        model: NoiseModel,
        x: Tensor,
        t: Tensor,
        condition: Condition,
        guidance: CoordinateScore | None,
        strength: float,
    ) -> Tensor:
        if guidance is None or strength == 0:
            return self.predict_epsilon(model, x, t, condition)
        with torch.enable_grad():
            xt = x.detach().requires_grad_()
            eps = self.predict_epsilon(model, xt, t, condition)
            score = guidance(xt, self.predict_x0(xt, t, eps), t, condition)
            if score.shape != (x.shape[0],):
                raise ValueError("A coordinate score must return one value per complex")
            (gradient,) = torch.autograd.grad(score.sum(), xt)
        if not torch.isfinite(gradient).all():
            raise ValueError("Coordinate score gradient is nonfinite")
        return (eps.detach() - strength * self._at("noise", t) * gradient).masked_fill(
            ~condition.ligand_mask[..., None], 0.0
        )

    @torch.no_grad()
    def sample(
        self,
        model: NoiseModel,
        condition: Condition,
        *,
        rng: torch.Generator | None = None,
        ddim_steps: int | None = None,
        eta: float = 0.0,
        guidance: CoordinateScore | None = None,
        guidance_strength: float = 0.0,
    ) -> Tensor:
        """Return new ligand coordinates in Å. No observed ligand pose is accepted.

        For optional score conditioning, add strength * grad_x_t(score) to the noise score
        -epsilon/sigma_t. The callback may differentiate through x0_hat; default is unguided.
        """
        if not 0 <= eta <= 1 or (ddim_steps is None and eta):
            raise ValueError("Eta in [0,1] is supported for DDIM only")
        if not math.isfinite(guidance_strength) or guidance_strength < 0 or (guidance is None and guidance_strength):
            raise ValueError("Invalid coordinate-score guidance strength")
        mask = condition.ligand_mask[..., None]
        grid = self.sampling_grid(ddim_steps)
        times = torch.tensor(grid, device=mask.device)
        x = torch.randn((*mask.shape[:2], 3), device=mask.device, generator=rng, dtype=torch.float32)
        x = x.masked_fill(~mask, 0.0)
        for i in range(len(grid) - 1):
            t = times[i].expand(x.shape[0])
            eps = self._epsilon(model, x, t, condition, guidance, guidance_strength)
            z = randn_like(x, rng) if (ddim_steps is None or eta) and grid[i + 1] > 0 else torch.zeros_like(x)
            if ddim_steps is None:
                x = self.ddpm_step(x, t, eps, z)
            else:
                x = self.ddim_step(x, t, times[i + 1].expand_as(t), eps, z, eta)
            x = x.masked_fill(~mask, 0.0)
        return condition.recover_angstrom(x)
