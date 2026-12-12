"""An SO(3)-equivariant denoiser with fixed receptor coordinates."""

import math

import torch
from torch import Tensor, nn
from torch.nn.functional import silu

from .inputs import EDGE_TYPES, LIGAND_FEATURES, POCKET_FEATURES, Condition


def oriented_tetrahedra(x: Tensor, condition: Condition) -> tuple[Tensor, Tensor]:
    """Tag-corrected signed volume per center and axial directions on its four points."""
    ids = condition.stereo_neighbors
    points = x[torch.arange(x.shape[0], device=x.device)[:, None, None], ids]
    center = x[:, :, None]
    scale = (1 + (points - center).square().sum(dim=-1).mean(dim=-1)).sqrt()
    relative = (points[:, :, :3] - points[:, :, 3:]) / scale[..., None, None]
    a, b, c = relative.unbind(dim=2)
    da = torch.linalg.cross(b, c)
    db = torch.linalg.cross(c, a)
    dc = torch.linalg.cross(a, b)
    sign = condition.stereo_sign.masked_fill(~condition.ligand_mask, 0.0)
    volume = sign * (a * da).sum(dim=-1)
    directions = sign[..., None, None] * torch.stack((da, db, dc, -(da + db + dc)), dim=2)
    index = ids.flatten(1)[..., None].expand(-1, -1, 3)
    axes = torch.zeros_like(x).scatter_add(1, index, directions.flatten(1, 2))
    return volume, axes


def pocket_neighbors(x: Tensor, pocket: Tensor, atom_id: Tensor, k: int) -> tuple[Tensor, Tensor, Tensor]:
    """Nearest receptor atoms per ligand atom, with stable atom ID breaking exact ties."""
    delta = pocket[:, None] - x[:, :, None]
    d2 = delta.square().sum(dim=-1)
    canonical = atom_id.argsort(dim=-1)[:, None].expand_as(d2)
    order = d2.gather(2, canonical).argsort(dim=-1, stable=True)[..., :k]
    index = canonical.gather(2, order)
    vector = delta.gather(2, index[..., None].expand(-1, -1, -1, 3))
    return index, vector, d2.gather(2, index)


class MessageBlock(nn.Module):
    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.receiver = nn.Linear(hidden, width)
        self.sender = nn.Linear(hidden, width)
        self.update = nn.Sequential(nn.Linear(hidden + 2 * width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h: Tensor,
        ligand_edges: Tensor,
        pocket_edges: Tensor,
        ligand_weights: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        recv = self.receiver(h)[:, :, None]
        lm = silu(ligand_edges + recv + self.sender(h)[:, None])
        pm = silu(pocket_edges + recv)
        aggregate = torch.cat((h, (lm * ligand_weights[..., None].to(lm.dtype)).sum(dim=2), pm.mean(dim=2)), dim=-1)
        return self.norm(h + self.update(aggregate)), lm, pm


class Denoiser(nn.Module):
    """Scalar messages and vector readout on each complex's own padded graph.

    The vector net estimates v; the returned epsilon = sigma_t * x_t + a_t * v.
    This fixes the terminal Gaussian term without requiring cancellation by a learned head.
    """

    def __init__(self, hidden: int = 128, edge_width: int = 32, layers: int = 5, pocket_neighbors: int = 16):
        super().__init__()
        if min(hidden, edge_width, layers, pocket_neighbors) < 1:
            raise ValueError("Positive denoiser dimensions and receptor neighborhood required")
        self.k = pocket_neighbors
        self.register_buffer("time_frequencies", torch.exp(-math.log(10_000) * torch.arange(16) / 16))
        self.register_buffer("radial_centers", torch.linspace(0, 5, 16))
        self.ligand_encoder = nn.Linear(LIGAND_FEATURES + 2, hidden)
        self.time_encoder = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.bond_encoder = nn.Embedding(EDGE_TYPES, edge_width)
        self.ligand_radial = nn.Linear(17, edge_width)
        self.pocket_radial = nn.Linear(17, edge_width)
        self.pocket_encoder = nn.Linear(POCKET_FEATURES, edge_width)
        self.blocks = nn.ModuleList(MessageBlock(hidden, edge_width) for _ in range(layers))
        self.ligand_vector = nn.Linear(edge_width, 1, bias=False)
        self.pocket_vector = nn.Linear(edge_width, 1, bias=False)
        self.node_vectors = nn.Linear(hidden, 3)

    def _distance(self, d2: Tensor) -> tuple[Tensor, Tensor]:
        d = (d2 + 1e-12).sqrt()
        rbf = (-4.0 * (d[..., None] - self.radial_centers).square()).exp()
        return torch.cat((rbf, d.log1p()[..., None]), dim=-1), (1 + d)[..., None]

    def forward(self, xt: Tensor, t: Tensor, condition: Condition, signal: Tensor, noise: Tensor) -> Tensor:
        mask = condition.ligand_mask
        x = xt.float().masked_fill(~mask[..., None], 0.0)
        pocket = condition.pocket
        psi, axial = oriented_tetrahedra(x, condition)
        phases = t.float()[:, None] * self.time_frequencies
        node_features = torch.cat(
            (condition.ligand_features, psi[..., None], x.square().sum(dim=-1, keepdim=True).log1p()),
            dim=-1,
        )
        h = self.ligand_encoder(node_features) + self.time_encoder(torch.cat((phases.sin(), phases.cos()), -1))[:, None]

        delta = x[:, None] - x[:, :, None]
        rbf, norm = self._distance(delta.square().sum(dim=-1))
        le = self.ligand_radial(rbf)
        le = le + self.bond_encoder(condition.bonds).to(le.dtype)
        eligible = mask[:, :, None] & mask[:, None] & ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        covalent = eligible & (condition.bonds != 0)
        degree = covalent.sum(dim=2, keepdim=True)
        w = (eligible / eligible.sum(dim=2, keepdim=True).clamp_min(1) + covalent / degree.clamp_min(1)) / (
            1 + (degree > 0)
        )

        neighbors, dp, d2 = pocket_neighbors(x, pocket, condition.pocket_atom_id, min(self.k, pocket.shape[1]))
        rbf_p, norm_p = self._distance(d2)
        protein = self.pocket_encoder(condition.pocket_features)
        protein = protein[torch.arange(x.shape[0], device=x.device)[:, None, None], neighbors]
        pe = self.pocket_radial(rbf_p) + protein
        for block in self.blocks:
            h, lm, pm = block(h, le, pe, w)

        lw = self.ligand_vector(lm).squeeze(-1).float() * w
        pw = self.pocket_vector(pm).float()
        coeff = self.node_vectors(h).float().unbind(dim=-1)
        centroid = x.sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True)[..., None]
        v = (
            ((delta / norm) * lw[..., None]).sum(dim=2)
            + ((dp / norm_p) * pw).mean(dim=2)
            + coeff[0][..., None] * x
            + coeff[1][..., None] * axial
            + coeff[2][..., None] * centroid
        )
        return (noise * x + signal * v).masked_fill(~mask[..., None], 0.0)
