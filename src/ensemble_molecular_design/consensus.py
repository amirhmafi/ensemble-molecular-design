"""Receptor-ensemble forward adapter for PocketXMol's unmodified sampling loop."""

from collections.abc import Callable, Mapping, Sequence

import torch

POCKET_GEOMETRY = ("pocket_pos", "pocket_knn_edge_index")
SHARED_LAYOUT = (
    "node_type",
    "node_pos",
    "halfedge_type",
    "halfedge_index",
    "fixed_node",
    "fixed_pos",
    "fixed_halfedge",
    "fixed_halfdist",
    "node_type_batch",
    "halfedge_type_batch",
    "pocket_atom_feature",
    "pocket_pos_batch",
    "pocket_center",
    "is_peptide",
)
PREDICTIONS = ("pred_node", "pred_halfedge", "pred_pos")
FIXED = (
    ("node_type", "node_in", "fixed_node"),
    ("halfedge_type", "halfedge_in", "fixed_halfedge"),
    ("node_pos", "pos_in", "fixed_pos"),
)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_layout(reference: Mapping, other: Mapping) -> None:
    """Prove the receptor batches share a ligand layout and an absolute origin."""
    for key in SHARED_LAYOUT:
        _check(torch.equal(reference[key], other[key]), f"Ensemble input mismatch: {key}")
    pos = other["pocket_pos"]
    edge = other["pocket_knn_edge_index"]
    _check(
        pos.shape == reference["pocket_pos"].shape
        and pos.ndim == 2
        and pos.shape[-1] == 3
        and bool(torch.isfinite(pos).all()),
        "Invalid receptor coordinate tensor",
    )
    _check(
        edge.shape == reference["pocket_knn_edge_index"].shape
        and edge.ndim == 2
        and edge.shape[0] == 2
        and edge.dtype == torch.long
        and bool(((edge >= 0) & (edge < len(pos))).all()),
        "Invalid receptor kNN tensor",
    )
    pocket_batch = other["pocket_pos_batch"]
    _check(torch.equal(pocket_batch[edge[0]], pocket_batch[edge[1]]), "Receptor kNN crosses proposals")


class ReceptorConsensus:
    """Evaluate every receptor on the same noised ligand, then average predictions."""

    def __init__(self, base: Callable, reference: Mapping, receptors: Sequence[Mapping], *, ensemble_size: int = 4):
        _check(
            ensemble_size in (4, 12) and len(receptors) == ensemble_size,
            "Consensus requires the configured number of receptor evaluations per step",
        )
        for rec in receptors:
            verify_layout(reference, rec)
        self.net = base
        self.views = [{key: rec[key] for key in POCKET_GEOMETRY} for rec in receptors]
        self.network_calls = 0
        self.steps = 0
        self._deltas: list[torch.Tensor] = []

    def __call__(self, batch) -> dict[str, torch.Tensor]:
        molecular = dict(batch)
        noisy = [molecular[k] for k in ("node_in", "halfedge_in", "pos_in")]
        versions = [t._version for t in noisy]
        outputs = []
        for view in self.views:
            outputs.append(self.net(molecular | view))
            self.network_calls += 1
            _check([t._version for t in noisy] == versions, "Denoiser mutated the shared noisy state")
        predicted = {}
        spread = {}
        shapes = {"pred_node": (noisy[0].numel(),), "pred_halfedge": (noisy[1].numel(),), "pred_pos": noisy[2].shape}
        _check(all(out.keys() == outputs[0].keys() for out in outputs), "Inconsistent denoiser output names")
        for key in outputs[0]:
            value = outputs[0][key]
            _check(
                value.is_floating_point()
                and all(out[key].shape == value.shape and out[key].dtype == value.dtype for out in outputs),
                f"Inconsistent ensemble predictions: {key}",
            )
            stack = torch.stack([out[key] for out in outputs])
            dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
            if key in PREDICTIONS:
                _check(
                    tuple(value.shape[: len(shapes[key])]) == tuple(shapes[key]) and value.ndim == 2,
                    f"Unexpected prediction shape: {key}",
                )
                spread[key] = (stack - stack[0]).abs().amax()
            if len(self.views) == 12:
                # Centering keeps twelve identical predictions exact in floating point.
                center = stack[0].to(dtype)
                predicted[key] = (center + (stack.to(dtype) - center).mean(0)).to(value.dtype)
            else:
                predicted[key] = stack.mean(0, dtype=dtype).to(value.dtype)
        _check(all(k in predicted for k in PREDICTIONS), "Denoiser omitted the atom, bond, or coordinate output")
        self._deltas.append(torch.stack([spread[k] for k in PREDICTIONS]))
        self.steps += 1
        return predicted

    def diagnostics(self) -> dict:
        maxima = torch.stack(self._deltas).amax(dim=0)
        _check(bool(torch.isfinite(maxima).all()), "Consensus produced nonfinite predictions")
        return {
            "updates": self.steps,
            "network_calls": self.network_calls,
            "max_member_difference": dict(zip(PREDICTIONS, maxima.tolist(), strict=True)),
        }


class FixedStateGuard:
    """Check that the published noiser and projector keep every protected entry exact."""

    def __init__(self, noiser, initial, *, verify_halfdist: bool = False):
        self.noiser = noiser
        self.num_steps = noiser.num_steps
        self.snap = {
            out: (initial[mask].clone().bool(), initial[out][initial[mask].bool()].clone()) for out, _, mask in FIXED
        }
        self.indices = initial["halfedge_index"].clone()
        self.halfdist = initial["fixed_halfdist"].clone() if verify_halfdist else None
        self.noising_calls = 0
        self.update_calls = 0

    def steps_loop(self, **kwargs):
        return self.noiser.steps_loop(**kwargs)

    def __call__(self, batch, step):
        state = self.noiser(batch, step)
        self.noising_calls += 1
        self._verify(state, noisy=True)
        return state

    def outputs2batch(self, batch, outputs):
        state = self.noiser.outputs2batch(batch, outputs)
        self.update_calls += 1
        self._verify(state, noisy=False)
        return state

    def _verify(self, state, *, noisy: bool) -> None:
        for out, inp, key in FIXED:
            mask, fixed = self.snap[out]
            _check(
                torch.equal(mask, state[key].bool()) and torch.equal(fixed, state[inp if noisy else out][mask]),
                f"Published sampler changed a protected {out} entry or mask",
            )
        _check(torch.equal(self.indices, state["halfedge_index"]), "Sampler changed the halfedge layout")
        if self.halfdist is not None:
            _check(torch.equal(self.halfdist, state["fixed_halfdist"]), "Sampler changed the fixed distance mask")
