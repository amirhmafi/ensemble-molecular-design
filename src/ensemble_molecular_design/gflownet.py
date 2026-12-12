"""Online ordered-history TB with an unconditional failure constraint."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from math import log
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn

from .macrocycle import Append, Close, LinkerEnvironment, State, TerminalResult
from .reverse import ExactReverseIndex


@dataclass(frozen=True)
class Architecture:
    model_dim: int = 128
    heads: int = 4
    layers: int = 2
    feedforward_dim: int = 512
    dropout: float = 0.0


@dataclass(frozen=True)
class Optimization:
    updates: int = 2000
    batch_trajectories: int = 64
    policy_lr: float = 0.001
    log_z_lr: float = 0.01
    initial_log_z: float = 0.0
    gradient_norm_clip: float = 1.0
    uniform_behavior_mixture: float = 0.10


class OnlinePolicy(nn.Module):
    """Masked transformer over ordered prefixes and indexed construction actions."""

    def __init__(self, env: LinkerEnvironment, architecture: Architecture, initial_log_z: float, depth: int) -> None:
        super().__init__()
        dim = architecture.model_dim
        if (
            dim < 2
            or dim % 2
            or architecture.heads < 1
            or dim % architecture.heads
            or architecture.layers < 1
            or architecture.feedforward_dim < 1
            or architecture.dropout
            or depth < 1
        ):
            raise ValueError("Invalid policy dimensions or nonzero dropout")
        self.action_ids = tuple(a.id for a in env.actions)
        ids = sorted({a.block_id for a in env.actions if isinstance(a, Append)})
        self.block_index = {block: i for i, block in enumerate(ids)}
        self.block_embedding = nn.Embedding(len(ids) + 1, dim, padding_idx=len(ids))
        self.port_embedding = nn.Embedding(3, dim, padding_idx=2)
        self.root_token = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.root_token, std=0.02)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim,
                architecture.heads,
                architecture.feedforward_dim,
                dropout=architecture.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(architecture.layers)
        )
        self.logits = nn.Linear(dim, len(self.action_ids))
        self.log_z = nn.Parameter(torch.tensor(initial_log_z, dtype=torch.float64))
        position = torch.empty((depth + 1, dim))
        phase = torch.arange(depth + 1).unsqueeze(1) * torch.exp(torch.arange(0, dim, 2) * (-log(10000) / dim))
        position[:, 0::2], position[:, 1::2] = phase.sin(), phase.cos()
        self.register_buffer("position", position, persistent=False)

    def forward(self, states: list[State], legal: Tensor) -> Tensor:
        depth = max(len(s.selections) for s in states)
        if (
            depth >= len(self.position)
            or legal.shape != (len(states), len(self.action_ids))
            or not legal.any(dim=-1).all()
        ):
            raise ValueError("Require one nonempty frozen mask per open in-budget history")
        blocks = torch.full((len(states), depth + 1), len(self.block_index), dtype=torch.long)
        ports = torch.full_like(blocks, 2)
        last = torch.tensor([len(state.selections) for state in states], dtype=torch.long)
        for i, state in enumerate(states):
            for j, action in enumerate(state.selections, 1):
                blocks[i, j] = self.block_index[action.block_id]
                ports[i, j] = action.port
        padding = torch.arange(depth + 1)[None, :] > last[:, None]
        embeds = self.block_embedding(blocks) + self.port_embedding(ports)
        tokens = torch.cat((self.root_token.expand(len(states), 1, -1), embeds[:, 1:]), dim=1)
        tokens = tokens + self.position[: depth + 1]
        for layer in self.encoder:
            tokens = layer(tokens, src_key_padding_mask=padding)
        logits = self.logits(tokens[torch.arange(len(states)), last])
        return logits.masked_fill(~legal, -torch.inf).log_softmax(dim=-1, dtype=torch.float64)


def adam(policy: OnlinePolicy, settings: Optimization) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {"params": [p for name, p in policy.named_parameters() if name != "log_z"], "lr": settings.policy_lr},
            {"params": [policy.log_z], "lr": settings.log_z_lr},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        foreach=False,
    )


@dataclass(frozen=True)
class Rollouts:
    states: list[State]
    log_model: Tensor  # [attempts], sum of selected unmixed log probabilities
    log_behavior: Tensor  # [attempts], probabilities used to sample, detached
    decisions: list[int]
    entropy_sums: list[float]
    policy_seconds: float
    environment_seconds: float
    wall_seconds: float


class RolloutNumericalError(FloatingPointError):
    def __init__(self, partial: Rollouts) -> None:
        super().__init__("Nonfinite enabled-action log probability")
        self.partial = partial


def rollout(
    env: LinkerEnvironment,
    policy: OnlinePolicy,
    count: int,
    rng: np.random.Generator,
    *,
    exploration: float,
) -> Rollouts:
    if count < 1 or not 0 <= exploration < 1:
        raise ValueError("Require a positive attempt count and behavior mixture in [0, 1)")
    start = phase = perf_counter()
    initial = env.initial()
    states = [initial] * count
    environment_seconds = perf_counter() - phase
    log_model = torch.zeros(count, dtype=torch.float64)
    log_behavior, entropies = np.zeros(count), np.zeros(count)
    decisions = [0] * count
    policy_seconds = 0.0
    actions = env.actions

    def snapshot() -> Rollouts:
        return Rollouts(
            states,
            log_model,
            torch.from_numpy(log_behavior),
            decisions,
            entropies.tolist(),
            policy_seconds,
            environment_seconds,
            perf_counter() - start,
        )

    while active := [i for i, state in enumerate(states) if state.status == "open"]:
        phase = perf_counter()
        open_states = [states[i] for i in active]
        prefixes = {s.selections: s for s in open_states}
        masks = {h: env.mask(s) for h, s in prefixes.items()}
        if any(tuple(e.action.id for e in mask) != policy.action_ids for mask in masks.values()):
            raise RuntimeError("The mask slot order changed")
        legal = torch.tensor([[e.allowed for e in masks[s.selections]] for s in open_states], dtype=torch.bool)
        environment_seconds += perf_counter() - phase
        phase = perf_counter()
        model = policy(open_states, legal)
        if not torch.isfinite(model[legal]).all():
            policy_seconds += perf_counter() - phase
            raise RolloutNumericalError(snapshot())
        detached = model.detach()
        probabilities = detached.exp().numpy()
        allowed = legal.numpy()
        behavior = (1 - exploration) * probabilities + exploration * allowed / allowed.sum(axis=1, keepdims=True)
        behavior /= behavior.sum(axis=1, keepdims=True)
        chosen = [int(rng.choice(len(actions), p=row)) for row in behavior]
        sequence = torch.arange(len(active))
        log_model = log_model.index_add(0, torch.tensor(active), model[sequence, chosen])
        log_behavior[active] += np.log(behavior[np.arange(len(active)), chosen])
        entropies[active] += -(detached.masked_fill(~legal, 0.0).numpy() * probabilities).sum(axis=1)
        policy_seconds += perf_counter() - phase
        phase = perf_counter()
        for i, slot in zip(active, chosen, strict=True):
            states[i] = env.step(states[i], actions[slot])
            decisions[i] += 1
        environment_seconds += perf_counter() - phase
    return snapshot()


def residuals(log_z: Tensor, log_forward: Tensor, rewards: Tensor, multiplicities: Tensor) -> Tensor:
    if (
        log_forward.shape != rewards.shape
        or rewards.shape != multiplicities.shape
        or not torch.isfinite(rewards).all()
        or bool((rewards <= 0).any())
        or not torch.isfinite(multiplicities).all()
        or bool((multiplicities < 1).any())
        or not torch.equal(multiplicities, multiplicities.floor())
    ):
        raise ValueError("Each successful path needs a positive reward and a certified parent count")
    return log_z + log_forward - rewards.log() + multiplicities.log()


def failure_constraint(log_model: Tensor, log_behavior: Tensor, failed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the failure estimate, its score-function surrogate, and detached path weights."""
    if log_model.shape != log_behavior.shape or log_model.shape != failed.shape or not len(failed):
        raise ValueError("Failure accounting requires all attempted paths, with no success-only renormalization")
    weights = (log_model.detach() - log_behavior.detach()).exp()
    contributions = weights * failed
    return contributions.mean(), (contributions * log_model).mean(), weights


def optimize(
    policy: OnlinePolicy,
    optimizer: torch.optim.Adam,
    samples: Rollouts,
    successful: list[int],
    rewards: list[float],
    counts: list[int],
    *,
    multiplier: float,
    failure_cap: float,
    dual_step: float,
    clip: float,
) -> dict:
    if any(state.status == "open" for state in samples.states):
        raise ValueError("An unabsorbed trajectory cannot enter the failure estimate")
    expected = [i for i, state in enumerate(samples.states) if state.status == "terminal"]
    if successful != expected or len(rewards) != len(expected) or len(counts) != len(expected):
        raise ValueError("An uncertified or omitted successful terminal cannot enter an optimizer update")
    failed = torch.tensor([state.status != "terminal" for state in samples.states], dtype=torch.bool)
    estimate, surrogate, weights = failure_constraint(samples.log_model, samples.log_behavior, failed)
    delta = (
        residuals(
            policy.log_z,
            samples.log_model[expected],
            torch.tensor(rewards, dtype=torch.float64),
            torch.tensor(counts, dtype=torch.float64),
        )
        if expected
        else None
    )
    tb = None if delta is None else delta.square().mean()
    value = multiplier * surrogate if tb is None else tb + multiplier * surrogate
    if not value.requires_grad or not torch.isfinite(value) or not torch.isfinite(weights).all():
        raise FloatingPointError("No finite differentiable trajectory objective")
    optimizer.zero_grad(set_to_none=True)
    value.backward()
    norm = nn.utils.clip_grad_norm_(policy.parameters(), clip, error_if_nonfinite=False)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite trajectory gradient; optimizer update not applied")
    before = float(policy.log_z.detach())
    # Stage Adam on copies so an invalid candidate never changes the live model or moments.
    candidate, candidate_adam = deepcopy((policy, optimizer))
    for current, trial in zip(policy.parameters(), candidate.parameters(), strict=True):
        if current.grad is not None:
            trial.grad = current.grad.detach().clone()
    candidate_adam.step()
    if not all(torch.isfinite(parameter).all() for parameter in candidate.parameters()) or not all(
        torch.isfinite(value).all()
        for state in candidate_adam.state.values()
        for value in state.values()
        if isinstance(value, Tensor)
    ):
        raise FloatingPointError("Nonfinite Adam candidate; optimizer update not applied")
    policy.load_state_dict(candidate.state_dict())
    optimizer.load_state_dict(candidate_adam.state_dict())
    weight_square_sum = float(weights.square().sum())
    return {
        "tb_loss": None if tb is None else float(tb.detach()),
        "tb_residuals": None if delta is None else delta.detach().tolist(),
        "log_z_eff_before": before,
        "log_z_eff_after": float(policy.log_z.detach()),
        "failure_score_surrogate": float(surrogate.detach()),
        "unconditional_failure_estimate_ips": float(estimate),
        "importance_weight_min": float(weights.min()),
        "importance_weight_max": float(weights.max()),
        "importance_weight_ess": float(weights.sum().square()) / weight_square_sum if weight_square_sum else None,
        "gradient_norm_preclip": float(norm),
        "gradient_clipped": float(norm) > clip,
        "failure_multiplier_before": multiplier,
        "failure_multiplier_after": max(0.0, multiplier + dual_step * (float(estimate) - failure_cap)),
    }


class GraphScorer:
    """Certify the full parent set before assigning any terminal reward."""

    def __init__(
        self,
        env: LinkerEnvironment,
        reward: Callable[[TerminalResult], float],
        *,
        max_reverse_work: int = 100_000,
        max_reverse_seconds: float = 3.0,
    ) -> None:
        self._reverse = ExactReverseIndex(env)
        self._reward = reward
        self._max_work, self._max_seconds = max_reverse_work, max_reverse_seconds
        self._cache: dict[str, tuple[frozenset[tuple[Append, ...]], TerminalResult, float]] = {}

    def score(self, state: State) -> tuple[TerminalResult, float, int]:
        if state.status != "terminal" or state.outcome is None or state.outcome.smiles is None:
            raise ValueError("Construction failure is not an eligible terminal")
        if state.environment_id != self._reverse.env.initial().environment_id:
            raise ValueError("Terminal came from a different environment")
        smiles = state.outcome.smiles
        if smiles not in self._cache:
            result = self._reverse.parents(smiles, max_work=self._max_work, max_seconds=self._max_seconds)
            if result.status != "exact" or not result.histories or state.selections not in result.histories:
                raise RuntimeError(f"No exact parent certificate for sampled Close: {result.stop_reason}")
            representative = self._reverse.env.initial()
            for a in result.histories[0]:
                representative = self._reverse.env.step(representative, a)
            outcome = self._reverse.env.step(representative, Close()).outcome
            if outcome is None or outcome.smiles != smiles:
                raise RuntimeError("Certified history did not replay to the sampled identity")
            value = float(self._reward(outcome))
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Trajectory balance needs a finite, positive terminal reward")
            self._cache[smiles] = frozenset(result.histories), outcome, value
        parents, outcome, value = self._cache[smiles]
        if state.selections not in parents:
            raise RuntimeError("Sampled Close is missing from the exact certificate")
        return outcome, value, len(parents)


def _join(chunks: list[Rollouts]) -> Rollouts:
    return Rollouts(
        [s for c in chunks for s in c.states],
        torch.cat([c.log_model for c in chunks]),
        torch.cat([c.log_behavior for c in chunks]),
        [n for c in chunks for n in c.decisions],
        [e for c in chunks for e in c.entropy_sums],
        sum(c.policy_seconds for c in chunks),
        sum(c.environment_seconds for c in chunks),
        sum(c.wall_seconds for c in chunks),
    )


def train_gflownet(
    env: LinkerEnvironment,
    policy: OnlinePolicy,
    scorer: GraphScorer,
    *,
    seed: int,
    settings: Optimization,
    raw_budget_per_update: int,
    failure_cap: float = 0.20,
    dual_step: float = 1.0,
    initial_multiplier: float = 1.0,
) -> list[dict]:
    """Fit to matched successful requests while including all failed paths in the loss."""
    if (
        settings.updates < 1
        or not 1 <= settings.batch_trajectories <= raw_budget_per_update
        or not 0 <= failure_cap <= 1
        or not np.isfinite([dual_step, initial_multiplier]).all()
        or dual_step < 0
        or initial_multiplier < 0
        or policy.log_z.device.type != "cpu"
    ):
        raise ValueError("Invalid GFlowNet update budget, failure constraint or non-CPU policy")
    rng = np.random.default_rng(seed)
    optimizer = adam(policy, settings)
    multiplier = initial_multiplier
    receipts = []
    policy.train()
    for _ in range(settings.updates):
        chunks, rewards, counts = [], [], []
        remaining = raw_budget_per_update
        while len(rewards) < settings.batch_trajectories and remaining:
            size = min(settings.batch_trajectories - len(rewards), remaining)
            chunk = rollout(env, policy, size, rng, exploration=settings.uniform_behavior_mixture)
            chunks.append(chunk)
            remaining -= size
            for state in chunk.states:
                if state.status == "terminal":
                    _, value, multiplicity = scorer.score(state)
                    rewards.append(value)
                    counts.append(multiplicity)
        if len(rewards) != settings.batch_trajectories:
            raise RuntimeError("Raw attempt cap exhausted before the matched scored-request update")
        samples = _join(chunks)
        accepted = [i for i, s in enumerate(samples.states) if s.status == "terminal"]
        receipt = optimize(
            policy,
            optimizer,
            samples,
            accepted,
            rewards,
            counts,
            multiplier=multiplier,
            failure_cap=failure_cap,
            dual_step=dual_step,
            clip=settings.gradient_norm_clip,
        )
        multiplier = receipt["failure_multiplier_after"]
        receipts.append(receipt | {"attempted": len(samples.states), "scored": len(rewards)})
    return receipts
