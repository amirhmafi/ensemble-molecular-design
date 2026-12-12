"""Portable numerical checks on independently authored synthetic inputs."""

import itertools
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from ensemble_molecular_design import evaluation
from ensemble_molecular_design.consensus import PREDICTIONS, ReceptorConsensus
from ensemble_molecular_design.ddpm import GaussianDiffusion
from ensemble_molecular_design.denoiser import Denoiser, pocket_neighbors
from ensemble_molecular_design.gflownet import Architecture, GraphScorer, OnlinePolicy, Optimization, train_gflownet
from ensemble_molecular_design.guidance import HarmonicBonds, PhysicalScore, sample_guided_ddpm
from ensemble_molecular_design.inputs import (
    Pair,
    Receptor,
    ReceptorEnsemble,
    collate_pairs,
    encode_pocket,
    ligand_graph,
)
from ensemble_molecular_design.macrocycle import (
    Append,
    BuildingBlock,
    Close,
    Core,
    LinkerEnvironment,
    Placement,
    Rejected,
    Site,
    construct_closed,
)
from ensemble_molecular_design.pipeline import CoordinatePoseSampler, pose_proposals, sample_graphs
from ensemble_molecular_design.pocketxmol import FixedGraphDocker, PocketXMolDraw, PocketXMolRuntime
from ensemble_molecular_design.projection import BondProjector, project_clean_ddpm
from ensemble_molecular_design.qc import GeometryTargets, QCLimits, QCResult, evaluate_pose, stereo_from_coords
from ensemble_molecular_design.refine import embed_aligned, refine_pose
from ensemble_molecular_design.reverse import ExactReverseIndex
from ensemble_molecular_design.rewards import FLOOR, evaluate_chemical, structural_reward

CORE_COORDS = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0]])


def graph_panel(*, stereo=False):
    core = Core.from_reference("[CH2:1]1[CH2:2][CH2:3]CCCCCCCCC1", exits=(3, 1))
    carbon = Site(6, 0, False)
    patterns = (
        (("chiral", "[*:1]CC[C@H](F)OCC[*:2]"),)
        if stereo
        else (
            ("short", "[*:1]CC[*:2]"),
            ("long", "[*:1]CCCC[*:2]"),
        )
    )
    blocks = tuple(
        BuildingBlock.from_smiles(k, s, mates=(carbon, carbon), annotations=("C-C", "C-C")) for k, s in patterns
    )
    return core, blocks, LinkerEnvironment(core, blocks, max_blocks=1 if stereo else 3, ring_window=(7, 13))


def state_after(env, *actions):
    state = env.initial()
    for a in actions:
        state = env.step(state, a)
    return state


def receptor_bank():
    xyz = np.array([[3.0, 0.2, 2.4], [-2.0, 1.2, 0.1], [0.7, -3.0, 1.0], [1.1, 2.4, -2.0]])
    return ReceptorEnsemble(
        tuple(
            Receptor(f"r{i}", ("1", "2", "3", "4"), (6, 7, 8, 6), xyz + [0.0, 0.0, i / 7], (0, 1, 2, 3))
            for i in range(4)
        )
    )


def test_masks_and_exact_parents_against_all_oriented_sequences():
    core, blocks, env = graph_panel()
    valid = defaultdict(set)
    action_pairs = tuple((b, i) for b in blocks for i in (0, 1))
    with pytest.raises(Rejected, match="no_blocks_to_close"):
        env.step(env.initial(), Close())
    for size in (1, 2, 3):
        for route in itertools.product(action_pairs, repeat=size):
            placements = tuple(Placement(b.fragment, b.stereo, i) for b, i in route)
            outcome = construct_closed(core, placements, ring_window=(7, 13), path_limit=200_000)
            if not outcome.valid:
                continue
            actions = tuple(Append(b.fragment.id, i) for b, i in route)
            state = env.initial()
            for a in (*actions, Close()):
                assert next(e for e in env.mask(state) if e.action == a).allowed
                state = env.step(state, a)
            assert state.outcome == outcome
            atoms = Chem.MolFromSmiles(outcome.smiles).GetNumAtoms()
            assert outcome.cycles.shared_sizes == (atoms,)
            assert len(set(outcome.cycles.witnesses[0][1])) == atoms
            valid[outcome.smiles].add(actions)
    assert len(valid) >= 3 and max(map(len, valid.values())) > 4
    index = ExactReverseIndex(env, cache_capacity=2)
    for smiles, routes in valid.items():
        assert set(index.parents(smiles, max_work=100_000, max_seconds=3).histories) == routes
    interrupted = ExactReverseIndex(env).parents(next(iter(valid)), max_work=1, max_seconds=3)
    assert interrupted.status == "budget_exceeded" and interrupted.histories is None


def test_masks_enforce_slot_type_and_do_not_mutate_the_prefix():
    core, blocks, _ = graph_panel()
    nitrogen = Site(7, 0, False)
    unusable = BuildingBlock.from_smiles(
        "wrong-mate", "[*:1]CCCC[*:2]", mates=(nitrogen, nitrogen), annotations=("C-C", "C-C")
    )
    env = LinkerEnvironment(core, (*blocks, unusable), max_blocks=1, ring_window=(7, 7))
    root = env.initial()
    mask = {e.action: e for e in env.mask(root)}
    assert mask[Append("long", 0)].allowed
    assert not mask[Append("short", 0)].allowed
    assert mask[Append("wrong-mate", 0)].reason == "incompatible_start_attachment"
    with pytest.raises(Rejected, match="incompatible_start_attachment"):
        env.step(root, Append("wrong-mate", 0))
    assert not root.selections and env.initial() == root
    outcome = state_after(env, Append("long", 0), Close()).outcome
    assert outcome.cycles.qualifying_sizes == (7,)


def test_stereo_roundtrip_core_and_fixed_graph_pipeline():
    _, _, env = graph_panel(stereo=True)
    state = state_after(env, Append("chiral", 0), Close())
    assert state.status == "terminal"
    t = GeometryTargets.from_terminal(state.outcome, env.core_atom_maps)
    assert len(t.specified_stereo) == 1
    ref, _ = embed_aligned(t, CORE_COORDS, 713)
    assert ref is not None
    reflected = ref.copy()
    reflected[:, 2] *= -1
    r = receptor_bank().members[0]
    assert "stereochemistry" in evaluate_pose(reflected, t, r, reference_core=CORE_COORDS).failures

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        p = OnlinePolicy(env, Architecture(16, 4, 1, 32), 0.0, 1)
    scorer = GraphScorer(env, lambda _: 0.2)
    before = p.logits.weight.detach().clone()
    updates = train_gflownet(
        env, p, scorer, seed=91, settings=Optimization(updates=1, batch_trajectories=5), raw_budget_per_update=8
    )
    assert not torch.equal(p.logits.weight.detach(), before)
    assert updates[0]["log_z_eff_before"] != updates[0]["log_z_eff_after"]
    proposals = sample_graphs(env, p, scorer, count=5, seed=19)
    assert all(x and x.smiles == state.outcome.smiles for x in proposals)
    c, _ = ddpm_fixture()
    d = GaussianDiffusion(4, 0.01, 0.2)
    sampler = CoordinatePoseSampler(
        lambda x, *_: torch.zeros_like(x), d, c.pocket_angstrom[0], c.pocket_features[0], 4.0, anchored_partial_step=1
    )
    # Use a replayed verified pose to make stereochemical retention a positive fixture.
    anchored = pose_proposals(
        [*proposals, None],
        lambda gt, rc, seed: embed_aligned(gt, rc, seed)[0],
        core_atom_maps=env.core_atom_maps,
        reference_core=CORE_COORDS,
        evaluator=r,
        seed=211,
        phase="p",
        draws=1,
    )
    assert len(anchored) == 6 and anchored[-1].status == "construction_failed"
    for row in anchored[:-1]:
        assert row.terminal.atom_maps_in_smiles_order == proposals[0].atom_maps_in_smiles_order
        assert row.qc is not None and "stereochemistry" not in row.qc.failures
        assert stereo_from_coords(t.mol, row.xyz_angstrom) == t.specified_stereo
        assert len(Chem.GetMolFrags(Chem.MolFromSmiles(row.terminal.smiles))) == 1
    coords = sampler(t, CORE_COORDS, 713)
    np.testing.assert_array_equal(coords[list(t.core)], ref[list(t.core)])
    assert stereo_from_coords(t.mol, coords) == t.specified_stereo
    negative = pose_proposals(
        [state.outcome],
        lambda *_: reflected,
        core_atom_maps=env.core_atom_maps,
        reference_core=CORE_COORDS,
        evaluator=r,
        seed=211,
        phase="p",
        draws=1,
    )[0]
    assert negative.status == "qc_rejected" and "stereochemistry" in negative.qc.failures


def test_refinement_reduces_objective_and_contact_is_not_full_receptor_clash():
    _, _, env = graph_panel(stereo=True)
    t = GeometryTargets.from_terminal(state_after(env, Append("chiral", 0), Close()).outcome, env.core_atom_maps)
    start, _ = embed_aligned(t, CORE_COORDS, 12)
    assert start is not None
    r = receptor_bank().members[0]
    opt = refine_pose(start, t, r, CORE_COORDS)
    assert np.isfinite(opt.heavy).all()
    assert opt.energy["objective_kcal_mol"] < opt.frames[0][4]["objective_kcal_mol"]
    clashing = Receptor(
        "clash", ("pocket", "outside"), (6, 6), np.stack([opt.heavy[0] + [3.8, 0.0, 0.0], opt.heavy[0]]), (0,)
    )
    qc = evaluate_pose(opt.heavy, t, clashing, reference_core=CORE_COORDS)
    assert "receptor_overlap" in qc.failures and "pocket_contact" not in qc.failures
    shifted = evaluate_pose(opt.heavy + 60, t, clashing, reference_core=CORE_COORDS)
    assert {"core_rmsd", "pocket_contact"} <= set(shifted.failures)
    bad = opt.heavy.copy()
    bad[np.argmax([a.GetDegree() for a in t.mol.GetAtoms()])] += 8.0
    assert "bond_rmse" in evaluate_pose(bad, t, r, reference_core=CORE_COORDS, limits=QCLimits()).failures
    bad[0] = np.nan
    assert evaluate_pose(bad, t, r, reference_core=CORE_COORDS).failures == ("nonfinite",)


def test_paired_seeds_phase_isolation_failed_draw_denominator_and_counts(monkeypatch):
    _, _, env = graph_panel(stereo=True)
    terminal = state_after(env, Append("chiral", 0), Close()).outcome
    bank = receptor_bank()
    common = dict(protocol="fixture", seed=14, attempts=4)
    fit = evaluation.StructuralScorer(bank, env.core_atom_maps, CORE_COORDS, phase="fit", **common)
    static = evaluation.StructuralScorer(bank, env.core_atom_maps, CORE_COORDS, phase="fit", static_index=2, **common)
    fresh = evaluation.StructuralScorer(bank, env.core_atom_maps, CORE_COORDS, phase="verify", **common)
    visited = []

    def attempt(self, draw, receptor, seed, targets):
        visited.append((draw, receptor.id, seed))
        if draw == 1:
            return evaluation.StructuralAttempt(draw, receptor.id, seed, "embedding_failed", None, True)
        if draw == 3:
            return evaluation.StructuralAttempt(draw, receptor.id, seed, "finite", QCResult(("core_rmsd",), {}), False)
        return evaluation.StructuralAttempt(draw, receptor.id, seed, "finite", QCResult((), {}), False)

    monkeypatch.setattr(evaluation.StructuralScorer, "_one_attempt", attempt)
    a, b = fit.score(terminal), static.score(terminal)
    assert fit.score(terminal) is a and len(visited) == 8
    assert [x.seed for x in a.attempts] == [x.seed for x in b.attempts]
    assert {x.receptor_id for x in b.attempts} == {"r2"}
    assert {x.seed for x in a.attempts}.isdisjoint({x.seed for x in fresh.score(terminal).attempts})
    assert fit.reward(terminal) == structural_reward(
        evaluate_chemical(terminal.smiles, terminal.atom_maps_in_smiles_order, env.core_atom_maps).reward,
        2,
        4,
    )
    record = evaluation.compare_proposals({"one": [terminal, None, terminal], "two": [None, None, terminal]}, fresh)
    assert record["one"].valid_proposals == 2 and record["one"].distinct_new_feasible_graphs == 1
    assert record["one"].structural_attempts == 4 and record["one"].structural_failures == 1
    assert record["one"].distinct_new_feasible_graphs == record["two"].distinct_new_feasible_graphs
    assert (
        evaluation.evaluate_proposals([terminal], fresh, exclusions=frozenset({terminal.smiles})).structural_attempts
        == 0
    )
    with pytest.raises(ValueError, match="equal nonzero"):
        evaluation.compare_proposals({"one": [terminal], "two": [terminal, None]}, fresh)
    assert structural_reward(FLOOR, 0, 4) == FLOOR * 0.1


def ddpm_fixture():
    graph = ligand_graph("C[C@H](O)F")
    pocket = torch.tensor(receptor_bank().members[0].pocket, dtype=torch.float32)
    features = encode_pocket(
        [
            {"atomic_number": z, "residue_name": "VAL", "atom_name": name, "backbone": flag}
            for z, name, flag in [(6, "CA", True), (7, "N", True), (8, "O", True), (6, "CB", False)]
        ]
    )
    xyz = torch.tensor([[-1.2, 0.3, 0.6], [0.3, 0.2, 0.1], [0.9, 1.3, 0.8], [1.2, -0.6, 0.9]])
    return collate_pairs([Pair(graph, xyz, pocket), Pair(ligand_graph("CC"), xyz[:2], pocket)], features, 4.0)


def test_ddpm_dimensions_gradients_equivariance_and_zero_guidance():
    from dataclasses import replace

    c, xyz = ddpm_fixture()
    rng = torch.Generator().manual_seed(20)
    q = GaussianDiffusion(7, 0.01, 0.12)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(90)
        model = Denoiser(24, 12, 2, 2).eval()
    a = c.normalize(xyz)
    t = torch.tensor([3, 5])
    eps = torch.randn(a.shape, generator=rng).masked_fill(~c.ligand_mask[..., None], 0)
    noisy = q.q_sample(a, t, eps)
    assert noisy.shape == (2, 4, 3)
    assert torch.count_nonzero(noisy[~c.ligand_mask]) == 0
    loss = q.loss(model, a, c, torch.Generator().manual_seed(9))
    assert float(loss.detach()) > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    r = torch.tensor([[0.36, -0.8, 0.48], [0.48, 0.6, 0.64], [-0.8, 0.0, 0.6]])
    shift = torch.tensor([3.7, -1.2, 2.9])
    torch.testing.assert_close(r.T @ r, torch.eye(3), rtol=0, atol=1e-6)
    c_r = replace(c, pocket_angstrom=c.pocket_angstrom @ r + shift)
    torch.testing.assert_close(c_r.normalize(xyz @ r + shift), a @ r, atol=2e-6, rtol=0)
    p, _, d2 = pocket_neighbors(noisy, c.pocket, c.pocket_atom_id, c.pocket.shape[1])
    p_rot, _, _ = pocket_neighbors(noisy @ r, c_r.pocket, c_r.pocket_atom_id, c.pocket.shape[1])
    assert torch.equal(p, p_rot) and float(d2.diff(dim=-1).abs().min()) > 1e-4
    u = q.predict_epsilon(model, noisy, t, c)
    v = q.predict_epsilon(model, noisy @ r, t, c_r)
    torch.testing.assert_close(v, u @ r, atol=3e-6, rtol=0)
    torch.testing.assert_close(
        q.ddpm_step(noisy @ r, t, v, eps @ r), q.ddpm_step(noisy, t, u, eps) @ r, atol=4e-6, rtol=0
    )
    base = q.sample(model, c, rng=torch.Generator().manual_seed(32))
    guided, shifts = sample_guided_ddpm(
        q, model, c, rng=torch.Generator().manual_seed(32), score=None, strength=0.0, max_t=2, cap_angstrom=0.05
    )
    assert torch.equal(base, guided) and shifts.shape == (0, 2, 2)


def test_guidance_finite_differences_and_displacement_cap():
    c, xyz = ddpm_fixture()
    q = GaussianDiffusion(6, 0.01, 0.12)
    bonds = HarmonicBonds(torch.tensor([[0, 1], [1, 2]]), torch.tensor([0.15, 0.14]), torch.tensor([1000.0, 800.0]))
    score = PhysicalScore(torch.full((4, 4), 3.4), 0.22, 1e-3, 2.0, bonds)
    x = c.normalize(xyz).requires_grad_()

    def cost(z):
        return score(z, z, torch.tensor([2, 2]), c).sum()

    (gradient,) = torch.autograd.grad(cost(x), x)
    step = 0.001
    for index in ((0, 0, 0), (0, 2, 1), (1, 1, 2), (1, 3, 0)):
        displacement = torch.zeros_like(x)
        displacement[index] = step
        finite = (cost(x.detach() + displacement) - cost(x.detach() - displacement)) / (2 * step)
        torch.testing.assert_close(gradient[index], finite, atol=0.006, rtol=0.003)
    assert torch.count_nonzero(gradient[~c.ligand_mask]) == 0
    result, trace = sample_guided_ddpm(
        q,
        lambda z, *_: torch.zeros_like(z),
        c,
        rng=torch.Generator().manual_seed(92),
        score=score,
        strength=400.0,
        max_t=3,
        cap_angstrom=0.025,
    )
    assert result.shape == xyz.shape and trace.shape == (3, 2, 2)
    assert torch.isfinite(trace).all() and torch.isfinite(result).all()
    assert torch.any(trace[..., 0] > 0.025) and torch.all(trace[..., 1] <= torch.tensor(0.02500001))


def test_bond_correction_ring_centroid_and_coincident_limit():
    edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    p = BondProjector.build(edges, torch.ones(4), 5)
    square = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0], [9.0, 8.0, 7.0]]])
    mask = torch.tensor([[True, True, True, True, False]])
    start = p.project(square, mask, 0)
    step = p.project(square, mask, 1)
    end = p.project(square, mask, 32)
    assert 0 < step.bond_max.item() < start.bond_max.item()
    assert end.bond_max.item() < 3e-4
    torch.testing.assert_close(end.coordinates[:, :4].mean(1), square[:, :4].mean(1), atol=1e-6, rtol=0)
    assert torch.equal(square[:, 4], end.coordinates[:, 4])
    bad = square.clone()
    bad[:, 0] = bad[:, 1]
    degenerate = p.project(bad, mask, 1)
    assert degenerate.any_undefined_direction.item() and torch.isfinite(degenerate.coordinates).all()

    c, _ = ddpm_fixture()
    d = GaussianDiffusion(4, 0.01, 0.12)
    proj = BondProjector.build(edges, torch.full((4,), 0.35), 4)

    def eps(x, *_):
        return torch.zeros_like(x)

    baseline = d.sample(eps, c, rng=torch.Generator().manual_seed(17))
    correction = project_clean_ddpm(d, eps, c, proj, 0, 20, torch.Generator().manual_seed(17))
    assert torch.equal(baseline, correction.angstrom)


class Batch(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def clone(self):
        return Batch({key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in self.items()})


def docking_batch(positions, pocket_shift=0.0, n_fixed=2):
    xyz = torch.as_tensor(np.array(positions), dtype=torch.float32)
    n = len(xyz)
    edge = torch.combinations(torch.arange(n), r=2).T.contiguous()
    edge_type = (edge[0] % 3 == 0).long()
    return Batch(
        node_type=torch.arange(n) % 3,
        node_pos=xyz,
        halfedge_type=edge_type,
        halfedge_index=edge,
        fixed_node=torch.ones(n, dtype=torch.bool),
        fixed_halfedge=torch.ones(len(edge_type), dtype=torch.bool),
        fixed_pos=torch.arange(n) < n_fixed,
        fixed_halfdist=torch.zeros(len(edge_type), dtype=torch.bool),
        node_type_batch=torch.zeros(n, dtype=torch.long),
        halfedge_type_batch=torch.zeros(len(edge_type), dtype=torch.long),
        pocket_atom_feature=torch.ones(2, 4),
        pocket_pos_batch=torch.zeros(2, dtype=torch.long),
        pocket_center=torch.zeros(1, 3),
        is_peptide=torch.zeros(1, dtype=torch.bool),
        pocket_pos=torch.tensor([[0.0, 0.2, 0.9], [1.0, -0.5, 0.2]]) + pocket_shift,
        pocket_knn_edge_index=torch.tensor([[0, 1], [1, 0]]),
    )


def predict_fixture(batch):
    p = batch["pocket_pos"][0]
    x = batch["pos_in"]
    f = batch["node_in"].float()
    e = batch["halfedge_in"].float()
    return {
        "pred_node": torch.stack((f + p[0], x[:, 0] - p[1], 2 * f - p[2]), -1),
        "pred_halfedge": torch.stack((e - p[2], -e + 2 * p[0]), -1),
        "pred_pos": 0.75 * x + p,
        "confidence_pos": torch.full_like(f, 0.5),
    }


@pytest.mark.parametrize("k", [4, 12])
def test_consensus_separate_predictions_permutation_and_shared_storage(k):
    bank = tuple(docking_batch([[0.1, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]], 1.3 * i - 3) for i in range(k))
    noisy = dict(
        node_in=bank[0].node_type.clone(), halfedge_in=bank[0].halfedge_type.clone(), pos_in=bank[0].node_pos.clone()
    )
    trace = []

    def net(batch):
        trace.append(tuple(batch[name].data_ptr() for name in noisy))
        return predict_fixture(batch)

    result = ReceptorConsensus(net, bank[0], bank, ensemble_size=k)(noisy)
    assert trace == [tuple(t.data_ptr() for t in noisy.values())] * k
    reverse = ReceptorConsensus(net, bank[0], bank[::-1], ensemble_size=k)(noisy)
    identical = ReceptorConsensus(net, bank[0], (bank[0],) * k, ensemble_size=k)(noisy)
    for key in PREDICTIONS:
        expected = torch.stack([predict_fixture(m | noisy)[key] for m in bank]).double().mean(0)
        torch.testing.assert_close(result[key].double(), expected, atol=4e-6, rtol=0)
        torch.testing.assert_close(result[key], reverse[key], atol=4e-6, rtol=0)
        torch.testing.assert_close(identical[key], predict_fixture(bank[0] | noisy)[key], atol=4e-6, rtol=0)


def test_dock_sdf_handoff_and_inverse_indexing(tmp_path):
    _, _, env = graph_panel(stereo=True)
    t = GeometryTargets.from_terminal(state_after(env, Append("chiral", 1), Close()).outcome, env.core_atom_maps)
    path = tmp_path / "pocket-reference.sdf"
    path.touch()
    marks = np.arange(t.mol.GetNumAtoms())[:, None] * np.array([1.0, 2.0, 3.0])

    def batch(settings, receptor, *, count):
        mol = Chem.SDMolSupplier(settings["data"]["input_ligand"], removeHs=False)[0]
        assert count == 1 and receptor == path and len(Chem.GetMolFrags(mol)) == 1
        assert Chem.MolToSmiles(mol) == Chem.MolToSmiles(t.mol)
        b = docking_batch(mol.GetConformer().GetPositions(), n_fixed=len(t.core))
        return b, {"num_node_types": 3, "num_edge_types": 2}, {}, None, mol

    def sample(batches, dims, noise, *, seed, task):
        assert seed == 17 and task == "dock"
        b = batches[0].clone()
        b.node_pos[~b.fixed_pos] = torch.tensor(
            marks[list(sorted(set(range(len(marks))) - set(t.core)))], dtype=torch.float32
        )
        return SimpleNamespace(batch=b)

    adapter = FixedGraphDocker(SimpleNamespace(batch=batch, sample=sample), (path,), path, (0.0, 0.0, 0.0), {}, {}, {})
    xyz = adapter(t, CORE_COORDS, 17)
    np.testing.assert_allclose(xyz[list(t.core)], CORE_COORDS, atol=1e-6, rtol=0)
    other = sorted(set(range(len(marks))) - set(t.core))
    np.testing.assert_array_equal(xyz[other], marks[other])


def test_single_view_runtime_rejects_unmatched_layout(tmp_path):
    def _unused(*args, **kwargs):
        raise AssertionError("Native loop must not run for an incompatible ensemble")

    runtime = PocketXMolRuntime(
        tmp_path, {"get_sample_noiser": _unused}, SimpleNamespace(noise={}), predict_fixture, torch.device("cpu")
    )
    batch = docking_batch([[0.0, 0.0, 0.0], [1.0, 0.1, 0.2], [2.0, 0.4, 0.6]])
    altered = batch.clone()
    altered["pocket_center"] += 1
    with pytest.raises(ValueError, match="pocket_center"):
        runtime.sample(
            (batch, batch, batch, altered), {"num_node_types": 3, "num_edge_types": 2}, {}, seed=45, task="dock"
        )


def test_native_decode_preserves_task_and_accounts_for_reconstruction_failure(tmp_path):
    class ReconstructionError(Exception):
        pass

    def reconstruct(info, *, in_mol):
        if info["task"] == "dock":
            assert in_mol is reference
            return Chem.Mol(in_mol)
        assert info["task"] == "sbdd"
        raise ReconstructionError()

    reference = Chem.MolFromSmiles("CC")
    api = {
        "seperate_outputs2": lambda *_, **_kwargs: ([{}, {}], [], {}),
        "reconstruct_from_generated_with_edges": reconstruct,
        "MolReconsError": ReconstructionError,
    }
    runtime = PocketXMolRuntime(tmp_path, api, SimpleNamespace(noise={}), predict_fixture, torch.device("cpu"))
    draw = PocketXMolDraw({"task": ["sbdd", "dock"]}, {}, {}, 1, 1)
    decoded = runtime.decode(draw, SimpleNamespace(decode_output=lambda **_: {}), reference)
    assert [entry.status for entry in decoded] == ["decoder_failure:ReconstructionError", "connected"]
    assert decoded[0].mol is None and Chem.MolToSmiles(decoded[1].mol) == "CC"
