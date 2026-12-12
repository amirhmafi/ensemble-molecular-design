"""Extraction smoke tests on new synthetic inputs; not scientific parity tests."""

import numpy as np
import pytest
import torch

from ensemble_molecular_design.consensus import PREDICTIONS, SHARED_LAYOUT, ReceptorConsensus
from ensemble_molecular_design.ddpm import GaussianDiffusion
from ensemble_molecular_design.denoiser import Denoiser
from ensemble_molecular_design.evaluation import StructuralScorer, compare_proposals, receptor_schedule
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
from ensemble_molecular_design.macrocycle import Append, BuildingBlock, Close, Core, LinkerEnvironment, Site
from ensemble_molecular_design.pipeline import CoordinatePoseSampler, pose_proposals, sample_graphs
from ensemble_molecular_design.pocketxmol import _anchored_graph
from ensemble_molecular_design.qc import GeometryTargets, evaluate_pose
from ensemble_molecular_design.refine import embed_aligned
from ensemble_molecular_design.reverse import ExactReverseIndex
from ensemble_molecular_design.rewards import evaluate_chemical
from ensemble_molecular_design.training import train_ddpm


@pytest.fixture
def environment():
    core = Core.from_reference("[CH2:1]1[CH2:2][CH2:3]CCCCCCCCC1", exits=(3, 1))
    carbon = Site(6, 0, False)
    block = BuildingBlock.from_smiles("chain", "[*:1]CCC[*:2]", mates=(carbon, carbon), annotations=("C-C", "C-C"))
    return LinkerEnvironment(core, (block,), max_blocks=3)


def closed(environment):
    state = environment.initial()
    for action in (Append("chain", 0), Append("chain", 1), Append("chain", 0), Close()):
        state = environment.step(state, action)
    assert state.status == "terminal"
    return state


@pytest.fixture
def core_reference():
    return np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0]])


@pytest.fixture
def ensemble():
    xyz = np.array([[3.0, 1.0, 3.0], [3.0, 0.0, 4.0], [0.0, 2.0, 4.0]])
    return ReceptorEnsemble(tuple(Receptor(str(i), ("a", "b", "c"), (6, 7, 8), xyz + i, (0, 1, 2)) for i in range(2)))


def test_exact_reverse_and_policy_update(environment):
    state = closed(environment)
    result = ExactReverseIndex(environment).parents(state.outcome.smiles, max_work=100_000, max_seconds=3)
    assert result.status == "exact" and len(result.histories) == 8
    scorer = GraphScorer(
        environment,
        lambda t: (
            evaluate_chemical(
                t.smiles,
                t.atom_maps_in_smiles_order,
                environment.core_atom_maps,
            ).reward
        ),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        policy = OnlinePolicy(environment, Architecture(16, 4, 1, 32), 0.0, 3)
    records = train_gflownet(
        environment,
        policy,
        scorer,
        seed=23,
        settings=Optimization(updates=1, batch_trajectories=2),
        raw_budget_per_update=2,
    )
    assert records[0]["scored"] == 2 and np.isfinite(records[0]["tb_loss"])
    assert records[0]["log_z_eff_after"] != records[0]["log_z_eff_before"]
    graphs = sample_graphs(environment, policy, scorer, count=2, seed=11)
    assert graphs[0].smiles == graphs[1].smiles == state.outcome.smiles
    assert graphs[0].atom_maps_in_smiles_order == graphs[1].atom_maps_in_smiles_order


def test_matched_structure_scoring_preserves_draws(environment, core_reference, ensemble):
    terminal = closed(environment).outcome
    scorer = StructuralScorer(
        ensemble, environment.core_atom_maps, core_reference, protocol="test", phase="verify", seed=31, attempts=2
    )
    a = scorer.score(terminal)
    assert scorer.score(terminal) is a and len(a.attempts) == 2
    assert all(t.qc is not None for t in a.attempts)
    matched = compare_proposals({"left": [terminal, None], "right": [terminal, terminal]}, scorer)
    assert matched["left"].proposals == matched["right"].proposals == 2
    assert matched["right"].distinct_valid_graphs == 1 and matched["right"].structural_attempts == 2
    assert receptor_schedule(ensemble, np.array([0.1, 0.2, 0.95])) == (
        ensemble.members[0],
        ensemble.members[0],
        ensemble.members[1],
    )


def test_actual_coordinate_model_training_and_pose_handoff(environment, core_reference, ensemble):
    terminal = closed(environment).outcome
    targets = GeometryTargets.from_terminal(terminal, environment.core_atom_maps)
    start, _ = embed_aligned(targets, core_reference, 103)
    assert start is not None
    receptor = ensemble.members[0]
    pocket = torch.tensor(receptor.pocket, dtype=torch.float32)
    feats = encode_pocket(
        [
            {"atomic_number": z, "residue_name": "ALA", "atom_name": name, "backbone": True}
            for z, name in zip((6, 7, 8), ("CA", "N", "O"), strict=True)
        ]
    )
    condition, xyz = collate_pairs([Pair(ligand_graph(terminal.smiles), torch.from_numpy(start), pocket)], feats, 4.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = Denoiser(hidden=16, edge_width=8, layers=2, pocket_neighbors=3)
    diffusion = GaussianDiffusion(steps=3, beta_start=0.01, beta_end=0.1)
    updates = train_ddpm(model, diffusion, [(condition, xyz)], steps=1, seed=13, learning_rate=0.001)
    assert updates[0].loss > 0 and updates[0].gradient_norm > 0
    sampler = CoordinatePoseSampler(model.eval(), diffusion, pocket, feats, 4.0, anchored_partial_step=2)
    rows = pose_proposals(
        [terminal, None, terminal],
        sampler,
        core_atom_maps=environment.core_atom_maps,
        reference_core=core_reference,
        evaluator=receptor,
        seed=9,
        phase="test",
        draws=1,
    )
    assert [p.proposal_index for p in rows] == [0, 1, 2]
    assert rows[1].status == "construction_failed"
    assert rows[0].xyz_angstrom is not None and rows[0].qc is not None
    assert rows[0].seed == rows[2].seed
    np.testing.assert_array_equal(rows[0].xyz_angstrom, rows[2].xyz_angstrom)
    anchored_start, _ = embed_aligned(targets, core_reference, rows[0].seed)
    assert anchored_start is not None
    np.testing.assert_array_equal(rows[0].xyz_angstrom[list(targets.core)], anchored_start[list(targets.core)])
    qc = evaluate_pose(rows[0].xyz_angstrom + 40.0, targets, receptor, reference_core=core_reference)
    assert {"core_rmsd", "pocket_contact"} <= set(qc.failures)

    terms = HarmonicBonds(
        torch.as_tensor(targets.bonds),
        torch.tensor(targets.bond_eq / 10, dtype=torch.float32),
        torch.full((len(targets.bonds),), 1000.0),
    )
    radii = torch.tensor(targets.ligand_vdw[:, None] + receptor.vdw[None, :], dtype=torch.float32)
    guided, shifts = sample_guided_ddpm(
        diffusion,
        model,
        condition,
        score=PhysicalScore(radii, 0.35, 1e-4, 1.0, terms),
        rng=torch.Generator().manual_seed(14),
        strength=1.0,
        max_t=2,
        cap_angstrom=0.05,
    )
    assert guided.shape == xyz.shape and torch.isfinite(guided).all()
    assert shifts.shape == (2, 1, 2) and torch.isfinite(shifts).all()


def test_consensus_reuses_noise_and_preserves_the_anchored_input(environment, core_reference):
    layout = dict.fromkeys(SHARED_LAYOUT, torch.zeros(1))
    layout.update(pocket_pos=torch.zeros((1, 3)), pocket_knn_edge_index=torch.zeros((2, 1), dtype=torch.long))
    noisy = {"node_in": torch.tensor([1]), "halfedge_in": torch.tensor([2]), "pos_in": torch.ones(1, 3)}
    seen = []

    def model(batch):
        seen.append(batch["pos_in"])
        v = batch["pocket_pos"][0, 0]
        return {key: noisy["pos_in"] + v for key in PREDICTIONS}

    bank = tuple(layout | {"pocket_pos": torch.full((1, 3), float(i))} for i in range(4))
    consensus = ReceptorConsensus(model, layout, bank)
    pred = consensus(noisy)
    assert all(x is noisy["pos_in"] for x in seen) and len(seen) == 4
    torch.testing.assert_close(pred["pred_pos"], torch.full((1, 3), 2.5))

    targets = GeometryTargets.from_terminal(closed(environment).outcome, environment.core_atom_maps)
    mol, order = _anchored_graph(targets, core_reference)
    np.testing.assert_array_equal(mol.GetConformer().GetPositions()[: len(core_reference)], core_reference)
    assert order[: len(core_reference)] == targets.core
