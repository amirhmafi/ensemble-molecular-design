"""An offline, single-thread graph-to-pose example on freshly authored inputs."""

import argparse
import itertools
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from _demo_io import begin, pose_for_export, resources, write_json
from rdkit import Chem
from rdkit.Chem import AllChem

from ensemble_molecular_design.ddpm import GaussianDiffusion
from ensemble_molecular_design.denoiser import Denoiser
from ensemble_molecular_design.evaluation import StructuralScorer, evaluate_proposals
from ensemble_molecular_design.gflownet import Architecture, GraphScorer, OnlinePolicy, Optimization, train_gflownet
from ensemble_molecular_design.guidance import HarmonicBonds, PhysicalScore
from ensemble_molecular_design.inputs import (
    Pair,
    Receptor,
    ReceptorEnsemble,
    collate_pairs,
    encode_pocket,
    ligand_graph,
)
from ensemble_molecular_design.macrocycle import BuildingBlock, Core, LinkerEnvironment, Site, TerminalResult
from ensemble_molecular_design.pipeline import CoordinatePoseSampler, PhysicsGuidance, pose_proposals, sample_graphs
from ensemble_molecular_design.qc import GeometryTargets, evaluate_pose
from ensemble_molecular_design.refine import embed_aligned, refine_pose
from ensemble_molecular_design.rewards import evaluate_chemical
from ensemble_molecular_design.training import train_ddpm


def inputs(config: dict) -> tuple[LinkerEnvironment, np.ndarray, ReceptorEnsemble]:
    g = config["graph"]
    core = Core.from_reference(g["mapped_reference_smiles"], exits=tuple(g["exits"]))
    carbon = Site(6, 0, False)
    fragments = [
        BuildingBlock.from_smiles(k, s, mates=(carbon, carbon), annotations=("C-C", "C-C"))
        for k, s in sorted(g["blocks"].items())
    ]
    env = LinkerEnvironment(core, fragments, max_blocks=g["max_blocks"], ring_window=tuple(g["window"]))
    mol = Chem.AddHs(Chem.MolFromSmiles(g["mapped_reference_smiles"]))
    p = AllChem.ETKDGv3()
    p.randomSeed = config["seed"]["scaffold"]
    p.useRandomCoords = p.useMacrocycleTorsions = p.useMacrocycle14config = True
    p.numThreads = 1
    if (
        AllChem.EmbedMolecule(mol, p) < 0
        or AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=1000) != 0
    ):
        raise RuntimeError("Synthetic reference did not embed and converge")
    by_map = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    ref = mol.GetConformer().GetPositions()[[by_map[k] for k in env.core_atom_maps]]
    if len(ref) < 3 or np.linalg.matrix_rank(ref - ref.mean(0), tol=1e-6) < 2:
        raise RuntimeError("Require at least three noncollinear scaffold points")
    angles = np.arange(12) * np.pi / 6
    circle = 3.7 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(12)))
    frame = ref.mean(0) + circle
    ids = tuple(f"marker-{j:02}" for j in range(len(frame)))
    xyz = (frame + [0.0, 0.0, 3.5], frame + [0.23, -0.14, 4.1], frame + [-0.18, 0.21, 4.6])
    bank = ReceptorEnsemble(
        tuple(Receptor(f"synthetic-{i}", ids, (6,) * len(ids), x, tuple(range(len(ids)))) for i, x in enumerate(xyz))
    )
    return env, ref, bank


def distinct(rows: tuple[TerminalResult | None, ...]) -> list[TerminalResult]:
    return list({t.molecule_id: t for t in rows if t is not None}.values())


def targets(terminal: TerminalResult, env: LinkerEnvironment) -> GeometryTargets:
    return GeometryTargets.from_terminal(terminal, env.core_atom_maps)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("cpu.json"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    config = json.loads(args.config.read_text())
    seed, budget, d = config["seed"], config["budget"], config["ddpm"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    begin(args.out, "offline_graph_to_pose", config)
    start = perf_counter()
    stages = {}
    env, ref, bank = inputs(config)
    reference = bank.members[0]
    features = encode_pocket(
        [{"atomic_number": 6, "residue_name": "ALA", "atom_name": "CB", "backbone": False} for _ in reference.atom_ids]
    )
    fit = StructuralScorer(
        bank,
        env.core_atom_maps,
        ref,
        protocol="cpu-demo",
        phase="fit",
        seed=seed["training_structure"],
        attempts=budget["structure_attempts"],
    )
    scorer = GraphScorer(env, fit.reward)
    torch.manual_seed(seed["policy_initialization"])
    policy = OnlinePolicy(env, Architecture(32, 4, 2, 64), 0.0, config["graph"]["max_blocks"])
    p0 = next(policy.parameters()).detach().clone()
    options = Optimization(updates=budget["policy_updates"], batch_trajectories=budget["successes_per_update"])
    rows = train_gflownet(
        env,
        policy,
        scorer,
        seed=seed["policy_training"],
        settings=options,
        raw_budget_per_update=budget["raw_cap_per_update"],
    )
    if torch.equal(next(policy.parameters()), p0):
        raise RuntimeError("The demo must perform an actual policy update")
    stages["gflownet_seconds"] = perf_counter() - start

    tic = perf_counter()
    pool = distinct(
        sample_graphs(
            env, policy, scorer, count=budget["training_pair_graph_pool"], seed=seed["structure_training_bank"]
        )
    )
    pairs, pair_stats = [], Counter()
    training_ids = set()
    for g, r in itertools.product(pool[: budget["pair_graph_limit"]], bank.members[:2]):
        t = targets(g, env)
        s = seed["structure_training_bank"] + sum(map(ord, g.molecule_id + r.id))
        xyz, code = embed_aligned(t, ref, s)
        if xyz is None:
            pair_stats[code] += 1
            continue
        opt = refine_pose(xyz, t, r, ref)
        if opt.status == "nonfinite_objective" or not np.isfinite(opt.heavy).all():
            pair_stats["refinement_failed"] += 1
            continue
        row = evaluate_pose(opt.heavy, t, r, reference_core=ref)
        pair_stats["qc_pass" if row.passed else "qc_rejected"] += 1
        if not row.passed:
            continue
        pairs.append(
            Pair(
                ligand_graph(g.smiles),
                torch.tensor(opt.heavy, dtype=torch.float32),
                torch.tensor(r.pocket, dtype=torch.float32),
            )
        )
        training_ids.add(g.molecule_id)
    if len(pairs) < 2:
        raise RuntimeError("Too few synthetic poses passed QC for this example")
    scale = d["cartesian_scale_angstrom"]
    batches = [collate_pairs([pairs[i], pairs[(i + 1) % len(pairs)]], features, scale) for i in range(len(pairs))]
    torch.manual_seed(seed["ddpm_initialization"])
    model = Denoiser(hidden=32, edge_width=12, layers=2, pocket_neighbors=8)
    diffusion = GaussianDiffusion(d["diffusion_steps"], d["beta_start"], d["beta_end"])
    ddpm = train_ddpm(
        model,
        diffusion,
        itertools.cycle(batches),
        steps=d["updates"],
        seed=seed["ddpm_training"],
        learning_rate=d["learning_rate"],
    )
    model.eval()
    stages["pair_generation_and_ddpm_seconds"] = perf_counter() - tic

    tic = perf_counter()
    verification = StructuralScorer(
        bank,
        env.core_atom_maps,
        ref,
        protocol="cpu-demo",
        phase="independent",
        seed=seed["independent_structure"],
        attempts=budget["structure_attempts"],
    )
    sampled = sample_graphs(
        env,
        policy,
        GraphScorer(env, verification.reward),
        count=budget["independent_raw_proposals"],
        seed=seed["independent_policy"],
    )
    chemical, structural = [], []
    unique = distinct(sampled)
    for g in unique:
        cr = evaluate_chemical(g.smiles, g.atom_maps_in_smiles_order, env.core_atom_maps)
        chemical.append(
            {
                "id": g.molecule_id,
                "smiles": g.smiles,
                "status": cr.status,
                "reward": cr.reward,
                "conformation": cr.conformational,
                "accessibility": cr.accessibility,
                "qed": cr.qed,
                "ring": g.cycles.shortest_qualifying,
            }
        )
        sr = verification.score(g)
        structural.append(
            {
                "id": sr.identity,
                "passes": sr.passes,
                "reward": verification.reward(g),
                "attempts": [asdict(a) for a in sr.attempts],
            }
        )
    summary = asdict(evaluate_proposals(sampled, verification))
    first_poses = unique[: budget["pose_graph_limit"]]
    pocket = torch.tensor(reference.pocket, dtype=torch.float32)
    samplers = {
        "unguided": {},
        "guided": {},
        "bond_correction": {"projection_steps": d["late_steps"]},
        "anchored_partial": {"anchored_partial_step": d["late_steps"]},
    }
    pose_log, pose_summaries = [], {}
    examples = {}
    for mode, defaults in samplers.items():

        def pose(gt: GeometryTargets, rc: np.ndarray, draw_seed: int) -> np.ndarray:
            kwargs = dict(defaults)
            if mode == "guided":
                bonds = HarmonicBonds(
                    torch.as_tensor(gt.bonds),
                    torch.tensor(gt.bond_eq / 10, dtype=torch.float32),
                    torch.full((len(gt.bonds),), 1500.0),
                )
                score = PhysicalScore(
                    torch.tensor(gt.ligand_vdw[:, None] + reference.vdw[None, :], dtype=torch.float32),
                    0.30,
                    0.001,
                    2.0,
                    bonds,
                )
                kwargs["guidance"] = PhysicsGuidance(
                    score, d["guidance_strength"], d["late_steps"], d["guidance_cap_angstrom"]
                )
            sampler = CoordinatePoseSampler(
                model, diffusion, pocket, features, scale, projection_iterations=d["bond_corrections"], **kwargs
            )
            return sampler(gt, rc, draw_seed)

        trials = pose_proposals(
            first_poses,
            pose,
            core_atom_maps=env.core_atom_maps,
            reference_core=ref,
            evaluator=reference,
            seed=seed["pose"],
            phase="demo_pose",
            draws=1,
        )
        pose_summaries[mode] = dict(Counter(t.status for t in trials))
        for t in trials:
            pose_log.append(
                {
                    "mode": mode,
                    "id": t.terminal.molecule_id,
                    "status": t.status,
                    "seed": t.seed,
                    "qc": asdict(t.qc) if t.qc is not None else None,
                }
            )
            if t.xyz_angstrom is not None and np.isfinite(t.xyz_angstrom).all():
                examples.setdefault(t.status, (f"coordinate_{mode}_{t.status}", t.terminal.smiles, t.xyz_angstrom))
    if not first_poses:
        raise RuntimeError("Independent sampling produced no valid graph for pose integration")
    g = first_poses[0]
    tg = targets(g, env)
    xyz, status = embed_aligned(tg, ref, seed["pose"])
    if xyz is None:
        raise RuntimeError(f"Control pose could not be constructed: {status}")
    opt = refine_pose(xyz, tg, reference, ref)
    positive = evaluate_pose(opt.heavy, tg, reference, reference_core=ref)
    translated = opt.heavy + [50.0, 0.0, 0.0]
    negative = evaluate_pose(translated, tg, reference, reference_core=ref)
    if negative.passed or "pocket_contact" not in negative.failures:
        raise RuntimeError("Intentional out-of-pocket QC example was not rejected")
    with Chem.SDWriter(str(args.out / "representatives.sdf")) as writer:
        writer.write(
            pose_for_export(g.smiles, opt.heavy, "conventional_control", "pass" if positive.passed else "qc_rejected")
        )
        writer.write(pose_for_export(g.smiles, translated, "translated_negative_control", "qc_rejected"))
        for status, (label, smi, xyz) in examples.items():
            writer.write(pose_for_export(smi, xyz, label, status))
    stages["verification_and_pose_seconds"] = perf_counter() - tic

    first, xyz = batches[0]
    history = [
        {
            "attempted": r["attempted"],
            "scored": r["scored"],
            "tb_loss": r["tb_loss"],
            "log_z": r["log_z_eff_after"],
            "failure_estimate": r["unconditional_failure_estimate_ips"],
        }
        for r in rows
    ]
    write_json(
        args.out / "results.json",
        {
            "scaffold_anchors": len(ref),
            "pocket_markers": len(reference.atom_ids),
            "ensemble_members": len(bank.members),
            "gflownet": history,
            "training_pairs": {"attempts": dict(pair_stats), "passed": len(pairs), "unique_graphs": len(training_ids)},
            "ddpm": {
                "updates": len(ddpm),
                "first_loss": ddpm[0].loss,
                "last_loss": ddpm[-1].loss,
                "first_batch_shape": {
                    "ligand": list(xyz.shape),
                    "ligand_features": list(first.ligand_features.shape),
                    "bonds": list(first.bonds.shape),
                    "pocket": list(first.pocket_angstrom.shape),
                    "pocket_features": list(first.pocket_features.shape),
                },
            },
            "independent": summary
            | {
                "graphs_outside_ddpm_training_pool": sum(g.molecule_id not in training_ids for g in unique),
                "identities": [t.molecule_id if t else None for t in sampled],
            },
            "chemical": chemical,
            "structural": structural,
            "pose_mode_counts": pose_summaries,
            "poses": pose_log,
            "controls": {"conventional": asdict(positive), "translated_rejection": asdict(negative)},
        },
    )
    write_json(
        args.out / "runtime.json", {"wall_seconds": perf_counter() - start, "stage_times": stages, **resources()}
    )
    print(json.dumps({"independent": summary, "pose_modes": pose_summaries, "training_pairs": len(pairs)}, indent=2))


if __name__ == "__main__":
    main()
