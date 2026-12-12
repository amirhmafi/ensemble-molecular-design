"""A bounded local demonstration of the pinned pretrained native PocketXMol model."""

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from _demo_io import begin, pose_for_export, resources, write_json
from _public_inputs import PublicInputs, prepare
from rdkit import Chem

from ensemble_molecular_design.pocketxmol import (
    CHECKPOINT_SHA256,
    CONFIG_SHA256,
    SOURCE_REVISION,
    DecodedMolecule,
    FixedGraphDocker,
    PocketXMolRuntime,
    _sample_rng,
)
from ensemble_molecular_design.qc import evaluate_pose, geometry_targets


def native_level() -> dict:
    return {
        "name": "advance",
        "min": 0.0,
        "max": 1.0,
        "step2level": {"scale_start": 0.99999, "scale_end": 0.00001, "width": 3},
    }


def generation_settings(config: dict, x: PublicInputs) -> dict:
    return {
        "data": {
            "input_ligand": str(x.ligand_path.resolve()),
            "is_pep": False,
            "pocket_args": {
                "ref_ligand_path": str(x.ligand_path.resolve()),
                "radius": config["native_radius_angstrom"],
            },
            "pocmol_args": {"pdbid": config["reference_accession"], "data_id": "public-sbdd"},
        },
        "transforms": {"featurizer_pocket": {"center": x.origin.tolist()}},
        "task": {"name": "sbdd", "transform": {"name": "sbdd"}},
        "noise": {"name": "sbdd", "num_steps": config["steps"], "prior": "from_train", "level": native_level()},
    }


def check_native_batch(batch, x: PublicInputs, expected: np.ndarray, samples: int, tol: float) -> None:
    for i in range(samples):
        crop = batch.pocket_pos[batch.pocket_pos_batch == i] + batch.pocket_center[i]
        coords = crop.detach().cpu().numpy()
        if coords.shape != expected.shape or not np.allclose(coords, expected, atol=tol, rtol=0):
            raise RuntimeError("Native pocket inputs fail public atom-order or frame verification")
        if tuple(batch.node_type[batch.node_type_batch == i].shape) != (x.target.mol.GetNumAtoms(),):
            raise RuntimeError("Unexpected native ligand layout")


def measured(model, run, k: int, steps: int) -> tuple:
    calls = []

    def examine(_model, args):
        (batch,) = args
        keys = ("node_in", "halfedge_in", "pos_in")
        calls.append(tuple((batch[key].data_ptr(), batch[key]._version, tuple(batch[key].shape)) for key in keys))

    handle = model.register_forward_pre_hook(examine)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = perf_counter()
    try:
        result = run()
        torch.cuda.synchronize()
    finally:
        handle.remove()
    if len(calls) != k * steps:
        raise RuntimeError("Measured pretrained forwards do not equal K times native updates")
    if any(len(set(calls[i : i + k])) != 1 for i in range(0, len(calls), k)):
        raise RuntimeError("Member forwards did not share the same noisy graph and positions")
    return result, {
        "model_forwards": len(calls),
        "shared_noisy_state_each_step": True,
        "noisy_tensor_shapes": dict(zip(("node", "halfedge", "xyz"), [item[2] for item in calls[0]], strict=True)),
        "sampling_seconds": perf_counter() - tic,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def canonical_pose(mol: Chem.Mol) -> tuple[str, np.ndarray]:
    if mol.GetNumConformers() != 1:
        raise ValueError("Expected one decoded pose")
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    order = json.loads(mol.GetProp("_smilesAtomOutputOrder"))
    return smiles, mol.GetConformer().GetPositions()[order]


def assess(decoded: list[DecodedMolecule], x: PublicInputs, arm: str, examples: dict) -> tuple[list[dict], dict]:
    results = []
    for i, entry in enumerate(decoded):
        row = {"draw": i, "decode": entry.status, "smiles": None, "qc": None}
        if entry.mol is None:
            row["outcome"] = "decode_failed"
        elif entry.status != "connected":
            row["outcome"] = "disconnected"
        else:
            try:
                smiles, xyz = canonical_pose(entry.mol)
                row["smiles"] = smiles
                t = geometry_targets(smiles)
                qc = evaluate_pose(xyz, t, x.evaluator)
            except (ValueError, RuntimeError) as exc:
                row["outcome"] = f"unsupported_geometry:{type(exc).__name__}"
            else:
                status = "qc_pass" if qc.passed else "qc_rejected"
                row |= {"outcome": status, "qc": asdict(qc)}
                if np.isfinite(xyz).all():
                    examples.setdefault(f"generation_{status}", (smiles, xyz, f"{arm}_{i}", status))
        results.append(row)
    valid = {r["smiles"] for r in results if r["decode"] == "connected" and r["smiles"] is not None}
    feasible = {r["smiles"] for r in results if r["outcome"] == "qc_pass"}
    return results, {
        "raw": len(results),
        "outcomes": dict(Counter(r["outcome"] for r in results)),
        "connected_distinct": len(valid),
        "qc_pass_distinct": len(feasible),
    }


def same_static(a, b, config: dict) -> dict:
    metrics = {}
    for k in ("pred_node", "pred_halfedge", "pred_pos"):
        delta = float((a.outputs[k] - b.outputs[k]).abs().max())
        tol = config["repeat_coordinate_tolerance_angstrom"] if k == "pred_pos" else config["repeat_logits_tolerance"]
        metrics[k] = {"maximum_absolute_difference": delta, "tolerance": tol, "passed": delta <= tol}
    for k in ("node", "halfedge", "pos"):
        left, right = a.trace["out"][k], b.trace["out"][k]
        delta = float(np.max(np.abs(left - right)))
        tol = config["repeat_coordinate_tolerance_angstrom"] if k == "pos" else 0.0
        metrics[f"every_updated_{k}"] = {"maximum_absolute_difference": delta, "tolerance": tol, "passed": delta <= tol}
    return metrics


class DockReceipt:
    def __init__(self, runtime: PocketXMolRuntime, x: PublicInputs, config: dict):
        self.runtime, self.x, self.config = runtime, x, config
        self.draw = None
        self.decoder = self.input_mol = None

    def batch(self, settings, receptor, *, count):
        row = self.runtime.batch(settings, receptor, count=count)
        check_native_batch(
            row[0],
            self.x,
            self.x.pocket_angstrom[0],
            count,
            self.config["native_preprocessed_coord_tolerance_angstrom"],
        )
        self.decoder, self.input_mol = row[-2:]
        if Chem.MolToSmiles(self.input_mol) != self.x.target.smiles:
            raise RuntimeError("Native docking preprocessing changed the public graph")
        return row

    def sample(self, batches, dims, noise, *, seed, task):
        self.draw = self.runtime.sample(batches, dims, noise, seed=seed, task=task)
        return self.draw


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("pocketxmol_public.json"))
    cli.add_argument("--public-assets", type=Path, required=True)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--train-config", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    config = json.loads(args.config.read_text())
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if (
        torch.cuda.device_count() != 1
        or "RTX 5090" not in torch.cuda.get_device_name(0)
        or torch.version.cuda != "12.8"
    ):
        raise RuntimeError("Select one local RTX 5090 and the isolated CUDA 12.8 runtime")
    root = args.upstream.resolve(strict=True)
    default = root / "data/trained_models/pxm"
    begin(
        args.out,
        "public_pretrained_pocketxmol",
        config
        | {
            "upstream_revision": SOURCE_REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "train_config_sha256": CONFIG_SHA256,
        },
    )
    started = perf_counter()
    x = prepare(config, args.public_assets, args.out / "inputs")
    runtime = PocketXMolRuntime.load(
        root,
        args.checkpoint or default / "checkpoints/pocketxmol.ckpt",
        args.train_config or default / "train_config/train.yml",
        device="cuda:0",
    )
    ligand_elements = {a.GetAtomicNum() for a in x.target.mol.GetAtoms()}
    vocabulary = set(runtime.train_config.transforms.featurizer.chem.atomic_numbers)
    if not ligand_elements <= vocabulary:
        raise ValueError("The public reference uses an unsupported ligand element")
    count, steps = config["draws_per_generation_arm"], config["steps"]
    settings = generation_settings(config, x)
    native = []
    for path, xyz in zip(x.paths, x.pocket_angstrom, strict=True):
        with _sample_rng(config["generation_seed"], runtime.device):
            row = runtime.batch(settings, path, count=count)
        batch = row[0]
        check_native_batch(batch, x, xyz, count, config["native_preprocessed_coord_tolerance_angstrom"])
        if batch.fixed_node.any() or batch.fixed_halfedge.any() or batch.fixed_pos.any():
            raise RuntimeError("Expected native full-prior SBDD with no fixed ligand entries")
        native.append(row)
    start, dims, noise, decoder, _ = native[0]
    other = native[1][0]
    if native[1][1:3] != (dims, noise):
        raise RuntimeError("Native dimensions or noise settings differ across the aligned public members")

    examples, stats, outputs, records = {}, {}, {}, {}
    arms = (("single", (start,)), ("repeat_static", (start,) * 4), ("two_public_members", (start, other, start, other)))
    for name, batches in arms:
        draw, receipt = measured(
            runtime.model,
            lambda: runtime.sample(batches, dims, noise, seed=config["generation_seed"], task="sbdd"),
            len(batches),
            steps,
        )
        outputs[name] = draw
        records[name], tally = assess(runtime.decode(draw, decoder), x, name, examples)
        if tally["raw"] != count:
            raise RuntimeError("Native decoder did not account for all requested slots")
        stats[name] = (
            receipt
            | tally
            | {
                "k_slots": len(batches),
                "native_reverse_updates": draw.updates,
                "molecule_forwards": draw.network_forwards * count,
            }
        )
        print(f"{name}: {tally}", flush=True)
    parity = same_static(outputs["single"], outputs["repeat_static"], config)
    parity["decoded_records_match"] = {
        "passed": [(r["decode"], r["smiles"]) for r in records["single"]]
        == [(r["decode"], r["smiles"]) for r in records["repeat_static"]],
    }
    write_json(args.out / "repeated_static.json", parity)
    if not all(row["passed"] for row in parity.values()):
        raise RuntimeError("Repeated-static qualification failed; see repeated_static.json")

    wrapper = DockReceipt(runtime, x, config)
    dock = FixedGraphDocker(
        wrapper,
        (x.paths[0],),
        x.ligand_path,
        tuple(x.origin),
        {"radius": config["native_radius_angstrom"]},
        {"free": 1, "flexible": 0},
        {"num_steps": steps, "prior": "from_train", "level": native_level()},
    )
    with _sample_rng(config["docking_seed"], runtime.device):
        xyz, dock_metrics = measured(
            runtime.model, lambda: dock(x.target, x.core_angstrom, config["docking_seed"]), 1, steps
        )
    (native_docked,) = runtime.decode(wrapper.draw, wrapper.decoder, wrapper.input_mol)
    exact_graph = native_docked.mol is not None and Chem.MolToSmiles(native_docked.mol) == x.target.smiles
    verdict = evaluate_pose(xyz, x.target, x.evaluator, reference_core=x.core_angstrom)
    anchor = xyz[list(x.target.core)] - x.core_angstrom
    label = "qc_pass" if verdict.passed else "qc_rejected"
    examples["fixed_graph_docking"] = (x.target.smiles, xyz, "fixed_graph_docking", label)
    fixed = dock_metrics | {
        "raw": 1,
        "native_reverse_updates": wrapper.draw.updates,
        "native_decode": native_docked.status,
        "native_exact_graph": exact_graph,
        "anchor_rmsd_angstrom": float(np.sqrt(np.square(anchor).sum(1).mean())),
        "maximum_anchor_displacement_angstrom": float(np.linalg.norm(anchor, axis=1).max()),
        "qc": asdict(verdict),
        "outcome": label,
    }
    with Chem.SDWriter(str(args.out / "representatives.sdf")) as ss:
        for smi, xyz, name, label in examples.values():
            ss.write(pose_for_export(smi, xyz, name, label))
    write_json(
        args.out / "results.json",
        {
            "scope": "public functional demo, not a scientific comparison",
            "arms": stats,
            "fixed_graph": fixed,
            "per_proposal": records,
            "repeat_static": parity,
            "public_preparation": x.receipt,
        },
    )
    write_json(
        args.out / "runtime.json",
        {
            **resources(),
            "device": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "wall_seconds": perf_counter() - started,
            "peak_gpu_allocated_mib": max(row["peak_gpu_allocated_mib"] for row in (*stats.values(), fixed)),
            "peak_gpu_reserved_mib": max(row["peak_gpu_reserved_mib"] for row in (*stats.values(), fixed)),
        },
    )
    print(
        f"fixed graph: native exact identity={exact_graph}, {fixed['outcome']}, anchor RMSD={fixed['anchor_rmsd_angstrom']:.6g} Å"
    )
    if not exact_graph:
        raise RuntimeError("Native docking decoded output does not match the fixed public graph")


if __name__ == "__main__":
    main()
