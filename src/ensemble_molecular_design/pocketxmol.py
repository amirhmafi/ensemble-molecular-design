"""Optional adapter for an externally installed, frozen PocketXMol model."""

import argparse
import importlib
import pickle
import random
import runpy
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from hashlib import file_digest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
import torch
from rdkit import Chem

from .consensus import FixedStateGuard, ReceptorConsensus
from .qc import GeometryTargets

SOURCE_REVISION = "65488cf635c856101dbe703ac97e2f10f58e005c"
CHECKPOINT_SHA256 = "76d918122e598a3c53c77727898659f059d217e680834b7d223b0205c2715c3a"
CONFIG_SHA256 = "7225ef261d7bf20afeec6b41760a7dda8608110a37cb3361395ab49c49a0963d"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _legacy_rdkit() -> None:
    try:
        importlib.import_module("rdkit.six")
    except ModuleNotFoundError as error:
        if error.name != "rdkit.six":
            raise
        six, moves = ModuleType("rdkit.six"), ModuleType("rdkit.six.moves")
        six.iteritems = lambda record: iter(record.items())
        moves.cPickle = pickle
        six.moves = moves
        sys.modules.update({"rdkit.six": six, "rdkit.six.moves": moves})


@contextmanager
def _source_path(root: Path):
    old = sys.path[:]
    try:
        sys.path.insert(0, str(root))
        yield
    finally:
        sys.path[:] = old


@contextmanager
def _sample_rng(seed: int, device: torch.device):
    if not 0 <= seed < 2**32:
        raise ValueError("PocketXMol seed must be an unsigned 32-bit integer")
    cpu, numpy_state = random.getstate(), np.random.get_state()
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(cpu)
        np.random.set_state(numpy_state)


@dataclass(frozen=True)
class PocketXMolRuntime:
    root: Path
    api: dict
    train_config: object
    model: torch.nn.Module
    device: torch.device

    @classmethod
    def load(
        cls,
        checkout: Path,
        checkpoint: Path,
        train_config: Path,
        *,
        device: str,
    ) -> "PocketXMolRuntime":
        """Use a trusted checkout and the checksummed public config and weights; never fetch assets."""
        root = Path(checkout).resolve(strict=True)
        if _sha256(Path(checkpoint)) != CHECKPOINT_SHA256 or _sha256(Path(train_config)) != CONFIG_SHA256:
            raise ValueError("PocketXMol public checkpoint or training config checksum does not match")
        revision = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=root, text=True)
        tracked = subprocess.run(["git", "--no-optional-locks", "diff", "--quiet", "HEAD", "--"], cwd=root, check=False)
        if revision.strip() != SOURCE_REVISION or tracked.returncode:
            raise ValueError("Expected the pinned upstream revision without tracked changes")
        for namespace in ("models", "scripts", "process", "utils"):
            module = sys.modules.get(namespace)
            if module is not None:
                path = tuple(getattr(module, "__path__", ())) or (getattr(module, "__file__", "."),)
                if not all(p and Path(p).resolve().is_relative_to(root) for p in path):
                    raise RuntimeError("Use the isolated PocketXMol interpreter without conflicting imports")
        target = torch.device(device)
        with _source_path(root):
            _legacy_rdkit()
            api = runpy.run_path(str(root / "scripts/sample_use.py"))
            train = api["make_config"](str(Path(train_config).resolve()))
            dims = api["DataModule"](train).get_in_dims()
            model = api["PMAsymDenoiser"](config=train.model, **dims).to(target).eval().requires_grad_(False)
            allowed = [argparse.Namespace, api["EasyDict"]]
            recognized = {f"{obj.__module__}.{obj.__qualname__}" for obj in allowed}
            if set(torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)) - recognized:
                raise ValueError("Unexpected objects in the pretrained checkpoint")
            with torch.serialization.safe_globals(allowed):
                data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(
                {k[6:]: v for k, v in data["state_dict"].items() if k.startswith("model.")}, strict=True
            )
        return cls(root, api, train, model, target)

    def batch(
        self,
        settings: dict,
        receptor: Path,
        *,
        count: int,
    ) -> tuple:
        """Invoke upstream preprocessing and preserve its ligand and pocket atom layout."""
        if count < 1:
            raise ValueError("PocketXMol batch size must be positive")
        with _source_path(self.root):
            conf = self.api["EasyDict"](deepcopy(settings))
            conf.data.protein_path = str(Path(receptor).resolve(strict=True))
            train = deepcopy(self.train_config)
            for key in conf.transforms:
                if key not in train.transforms:
                    raise ValueError(f"Unrecognized PocketXMol transform: {key}")
                train.transforms[key].update(conf.transforms[key])
            module = self.api["DataModule"](train)
            featurizers = module.get_featurizers()
            transforms = featurizers + [self.api["get_transforms"](conf.task.transform, mode="use")]
            data, _, input_mol = self.api["get_input_data"](**conf.data)
            dataset = self.api["UseDataset"](
                data, n=count, task=conf.task.name, transforms=self.api["Compose"](transforms)
            )
            follow = list(chain.from_iterable(getattr(t, "follow_batch", []) for t in transforms))
            exclude = list(chain.from_iterable(getattr(t, "exclude_keys", []) for t in transforms))
            loader = self.api["DataLoader"](
                dataset, count, shuffle=False, num_workers=0, follow_batch=follow, exclude_keys=exclude
            )
            batch = next(iter(loader)).to(self.device)
            if (
                batch.pocket_pos.ndim != 2
                or batch.pocket_pos.shape[1] != 3
                or not torch.isfinite(batch.pocket_pos).all()
            ):
                raise ValueError("Upstream pocket coordinates must be finite [atom, xyz]")
            decoder = next((f for f in featurizers if hasattr(f, "decode_output")), None)
            return batch, module.get_in_dims(), conf.noise, decoder, input_mol

    def sample(
        self,
        batches: tuple,
        dims: dict,
        noise,
        *,
        seed: int,
        task: str,
        verify_halfdist: bool = False,
    ) -> "PocketXMolDraw":
        if len(batches) not in (1, 4, 12) or task not in ("maskfill", "dock", "sbdd"):
            raise ValueError("Expected 1, 4 or 12 aligned views and a non-autoregressive native task")
        first = batches[0]
        state = first.clone()
        model = (
            self.model
            if len(batches) == 1
            else ReceptorConsensus(
                self.model,
                dict(first),
                tuple(map(dict, batches)),
                ensemble_size=len(batches),
            )
        )
        with _source_path(self.root), _sample_rng(seed, self.device):
            noiser = self.api["get_sample_noiser"](
                noise,
                dims["num_node_types"],
                dims["num_edge_types"],
                mode="sample",
                device=str(self.device),
                ref_config=self.train_config.noise,
            )
            guard = FixedStateGuard(noiser, state, verify_halfdist=verify_halfdist)
            final, outputs, trace = self.api["sample_loop3"](
                state, model, guard, str(self.device), is_ar=task, off_tqdm=True
            )
        if guard.noising_calls != noiser.num_steps or guard.update_calls != noiser.num_steps:
            raise RuntimeError("Expected one native update per reverse step")
        calls = noiser.num_steps
        if isinstance(model, ReceptorConsensus):
            calls = model.diagnostics()["network_calls"]
        if calls != len(batches) * noiser.num_steps:
            raise RuntimeError("Mismatched ensemble forward budget")
        return PocketXMolDraw(final, outputs, trace, noiser.num_steps, calls)

    def generate(
        self,
        settings: dict,
        receptors: tuple[Path, ...],
        *,
        count: int,
        seed: int,
        task: str,
        verify_halfdist: bool = False,
    ) -> tuple["PocketXMolDraw", list["DecodedMolecule"]]:
        """Run native linking or de novo sampling with explicit, aligned receptor inputs."""
        if len(receptors) not in (1, 4, 12) or task not in ("maskfill", "sbdd"):
            raise ValueError("Expected 1, 4 or 12 supplied views and a native generation task")
        if "center" not in settings.get("transforms", {}).get("featurizer_pocket", {}):
            raise ValueError("Specify a common pocket origin explicitly")
        rows = [self.batch(settings, r, count=count) for r in receptors]
        _, dims, noise, decoder, input_mol = rows[0]
        if any(d != dims or n != noise for _, d, n, _, _ in rows):
            raise ValueError("PocketXMol member dimensions or schedules disagree")
        draw = self.sample(
            tuple(row[0] for row in rows), dims, noise, seed=seed, task=task, verify_halfdist=verify_halfdist
        )
        return draw, self.decode(draw, decoder, input_mol)

    def decode(self, draw: "PocketXMolDraw", decoder, input_mol=None) -> list["DecodedMolecule"]:
        if decoder is None:
            raise ValueError("Native chemical decoder was not present in the task featurizer")
        with _source_path(self.root):
            generated, _, _ = self.api["seperate_outputs2"](draw.batch, draw.outputs, draw.trace, off_tqdm=True)
            tasks = draw.batch["task"]
            if len(tasks) != len(generated):
                raise ValueError("Native reconstruction requires one task label per decoded proposal")
            results = []
            failed_reconstruction = self.api["MolReconsError"]
            for row, task in zip(generated, tasks, strict=True):
                try:
                    info = decoder.decode_output(**row) | {"task": task}
                    mol = self.api["reconstruct_from_generated_with_edges"](info, in_mol=input_mol)
                    if mol is None or not mol.GetNumAtoms():
                        results.append(DecodedMolecule(None, "empty_reconstruction"))
                    else:
                        status = "connected" if len(Chem.GetMolFrags(mol)) == 1 else "disconnected"
                        results.append(DecodedMolecule(mol, status))
                except (ValueError, RuntimeError, failed_reconstruction) as exc:
                    results.append(DecodedMolecule(None, f"decoder_failure:{type(exc).__name__}"))
        return results


@dataclass(frozen=True)
class PocketXMolDraw:
    batch: object
    outputs: dict
    trace: dict
    updates: int
    network_forwards: int


@dataclass(frozen=True)
class DecodedMolecule:
    mol: Chem.Mol | None
    status: str


def _with_coords(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    mol.RemoveAllConformers()
    conformer = Chem.Conformer(len(xyz))
    for i, row in enumerate(xyz):
        conformer.SetAtomPosition(i, row.tolist())
    conformer.Set3D(True)
    mol.AddConformer(conformer, assignId=True)
    return mol


def _anchored_graph(targets: GeometryTargets, reference: np.ndarray) -> tuple[Chem.Mol, tuple[int, ...]]:
    reference = np.asarray(reference, dtype=float)
    if not targets.core or reference.shape != (len(targets.core), 3) or not np.isfinite(reference).all():
        raise ValueError("Fixed-graph docking requires ordered core positions")
    molecule = targets.mol
    core = set(targets.core)
    rest = tuple(i for i in range(molecule.GetNumAtoms()) if i not in core)
    order = (*targets.core, *rest)
    reindex = {old: new for new, old in enumerate(order)}
    anchors = sorted({reindex[i] for e in targets.junction_bonds for i in targets.bonds[e] if i in core})
    if len(anchors) != 2 or not rest:
        raise ValueError("Anchored docking requires two distinct core junctions")
    ordered = Chem.RenumberAtoms(molecule, order)
    if Chem.MolToSmiles(ordered) != Chem.MolToSmiles(molecule):
        raise RuntimeError("Reordering changed the canonical graph")
    left, right = reference[anchors]
    midpoint = 0.5 * (left + right)
    outward = midpoint - reference.mean(axis=0)
    length = np.linalg.norm(outward)
    outward = outward / length if length > 1e-6 else np.array([0.0, 0.0, 1.0])
    steps = (np.arange(1, len(rest) + 1) / (len(rest) + 1.0))[:, None]
    exterior = left + steps * (right - left) + np.sin(np.pi * steps) * (1.2 * len(rest)) * outward
    return _with_coords(ordered, np.concatenate((reference, exterior))), order


@dataclass(frozen=True)
class FixedGraphDocker:
    """Pose generator compatible with the graph-to-pose pipeline."""

    runtime: PocketXMolRuntime
    receptor_paths: tuple[Path, ...]
    pocket_reference: Path
    common_origin_angstrom: tuple[float, float, float]
    pocket_args: dict
    docking_settings: dict
    noise: dict
    anchor_tolerance_angstrom: float = 0.001

    def __call__(self, targets: GeometryTargets, reference: np.ndarray, seed: int) -> np.ndarray:
        if (
            len(self.receptor_paths) not in (1, 4, 12)
            or np.shape(self.common_origin_angstrom) != (3,)
            or not np.isfinite(self.common_origin_angstrom).all()
            or not np.isfinite(self.anchor_tolerance_angstrom)
            or self.anchor_tolerance_angstrom <= 0
        ):
            raise ValueError("Invalid docking ensemble or coordinate frame")
        molecule, order = _anchored_graph(targets, reference)
        with TemporaryDirectory(prefix="emd-dock-") as scratch:
            sdf = Path(scratch) / "graph.sdf"
            with Chem.SDWriter(str(sdf)) as writer:
                writer.write(molecule)
            settings = {
                "data": {
                    "input_ligand": str(sdf),
                    "is_pep": False,
                    "pocket_args": self.pocket_args
                    | {
                        "ref_ligand_path": str(self.pocket_reference.resolve(strict=True)),
                    },
                },
                "transforms": {"featurizer_pocket": {"center": list(self.common_origin_angstrom)}},
                "task": {
                    "name": "dock",
                    "transform": {
                        "name": "dock",
                        "settings": self.docking_settings,
                        "fix_some": {"atom": list(range(len(targets.core)))},
                    },
                },
                "noise": self.noise | {"name": "dock", "pre_process": "fix_some"},
            }
            rows = [self.runtime.batch(settings, r, count=1) for r in self.receptor_paths]
            before, dims, noise, _, _ = rows[0]
            if any(d != dims or n != noise for _, d, n, _, _ in rows):
                raise ValueError("PocketXMol docking member dimensions or schedules disagree")
            if (
                not bool(before.fixed_node.all())
                or not bool(before.fixed_halfedge.all())
                or before.fixed_pos.bool().nonzero().flatten().tolist() != list(range(len(targets.core)))
            ):
                raise RuntimeError("Upstream docking preprocessing did not freeze the whole graph and mapped core")
            draw = self.runtime.sample(tuple(r[0] for r in rows), dims, noise, seed=seed, task="dock")
            final = draw.batch
            if any(
                not torch.equal(before[k], final[k])
                for k in ("node_type", "halfedge_type", "halfedge_index", "pocket_center")
            ):
                raise RuntimeError("Fixed-graph docking changed graph or frame")
            xyz = (final.node_pos + final.pocket_center).detach().cpu().numpy()
        if xyz.shape != (len(order), 3) or not np.isfinite(xyz).all():
            raise RuntimeError("PocketXMol docking returned invalid coordinates")
        anchor_rmsd = np.sqrt(np.square(xyz[: len(targets.core)] - reference).sum(1).mean())
        if anchor_rmsd > self.anchor_tolerance_angstrom:
            raise RuntimeError("Anchored docking exceeded the core placement tolerance")
        return xyz[np.argsort(order)]
