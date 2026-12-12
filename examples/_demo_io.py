"""Portable receipts and small coordinate-only exports for the demonstrations."""

import hashlib
import json
import resource
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def begin(out: Path, name: str, config: dict) -> None:
    out.mkdir(parents=True, exist_ok=False)
    modules = sorted((*ROOT.glob("src/ensemble_molecular_design/*.py"), *ROOT.glob("examples/*.py")))
    files = {path.relative_to(ROOT).as_posix(): digest(path) for path in modules}
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], check=False, capture_output=True, text=True
    )
    write_json(
        out / "manifest.json",
        {
            "demo": name,
            "scope": "local functional demonstration; not a scientific comparison",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": head.stdout.strip() if head.returncode == 0 else None,
            "source_file_sha256": files,
            "config": config,
            "runtime": {"torch": str(torch.__version__), "rdkit": rdBase.rdkitVersion, "numpy": np.__version__},
        },
    )


def resources() -> dict:
    result = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "peak_rss_mib": result.ru_maxrss / 1024,
        "user_cpu_seconds": result.ru_utime,
        "system_cpu_seconds": result.ru_stime,
    }


def pose_for_export(smiles: str, xyz: np.ndarray, label: str, status: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite coordinates in the exported SMILES atom order")
    conformer = Chem.Conformer(len(xyz))
    for i, row in enumerate(xyz):
        conformer.SetAtomPosition(i, row.tolist())
    conformer.Set3D(True)
    mol.AddConformer(conformer, assignId=True)
    mol.SetProp("_Name", label)
    mol.SetProp("demo_status", status)
    return mol
