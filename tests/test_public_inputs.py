"""Check public ligand integrity without depending on request metadata."""

from pathlib import Path

import pytest
from rdkit import Chem


def test_ligand_digest_ignores_request_metadata_but_not_geometry(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from _public_inputs import asset_digest

    molecule = Chem.MolFromSmiles("CCO")
    first = Chem.Conformer(molecule.GetNumAtoms())
    molecule.AddConformer(first)
    original = Chem.MolToMolBlock(molecule)
    molecule.GetConformer().SetAtomPosition(1, (1.2, 0.0, 0.0))
    shifted = Chem.MolToMolBlock(molecule)
    path = tmp_path / "molecule.sdf"

    def write(block, job_id):
        path.write_text(f"{block}> <model_server_result.job_id>\n{job_id}\n\n$$$$\n")
        return asset_digest(path, "sdf_ctab")

    assert write(original, "first-request") == write(original, "second-request")
    assert write(shifted, "second-request") != write(original, "second-request")

    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="one complete SDF record"):
        asset_digest(path, "sdf_ctab")
