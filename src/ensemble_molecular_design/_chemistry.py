"""Typed ports, canonical graph identity and bond chemistry helpers."""

import json
from dataclasses import dataclass
from typing import Literal

from rdkit import Chem

TRANS = {"STEREOE", "STEREOTRANS"}


DOUBLE_GEOMETRIES = TRANS | {"STEREOZ", "STEREOCIS"}


HANDS = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1, Chem.ChiralType.CHI_TETRAHEDRAL_CCW: -1}


def json_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, order=True)
class Site:
    element: int
    charge: int
    aromatic: bool


def _permutation_sign(order: list[int]) -> int:
    return (-1) ** sum(a > b for i, a in enumerate(order) for b in order[i + 1 :])


def _ordered_smiles(mol: Chem.Mol, colors: list[str], *, stereo: bool) -> tuple[str, list[int], list[str]]:
    palette = sorted(set(colors))
    codes = {color: i for i, color in enumerate(palette, 1)}
    for atom, color in zip(mol.GetAtoms(), colors, strict=True):
        atom.SetAtomMapNum(codes[color])
    mol.UpdatePropertyCache(strict=False)
    text = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=stereo)
    return text, json.loads(mol.GetProp("_smilesAtomOutputOrder")), palette


ClosureKind = Literal["amide", "ester", "ether", "triazole", "olefin", "C-C"]


PRIORITY: tuple[ClosureKind, ...] = ("amide", "ester", "ether", "triazole", "olefin", "C-C")


Edge = tuple[int, int]


class RepresentationError(ValueError):
    """Unsupported molecular graph or inconsistent reconstruction instructions."""


_ACYL = "[$([CX3](=[OX1])[#6]),$([CX3H1]=[OX1])]"


_ETHER_C = "[#6;!$([#6]=[#8,#7,#16])]"


_RULES = (
    ("amide", _ACYL + "-[#7]", ((0, 1),)),
    ("ester", _ACYL + "-[O;X2;H0;+0]-[#6]", ((0, 1),)),
    ("ether", _ETHER_C + "-[O;X2;H0;+0]-" + _ETHER_C, ((0, 1), (1, 2))),
    ("triazole", "[n]1:[n]:[n]:[c]:[c]:1", ((2, 3), (4, 0))),
    ("triazole", "[n]1:[n]:[c]:[n]:[c]:1", ((1, 2), (2, 3), (3, 4), (4, 0))),
    ("olefin", "[#6;!a]=[#6;!a]", ((0, 1),)),
    ("C-C", "[#6]-[#6]", ((0, 1),)),
)


def _query(smarts: str) -> Chem.Mol:
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        raise RepresentationError(f"Invalid SMARTS: {smarts}")
    return query


_QUERIES = tuple((kind, _query(smarts), bonds) for kind, smarts, bonds in _RULES)


def _edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def reaction_bonds(mol: Chem.Mol) -> dict[Edge, ClosureKind]:
    """Candidate bond chemistry, independent of the large-cycle requirement."""
    by_kind: dict[ClosureKind, set[Edge]] = {kind: set() for kind in PRIORITY}
    for kind, query, bonds in _QUERIES:
        for match in mol.GetSubstructMatches(query, uniquify=False, maxMatches=0):
            by_kind[kind].update(_edge(match[i], match[j]) for i, j in bonds)
    return {edge: kind for kind in reversed(PRIORITY) for edge in by_kind[kind]}
