"""Typed macrocycle construction, masks and terminal graph certificates."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import pairwise
from typing import Literal

from rdkit import Chem

from ._chemistry import (
    DOUBLE_GEOMETRIES,
    HANDS,
    TRANS,
    Site,
    _edge,
    _ordered_smiles,
    _permutation_sign,
    json_key,
    reaction_bonds,
)


@dataclass(frozen=True, order=True)
class Endpoint:
    site: Site
    hydrogens: int
    degree: int

    @classmethod
    def of(cls, atom: Chem.Atom) -> "Endpoint":
        return cls(
            Site(atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsAromatic()),
            atom.GetTotalNumHs(includeNeighbors=True),
            atom.GetDegree(),
        )


@dataclass(frozen=True, order=True)
class Slot:
    core_map: int
    core: Site
    outside: Endpoint
    annotation: str
    outside_hybridization: str | None = None


INTERNAL_BONDS = {"SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"}


LINK_BONDS = {"SINGLE", "DOUBLE"}


NO_STEREO = Chem.BondStereo.STEREONONE


NO_HAND = Chem.ChiralType.CHI_UNSPECIFIED


class Rejected(ValueError):
    """A proposal or input occurrence violates a named construction requirement."""


@dataclass(frozen=True)
class AtomState:
    element: int
    charge: int
    aromatic: bool
    isotope: int
    explicit_h: int
    implicit_h: int
    no_implicit: bool
    radicals: int

    @classmethod
    def of(cls, atom: Chem.Atom) -> "AtomState":
        return cls(
            atom.GetAtomicNum(),
            atom.GetFormalCharge(),
            atom.GetIsAromatic(),
            atom.GetIsotope(),
            atom.GetNumExplicitHs(),
            atom.GetNumImplicitHs(),
            atom.GetNoImplicit(),
            atom.GetNumRadicalElectrons(),
        )

    @property
    def site(self) -> Site:
        return Site(self.element, self.charge, self.aromatic)

    def make_atom(self) -> Chem.Atom:
        atom = Chem.Atom(self.element)
        atom.SetFormalCharge(self.charge)
        atom.SetIsAromatic(self.aromatic)
        atom.SetIsotope(self.isotope)
        atom.SetNumExplicitHs(self.explicit_h)
        atom.SetNoImplicit(self.no_implicit)
        atom.SetNumRadicalElectrons(self.radicals)
        return atom


@dataclass(frozen=True)
class Port:
    atom: int
    bond: str
    mate: Site
    bond_annotation: str
    cut_geometry: str = ""


@dataclass(frozen=True)
class Fragment:
    id: str
    atoms: tuple[AtomState, ...]
    bonds: tuple[tuple[int, int, str], ...]
    ports: tuple[Port, Port]
    neighbors: tuple[frozenset[int], ...]  # local atom indices and port tokens n, n+1

    def endpoint(self, i: int) -> Endpoint:
        anchor = self.ports[i].atom
        atom = self.atoms[anchor]
        return Endpoint(atom.site, atom.explicit_h + atom.implicit_h, len(self.neighbors[anchor]))


def slot_matches(block: Fragment, i: int, slot: Slot) -> bool:
    p = block.ports[i]
    return (
        p.bond == "SINGLE"
        and not p.cut_geometry
        and p.bond_annotation == slot.annotation
        and p.mate == slot.core
        and block.endpoint(i) == slot.outside
    )


def contact_key(block: Fragment, i: int) -> tuple[str, str, Site, Site]:
    port = block.ports[i]
    return port.bond, port.bond_annotation, block.endpoint(i).site, port.mate


def reciprocal(key: tuple[str, str, Site, Site]) -> tuple[str, str, Site, Site]:
    bond, annotation, endpoint, mate = key
    return bond, annotation, mate, endpoint


@dataclass(frozen=True)
class Stereo:
    hands: tuple[tuple[int, int], ...] = ()
    # Atom and ligand IDs are fragment-local tokens; trans is relative to those ligands.
    doubles: tuple[tuple[int, int, int, int, bool], ...] = ()


@dataclass(frozen=True)
class Placement:
    fragment: Fragment
    stereo: Stereo
    incoming: int


@dataclass(frozen=True)
class Core:
    template: Chem.Mol
    state: tuple
    slots: tuple[Slot, Slot]

    @property
    def size(self) -> int:
        return self.template.GetNumAtoms()

    @property
    def exits(self) -> tuple[int, int]:
        return self.slots[0].core_map, self.slots[1].core_map

    @classmethod
    def from_reference(
        cls,
        mapped_smiles: str,
        *,
        exits: tuple[int, int],
        outside_hybridizations: tuple[str | None, str | None] = (None, None),
    ) -> "Core":
        """Take mapped atoms 1..N as the protected subgraph of a supplied reference."""
        mol = Chem.MolFromSmiles(mapped_smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms()):
            raise Rejected("invalid_heavy_atom_scaffold_reference")
        marked = [a for a in mol.GetAtoms() if a.GetAtomMapNum()]
        by_map = {a.GetAtomMapNum(): a for a in marked}
        size = len(marked)
        if (
            len(by_map) != size
            or by_map.keys() != set(range(1, size + 1))
            or len(exits) != 2
            or len(set(exits)) != 2
            or not set(exits) <= by_map.keys()
            or len(outside_hybridizations) != 2
        ):
            raise Rejected("invalid_core_maps_or_exits")
        crossing = {m: [a for a in atom.GetNeighbors() if not a.GetAtomMapNum()] for m, atom in by_map.items()}
        if (
            {m for m, ns in crossing.items() if ns} != set(exits)
            or any(len(crossing[m]) != 1 for m in exits)
            or len({crossing[m][0].GetIdx() for m in exits}) != 2
        ):
            raise Rejected("expected_two_distinct_single_exit_contacts")
        annotations = reaction_bonds(mol)
        slots = []
        for m, hybrid in zip(exits, outside_hybridizations, strict=True):
            inner, outer = by_map[m], crossing[m][0]
            a, b = inner.GetIdx(), outer.GetIdx()
            bond = mol.GetBondBetweenAtoms(a, b)
            if (
                bond.GetBondType() != Chem.BondType.SINGLE
                or bond.GetStereo() != NO_STEREO
                or (hybrid is not None and str(outer.GetHybridization()) != hybrid)
            ):
                raise Rejected("unsupported_core_exit_bond_or_hybridization")
            slots.append(Slot(m, Endpoint.of(inner).site, Endpoint.of(outer), annotations.get(_edge(a, b), ""), hybrid))

        graph = Chem.RWMol()
        for m, atom in sorted(by_map.items()):
            if atom.GetChiralTag() != NO_HAND or atom.GetNumRadicalElectrons():
                raise Rejected("unsupported_protected_atom_state")
            clean = AtomState.of(atom).make_atom()
            clean.SetAtomMapNum(m)
            graph.AddAtom(clean)
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum()
            if a and b:
                if bond.GetStereo() != NO_STEREO:
                    raise Rejected("unsupported_protected_bond_stereo")
                _add(graph, a - 1, b - 1, str(bond.GetBondType()))
        if len(Chem.GetMolFrags(graph)) != 1:
            raise Rejected("disconnected_protected_scaffold")
        return cls(graph.GetMol(), core_state(mol, size), (slots[0], slots[1]))


def _matches_hybridization(atom: Chem.Atom, slot: Slot) -> bool:
    return slot.outside_hybridization is None or str(atom.GetHybridization()) == slot.outside_hybridization


def core_paths(core: Core, limit: int) -> dict[int, tuple[int, ...]]:
    graph = {a.GetAtomMapNum(): {n.GetAtomMapNum() for n in a.GetNeighbors()} for a in core.template.GetAtoms()}
    if graph.keys() != set(range(1, core.size + 1)) or len(set(core.exits)) != 2 or not set(core.exits) <= graph.keys():
        raise Rejected("invalid_core_template")
    return path_witnesses(graph, *core.exits, limit)


def core_state(mol: Chem.Mol, core_size: int) -> tuple:
    sites = {a.GetAtomMapNum(): a for a in mol.GetAtoms() if 1 <= a.GetAtomMapNum() <= core_size}
    if (
        sites.keys() != set(range(1, core_size + 1))
        or sum(1 <= a.GetAtomMapNum() <= core_size for a in mol.GetAtoms()) != core_size
    ):
        raise Rejected("missing_or_duplicate_protected_atom_labels")
    atoms = tuple(
        (
            AtomState.of(a),
            a.GetTotalNumHs(includeNeighbors=True),
            a.GetDegree(),
            a.GetTotalValence(),
            a.GetHybridization(),
            a.GetChiralTag(),
        )
        for _, a in sorted(sites.items())
    )
    bonds = tuple(
        sorted(
            (
                _edge(b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()),
                b.GetBondType(),
                b.GetIsAromatic(),
                b.GetIsConjugated(),
                b.IsInRing(),
                b.GetStereo(),
            )
            for b in mol.GetBonds()
            if b.GetBeginAtom().GetAtomMapNum() in sites and b.GetEndAtom().GetAtomMapNum() in sites
        )
    )
    return atoms, bonds


def _add(mol: Chem.RWMol, a: int, b: int, kind: str) -> None:
    if a == b or mol.GetBondBetweenAtoms(a, b) is not None:
        raise Rejected("self_bond_or_repeated_graph_edge")
    mol.AddBond(a, b, Chem.BondType.names[kind])
    if kind == "AROMATIC":
        mol.GetBondBetweenAtoms(a, b).SetIsAromatic(True)


def _connected(graph: dict[int, set[int]], start: int) -> bool:
    seen, stack = {start}, [start]
    while stack:
        new = graph[stack.pop()] - seen
        stack.extend(new)
        seen.update(new)
    return seen == graph.keys()


def _paths(graph: dict[int, set[int]], start: int, end: int, limit: int) -> Iterable[tuple[int, ...]]:
    stack = [(start,)]
    while stack:
        limit -= 1
        if limit < 0:
            raise Rejected("chordless_search_budget_exhausted")
        path = stack.pop()
        if path[-1] == end:
            yield path
            continue
        # A step touching any earlier path vertex introduces a chord.
        used = set(path)
        for v in sorted(graph[path[-1]] - used, reverse=True):
            if not (graph[v] & (used - {path[-1]})):
                stack.append((*path, v))


def _stereo_plan(
    placements: tuple[Placement, ...],
    local: list[dict[int, int]],
) -> tuple[dict[int, tuple[int, dict[int, int]]], dict[tuple[int, int], tuple[int, int, int, int, bool]]]:
    hands, doubles = {}, {}
    for placement, indices in zip(placements, local, strict=True):
        for i, hand in placement.stereo.hands:
            hands[indices[i]] = (hand, {indices[j]: j for j in placement.fragment.neighbors[i]})
        for a, b, left, right, trans in placement.stereo.doubles:
            x, y, left_index, right_index = (indices[j] for j in (a, b, left, right))
            doubles[_edge(x, y)] = (x, y, left_index, right_index, trans)
    return hands, doubles


def _certify_stereo(mol: Chem.Mol, hands: dict, doubles: dict, order: dict[int, int]) -> None:
    for i, (sign, indices) in hands.items():
        atom = mol.GetAtomWithIdx(order[i])
        token_by_idx = {order[j]: t for j, t in indices.items()}
        observed = [n.GetIdx() for n in atom.GetNeighbors()]
        if (
            set(observed) != token_by_idx.keys()
            or atom.GetChiralTag() not in HANDS
            or HANDS[atom.GetChiralTag()] * _permutation_sign([token_by_idx[j] for j in observed]) != sign
        ):
            raise Rejected("lost_or_changed_source_tetrahedral_stereo")
    if {a.GetIdx() for a in mol.GetAtoms() if a.GetChiralTag() != NO_HAND} != {order[i] for i in hands}:
        raise Rejected("unexpected_atom_stereochemistry")
    if sum(b.GetStereo() != NO_STEREO for b in mol.GetBonds()) != len(doubles):
        raise Rejected("lost_or_unexpected_double_bond_stereo")
    for a, b, left_index, right_index, trans in doubles.values():
        bond = mol.GetBondBetweenAtoms(order[a], order[b])
        if bond is None or str(bond.GetStereo()) not in DOUBLE_GEOMETRIES:
            raise Rejected("unverifiable_double_bond_stereo")
        refs = tuple(bond.GetStereoAtoms())
        if len(refs) != 2:
            raise Rejected("unverifiable_double_bond_stereo")
        left, right = refs if bond.GetBeginAtomIdx() == order[a] else refs[::-1]
        if (str(bond.GetStereo()) in TRANS) != (trans ^ (left != order[left_index]) ^ (right != order[right_index])):
            raise Rejected("changed_source_double_bond_stereo")


def _add_stereo(mol: Chem.Mol, hands: dict, doubles: dict) -> str:
    for i, (sign, indices) in hands.items():
        atom = mol.GetAtomWithIdx(i)
        order = [indices[n.GetIdx()] for n in atom.GetNeighbors()]
        atom.SetChiralTag(next(tag for tag, hand in HANDS.items() if hand == sign * _permutation_sign(order)))
    for a, b, left, right, trans in doubles.values():
        bond = mol.GetBondBetweenAtoms(a, b)
        bond.SetStereoAtoms(*((left, right) if bond.GetBeginAtomIdx() == a else (right, left)))
        bond.SetStereo(Chem.BondStereo.STEREOTRANS if trans else Chem.BondStereo.STEREOCIS)
    Chem.SetDoubleBondNeighborDirections(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    _certify_stereo(mol, hands, doubles, dict(enumerate(range(mol.GetNumAtoms()))))
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None or parsed.GetNumAtoms() != mol.GetNumAtoms():
        raise Rejected("product_smiles_roundtrip_failed")
    order = {old: new for new, old in enumerate(json.loads(mol.GetProp("_smilesAtomOutputOrder")))}
    _certify_stereo(parsed, hands, doubles, order)
    if Chem.MolToSmiles(parsed, canonical=True, isomericSmiles=True) != smiles:
        raise Rejected("product_canonical_identity_unstable")
    return smiles


PortKey = tuple[str, str, Site, Site]


GraphPath = tuple[int, ...]


def path_witnesses(graph: dict[int, set[int]], start: int, end: int, limit: int) -> dict[int, GraphPath]:
    witnesses: dict[int, GraphPath] = {}
    for path in _paths(graph, start, end, limit):
        size = len(path)
        if size not in witnesses or path < witnesses[size]:
            witnesses[size] = path
    if not witnesses:
        raise Rejected("no_internal_attachment_path")
    return dict(sorted(witnesses.items()))


@dataclass(frozen=True)
class Template:
    fragment: Fragment
    graph: Chem.Mol
    canonical_order: tuple[int, ...]
    graph_id: str
    paths: dict[int, GraphPath]
    can_start: tuple[bool, bool]
    can_finish: tuple[bool, bool]


def make_template(fragment: Fragment, limit: int, slots: tuple[Slot, Slot]) -> Template:
    graph = Chem.RWMol()
    for a in fragment.atoms:
        graph.AddAtom(a.make_atom())
    for i, j, bond in fragment.bonds:
        _add(graph, i, j, bond)
    for port in fragment.ports:
        dummy = Chem.Atom(0)
        dummy.SetNoImplicit(True)
        _add(graph, port.atom, graph.AddAtom(dummy), port.bond)
    if Chem.SanitizeMol(graph, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        raise Rejected("open_template_sanitization_failed")
    n = len(fragment.atoms)
    if any(AtomState.of(graph.GetAtomWithIdx(i)) != a for i, a in enumerate(fragment.atoms)):
        raise Rejected("open_template_atom_state_changed")
    open_bonds = (*fragment.bonds, *((p.atom, n + i, p.bond) for i, p in enumerate(fragment.ports)))
    for i, j, kind in open_bonds:
        bond = graph.GetBondBetweenAtoms(i, j)
        if bond is None or str(bond.GetBondType()) != kind or bond.GetIsAromatic() != (kind == "AROMATIC"):
            raise Rejected("open_template_bond_state_changed")
    adjacent = {i: {j for j in neighbors if j < n} for i, neighbors in enumerate(fragment.neighbors)}
    paths = path_witnesses(adjacent, *(p.atom for p in fragment.ports), limit)
    colors = tuple(
        [json_key(["atom", asdict(a)]) for a in fragment.atoms]
        + [json_key(["port", port.bond, asdict(port.mate), port.bond_annotation]) for port in fragment.ports]
    )
    smi, order, palette = _ordered_smiles(graph, list(colors), stereo=False)
    for i, color in enumerate(colors):
        graph.GetAtomWithIdx(i).SetProp("_blockColor", color)
    left = tuple(
        slot_matches(fragment, i, slots[0])
        and _matches_hybridization(graph.GetAtomWithIdx(fragment.ports[i].atom), slots[0])
        for i in (0, 1)
    )
    right = tuple(
        slot_matches(fragment, i, slots[1])
        and _matches_hybridization(graph.GetAtomWithIdx(fragment.ports[i].atom), slots[1])
        for i in (0, 1)
    )
    return Template(
        fragment, graph.GetMol(), tuple(order), _digest([smi, palette]), paths, (left[0], left[1]), (right[0], right[1])
    )


def exterior_lengths(core: Iterable[int], window: tuple[int, int]) -> set[int]:
    return {n - c for c in core for n in range(window[0], window[1] + 1) if n > c}


@dataclass(frozen=True)
class SharedCycles:
    shared_sizes: tuple[int, ...]
    qualifying_sizes: tuple[int, ...]
    shortest_qualifying: int | None
    has_below_window: bool
    has_above_window: bool
    witnesses: tuple[tuple[int, tuple[int, ...]], ...]  # one mapped cycle per distinct size


@dataclass(frozen=True)
class TerminalResult:
    stage: str
    reason: str | None = None
    detail: str | None = None
    cycles: SharedCycles | None = None
    smiles: str | None = None
    molecule_id: str | None = None
    atom_maps_in_smiles_order: tuple[int, ...] = ()

    @property
    def valid(self) -> bool:
        return self.smiles is not None


def _paths_by_size(
    adjacency: dict[int, set[int]],
    start: int,
    end: int,
    limit: int,
) -> dict[int, tuple[int, ...]]:
    result: dict[int, tuple[int, ...]] = {}
    for path in _paths(adjacency, start, end, limit):
        if len(path) not in result or path < result[len(path)]:
            result[len(path)] = path
    return result


def certify_shared_cycles(mol: Chem.Mol, core: Core, *, ring_window: tuple[int, int], path_limit: int) -> SharedCycles:
    """Measure all shared sizes on the actual sanitized graph, not on block metadata."""
    atoms = {a.GetAtomMapNum(): a for a in mol.GetAtoms()}
    if (
        len(atoms) != mol.GetNumAtoms()
        or any(m <= 0 or a.GetAtomicNum() < 2 for m, a in atoms.items())
        or not set(range(1, core.size + 1)) <= atoms.keys()
    ):
        raise Rejected("invalid_mapped_heavy_atom_inventory")
    inner = {m: set() for m in atoms if m <= core.size}
    outer = {m: set() for m in atoms if m > core.size}
    slots = {s.core_map: s for s in core.slots}
    crossings: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        a, b = sorted((bond.GetBeginAtom().GetAtomMapNum(), bond.GetEndAtom().GetAtomMapNum()))
        if a in inner and b in outer:
            if a not in slots:
                raise Rejected("unexpected_protected_boundary_bond")
            endpoint = atoms[b]
            if (
                Endpoint.of(endpoint) != slots[a].outside
                or bond.GetBondType() != Chem.BondType.SINGLE
                or bond.GetIsAromatic()
                or not _matches_hybridization(endpoint, slots[a])
            ):
                raise Rejected("incorrect_exit_chemistry")
            crossings.append((a, b))
        else:
            graph = inner if a in inner else outer
            graph[a].add(b)
            graph[b].add(a)
    crossings.sort(key=lambda edge: core.exits.index(edge[0]))
    if tuple(a for a, _ in crossings) != core.exits:
        raise Rejected("incorrect_exit_multiplicity")
    (a, x), (b, y) = crossings
    if x == y:
        raise Rejected("shared_exterior_exit_atom")
    if not _connected(outer, x):
        raise Rejected("exterior_not_one_connected_component")

    # With exactly two crossing edges, every shared induced cycle decomposes
    # into two induced paths, and no other edge can connect those paths.
    core_paths = _paths_by_size(inner, a, b, path_limit)
    exterior_paths = _paths_by_size(outer, x, y, path_limit)
    witnesses: dict[int, tuple[int, ...]] = {}
    for i, p in core_paths.items():
        for j, q in exterior_paths.items():
            cycle = (*p, *reversed(q))
            witnesses[i + j] = min(witnesses.get(i + j, cycle), cycle)
    for cycle in witnesses.values():
        vertices = set(cycle)
        if len(vertices) != len(cycle) or any(
            sum(n.GetAtomMapNum() in vertices for n in atoms[m].GetNeighbors()) != 2 for m in cycle
        ):
            raise RuntimeError("Internal error: induced-cycle certificate contains a chord or duplicate")
    lo, hi = ring_window
    sizes = tuple(sorted(witnesses))
    qualifying = tuple(n for n in sizes if lo <= n <= hi)
    return SharedCycles(
        sizes,
        qualifying,
        qualifying[0] if qualifying else None,
        any(n < lo for n in sizes),
        any(n > hi for n in sizes),
        tuple(sorted(witnesses.items())),
    )


def construct_closed(
    core: Core, placements: tuple[Placement, ...], *, ring_window: tuple[int, int], path_limit: int
) -> TerminalResult:
    """Close one explicit chain, preserving every atom, bond, port and source stereo record."""
    cycles = None
    stage = "port_assignment"
    try:
        if not placements or any(
            type(p.incoming) is not int or p.incoming not in (0, 1) or len(p.fragment.ports) != 2 for p in placements
        ):
            raise Rejected("invalid_two_port_chain")
        if any(port.cut_geometry for p in placements for port in p.fragment.ports):
            raise Rejected("unsupported_cut_stereochemistry")
        first, last = placements[0], placements[-1]
        if not slot_matches(first.fragment, first.incoming, core.slots[0]):
            raise Rejected("incompatible_start_attachment")
        if not slot_matches(last.fragment, 1 - last.incoming, core.slots[1]):
            raise Rejected("incompatible_end_closure")
        if len(placements) == 1 and first.fragment.ports[0].atom == first.fragment.ports[1].atom:
            raise Rejected("shared_exterior_exit_atom")
        for a, b in pairwise(placements):
            if contact_key(a.fragment, 1 - a.incoming) != reciprocal(contact_key(b.fragment, b.incoming)):
                raise Rejected("nonreciprocal_port_chemistry")

        stage = "assembly"
        graph = Chem.RWMol(core.template)
        core_idx = {a.GetAtomMapNum(): a.GetIdx() for a in graph.GetAtoms()}
        local: list[dict[int, int]] = []
        expected_atoms = {}
        expected_bonds = {_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): str(b.GetBondType()) for b in graph.GetBonds()}
        links = {}
        consumed = set()

        def bind(endpoint: int | tuple[int, int], other: int) -> None:
            if isinstance(endpoint, tuple):
                copy, p = endpoint
                if endpoint in consumed:
                    raise Rejected("port_consumed_twice")
                consumed.add(endpoint)
                local[copy][len(placements[copy].fragment.atoms) + p] = other

        def index(endpoint: int | tuple[int, int]) -> int:
            if isinstance(endpoint, int):
                return core_idx[endpoint]
            copy, p = endpoint
            return local[copy][placements[copy].fragment.ports[p].atom]

        def link(a: int | tuple[int, int], b: int | tuple[int, int], bond: str, annotation: str) -> None:
            x, y = index(a), index(b)
            _add(graph, x, y, bond)
            bind(a, y)
            bind(b, x)
            edge = _edge(x, y)
            expected_bonds[edge] = bond
            links[edge] = annotation

        for copy, placement in enumerate(placements):
            fragment = placement.fragment
            indices = {}
            for i, state in enumerate(fragment.atoms):
                idx = graph.AddAtom(state.make_atom())
                graph.GetAtomWithIdx(idx).SetAtomMapNum(idx + 1)
                indices[i] = idx
                expected_atoms[idx] = state
            for a, b, kind in fragment.bonds:
                i, j = indices[a], indices[b]
                _add(graph, i, j, kind)
                expected_bonds[_edge(i, j)] = kind
            local.append(indices)
            if copy == 0:
                link(core.exits[0], (copy, placement.incoming), "SINGLE", core.slots[0].annotation)
            else:
                port = fragment.ports[placement.incoming]
                link(
                    (copy - 1, 1 - placements[copy - 1].incoming),
                    (copy, placement.incoming),
                    port.bond,
                    port.bond_annotation,
                )
        link((len(placements) - 1, 1 - last.incoming), core.exits[1], "SINGLE", core.slots[1].annotation)

        stage = "sanitization"
        mol = graph.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except (ValueError, RuntimeError) as exc:
            raise Rejected(f"rdkit_sanitization_failed: {exc}") from exc
        if len(Chem.GetMolFrags(mol)) != 1:
            raise Rejected("disconnected_product")
        stage = "protected_core"
        if core_state(mol, core.size) != core.state:
            raise Rejected("protected_atom_or_internal_bond_state_changed")
        stage = "port_and_fragment_integrity"
        if (
            consumed != {(i, p) for i in range(len(placements)) for p in (0, 1)}
            or mol.GetNumAtoms() != core.size + len(expected_atoms)
            or any(
                mol.GetBondBetweenAtoms(index((i, p)), local[i][len(placements[i].fragment.atoms) + p]) is None
                for i, p in consumed
            )
        ):
            raise Rejected("incomplete_port_or_atom_accounting")
        if any(AtomState.of(mol.GetAtomWithIdx(i)) != state for i, state in expected_atoms.items()):
            raise Rejected("fragment_atom_state_changed")
        observed_bonds = {_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx()): str(b.GetBondType()) for b in mol.GetBonds()}
        if observed_bonds != expected_bonds or any(
            b.GetIsAromatic() != (b.GetBondType() == Chem.BondType.AROMATIC) for b in mol.GetBonds()
        ):
            raise Rejected("fragment_or_link_bond_state_changed")
        kinds = reaction_bonds(mol)
        if any(kinds.get(edge, "") != annotation for edge, annotation in links.items()):
            raise Rejected("assembled_link_chemical_annotation_changed")
        stage = "shared_cycles"
        cycles = certify_shared_cycles(mol, core, ring_window=ring_window, path_limit=path_limit)
        if not cycles.qualifying_sizes:
            raise Rejected("no_shared_chordless_cycle_in_window")
        stage = "stereochemistry"
        hands, doubles = _stereo_plan(placements, local)
        map_by_index = tuple(atom.GetAtomMapNum() for atom in mol.GetAtoms())
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        try:
            smiles = _add_stereo(mol, hands, doubles)
        except Rejected:
            raise
        except (ValueError, RuntimeError) as exc:
            raise Rejected(f"rdkit_stereo_assignment_failed: {exc}") from exc
        order = json.loads(mol.GetProp("_smilesAtomOutputOrder"))
        return TerminalResult(
            "terminal",
            cycles=cycles,
            smiles=smiles,
            molecule_id="mol-" + sha256(smiles.encode()).hexdigest(),
            atom_maps_in_smiles_order=tuple(map_by_index[i] for i in order),
        )
    except Rejected as exc:
        reason, _, detail = str(exc).partition(": ")
        return TerminalResult(stage, reason, detail or None, cycles)


def _digest(value: object) -> str:
    return sha256(json_key(value).encode()).hexdigest()


@dataclass(frozen=True)
class Append:
    block_id: str
    port: int

    @property
    def id(self) -> str:
        return f"append:{self.block_id}:{self.port}"


@dataclass(frozen=True)
class Close:
    @property
    def id(self) -> str:
        return "close"


Action = Append | Close


Status = Literal["open", "dead_end", "rejected", "terminal"]


@dataclass(frozen=True)
class State:
    environment_id: str
    selections: tuple[Append, ...] = ()
    status: Status = "open"
    reason: str | None = None
    outcome: TerminalResult | None = None

    @property
    def id(self) -> str:
        return "state-" + _digest([self.environment_id, [a.id for a in self.selections], self.status])

    @property
    def terminus(self) -> tuple[int, int] | None:
        """Exterior terminus as (copy index, unused port); absent at the root."""
        if self.status != "open":
            return None
        return (len(self.selections) - 1, 1 - self.selections[-1].port) if self.selections else None


@dataclass(frozen=True)
class MaskEntry:
    action: Action
    reason: str | None

    @property
    def allowed(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class BuildingBlock:
    fragment: Fragment
    stereo: Stereo = field(default_factory=Stereo)
    recorded_lengths: tuple[int, ...] | None = None

    @classmethod
    def from_smiles(
        cls,
        block_id: str,
        smiles: str,
        *,
        mates: tuple[Site, Site],
        annotations: tuple[str, str],
    ) -> "BuildingBlock":
        """Parse a block with degree-one dummy atoms [*:1] and [*:2] as indexed ports."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or len(mates) != 2 or len(annotations) != 2:
            raise Rejected("invalid_fragment_input")
        heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        dummy = {a.GetAtomMapNum(): a for a in dummies}
        if (
            not heavy
            or len(dummies) != 2
            or dummy.keys() != {1, 2}
            or len(heavy) + 2 != mol.GetNumAtoms()
            or any(a.GetAtomMapNum() or a.GetNumRadicalElectrons() for a in heavy)
        ):
            raise Rejected("invalid_fragment_atom_or_port_inventory")
        count = len(heavy)
        index = {a.GetIdx(): i for i, a in enumerate(heavy)}
        ports = []
        for i in (1, 2):
            port = dummy[i]
            if (
                port.GetDegree() != 1
                or port.GetFormalCharge()
                or port.GetIsotope()
                or port.GetChiralTag() != NO_HAND
                or port.GetNeighbors()[0].GetIdx() not in index
            ):
                raise Rejected("invalid_dummy_port_atom")
            anchor = port.GetNeighbors()[0]
            bond = mol.GetBondBetweenAtoms(anchor.GetIdx(), port.GetIdx())
            if str(bond.GetBondType()) not in LINK_BONDS or bond.GetStereo() != NO_STEREO:
                raise Rejected("unsupported_port_bond_or_cut_stereo")
            ports.append(Port(index[anchor.GetIdx()], str(bond.GetBondType()), mates[i - 1], annotations[i - 1]))
        index.update({dummy[i].GetIdx(): count + i - 1 for i in (1, 2)})
        neighbors = [tuple(index[n.GetIdx()] for n in a.GetNeighbors()) for a in heavy]
        bonds, hands, doubles = [], [], []
        for i, a in enumerate(heavy):
            if (tag := a.GetChiralTag()) != NO_HAND:
                if tag not in HANDS:
                    raise Rejected("unsupported_fragment_atom_stereo")
                hands.append((i, HANDS[tag] * _permutation_sign(list(neighbors[i]))))
        if mol.GetStereoGroups():
            raise Rejected("unsupported_enhanced_fragment_stereo")
        for b in mol.GetBonds():
            a, c = index[b.GetBeginAtomIdx()], index[b.GetEndAtomIdx()]
            if a >= count or c >= count:
                continue
            kind = str(b.GetBondType())
            if kind not in INTERNAL_BONDS:
                raise Rejected("unsupported_internal_bond_type")
            bonds.append((*_edge(a, c), kind))
            if b.GetStereo() != NO_STEREO:
                tag = str(b.GetStereo())
                if kind != "DOUBLE" or tag not in DOUBLE_GEOMETRIES or len(b.GetStereoAtoms()) != 2:
                    raise Rejected("unsupported_fragment_bond_stereo")
                left, right = (index[j] for j in b.GetStereoAtoms())
                doubles.append((a, c, left, right, tag in TRANS))
        fragment = Fragment(
            block_id,
            tuple(map(AtomState.of, heavy)),
            tuple(sorted(bonds)),
            (ports[0], ports[1]),
            tuple(map(frozenset, neighbors)),
        )
        stereo = Stereo(tuple(hands), tuple(doubles))
        _verify_source_stereo(fragment, stereo)
        return cls(fragment, stereo)


def _verify_source_stereo(fragment: Fragment, stereo: Stereo) -> None:
    neighbors = dict(enumerate(fragment.neighbors))
    hands, pairs = set(), set()
    for atom, sign in stereo.hands:
        if atom in hands or atom not in neighbors or sign not in (-1, 1) or len(neighbors[atom]) not in (3, 4):
            raise Rejected("invalid_block_tetrahedral_overlay")
        hands.add(atom)
    doubles = {frozenset((i, j)) for i, j, kind in fragment.bonds if kind == "DOUBLE"}
    for i, j, a, b, trans in stereo.doubles:
        edge = frozenset((i, j))
        if (
            edge in pairs
            or edge not in doubles
            or a not in (neighbors[i] - {j})
            or b not in (neighbors[j] - {i})
            or type(trans) is not bool
        ):
            raise Rejected("invalid_block_double_bond_overlay")
        pairs.add(edge)


def _lengths(bits: int) -> Iterable[int]:
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


@dataclass(frozen=True)
class _Position:
    placement: Placement
    lengths: tuple[int, ...]
    incoming: PortKey
    next_required: PortKey
    can_start: bool
    can_close: bool


class LinkerEnvironment:
    """Locally typed, depth-bounded mask. An enabled Close can still fail validation."""

    def __init__(
        self,
        core: Core,
        blocks: Iterable[BuildingBlock],
        *,
        max_blocks: int,
        ring_window: tuple[int, int] = (12, 22),
        path_limit: int = 200_000,
    ) -> None:
        if type(max_blocks) is not int or not 1 <= max_blocks <= 8 or path_limit <= 0:
            raise ValueError("Invalid construction or cycle-search budget")
        if len(ring_window) != 2 or not 3 <= ring_window[0] <= ring_window[1]:
            raise ValueError("Invalid shared ring window")
        self._max_blocks, self._path_limit = max_blocks, path_limit
        self.ring_window = ring_window
        self._core = Core(Chem.Mol(core.template), core.state, core.slots)
        self._core_lengths = tuple(core_paths(self._core, path_limit))
        self._verify_core_reservations()
        admissible = exterior_lengths(self._core_lengths, self.ring_window)
        if not admissible:
            raise ValueError("Scaffold and ring window have no admissible exterior path lengths")
        self._exterior_bits = sum(1 << n for n in admissible)
        self._cap_bits = (1 << (max(admissible) + 1)) - 1

        positions, block_identity = {}, {}
        for block in blocks:
            f, stereo = block.fragment, block.stereo
            if not f.id or f.id in block_identity:
                raise Rejected("invalid_or_duplicate_block_id")
            if len(f.ports) != 2 or any(
                not 0 <= p.atom < len(f.atoms) or p.cut_geometry or p.bond not in LINK_BONDS for p in f.ports
            ):
                raise Rejected("invalid_block_port_inventory_or_cut_stereo")
            if any(a.element < 2 or a.radicals for a in f.atoms):
                raise Rejected("unsupported_block_atom")
            _verify_source_stereo(f, stereo)
            template = make_template(f, path_limit, self._core.slots)
            adjacency = {
                a.GetIdx(): {p.GetIdx() for p in a.GetNeighbors()}
                for a in template.graph.GetAtoms()
                if a.GetIdx() < len(f.atoms)
            }
            if tuple(map(frozenset, adjacency.values())) != f.neighbors or not _connected(
                {i: ns & adjacency.keys() for i, ns in adjacency.items()},
                0,
            ):
                raise Rejected("block_adjacency_or_port_accounting_disagrees")
            lengths = tuple(template.paths)
            if block.recorded_lengths is not None and block.recorded_lengths != lengths:
                raise Rejected("frozen_block_path_lengths_changed")
            block_identity[f.id] = [
                [asdict(a) for a in f.atoms],
                f.bonds,
                [asdict(p) for p in f.ports],
                asdict(stereo),
            ]
            for p in (0, 1):
                positions[Append(f.id, p)] = _Position(
                    Placement(f, stereo, p),
                    lengths,
                    contact_key(f, p),
                    reciprocal(contact_key(f, 1 - p)),
                    template.can_start[p],
                    template.can_finish[1 - p],
                )
        self._positions = positions
        self._actions: tuple[Action, ...] = (*sorted(positions, key=lambda a: (a.block_id, a.port)), Close())
        self._id = "env-" + _digest(
            [
                "two-port-v1",
                self.ring_window,
                max_blocks,
                path_limit,
                str(self._core.state),
                [asdict(slot) for slot in self._core.slots],
                block_identity,
            ]
        )
        self._suffix = self._build_suffix()

    @property
    def actions(self) -> tuple[Action, ...]:
        return self._actions

    @property
    def core_atom_maps(self) -> tuple[int, ...]:
        return tuple(range(1, self._core.size + 1))

    def _verify_core_reservations(self) -> None:
        open_core = Chem.RWMol(self._core.template)
        indices = {a.GetAtomMapNum(): a.GetIdx() for a in open_core.GetAtoms()}
        for m in self._core.exits:
            dummy = Chem.Atom(0)
            dummy.SetNoImplicit(True)
            _add(open_core, indices[m], open_core.AddAtom(dummy), "SINGLE")
        if Chem.SanitizeMol(open_core, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
            raise Rejected("invalid_protected_core_valence")
        atoms, bonds = core_state(open_core, self._core.size)
        expected_atoms, expected_bonds = self._core.state
        # Ring flags on bonds in the scaffold require Close.
        if atoms != expected_atoms or [b[:4] + b[5:] for b in bonds] != [b[:4] + b[5:] for b in expected_bonds]:
            raise Rejected("protected_core_reservations_disagree")

    def _add_block_lengths(self, bits: int, pos: _Position) -> int:
        total = 0
        for n in pos.lengths:
            total |= bits << n
        return total & self._cap_bits

    def _build_suffix(self) -> list[dict[PortKey, int]]:
        # Entry d,k: nonempty returns of at most d blocks from requested chemistry k.
        tables: list[dict[PortKey, int]] = [{}]
        for _ in range(self._max_blocks):
            previous, possible = tables[-1], {}
            for p in self._positions.values():
                tails = int(p.can_close) | previous.get(p.next_required, 0)
                bits = self._add_block_lengths(tails, p)
                if bits:
                    possible[p.incoming] = possible.get(p.incoming, 0) | bits
            tables.append(possible)
        return tables

    def _validate_state(self, state: State) -> None:
        if state.environment_id != self._id:
            raise ValueError("State belongs to a different linker environment")

    def _position(self, action: Append) -> _Position:
        if type(action.port) is not int or action.port not in (0, 1):
            raise Rejected("invalid_port_index")
        if action not in self._positions:
            raise Rejected("unknown_block")
        return self._positions[action]

    @staticmethod
    def _attachment_problem(last: _Position | None, next_position: _Position) -> str | None:
        if last is None:
            return None if next_position.can_start else "incompatible_start_attachment"
        return None if last.next_required == next_position.incoming else "nonreciprocal_port_chemistry"

    def _prefix(self, state: State) -> tuple[_Position | None, int]:
        last, bits = None, 1  # bit zero: no exterior yet
        if len(state.selections) > self._max_blocks:
            raise Rejected("invalid_prefix_depth")
        for append in state.selections:
            pos = self._position(append)
            if issue := self._attachment_problem(last, pos):
                raise Rejected(f"invalid_prefix: {issue}")
            last, bits = pos, self._add_block_lengths(bits, pos)
        return last, bits

    @staticmethod
    def _can_close(last: _Position, depth: int) -> bool:
        p = last.placement.fragment.ports
        return last.can_close and (depth > 1 or p[0].atom != p[1].atom)

    def _reason(self, action: Action, last: _Position | None, bits: int, depth: int) -> str | None:
        if isinstance(action, Close):
            if last is None:
                return "no_blocks_to_close"
            if not self._can_close(last, depth):
                return "incompatible_end_closure"
            return None if bits & self._exterior_bits else "no_shared_chordless_path_in_window"
        try:
            pos = self._position(action)
        except Rejected as exc:
            return str(exc)
        if depth == self._max_blocks:
            return "max_blocks_reached"
        if issue := self._attachment_problem(last, pos):
            return issue
        new_bits = self._add_block_lengths(bits, pos)
        if self._can_close(pos, depth + 1) and new_bits & self._exterior_bits:
            return None
        remaining = self._suffix[self._max_blocks - depth - 1].get(pos.next_required, 0)
        if any((remaining << n) & self._exterior_bits for n in _lengths(new_bits)):
            return None
        return "no_bounded_in_window_completion"

    def mask(self, state: State) -> tuple[MaskEntry, ...]:
        self._validate_state(state)
        if state.status != "open":
            return tuple(MaskEntry(a, f"state_{state.status}") for a in self.actions)
        last, bits = self._prefix(state)
        return tuple(MaskEntry(a, self._reason(a, last, bits, len(state.selections))) for a in self.actions)

    def _mark_dead_end(self, state: State) -> State:
        last, bits = self._prefix(state)
        if any(self._reason(a, last, bits, len(state.selections)) is None for a in self.actions):
            return state
        return replace(state, status="dead_end", reason="no_enabled_action")

    def initial(self) -> State:
        return self._mark_dead_end(State(self._id))

    def step(self, state: State, action: Action) -> State:
        self._validate_state(state)
        if state.status != "open":
            raise Rejected(f"state_{state.status}")
        if not isinstance(action, (Append, Close)):
            raise Rejected("unknown_action")
        last, bits = self._prefix(state)
        if reason := self._reason(action, last, bits, len(state.selections)):
            raise Rejected(reason)
        if isinstance(action, Append):
            return self._mark_dead_end(replace(state, selections=(*state.selections, action)))
        result = construct_closed(
            self._core,
            tuple(self._positions[a].placement for a in state.selections),
            ring_window=self.ring_window,
            path_limit=self._path_limit,
        )
        return replace(state, status="terminal" if result.valid else "rejected", reason=result.reason, outcome=result)
