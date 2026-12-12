"""Bounded inverse of the two-port terminal map, with exact forward replay."""

from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Literal

from rdkit import Chem

from .macrocycle import Append, Close, Fragment, LinkerEnvironment, Rejected, State

History = tuple[Append, ...]
AtomLabel = tuple[int, int, int]  # element, formal charge, isotope
Adjacency = dict[int, dict[int, str]]
Signature = tuple[tuple[tuple[AtomLabel, int, int], ...], tuple[str, ...]]
IntervalChoices = Callable[[int, int], tuple[Append, ...]]


class BudgetExceeded(RuntimeError):
    """A cap was reached before the full parent set could be certified."""


class _Budget:
    def __init__(self, work: int, deadline: float) -> None:
        self.work, self.deadline = work, deadline
        self.counts: Counter[str] = Counter()
        self.spent = 0

    def tick(self, name: str) -> None:
        self.spent += 1
        self.check()
        self.counts[name] += 1

    def check(self) -> None:
        if self.spent > self.work:
            raise BudgetExceeded("query_work_budget")
        if perf_counter() >= self.deadline:
            raise BudgetExceeded("query_wall_clock_budget")


@dataclass(frozen=True)
class ReverseResult:
    status: Literal["exact", "budget_exceeded"]
    histories: tuple[History, ...] | None
    wall_seconds: float
    counters: dict[str, int]
    stop_reason: str | None = None
    distinct_protected_atom_sets: int | None = None


def _graph(mol: Chem.Mol) -> tuple[dict[int, AtomLabel], Adjacency]:
    labels = {a.GetIdx(): (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope()) for a in mol.GetAtoms()}
    graph: Adjacency = {i: {} for i in labels}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        graph[a][b] = graph[b][a] = str(bond.GetBondType())
    return labels, graph


def _fragment_graph(fragment: Fragment) -> tuple[dict[int, AtomLabel], Adjacency]:
    labels = {i: (a.element, a.charge, a.isotope) for i, a in enumerate(fragment.atoms)}
    graph: Adjacency = {i: {} for i in labels}
    for i, j, kind in fragment.bonds:
        graph[i][j] = graph[j][i] = kind
    return labels, graph


def _signature(
    labels: dict[int, AtomLabel],
    graph: Adjacency,
    atoms: frozenset[int],
    start: int,
    end: int,
) -> Signature:
    # Necessary, not sufficient: no atom-order-dependent stereo or implicit-H flags enter the key.
    degrees = []
    kinds = []
    for i in atoms:
        inner = atoms.intersection(graph[i])
        degrees.append((labels[i], len(inner), int(i == start) + 2 * int(i == end)))
        kinds.extend(graph[i][j] for j in inner if i < j)
    return tuple(sorted(degrees)), tuple(sorted(kinds))


def _core_embeddings(
    labels: dict[int, AtomLabel],
    graph: Adjacency,
    core_labels: dict[int, AtomLabel],
    core_graph: Adjacency,
    exits: tuple[int, int],
    budget: _Budget,
) -> Iterator[dict[int, int]]:
    candidates = {
        i: tuple(j for j in labels if labels[j] == label and len(graph[j]) == len(core_graph[i]) + (i in exits))
        for i, label in core_labels.items()
    }

    def visit(mapping: dict[int, int], used: set[int]) -> Iterator[dict[int, int]]:
        if len(mapping) == len(core_graph):
            budget.tick("core_embeddings")
            yield mapping.copy()
            return
        i = min(
            core_graph.keys() - mapping.keys(),
            key=lambda k: (-len(core_graph[k].keys() & mapping.keys()), len(candidates[k]), -len(core_graph[k]), k),
        )
        matched_neighbors = core_graph[i].keys() & mapping.keys()
        choices = (
            graph[mapping[min(matched_neighbors)]].keys() & set(candidates[i]) if matched_neighbors else candidates[i]
        )
        for j in sorted(choices):
            budget.tick("core_match_trials")
            if j in used or any(core_graph[i].get(k) != graph[j].get(v) for k, v in mapping.items()):
                continue
            mapping[i] = j
            used.add(j)
            yield from visit(mapping, used)
            used.remove(j)
            del mapping[i]

    yield from visit({}, set())


def _walk(
    graph: Adjacency,
    start: int,
    budget: _Budget,
    *,
    omit: frozenset[int] = frozenset(),
) -> dict[int, int]:
    parent = {start: start}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        budget.tick("exterior_walk_vertices")
        for j in sorted(graph[i]):
            if j not in parent and not (i in omit and j in omit):
                parent[j] = i
                queue.append(j)
    return parent


def _bridge_intervals(
    graph: Adjacency,
    start: int,
    end: int,
    budget: _Budget,
) -> tuple[list[tuple[int, int]], list[frozenset[int]]] | None:
    parent = _walk(graph, start, budget)
    if len(parent) != len(graph):
        return None
    backwards = []
    while end != start:
        before = parent[end]
        backwards.append((before, end))
        end = before
    cuts, prefixes = [], [frozenset()]
    # An exit-separating bridge is on every exit path. Cutting one partitions the exterior.
    for a, b in reversed(backwards):
        left = _walk(graph, start, budget, omit=frozenset((a, b)))
        if b not in left:
            cuts.append((a, b))
            prefixes.append(frozenset(left))
    prefixes.append(frozenset(graph))
    return cuts, prefixes


class ReverseIndex:
    """The index is tied to one immutable environment; no guessed port metadata."""

    def __init__(self, env: LinkerEnvironment, *, cache_capacity: int = 0) -> None:
        if cache_capacity < 0:
            raise ValueError("Cache capacity must be nonnegative")
        self.env = env
        self._cache_capacity = cache_capacity
        self._certified: OrderedDict[str, tuple[tuple[History, ...], int]] = OrderedDict()
        # Use the exact templates resolved by the pinned environment, not a parallel vocabulary.
        core = env._core.template
        by_map = {a.GetAtomMapNum(): a.GetIdx() for a in core.GetAtoms()}
        self.exits = tuple(by_map[m] for m in env._core.exits)
        self.core_labels, self.core_graph = _graph(core)
        candidates: dict[Signature, list[Append]] = defaultdict(list)
        self.port_bonds: dict[Append, tuple[str, str]] = {}
        self.depth_cap = env._max_blocks
        for action in env.actions:
            if not isinstance(action, Append):
                continue
            fragment = env._positions[action].placement.fragment
            left, right = fragment.ports[action.port], fragment.ports[1 - action.port]
            labels, graph = _fragment_graph(fragment)
            candidates[_signature(labels, graph, frozenset(graph), left.atom, right.atom)].append(action)
            self.port_bonds[action] = (left.bond, right.bond)
        self.candidates = dict(candidates)

    def parents(self, smiles: str, *, max_work: int, max_seconds: float) -> ReverseResult:
        """Return all actual Close incoming histories, or explicitly no certified set."""
        if max_work < 1 or not isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("Reverse search budgets must be finite and positive")
        start = perf_counter()
        budget = _Budget(max_work, start + max_seconds)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetAtomMapNum() for a in mol.GetAtoms()):
            raise ValueError("Expected one sanitizable, unmapped molecular graph")
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        try:
            if self._cache_capacity:
                if (hit := self._certified.get(canonical)) is not None:
                    budget.check()
                    self._certified.move_to_end(canonical)
                    return ReverseResult(
                        "exact", hit[0], perf_counter() - start, {"cache_hit": 1}, distinct_protected_atom_sets=hit[1]
                    )
                budget.counts["cache_miss"] += 1
            labels, graph = _graph(mol)
            histories, core_sets = self._parents(canonical, labels, graph, budget)
            ordered = tuple(sorted(histories, key=lambda route: tuple(a.id for a in route)))
            budget.check()
        except BudgetExceeded as err:
            return ReverseResult("budget_exceeded", None, perf_counter() - start, dict(budget.counts), str(err))
        if self._cache_capacity:
            self._certified[canonical] = (ordered, len(core_sets))
            budget.counts["cache_insertions"] += 1
            if len(self._certified) > self._cache_capacity:
                self._certified.popitem(last=False)
                budget.counts["cache_evictions"] += 1
        return ReverseResult(
            "exact",
            ordered,
            perf_counter() - start,
            dict(budget.counts),
            distinct_protected_atom_sets=len(core_sets),
        )

    def _prepare_choices(
        self,
        choices: IntervalChoices,
        rooted: Callable[[int, int], "_RootedGraph"],
        last: int,
        budget: _Budget,
    ) -> IntervalChoices:
        return choices

    def _parents(
        self,
        canonical: str,
        labels: dict[int, AtomLabel],
        graph: Adjacency,
        budget: _Budget,
    ) -> tuple[set[History], set[tuple[int, ...]]]:
        prefixes: dict[History, State | None] = {(): self.env.initial()}
        tested_closes: set[History] = set()
        found: set[History] = set()
        core_sets: set[tuple[int, ...]] = set()

        def append(state: State, action: Append, route: History) -> State | None:
            if route not in prefixes:
                budget.tick("append_replays")
                try:
                    child = self.env.step(state, action)
                except Rejected:
                    budget.counts["masked_appends"] += 1
                    child = None
                if child is not None and child.status == "dead_end":
                    budget.counts["dead_end_appends"] += 1
                    child = None
                prefixes[route] = child
            return prefixes[route]

        def close(state: State, route: History) -> None:
            if route in tested_closes:
                budget.counts["duplicate_indexed_candidates"] += 1
                return
            tested_closes.add(route)
            budget.tick("close_replays")
            try:
                child = self.env.step(state, Close())
            except Rejected:
                budget.counts["masked_closes"] += 1
                return
            if child.status == "rejected":
                budget.counts["rejected_closes"] += 1
            elif child.status != "terminal" or child.outcome is None:
                raise RuntimeError("Frozen environment did not return an absorbing Close outcome")
            elif child.outcome.smiles == canonical:
                found.add(route)
                core_sets.add(
                    tuple(
                        i
                        for i, index in enumerate(child.outcome.atom_maps_in_smiles_order)
                        if index <= self.env._core.size
                    )
                )
            else:
                budget.counts["different_isomeric_terminal"] += 1

        def decompose(core_mapping: dict[int, int]) -> None:
            core = set(core_mapping.values())
            outer = graph.keys() - core
            exit_atoms = tuple(core_mapping[i] for i in self.exits)
            (left,), (right,) = (tuple(graph[i].keys() & outer) for i in exit_atoms)
            if left == right or any(graph[i][j] != "SINGLE" for i, j in zip(exit_atoms, (left, right), strict=True)):
                return
            ext = {i: {j: k for j, k in graph[i].items() if j in outer} for i in outer}
            intervals = _bridge_intervals(ext, left, right, budget)
            if intervals is None:
                return
            cuts, frontiers = intervals
            last = len(cuts) + 1
            cuts = [(exit_atoms[0], left), *cuts, (right, exit_atoms[1])]
            incoming = (right_atom for _, right_atom in cuts)
            outgoing = (left_atom for left_atom, _ in cuts)
            bonds = [graph[a][b] for a, b in cuts]
            starts, ends = tuple(incoming), tuple(outgoing)
            memo: dict[tuple[int, int], tuple[Append, ...]] = {}

            def choices(i: int, j: int) -> tuple[Append, ...]:
                if (i, j) not in memo:
                    budget.tick("interval_signatures")
                    key = _signature(labels, ext, frontiers[j] - frontiers[i], starts[i], ends[j])
                    memo[i, j] = tuple(
                        a for a in self.candidates.get(key, ()) if self.port_bonds[a] == (bonds[i], bonds[j])
                    )
                return memo[i, j]

            def rooted(i: int, j: int) -> "_RootedGraph":
                return _rooted_graph(labels, ext, frontiers[j] - frontiers[i], starts[i], ends[j])

            def visit(i: int, state: State, history: History) -> None:
                if i == last:
                    close(state, history)
                    return
                if len(history) == self.depth_cap:
                    return
                for j in range(i + 1 if len(history) + 1 < self.depth_cap else last, last + 1):
                    budget.tick("interval_visits")
                    for action in available(i, j):
                        budget.tick("indexed_action_candidates")
                        route = (*history, action)
                        if (next_state := append(state, action, route)) is not None:
                            visit(j, next_state, route)

            root = prefixes[()]
            if root is not None and root.status == "open":
                available = self._prepare_choices(choices, rooted, last, budget)
                visit(0, root, ())

        for mapping in _core_embeddings(labels, graph, self.core_labels, self.core_graph, self.exits, budget):
            decompose(mapping)
        return found, core_sets


@dataclass(frozen=True)
class _RootedGraph:
    keys: dict[int, tuple[AtomLabel, int, int]]  # atom labels, induced degree, ordered anchor flags
    edges: Adjacency


def _rooted_graph(
    labels: dict[int, AtomLabel],
    graph: Adjacency,
    atoms: frozenset[int],
    start: int,
    end: int,
) -> _RootedGraph:
    if start not in atoms or end not in atoms:
        raise ValueError("An interval must contain both attachment anchors")
    edges = {i: {j: kind for j, kind in graph[i].items() if j in atoms} for i in sorted(atoms)}
    keys = {i: (labels[i], len(edges[i]), int(i == start) + 2 * int(i == end)) for i in edges}
    return _RootedGraph(keys, edges)


def _isomorphic(source: _RootedGraph, target: _RootedGraph, budget: _Budget) -> bool:
    """Test a labelled induced bijection, not substructure containment."""
    if len(source.keys) != len(target.keys):
        return False
    by_key: dict[tuple[AtomLabel, int, int], list[int]] = defaultdict(list)
    for j, key in target.keys.items():
        by_key[key].append(j)
    candidates = {i: by_key.get(key, ()) for i, key in source.keys.items()}
    if not all(candidates.values()):
        return False
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def visit() -> bool:
        if len(mapping) == len(source.keys):
            return True
        remaining = source.keys.keys() - mapping.keys()
        i = min(remaining, key=lambda k: (len(candidates[k]), -len(source.edges[k].keys() & mapping.keys()), k))
        for j in candidates[i]:
            budget.tick("block_match_trials")
            if j in used or any(source.edges[i].get(k) != target.edges[j].get(v) for k, v in mapping.items()):
                continue
            mapping[i] = j
            used.add(j)
            if visit():
                return True
            used.remove(j)
            del mapping[i]
        return False

    return visit()


class ExactReverseIndex(ReverseIndex):
    """Filter by a necessary condition on each block of any successful Close.

    The builder uses disjoint connected copies, joined by single graph edges.
    After core removal the inter-copy edges therefore separate the two exits.
    Cutting them recovers the induced copies and ordered port anchors. Close
    checks atom and bond preservation after sanitization, so each true copy
    has the labelled bijection tested here. Existence of a bijection is tested
    per indexed action; neither atom automorphisms nor block stereo are used
    to merge actions. Replay still decides chemistry and terminal stereo.
    """

    def __init__(self, env: LinkerEnvironment, *, cache_capacity: int = 0) -> None:
        super().__init__(env, cache_capacity=cache_capacity)
        self._blocks: dict[Append, _RootedGraph] = {}
        for action in self.port_bonds:
            fragment = env._positions[action].placement.fragment
            labels, graph = _fragment_graph(fragment)
            self._blocks[action] = _rooted_graph(
                labels,
                graph,
                frozenset(graph),
                fragment.ports[action.port].atom,
                fragment.ports[1 - action.port].atom,
            )

    def _prepare_choices(
        self,
        choices: IntervalChoices,
        rooted: Callable[[int, int], _RootedGraph],
        last: int,
        budget: _Budget,
    ) -> IntervalChoices:
        kept: dict[tuple[int, int], tuple[Append, ...]] = {}
        before = [[0] * (self.depth_cap + 1) for _ in range(last + 1)]
        after = [[0] * (self.depth_cap + 1) for _ in range(last + 1)]
        before[0][0] = after[0][0] = 1
        # Count complete pre-mask indexed paths up to the depth cap without enumerating them.
        for i in range(last):
            if not any(before[i][:-1]):
                continue
            has_filtered_prefix = any(after[i][:-1])
            for j in range(i + 1, last + 1):
                budget.tick("interval_filter_visits")
                broad = choices(i, j)
                if not broad:
                    continue
                strict = ()
                if has_filtered_prefix:
                    target = rooted(i, j)
                    strict = tuple(a for a in broad if _isomorphic(self._blocks[a], target, budget))
                    if strict:
                        kept[i, j] = strict
                for d in range(self.depth_cap):
                    before[j][d + 1] += before[i][d] * len(broad)
                    after[j][d + 1] += after[i][d] * len(strict)
        budget.counts["candidate_histories_before_filter"] += sum(before[last])
        budget.counts["candidate_histories_after_filter"] += sum(after[last])
        return lambda i, j: kept.get((i, j), ())
