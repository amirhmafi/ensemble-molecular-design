# Portability and attribution

## Input and output contract

- `Core.from_reference` takes one connected heavy-atom reference graph with
  contiguous protected maps `1..N` and exactly two distinct, ordered, single
  bond exits. `BuildingBlock.from_smiles` takes a caller's mapped `[*:1]` and
  `[*:2]` ports, with typed mate chemistry and bond annotations. No reference,
  fragment set or policy checkpoint is loaded by default.
- `ReceptorEnsemble` takes equal, ordered atom IDs, matched elements and the
  same pocket indices for all members. Coordinates and the core reference
  are in Å. The caller establishes the common frame and verifies atom
  correspondence; there is no receptor preparation or frame selection.
- Fixed-graph DDPM training consumes explicit graph/pocket/pose batches.
  Coordinates are converted to pocket-relative normalized units before the
  masked epsilon-prediction loss; reported poses are back in Å.
- Quality control returns failure reasons and raw metrics in the receptor
  frame. Report raw attempts, technical failures, distinct graphs and
  strict passes separately. Use new scorer instances and seed domains for
  verification, and supply exact-identity exclusions explicitly.

## Behaviors retained and changed

| Component | Retained | Portable change |
| --- | --- | --- |
| Macrocycle construction | Indexed orientations, suffix bitset reachability, sanitized closure audit, chordless shared-cycle witnesses and stereo round trip | The scaffold size, ordered exit IDs, mate chemistry and ring window are inputs. Close is labeled `close`; the environment identity incorporates the new contract. This is still a two-exit single-closure environment, not a general synthesis planner. |
| Reverse transitions and GFlowNet | Exact rooted interval filtering then forward replay; unresolved searches return no parent set. Conditional-success trajectory balance with the certified parent count and a separate importance-weighted failure term. | Training accepts a reward callback and matching budgets instead of a campaign journal. It runs on CPU; no automatic restart, policy or data download. |
| Chemical and structural rewards | The ligand-only floor, four-power chemical objective, deterministic conformer search and deduplication; receptor-aware restrained MMFF94s and pass fractions over all requested attempts. | Core maps and receptor banks are explicit. Structural draws can use a static member or uniform sampling with replacement. Cache scope is one scorer (bank, condition, phase and seed); keep the same seed domain when comparing matched starts across receptor conditions. |
| Coordinate DDPM | Pocket-conditioned Cartesian denoiser, linear DDPM schedule, masked noise loss, optional capped energy gradients on the clean estimate, and late simultaneous bond corrections with the same posterior coefficients. | Caller supplies minibatches, bond coefficients, and model states. CPU uses unfused AdamW; the portable interface does not reimplement a study-specific training scheduler, dataset or pretraining run. |
| Graph-to-pose handoff | A certified isomeric graph and mapped core condition a graph-preserving pose sampler. Separate implementations support anchored partial DDPM and native fixed-graph PocketXMol docking. | The caller chooses the pose generator. Structural-reward policy training can use conventional refinement; neither docking nor coordinate diffusion is jointly trained with that policy. No learned advantage follows from this wiring. |
| Structural QC | MMFF94s equilibrium geometry, specified stereo, full-receptor overlap, intraligand overlap beyond three bonds, symmetry-minimized no-fit core RMSD and crop contact. | Only portable geometry gates are applied. No input-derived experimental coordinate target or historical gate is implied. Ring/junction/core metrics without a relevant reference are not applicable; macrocycle scoring supplies these references. Different input structures or QC contracts need not produce the same exclusions or counts. |

## Numerical verification scope

The offline suite uses authored synthetic fixtures. It checks that exact
reverse sets match exhaustively enumerated small graphs, that a successful
trajectory-balance update changes the policy and log-normalization, and
that scored attempts are neither dropped on failure nor re-evaluated within
one cache. The pose checks distinguish fixed graph identity from 3D
stereochemistry: the latter can still fail and must pass coordinate QC.

The coordinate denoiser is designed to transform under proper rigid
motions. A paired path comparison must transform the initial noise and
each subsequent innovation, not just reuse a random seed. With well
separated neighbors the CPU fixtures agree within floating-point tolerance.
At a distance tie, numerical rounding can change the selected neighbors
after rotation; no general bitwise or near-tie equivariance is guaranteed.
Tests of bond correction concern simultaneous endpoint updates, centroid
preservation and residual reduction, not exact enforcement in finite steps.
For meaningful anchored placement use at least three noncollinear mapped
core atoms; a two-point fit does not determine roll about the connecting
axis.

The CPU invariant suite exercises native update and mask semantics with
injected numerical inputs. The separate [public GPU example](../examples/README.md)
exercises the pretrained checkpoint, upstream structure preprocessing,
and native chemical decoding on one public case.

## Optional pretrained runtime

The core package does not import PyG, Open Babel or the upstream model
on import. The [isolated dependency lock](../requirements/pocketxmol-cu128.lock.txt)
declares the qualified Linux CUDA runtime for the public example. Use a separate interpreter
and a trusted checkout of the pinned
[PocketXMol source](https://github.com/pengxingang/PocketXMol/tree/65488cf635c856101dbe703ac97e2f10f58e005c).
The adapter requires the published weights and matching configuration from
[Zenodo](https://zenodo.org/records/17801271) and checks their digests before
strict, weights-only loading. No code or weights are bundled or fetched by
the adapter. Supply explicit native task settings and aligned receptor
files. One view is the ordinary sampler; consensus retains the four- and
twelve-view modes. The pinned atom/bond/logit handling delegates to
upstream code; reductions average predictions on a shared ligand state,
not receptor coordinates.

## Attribution and limitations

- The pretrained pocket encoder, denoiser, noiser and decoder are
  [PocketXMol (Peng et al.)](https://doi.org/10.1016/j.cell.2026.01.003),
  derived upstream from MolDiff. The source is MIT; the separate model
  deposit is listed under CC BY 4.0. Open Babel is a separately installed
  upstream dependency with GPL terms, not redistributed here.
- The project contribution is the research implementation of consensus,
  graph construction and exact-parent accounting, structural feedback,
  physics interventions and paired evaluation. The underlying
  [trajectory balance](https://arxiv.org/abs/2201.13259) and
  [DDPM](https://arxiv.org/abs/2006.11239) algorithms are published; bond
  correction is inspired by iterative constraint algorithms and does not
  guarantee convergence. RDKit supplies ETKDG, MMFF94s, SA and QED.
- AI-assisted development used GitHub Copilot, Claude and ChatGPT. See the
  [MIT license](../LICENSE) for rights-cleared project code and
  [third-party notices](../THIRD_PARTY_NOTICES.md) for separate terms.
- Agreement on a synthetic fixture is not numerical parity with the source
  studies. Matching a seed does not promise bitwise replay across library,
  device or platform changes. Equal receptor weights are not thermodynamic
  populations. Better local bond geometry need not improve joint QC, binding
  or activity.
