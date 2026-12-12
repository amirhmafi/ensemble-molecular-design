# Methodology

The project uses externally supplied receptor conformations in two ways:
inference-time prediction consensus and feasibility feedback for learning a
graph policy. The coordinate DDPM and native PocketXMol adapter are separate
pose backends. [Portability notes](portability.md) describe contract changes
and the limits of numerical verification.

## Ensemble-conditioned diffusion

![Ensemble-consensus architecture.](figures/ensemble-consensus.svg)

The [adapter](../src/ensemble_molecular_design/consensus.py) wraps the
frozen upstream PocketXMol denoiser; it does not change its trained model,
noiser, schedules or decoder. Write $S_t=(a_t,b_t,X_t)$ for one shared
noisy ligand batch: indexed atom and half-edge states and Cartesian
positions. For member $k$, change only the pocket Cartesian coordinates
and pocket-local kNN edges in the forward input. The batch must otherwise
agree on ligand layout, atom/edge masks, pocket features, pocket batch
IDs and center. The caller owns atom correspondence and rigid alignment.

With $N$ ligand atoms and $E$ half-edges across a batch, each forward
returns atom logits $A_k\in\mathbb R^{N\times C_a}$, bond logits
$B_k\in\mathbb R^{E\times C_b}$ and positions
$X_k\in\mathbb R^{N\times3}$ in the same frame:

$$
\bar A=\frac1K\sum_k A_k,\qquad
\bar B=\frac1K\sum_k B_k,\qquad
\bar X=\frac1K\sum_k X_k .
$$

The code averages raw logits, not probabilities or atom/bond decisions.
It reduces the other floating outputs required by the sampler in the same
way. The native update consumes these predictions once per timestep;
there are $T$ updates and $KT$ batch forwards. Receptor coordinates are
**not** averaged. The [runtime](../src/ensemble_molecular_design/pocketxmol.py)
bypasses the reducer for $K=1$ and supports $K=4,12$ ensemble slots.

The mean is permutation invariant in exact arithmetic; different
reduction orders can change floating-point results. For $K=12$ the
implementation accumulates differences relative to the first prediction
and restores that prediction after the mean, preserving repeated-identical
values. Repeated-static parity uses the same noisy ligand and seed and
compares the updated trajectory, not just final geometry. It matched
exactly in the [pretrained public case](../examples/README.md).

A position mean between modes can put atoms in empty space, create
clashes or distort geometry. It is neither a Boltzmann average nor
an exact posterior marginal over receptors. A repeated slot increases
that receptor's weight. A fixed-mask guard checks exact preservation of
protected atom and edge entries at every step, but does not establish
that a free output is chemically valid; native decoding and QC follow.

## Structure-aware GFlowNet

![Masked transformer policy and exact-parent trajectory balance.](figures/gflownet.svg)

### Construction and policy

The [environment](../src/ensemble_molecular_design/macrocycle.py) uses a
protected scaffold with two ordered exits. A state is the indexed
history of oriented two-port fragment additions. `Append(block, port)`
uses the selected incoming port; `Close` joins the active terminus to
the second scaffold exit. Typed mate chemistry, valence reservations,
remaining depth and a suffix reachability bitset remove impossible
actions before softmax. The final close is independently sanitized
and checked for the exact core and port inventory, shared chordless
cycles within the configured ring window, and stereochemistry.

The [forward transformer](../src/ensemble_molecular_design/gflownet.py)
encodes a learned root token and additive block, orientation and
sinusoidal position embeddings. The last occupied token yields one
logit per indexed action; padding and illegal actions are masked.
Absorbing failures remain in the trajectory log.

### Exact reverse transitions and loss

Removing the last append uniquely recovers a nonterminal history.
The merged terminal graph $G$ can have several indexed incoming
histories. The [reverse index](../src/ensemble_molecular_design/reverse.py)
enumerates induced scaffold matches and exit-separating bridges, prunes
incompatible intervals by rooted graph matching, and replays the
remaining routes through the forward rules. Only routes reproducing
the canonical isomeric graph count. If the query budget runs out,
there is no certified parent count and the training update stops.

For the $k(G)$ certified incoming histories, $P_B$ is $1/k(G)$ at
the terminal and $1$ for ordinary prefix deletion. On a successful
trajectory $\tau$, the residual and loss are

$$
\Delta_\tau=\log Z_{\mathrm{eff}}+\log P_F(\tau)-\log R(G)+\log k(G),
\qquad
L_{\mathrm{TB}}=\operatorname{mean}_{\tau\ \mathrm{successful}}\Delta_\tau^2 .
$$

The rollout behavior policy is
$q(a\mid s)=(1-\epsilon)P_F(a\mid s)+\epsilon U_{\mathrm{legal}}(a\mid s)$.
On all attempts, define $w_\tau=P_F(\tau)/q(\tau)$ and an absorbing failure
indicator $F_\tau$. The implementation adds
$\lambda\operatorname{mean}[\operatorname{stopgrad}(w_\tau F_\tau)\log P_F(\tau)]$
as the score-function term for the unconditional failure constraint.
The multiplier is updated separately by projected ascent using the
estimated failure rate and the configured cap. Construction failures get
no fabricated terminal reward. At zero residual and with full support
the distribution conditional on success is proportional to $R$; a
finite fitted policy does not guarantee exact sampling.

### Chemical and structural rewards

In the [chemical evaluator](../src/ensemble_molecular_design/rewards.py),
$D$ is the mean exterior-heavy-atom RMSD over unordered conformer pairs
after proper fits on the mapped scaffold. Request eight molecule-seeded
ETKDGv3 conformers, minimize with ligand-only MMFF94s, retain only finite
converged conformers and deduplicate at exterior RMSD $\leq0.25$ Å.
With $S=\mathrm{clip}[(10-\mathrm{SA})/9,0,1]$ and RDKit $Q=\mathrm{QED}$,

$$
R_{v2}(G)=\max\!\left(10^{-6},
\left[0.50e^{-D/(1\,\mathring{\mathrm A})}+0.25S+0.25Q\right]^4\right).
$$

Fewer than two usable conformers or an unevaluable objective returns
the marked floor. The weights, exponent and floor are fixed; they are
not fitted by trajectory balance. The dispersion term is a ligand-only
geometric proxy, not binding preorganization or an affinity estimate.

For the [structural reward](../src/ensemble_molecular_design/evaluation.py),
request $m$ separate graph/phase-seeded conformer–receptor trials. Use
either one fixed receptor or uniform draws **with replacement** from
the supplied bank. Scaffold-align each ETKDG start and minimize the
intramolecular MMFF94s energy with core and stereo restraints and a
soft repulsion against fixed receptor atoms. Then apply the geometry QC:

$$
R(G) = R_{v2}(G)\left[0.10+0.90\frac{\sum_{j=1}^{m}\mathbf 1\{\mathrm{QC}_j\}}
{m}\right].
$$

Technical failures stay in $m$. This scorer is conventional, not learned
docking. It caches structural scores within a bank, receptor condition
and phase. Independent final sampling uses the frozen policy without
exploration or updates, separate seed domains and a common evaluator.
Count raw proposals, usable structures and distinct successes separately.

## Physics-guided DDPM

![Coordinate DDPM with optional energy guidance or bond correction.](figures/physics-guided-ddpm.svg)

### Coordinate model

The [denoiser](../src/ensemble_molecular_design/denoiser.py) conditions on
ligand atom features, stereochemistry, bond types, and an ordered receptor
pocket. Center coordinates on the pocket centroid and divide by the
configured Å scale $L_s$. Ligand tensors are padded to $[B,L,3]$ and
$[B,L,F_l]$, bond codes to $[B,L,L]$, and pocket coordinates to $[B,P,3]$.

Scalar messages use radial distance features and bond labels. A Cartesian
readout combines ligand and pocket displacement vectors, position and
centroid terms, and chirality-sensitive vectors from ordered tetrahedra.
The returned noise is $\epsilon_\theta=\sigma_t x_t+a_t v_\theta$.
The architecture is designed for proper rotations and translations, not
reflection invariance. Floating-point tie changes in the distance-sorted
neighborhood can break pathwise agreement. Transformation tests rotate
the initial Gaussian and each subsequent innovation as well as the inputs.

For $\alpha_t=1-\beta_t$,
$\bar\alpha_t=\prod_{j=1}^{t}\alpha_j$,
$a_t=\sqrt{\bar\alpha_t}$, and $\sigma_t=\sqrt{1-\bar\alpha_t}$,
the [forward and training paths](../src/ensemble_molecular_design/ddpm.py)
sample

$$
x_t=a_t x_0+\sigma_t\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

[Training](../src/ensemble_molecular_design/training.py) minimizes mean
squared noise error over the active ligand coordinates, averaging each
ligand's atomwise error before averaging the batch. At inference
$\widehat x_0=(x_t-\sigma_t\epsilon_\theta)/a_t$. A DDPM step samples

$$
x_{t-1}=A_t\widehat x_0+B_t x_t+\sqrt{\widetilde\beta_t}\,z,
\quad
A_t=\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},
\quad
B_t=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},
\quad
\widetilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}.
$$

The final step has no innovation. Padding is held at zero. The base
coordinate sampler also offers reduced-step DDIM; the two interventions
below use ancestral DDPM.

### Differentiable guidance

The [physical score](../src/ensemble_molecular_design/guidance.py) is
the negative of a nonnegative energy on $\widehat x_0$ after converting
it back to Å. The steric term averages squared positive van der Waals
overlaps ($[r_{ij}-d_{ij}-\mathrm{slack}]_+$) over active ligand atoms,
using a smoothed distance $d_{ij}$. The optional strain term averages
$\tfrac12k_e(\ell_e-\ell_{0e})^2$ over active bonds and divides by an
energy scale; bond lengths and stiffness are in nm and kJ/mol/nm².
It is a geometry objective, not a calculated binding energy.

Let $g=\nabla_{x_t}[-E(\widehat x_0)]$, including differentiation
through the denoiser, and $\delta=\lambda\sigma_t g$.
The unscaled posterior mean shift in Å is
$u=L_s A_t(\sigma_t/a_t)\delta$. In the configured late window, use
$\epsilon'=\epsilon_\theta-s\delta$, with
$s=c/\max(c,\max_i\|u_i\|_2)$ and displacement budget $c$ in Å.
This caps the largest **mean shift per atom**; it does not constrain the
Gaussian innovation or total motion. Zero strength uses the unguided
update and the same noise stream.

### Iterative bond correction

The [projector](../src/ensemble_molecular_design/projection.py) computes
$r_e=\|x_i-x_j\|-\ell_{0e}$ for every active edge $(i,j)$ and moves its
endpoints by opposite increments along the unit bond direction.
It sums simultaneous corrections with an incidence matrix and scales
them by $0.5/\max(1,d_{\max})$, where $d_{\max}$ is the largest active
bond degree of the molecule. This preserves the arithmetic centroid
of active atoms. Coincident endpoints have no defined direction and
are flagged. The late reverse sampler substitutes the corrected clean
estimate into the same posterior coefficients and variance.

This is iterative, approximate bond-length correction. It is not an
exact constraint solver and neither residual reduction nor a favorable
bond RMSE implies correct angles, torsions, stereo, or pose placement.

## Integrated molecular generation

![Integrated molecular graph, pose generation, and evaluation workflow.](figures/graph-to-pose.svg)

The [pipeline](../src/ensemble_molecular_design/pipeline.py) takes a
closed graph, a deterministic representative construction history, and
the canonical atom order with its scaffold map. Pose generation changes
coordinates, not bond or atom identities. Coordinate DDPM can start
from noise or from a partially noised aligned conformer, replacing
the selected core coordinates of the clean estimate. In fixed-graph
PocketXMol docking, the adapter puts the scaffold first for the native
task, guards fixed atom/bond/coordinate entries, and inverts the permutation
before returning to the canonical order. Three noncollinear anchors are
needed for a well-determined rigid reference.

[Portable QC](../src/ensemble_molecular_design/qc.py) recomputes specified
stereo from coordinates, compares bonds and junctions to graph-derived
MMFF94s equilibria, checks ligand and full-receptor overlap, and measures
in-frame scaffold RMSD and crop contact. Tests distinguish a small
bond residual from complete geometric feasibility. The portable predicate
is deliberately not the original historical evaluator; it takes explicit
geometry and has no historical input-specific gates.

An attempted graph may fail construction, pose generation, decoding or
QC. Raw counts retain these failures and repeats; a molecule counts as
feasible once per arm if at least one eligible trial passes. The canonical
isomeric SMILES gives identity, not a claim of chemical novelty. The
two independently trained models do not form a jointly optimized system.
See the [demo outputs and limitations](../examples/README.md) and
[attribution inventory](../THIRD_PARTY_NOTICES.md).
