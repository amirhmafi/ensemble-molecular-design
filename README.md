# Ensemble Molecular Design

**Design molecular graphs and poses against more than one receptor conformation.**
A single pocket snapshot can favor molecules that fit only that geometry. This
project implements two ways to use an aligned ensemble: combine receptor-
conditioned predictions during diffusion, or use structural feasibility to
shape the reward for a graph generator. Receptors, scaffolds and training
pairs are supplied by the caller.

![Receptor-ensemble diffusion: a shared noisy ligand is scored against each pocket, then the predicted logits and positions are averaged before one native update.](docs/figures/ensemble-consensus.svg)

| Research implementation | What it does |
| --- | --- |
| [Ensemble consensus](docs/methodology.md#ensemble-conditioned-diffusion) | Evaluates the same noisy ligand in each pocket with a frozen PocketXMol denoiser. Averages atom/bond logits and position predictions separately, then performs one native update. |
| [Structure-aware GFlowNet](docs/methodology.md#structure-aware-gflownet) | Builds scaffold-constrained macrocycles with typed actions and certified closure. A masked transformer learns by trajectory balance using exact reverse history counts and a feasibility-adjusted chemical reward. |
| [Physics-guided coordinate DDPM](docs/methodology.md#physics-guided-ddpm) | Denoises fixed-graph Cartesian poses with an equivariant model. Optional capped energy gradients or iterative bond correction intervene in the reverse update. |
| [Graph-to-pose evaluation](docs/methodology.md#integrated-molecular-generation) | Passes the certified atom order to coordinate diffusion or fixed-graph PocketXMol docking, then applies geometric QC and counts distinct molecular identities without dropping failed attempts. |

The consensus reduction is $\bar Y_t=K^{-1}\sum_{k=1}^K f_\theta(S_t,R_k)$.
For a successful graph history, the trajectory-balance residual is
$\log Z_{\mathrm{eff}}+\log P_F(\tau)+\log k(G)-\log R(G)$, with certified
parent count $k(G)$ and
$R(G)=R_{v2}(G)[0.10+0.90\,n_{\mathrm{pass}}/m]$.
The coordinate sampler uses the DDPM posterior
$x_{t-1}=A_t\widehat{x}_0+B_t x_t+\sqrt{\widetilde\beta_t}\,z$;
guidance changes the predicted noise, whereas bond correction changes
the clean estimate. The graph and pose models are **not jointly trained**.

## Run the examples

Python 3.12 with [uv](https://docs.astral.sh/uv/). Install once, then run
the synthetic example entirely offline:

```sh
uv sync --locked
CUDA_VISIBLE_DEVICES='' UV_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
uv run --locked --offline --no-sync python -B examples/cpu_demo.py --out outputs/cpu-demo
make test
```

**CPU result:** 9 distinct graphs from 16 independent proposals; 32/36
conventional structural attempts passed QC. The custom DDPM completed
training and sampling, but **0/16 learned poses passed strict QC**.
**Optional GPU:** the [pretrained public-structure example](examples/README.md#optional-gpu-public-structures-and-pretrained-pocketxmol)
uses an isolated CUDA environment. It verifies repeated-static parity,
native decoding and fixed-graph anchors on two aligned public structures.
See the [reproduction guide](examples/README.md) for pinned assets, seeds,
runtime, rejection counts and output formats.

## What the results establish

The examples establish execution and reproducibility on the recorded
runtimes, not scientific superiority. Equal-weight consensus is not a
physical population model, and averaging positions can blend incompatible
poses. Bond correction is approximate. The [portable QC](docs/portability.md)
differs from the original historical evaluator; geometric feasibility is
not evidence of binding, biological activity, or synthesizability.

The project implements the consensus adapter, graph environment and exact
reverse accounting, structural reward integration, and pose/QC workflow.
PocketXMol is pretrained upstream; trajectory balance and DDPM are published
methods. Development and verification included AI assistance. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff).

