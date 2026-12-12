# Reproducing the demonstrations

These are local functional demonstrations, not performance or binding
benchmarks. Neither example uses a private structure, trained project model,
or historical result. All generated files go under the ignored `outputs/`
directory. Use a fresh output path for each run.

## Offline CPU: graph construction to 3D poses

First install the core dependencies with `uv sync --locked` on Python 3.12.
With those dependencies installed, run from the repository root:

```sh
CUDA_VISIBLE_DEVICES='' UV_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
uv run --locked --offline --no-sync python -B examples/cpu_demo.py --out outputs/cpu-demo
```

[`cpu.json`](cpu.json) specifies every random seed and draw budget. The five
noncollinear scaffold atoms come from an independently embedded cyclododecane
reference. Five typed two-port fragments supply the construction actions.
Three synthetic 12-atom pockets have the same marker order and are already
in one Cartesian frame. No files are downloaded and no GPU is required.

The runner trains the actual GFlowNet with trajectory balance and
structure-aware rewards. It uses a separate policy RNG and structural
scorer for post-training sampling; those scores do not update the policy.
The coordinate denoiser is trained separately on conventional aligned
poses that passed QC. On a fixed subset of new proposals, it runs unguided
DDPM, capped physical guidance, late bond correction, and anchored partial
DDPM on matched graph-keyed draw seeds. No joint training is involved.

| Observed on the locked CPU environment | Result |
| --- | ---: |
| GFlowNet updates / raw training proposals / scored requests | 3 / 24 / 24 |
| Independent raw proposals / valid constructions / distinct graphs | 16 / 16 / 9 |
| Distinct graphs with chemical objectives evaluated | 9 |
| Fresh conventional structural attempts passed | 32/36 |
| Distinct graphs with a conventional structural pass | 9 |
| Coordinate DDPM training pairs passed / attempted | 11/12 (6 graphs) |
| Coordinate DDPM optimizer updates | 32 |
| Learned poses passing portable QC | 0/16 (4 per mode) |
| Separate conventional and translated QC controls | 1/1 and 0/1 |

Four conventional QC failures and the one rejected training pair remain
in their respective denominators. None of the finite learned poses passed
all geometric gates; common failures included junction angle, internal
overlap and receptor overlap. The intentionally translated control failed
in-frame core and pocket contact. A short training run passing software
checks is not evidence of effective generalization.

Input contracts: coordinates are in Å, atom positions and graph rows share
canonical SMILES order, and anchors are ordered by scaffold map. The first
denoiser batch is `[2,19,3]` ligand coordinates, `[2,19,20]` ligand features,
`[2,19,19]` bond codes, `[2,12,3]` pocket coordinates and `[2,12,70]` pocket
features; masks cover padded ligand positions. Relative coordinates use
the pocket centroid and a 4 Å scale. In repeated runs on the same lock and
host, `results.json` and `representatives.sdf` matched byte-for-byte. An
observed run took approximately **8 s** of timed workflow and **522 MiB**
of peak process RSS; timings exclude dependency installation and vary by
host.

## Optional GPU: public structures and pretrained PocketXMol

The public inputs are [8C7Y](https://www.rcsb.org/structure/8C7Y), chain A
(BRAF V600E with TXV), and [8C7X](https://www.rcsb.org/structure/8C7X), chain A
(wild-type BRAF with the same ligand). The bound reference is
[TXV](https://www.rcsb.org/ligand/TXV) at author residue A 819 in 8C7Y.
Credit the entry depositors; [wwPDB archive files are CC0](https://www.wwpdb.org/about/usage-policies).
The model is [PocketXMol (Peng et al.)](https://doi.org/10.1016/j.cell.2026.01.003):
MIT software at the pinned revision, with a separate
[CC BY 4.0 model deposit](https://zenodo.org/records/17801271). Nothing from
the optional environment, weights or source data is bundled.

One-time setup on Linux x86-64 with Python 3.12:

```sh
uv venv .venv-pocketxmol --python 3.12
uv pip sync --python .venv-pocketxmol/bin/python requirements/pocketxmol-cu128.lock.txt
mkdir -p assets/public
curl -q -fL https://files.rcsb.org/download/8C7Y.pdb -o assets/public/8C7Y.pdb
curl -q -fL https://files.rcsb.org/download/8C7X.pdb -o assets/public/8C7X.pdb
curl -q -fL 'https://models.rcsb.org/v1/8c7y/ligand?auth_asym_id=A&auth_seq_id=819&encoding=sdf' \
  -o assets/public/8C7Y-TXV.sdf
```

Prepare a separate copy of the official
[PocketXMol checkout at `65488cf`](https://github.com/pengxingang/PocketXMol/tree/65488cf635c856101dbe703ac97e2f10f58e005c),
following its instructions for the public sampling checkpoint and training
configuration. Set `POCKETXMOL_DIR` to that checkout. Defaults under that
checkout are `data/trained_models/pxm/checkpoints/pocketxmol.ckpt` and
`data/trained_models/pxm/train_config/train.yml`; use `--checkpoint` and
`--train-config` if the archive is unpacked elsewhere. The script verifies
the pinned commit, both artifact digests, and the files in
[`pocketxmol_public.json`](pocketxmol_public.json) before model inference.
The PDBs are pinned as complete files. For TXV, the pin covers the
SDF molecular block (count, atom, bond and property lines through `M  END`);
the server's request IDs, timestamps and timing fields are not reproducible.

```sh
CUDA_VISIBLE_DEVICES=0 UV_PROJECT_ENVIRONMENT=.venv-pocketxmol UV_OFFLINE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8 \
uv run --locked --offline --no-sync python -B examples/pocketxmol_demo.py \
  --upstream "$POCKETXMOL_DIR" --public-assets assets/public --out outputs/pocketxmol-demo
```

The example was qualified on an RTX 5090 with PyTorch 2.7.0+cu128,
PyG 2.6.1 and RDKit 2024.9.6. The isolated interpreter occupied about
**6.9 GiB** on disk, plus a **243.5 MB** checkpoint. On the observed
run, the full task took **37.45 s**, with **341 MiB** peak PyTorch
allocation, **426 MiB** reserved by its allocator, and about **2.22 GiB**
process RSS. These GPU numbers are not total system VRAM consumption.

### Input qualification and measured outputs

The two proteins are aligned by a proper rigid fit on **273 exact-match
C-alpha labels**. Post-fit RMSD was **0.153 Å**. The ligand fixes the origin
and 7 Å contact crop on the reference. The crop contains **351 heavy atoms
from 43 equally typed residues** with identical atom inventory and order
in both structures; the cropped members differ by **0.223 Å** RMSD.
The prepared inputs were checked against the actual native model batches.
The deposited ligand provides 34 heavy atoms supported by the model and
six noncollinear fixed-ring atoms with two distinct junctions for docking.

| Native execution | Receptor slots | Batch forwards | Updates | Decoded connected / raw | Portable QC pass / raw | Sampling wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-receptor generation | 1 | 100 | 100 | 2/2 | 2/2 | 3.71 s |
| Identical-receptor consensus | 4 | 400 | 100 | 2/2 | 2/2 | 13.22 s |
| Two-public-member consensus (`A,B,A,B`) | 4 | 400 | 100 | 2/2 | 2/2 | 13.18 s |
| Fixed-graph TXV pose generation | 1 | 100 | 100 | 1/1 | 1/1 | 3.33 s |

All generations used 34 ligand slots per proposal with no ligand entries
fixed. The native full prior starts generation; TXV sets the slot count and
pocket reference, not a protected graph in those arms. The batches had
`[68]` atom labels, `[1122]` bond half-edges, and `[68,3]` coordinates.
Each forward evaluated the batch of two; thus the three generation arms
used 200, 800 and 800 molecule-level forwards, respectively. Runtime hooks
confirmed the same noisy atom, bond and coordinate tensors for every
member at a step. The repeated-static control matched its single-receptor
counterpart exactly for final prediction heads, the full updated atom,
bond and coordinate traces, and decoded identities. The fixed-graph dock
retained the exact native-decoded isomeric graph. The anchored-coordinate
RMSD was **2.68e-6 Å** (maximum displacement **3.81e-6 Å**).

All final public proposals decoded and passed this example's QC, so there
were **zero final public rejections**. One identical-seed replay on the same
GPU and optional lock matched the numerical records (excluding measured time
and allocator fields) and exported SDF bytes. RDKit aromaticity warnings appeared
inside the native reconstruction before its recovery succeeded; these
are not counted as additional proposals. The same 8C7Y receptor supplies
the full-protein QC context and one conditioning view. The counts are not
independent replicates, do not establish superiority, and the public
structures are not certified absent from pretrained data.

### Files and troubleshooting

- `manifest.json` stores the resolved seed/configuration and source
  digests; study metadata and local absolute input paths are not recorded.
  These demonstrations were uncommitted and are identified as local
  functional runs. `results.json` retains every attempted outcome;
  `runtime.json` records resource measurements. The GPU run also writes
  its preparation and repeated-static receipts.
- `representatives.sdf` contains a few finite conformers and explicit
  `demo_status` values. An SDF marked `qc_rejected` is not a candidate
  recommendation. The output folders and prepared receptors are not part
  of the candidate source tree.
- Use separate CPU and CUDA environments. If native imports fail,
  synchronize the optional lock; it includes the upstream import-time
  peptide builder even for this small-molecule task. Do not replace the
  native decoder to bypass an import or reconstruction failure.
- A public asset digest mismatch means the archive representation has
  changed in the pinned portion. Verify revision and preprocessing rather
  than disabling the check. A pocket-order failure usually indicates mismatched or unaligned
  inputs. Do not alter the parity tolerances to get a passing result.
- Select a free local GPU before running the optional example. It needs a
  driver compatible with the CUDA 12.8 wheels and the matching PyG
  scatter/cluster wheels. Only the recorded device/runtime is qualified;
  platform-wide byte replay is not claimed.
