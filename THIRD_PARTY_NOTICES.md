# Attribution and third-party notices

## Scope

The source distribution and wheel do not bundle upstream repositories,
dependency wheels, pretrained weights, receptor structures, datasets,
or example run artifacts. Dependency and asset terms apply separately
from the terms of this project's code. The [MIT license](LICENSE) applies
only to rights-cleared original project code. It does not relicense
third-party software, checkpoints, public structures, or other assets.

## Models, published methods and public inputs

| Work | Use and attribution |
| --- | --- |
| **PocketXMol**, Peng et al., [*Cell* (2026)](https://doi.org/10.1016/j.cell.2026.01.003) | The optional adapter loads the separately supplied [pinned upstream source and MIT license](https://github.com/pengxingang/PocketXMol/blob/65488cf635c856101dbe703ac97e2f10f58e005c/LICENSE). Its pocket encoder, denoiser, native updates and decoder are upstream. PocketXMol credits [MolDiff](https://github.com/pengxingang/MolDiff), an MIT-licensed upstream lineage, not a model trained here. |
| **PocketXMol pretrained model** | Cite the separate [Zenodo deposit](https://doi.org/10.5281/zenodo.17801271), labeled CC BY 4.0. The example uses the public checkpoint and its matching training configuration. It verifies both digests and does not fetch either on import. |
| **Trajectory balance and transformers** | [*Trajectory balance: Improved credit assignment in GFlowNets*](https://arxiv.org/abs/2201.13259) and [Vaswani et al., *Attention Is All You Need*](https://arxiv.org/abs/1706.03762). The graph state, action masks, exact history enumeration and reward integration here are implementation work, not new trajectory-balance theory. |
| **DDPM and bond geometry** | [Ho, Jain and Abbeel, *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239). Bond correction is a geometric endpoint iteration inspired by the family of [SHAKE-style constraints](https://doi.org/10.1016/0021-9991%2877%2990098-5), not an implementation of SHAKE or LINCS. |
| **Cheminformatics and geometry** | [RDKit](https://www.rdkit.org/) provides stereochemistry, ETKDG conformers, MMFF94s, [SA](https://doi.org/10.1186/1758-2946-1-8) and [QED](https://doi.org/10.1038/nchem.1243). See [Riniker and Landrum](https://doi.org/10.1021/acs.jcim.5b00654) for ETKDG and [Kabsch](https://doi.org/10.1107/S0567739476001873) for proper rigid fitting. |
| **Public demonstration structures** | Cite the depositors of [PDB 8C7Y](https://doi.org/10.2210/pdb8C7Y/pdb), [PDB 8C7X](https://doi.org/10.2210/pdb8C7X/pdb), and the bound [TXV](https://www.rcsb.org/ligand/TXV) instance in 8C7Y. The [wwPDB archive policy](https://www.wwpdb.org/about/usage-policies) dedicates archive files under CC0 1.0. The input URLs and digests are in [pocketxmol_public.json](examples/pocketxmol_public.json). The offline example is independently constructed, not sampled from a structure dataset. |

## Software dependencies

| Layer | Inventory and terms |
| --- | --- |
| Core runtime | Python 3.12 under the PSF license. PyTorch, NumPy, SciPy and RDKit are installed separately. Their principal source licenses are BSD-style; distribution notices also cover additional incorporated components. Consult the actual wheels' included notices. |
| Development and build | `uv` (MIT/Apache-2.0), Hatchling (MIT), pytest (MIT), and Ruff (MIT) are tools, not vendored application code. The [core lock](uv.lock) lists runtime and development resolution. |
| Optional pretrained runtime | The [CUDA lock](requirements/pocketxmol-cu128.lock.txt) lists separately installed Torch/CUDA and PyG wheels, the RDKit build, Open Babel, Biopython, and further upstream dependencies. PyG and its extension sources have MIT licenses; NVIDIA-distributed components have their own terms. Open Babel's [GPL terms](https://github.com/openbabel/openbabel/blob/openbabel-3-1-1/COPYING) apply to that external dependency. No optional package, wheel, checkpoint, or CUDA library is redistributed here. Packaging this runtime as a bundled image or binary would need its own review. |

## Upstream MIT notices

- PocketXMol: Copyright (c) 2024 Peng Xingang.
- MolDiff: Copyright (c) 2023 Peng Xingang.

Both upstream projects use these MIT terms:

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Contributions and acknowledgments

Project-specific work comprises the shared-state consensus adapter,
constrained macrocycle environment and exact reverse accounting,
structure-aware reward wiring, coordinate guidance and bond correction,
graph-to-pose interfaces, and controlled execution and QC. The project
uses published algorithms and an upstream pretrained model. Acknowledgments:
AI-assisted development using GitHub Copilot, Claude and ChatGPT. There is
no claim that one person wrote all inherited code or devised every method.
See [CITATION.cff](CITATION.cff) for the project citation and upstream references.
