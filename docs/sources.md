# Sources

COVET was introduced with [ENVI](https://github.com/dpeerlab/ENVI),
[Nature Biotechnology](https://www.nature.com/articles/s41587-024-02193-4)
(online 2 April 2024; volume 43, pages 269–280, 2025). The preprocessing
contract recorded by our adapter uses ENVI commit
`138464fa177f3a8483c8a2ddf0423de8128d0c4d`.

The [PRISM preprint](https://www.biorxiv.org/content/10.64898/2026.02.03.703456v1)
was posted on 5 February 2026. We use
[PRISM_Tutorial commit bb68591](https://github.com/musg-create/PRISM_Tutorial/commit/bb68591a58f455d0b8be49be6feb94a5633fa24b),
dated 3 September 2026. Its unchanged `prior.py` is bundled with its original
[MIT license](../src/covet_compact/_vendor/prism/LICENSE). The full neural
model is acquired separately for the [training experiment](FULL_PRISM_20261111.md).
The 2024 copyright year in that license is separate from the commit date.

The proposal also cites [MoNet: Moments Embedding Network](https://arxiv.org/abs/1802.07303)
for related moment-embedding methods. Its revised version is dated 29 March
2018. The compact square-root identity is existing algebra; this project's
contribution is its implementation and evaluation in the COVET/PRISM workflow.

## Data

| Dataset | Source and credit | Use here |
|:--|:--|:--|
| Xenium | Doron Haviv, Jan Remsik, Adrienne Boire and Dana Pe'er (2024), [Zenodo 10712720](https://doi.org/10.5281/zenodo.10712720), CC BY 4.0. | Frozen subsets and complete 74,132-cell object. |
| MERFISH | Public [ENVI st_data.h5ad](https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad), linked by ENVI. | Complete `mouse1_slice1` and `mouse2_slice99` sections. |
| Paired spatial RNA/ADT | Xuhua Yan (2024), *Datasets used in SpaMosaic's experiments*, [version 1.1, Zenodo 12654113](https://doi.org/10.5281/zenodo.12654113), CC BY 4.0. | Human lymph-node S1 pair for PRISM training. |

Expression data are acquired separately. [Data provenance](data.md) records
checksums, selections and preprocessing. The paired experiment uses the stated
SpaMosaic version 1.1; the pinned PRISM dataset guide also links a newer archive,
whose byte identity is not asserted here. MERFISH redistribution terms were
not established, so no molecular fixture is included.

The bundled PRISM license applies to that upstream code. A license for this
project's original implementation has not been assigned. Python dependencies
are installed separately under their own licenses.
