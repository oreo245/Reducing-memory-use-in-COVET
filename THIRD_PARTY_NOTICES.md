# Third-party notices

## PRISM

This repository bundles the unchanged `prior.py` from
[PRISM_Tutorial commit bb68591a58f455d0b8be49be6feb94a5633fa24b](https://github.com/musg-create/PRISM_Tutorial/commit/bb68591a58f455d0b8be49be6feb94a5633fa24b).
The source, original MIT license and provenance metadata are in
[`src/covet_compact/_vendor/prism/`](src/covet_compact/_vendor/prism/).

**Copyright (c) 2024 School of Computer Science and Engineering, SCUT.**

The complete upstream license is preserved in
[`src/covet_compact/_vendor/prism/LICENSE`](src/covet_compact/_vendor/prism/LICENSE).
Keep that notice with copies of the vendored code. This package loads the prior
needed for its graph and neighbor-selection workflow; it does not bundle the
complete PRISM distribution.

## COVET, dependencies and data

[ENVI](https://github.com/dpeerlab/ENVI) provides the original COVET workflow.
ENVI source code and real expression datasets are not bundled here.
Python dependencies retain their own distribution licenses.

Xenium source credit: Doron Haviv, Jan Remsik, Adrienne Boire and Dana Pe'er
(2024), [Zenodo DOI 10.5281/zenodo.10712720](https://doi.org/10.5281/zenodo.10712720),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
MERFISH redistribution terms have not been established; expression data is
downloaded separately. See [source and license details](docs/third_party.md)
and [data provenance](docs/data.md).

## Paired spatial RNA/ADT training data

The full PRISM experiment downloads the human lymph-node S1 RNA/ADT members
from Xuhua Yan (2024), *Datasets used in SpaMosaic's experiments*, version 1.1,
[Zenodo DOI 10.5281/zenodo.12654113](https://doi.org/10.5281/zenodo.12654113),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The molecular files remain outside this repository. Downloaded member names,
ZIP CRC checks and SHA256 identities are recorded with the
[full-workflow experiment](docs/FULL_PRISM_20261111.md).

The complete upstream PRISM model is acquired separately at the pinned commit
for that experiment. Its source and MIT license are retained in the external
checkout; the model source is not newly vendored into this package.

## Original project code

A license for the original Compact COVET implementation has not been assigned.
The upstream MIT license applies to its vendored code; it does not assign a
license to the rest of this project. Names and references do not imply upstream
endorsement.
