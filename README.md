# Compact COVET

**Smaller matrix square roots for spatial neighborhood comparisons.**

[Install](#installation) · [Run an example](#quick-start) · [Results](#results) · [Documentation](docs/README.md)

This is our MLSCSG project on reducing COVET's memory use. We store each
neighborhood's matrix square root as a small factor, calculate the existing
COVET/AOT distance from those factors, and use PRISM's released code to select
neighbors. The repository includes the implementation, examples, experiments
and measured results on MERFISH, Xenium and paired spatial RNA/protein data.

For a shared ridge `alpha`, the representation is

```text
sqrt(C_i) = sqrt(alpha) I + B_i B_i.T
d(i, j)  = ||B_i B_i.T - B_j B_j.T||_F^2
```

`B_i` has shape `G × min(k, G)` for `G` genes and `k` spatial neighbors.
No positive mode is deliberately discarded. Search still considers every
candidate and remains quadratic in the cell count. See [methods](docs/methods.md)
for the derivation and [the numerical contract](docs/numerical_contract.md)
for floating-point behavior.

## Installation

The recorded CUDA experiments use Python 3.12 and PyTorch 2.7.1 with CUDA 12.8.

```sh
git clone https://github.com/oreo245/Reducing-memory-use-in-COVET.git MLSCSG
cd MLSCSG
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ".[test,reproduce]"
```

For CPU, replace `cu128` with `cpu`. The [CUDA setup guide](docs/FRESH_CUDA_20261111.md)
includes the additional PyG wheels for full PRISM training. Our runtime checks
used Windows and an RTX 5080 Laptop GPU; other platforms need their appropriate
[PyTorch build](https://pytorch.org/get-started/previous-versions/).

## Quick start

Run a small PRISM graph example without downloading data:

```sh
python examples/run_example.py --output example-output --zero-policy
```

```text
Saved 48 cells, 12 genes, 3 consumer neighbors per cell to example-output
Sidecar roots and pair distances matched after reload.
```

Use a new output directory. Add `--device cuda` for CUDA search.
The example saves `aot_graph.npz`, `consumer.npz`, a reloadable `reference/`
and `summary.json`. `--zero-policy` applies the optional shared certified-zero
rule after retaining graph candidates; it can change downstream selections.

To reconstruct factors in Python:

```python
from covet_compact import compute_covet_compact

# Expression in adata.X; coordinates in adata.obsm["spatial"].
model = compute_covet_compact(
    adata, k=6, g=-1, log_transform=True, dtype="float64", device="cpu"
)
roots = model.roots([0, 1])
distances = model.distances([[0, 1]])
```

Set `log_transform=False` for expression already on the intended transformed
scale. These methods use reference-local row indices. The
[examples guide](examples/README.md) covers saved references, original input IDs
and the CLI; the [MERFISH walkthrough](docs/REAL_DATA_REPRODUCTION.md) runs all
2,378 cells and 254 genes of a complete section.

For compact/dense graph construction, use
[`compute_selected_graph`](docs/AUTOMATIC_SELECTION.md) with `mode="compact"`,
`"dense"` or `"auto"`. Automatic mode checks memory estimates and times bounded
pilots. Its time includes the pilot, so a known fixed backend can be faster.

## Results

Individual measurements and summaries are saved as CSV/JSON in [`results/`](results/).
The experiment notes explain their timing boundaries and qualification rules:

- [MERFISH and original scaling](docs/results.md)
- [CUDA Xenium runs and automatic selection](docs/CUDA_XENIUM_20261111.md)
- [Float32/float64 agreement and optional refinement](docs/AGREEMENT_AND_PRECISION.md)
- [Paired PRISM training and the same-seed control](docs/FULL_PRISM_20261111.md)

Compact is slower in some regimes. Smaller factors do not guarantee a lower
whole-process memory peak, and numerical agreement does not guarantee identical
donor selections. Float64 adds storage and computation; these experiments do
not demonstrate a biological benefit from using it. The PRISM backends supply
identical model inputs, so their observed accuracy differences do not establish
a backend ranking.

## Code organization

- [`src/covet_compact/`](src/covet_compact/): factors, distances, CPU/CUDA search, automatic selection and CLI.
- [`src/prism_compact_adapter.py`](src/prism_compact_adapter.py): PRISM graph adapter and reference mappings.
- [`src/prism_compact_io.py`](src/prism_compact_io.py): save, reload and query factors by original input ID.
- [`examples/`](examples/README.md): synthetic example, saved-factor usage and real-data walkthrough.
- [`scripts/`](scripts/): data preparation, experiment runners, analysis and independent audits.
- [`results/`](results/): individual measurements, summaries and numerical checks.
- [`tests/`](tests/): numerical, graph, selection and persistence regressions.
- [`docs/`](docs/README.md): methods, setup, experiment reports and reproduction guides.

## Tests and reproduction

```sh
python -m pytest tests -q -p no:cacheprovider
python -B scripts/check_repository.py
```

CUDA tests require a CUDA-enabled environment. One archived-graph regression
uses an optional external fixture. See [verification](verification/README.md)
for recorded installed-package checks and [reproduction](docs/reproduction.md)
for the frozen experiment settings. Real molecular data, model checkpoints
and dense intermediate arrays stay outside the tracked repository.

COVET comes from [ENVI](https://github.com/dpeerlab/ENVI); the bundled prior
comes from [PRISM_Tutorial](https://github.com/musg-create/PRISM_Tutorial).
Source pins, papers and dataset credits are in [sources](docs/sources.md).
