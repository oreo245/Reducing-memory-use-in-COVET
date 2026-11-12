<div align="center">

# Compact COVET

**Smaller matrix square roots for spatial neighborhood comparisons.**

[Install](#installation) · [Run an example](#quick-start) · [Results](#results) · [Documentation](docs/README.md)

<img src="docs/assets/compact-covet-overview.svg" alt="Spatial neighborhoods become compact COVET factors for distance search and PRISM neighbor selection." width="100%">

</div>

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
git clone https://github.com/oreo245/MLSCSG.git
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

To construct factors in Python:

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

### Complete Xenium on CUDA

All three modes completed on **74,132 cells and 243 genes**. Single-run pipeline
times were **639.1 s** for bounded dense, **133.3 s** for compact and **130.8 s**
for automatic, which selected compact. Peak Torch allocation was **8.21 GiB**
for dense and **0.44 GiB** for compact/automatic.

![Complete Xenium CUDA pipeline times and peak Torch allocation](docs/assets/cuda-whole-xenium-validation.svg)

These complete-input runs have sampled numerical validation. Compact/automatic
differ from bounded dense on **four consumer queries at G243** and **one at G64**.
The bounded dense implementation avoids the original native allocator's memory
limit. These results do not establish exact interchangeability with native PRISM.

A later [float64 refinement](docs/AGREEMENT_AND_PRECISION.md) resolves the observed
support and consumer differences by rescanning affected rows against every
candidate and using certified covariance classes for ties. The corrected G64
and G243 graphs agree across all tested paths. It adds a separate CPU postprocess;
the fast-mode timings and original outcomes above remain their recorded results.

Three repeated small-input regimes test the selector's crossover behavior:

| N=2,048 · median pipeline time | Bounded dense | Compact | Automatic | Choice |
|:--|--:|--:|--:|:--|
| G=243 · k=6 | 12.365 s | 0.807 s | 2.912 s | Compact |
| G=128 · k=48 | 12.600 s | 6.060 s | 8.750 s | Compact |
| G=64 · k=96 | 6.375 s | 29.306 s | 12.648 s | Dense |

All 27 small runs agree exactly on ordered consumers with their bounded dense
control. Automatic chose the faster fixed backend in all nine repeated
decisions and both complete-panel runs. This comparison covers its two candidate
backends. See [Xenium experiments](docs/CUDA_XENIUM_20261111.md) for every run,
released-path replays and timing boundaries.

### Full PRISM training

We ran the released PRISM workflow on **3,484 paired RNA/protein locations**,
with **31 proteins** and **1,742 held-out protein locations**. Four prior backends
and three seeds produced 12 primary models, plus a same-seed native repeat.
Every primary model beat both observed-only imputation baselines.

The backends supplied identical ordered donors and model inputs. The same-seed
control showed CUDA run-to-run variation, so small prediction differences do
not establish an accuracy ranking. All 13 saved checkpoints independently
reproduce their saved predictions within the stated CPU/CUDA tolerance. See
[the training report](docs/FULL_PRISM_20261111.md).

### Original scaling study

The preserved study has **201 runs and 54 paired comparisons**. Under the shared
zero policy, **44 comparisons** pass numerical, persistence and exact ordered
consumer checks; compact is faster in **39** and slower in **five**. Comparisons
share workers and are not independent datasets. Larger neighborhoods can lose
both runtime and memory advantages. The [original results](docs/results.md)
retain slower cases, precision differences and all qualification rules.

The [proposal assessment](docs/PROPOSAL_AUDIT.md) maps each research aim to the
evidence. The [current review](docs/REPOSITORY_REVIEW.md) records the independent
artifact checks, corrected bugs and remaining limits.

## Code organization

- [`src/covet_compact/`](src/covet_compact/): factors, distances, CPU/CUDA search, automatic selection and CLI.
- [`src/prism_compact_adapter.py`](src/prism_compact_adapter.py): PRISM graph adapter and reference mappings.
- [`src/prism_compact_io.py`](src/prism_compact_io.py): save, reload and query factors by original input ID.
- [`examples/`](examples/README.md): synthetic example, saved-factor usage and real-data walkthrough.
- [`scripts/`](scripts/): data preparation, experiment runners, analysis and independent audits.
- [`results/`](results/): measurements, numerical checks and experiment figures.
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
