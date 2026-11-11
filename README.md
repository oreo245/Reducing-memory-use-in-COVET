<div align="center">

# Compact COVET

**Compact matrix square roots for spatial neighborhood comparisons.**

[Installation](#installation) · [Examples](#examples) · [Results](#results) · [Documentation](docs/README.md) · [Proposal audit](docs/PROPOSAL_AUDIT.md)

<img src="docs/assets/compact-covet-overview.svg" alt="Spatial neighborhoods become compact COVET factors, which support exhaustive distance search and PRISM neighbor selection." width="100%">

</div>

Compact COVET represents each cell's neighborhood with a small factor instead of
a dense gene-by-gene matrix square root. It computes the existing COVET/AOT
distance from those factors and connects to PRISM's released neighbor-selection
code. This repository contains the implementation, runnable examples, and the
numerical and performance evidence for our MLSCSG course project.

For a shared ridge `alpha`, the representation is

```text
sqrt(C_i) = sqrt(alpha) I + B_i B_i.T
d(i, j)  = ||B_i B_i.T - B_j B_j.T||_F^2
```

Each factor has shape `G × min(k, G)`, where `G` is the gene count and `k` is the
spatial neighborhood size. No positive mode is deliberately discarded. Search
is exhaustive; the implementation supports CPU and CUDA paths. See the
[method](docs/methods.md) for the construction and its assumptions.

## Installation

Python **3.12** was used for the recorded experiments and CPU verification.
From a terminal:

```sh
git clone https://github.com/oreo245/MLSCSG.git
cd MLSCSG
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[test,reproduce]"
```

For CUDA, replace the CPU Torch command with the appropriate command from the
[official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).
Historical GPU benchmarks used Torch 2.7.1 with CUDA 12.8.
[Environment details](docs/environment.md) distinguish those benchmarks from
the CPU checks.

## Examples

### Synthetic PRISM example

Run a complete small example without downloading data:

```sh
python examples/run_example.py --output example-output --zero-policy
```

Expected terminal output:

```text
Saved 48 cells, 12 genes, 3 consumer neighbors per cell to example-output
Sidecar roots and pair distances matched after reload.
```

The output directory must be new. Add `--device cuda` to use CUDA search. The
optional `--zero-policy` applies the shared certified-zero rule before neighbor
selection; omit it to use the original compact numerical behavior.

| Output | Contents |
|:--|:--|
| `aot_graph.npz` | Sparse neighborhood-distance graph. |
| `consumer.npz` | Selected neighbors and explicit cell-ID mappings. |
| `reference/` | Saved factors and metadata for on-demand access. |
| `summary.json` | Dimensions, precision, policy and reload checks. |

### Real data and Python API

The [complete MERFISH walkthrough](docs/REAL_DATA_REPRODUCTION.md) covers data
acquisition, preparation and comparison for all **2,378 cells and 254 genes**
of `mouse1_slice1`. The [examples guide](examples/README.md) also covers the
AnnData CLI and saved-factor access.

```python
from covet_compact import compute_covet_compact

# adata contains expression in X and coordinates in obsm["spatial"].
model = compute_covet_compact(
    adata, k=6, g=-1, log_transform=True, dtype="float64", device="cpu"
)
roots = model.roots([0, 1])        # Reconstruct only requested matrix roots.
distances = model.distances([[0, 1]])
```

Use `log_transform=False` for expression already on the intended transformed
scale. This API uses reference-local row indices; the PRISM adapter and saved
reference have explicit mappings to original input IDs. See the
[index conventions](docs/numerical_contract.md#index-spaces).

## Results

The preserved scaling study contains **201 runs** and **54 paired comparisons**
across ten Xenium configurations. **44 comparisons** pass the shared-policy
numerical, persistence and exact ordered-neighbor checks: compact is faster in
39 and slower in five. Comparisons share runs and are not independent workloads.

Selected qualified comparisons use median adjusted complete-process time:

| Configuration | Baseline | Compact | Baseline / compact |
|:--|--:|--:|--:|
| CPU · N=2,048 · G=243 · k=6 | Packed sklearn: 15.877 s | Factor32: 6.637 s | **2.392×** |
| CUDA · N=2,048 · G=243 · k=6 | Native-full: 13.825 s | Factor64: 6.344 s | **2.179×** |
| CPU · N=2,048 · G=128 · k=48 | Packed: 8.449 s | Factor64: 40.315 s | **0.210×** |

Ratios above 1 favor compact. Larger panels and small neighborhoods show the
clearest gains; larger neighborhoods can be slower and use more memory.
Adjusted process time subtracts measured diagnostic extras. Host-memory peaks
include diagnostics. Factor32/64 label factor storage and search precision;
benchmark construction is float64, with a float64 cancellation fallback.
Sklearn accumulation is library-dependent; native/factor64 comparisons use
different search precision.
The [full results](docs/results.md), [54-row table](results/scaling_summary.csv)
and [data dictionary](docs/result_data_dictionary.md) retain every comparison
and explain the measurement boundaries.

Two complete MERFISH sections have successful checks within the tested
contracts. Whole Xenium retains some neighbor ordering and membership
differences. The [proposal audit](docs/PROPOSAL_AUDIT.md) maps each aim to its
evidence: precision, matched-data comparisons and PRISM graph/consumer work are
covered; full PRISM training and biological prediction accuracy are untested.

## Code organization

| Path | Purpose |
|:--|:--|
| [`src/covet_compact/`](src/covet_compact/) | Factor construction, distances, exhaustive search, AnnData API and CLI. |
| [`src/prism_compact_adapter.py`](src/prism_compact_adapter.py) | PRISM graph construction with explicit reference mappings. |
| [`src/prism_compact_io.py`](src/prism_compact_io.py) | Save, reload and query compact references by original input ID. |
| [`src/prism_zero_contract.py`](src/prism_zero_contract.py) | Optional certified-zero policy and consumer wrapper. |
| [`examples/`](examples/README.md) | Synthetic and complete MERFISH examples. |
| [`scripts/`](scripts/) | Data preparation, experiment workers and result analysis. |
| [`reproduction/`](reproduction/) | Frozen configurations, selections and resource plans. |
| [`results/`](results/) | Recorded measurements and supporting evidence. |
| [`tests/`](tests/) | Numerical, neighbor-selection and persistence regressions. |
| [`docs/`](docs/README.md) | Methods, numerical contract, data and reproduction guides. |

## Tests and reproduction

```sh
python -m pytest tests -q -p no:cacheprovider
python -B scripts/check_repository.py
```

The November 2026 checkout check passed **21 tests**, with one optional archived
graph replay skipped. With the external historical fixture supplied, all
**22 tests** passed. The synthetic example also passed against this checkout.
[Current review](docs/REPOSITORY_REVIEW.md) records these checks separately from
the [historical verification](verification/README.md).

For the benchmark workflow, start with [data preparation](docs/data.md), then
follow the [reproduction guide](docs/reproduction.md). Real expression datasets
and dense intermediate arrays are downloaded or generated outside the tracked
repository.

## Scope and attribution

The algebra preserves the metric; floating-point results are checked against
the [numerical contract](docs/numerical_contract.md). Certified zero handling
does not impose a universal tie order or refill removed neighbors. Performance
and exact neighbor agreement depend on the tested configuration.

COVET comes from [ENVI](https://github.com/dpeerlab/ENVI); the bundled PRISM prior
comes from [PRISM_Tutorial](https://github.com/musg-create/PRISM_Tutorial).
The upstream prior retains its MIT notice. See
[third-party notices](THIRD_PARTY_NOTICES.md) for the pinned source and data
credits. A license for this project's original code has not been assigned.
