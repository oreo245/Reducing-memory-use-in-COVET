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

Python **3.12** was used for the recorded experiments and fresh CUDA installation.
From a terminal:

```sh
git clone https://github.com/oreo245/MLSCSG.git
cd MLSCSG
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install ".[test,reproduce]"
```

For CPU, replace `cu128` with `cpu`. The [fresh CUDA guide](docs/FRESH_CUDA_20261111.md)
records the clean installation, RTX 5080 checks and the additional PyG wheels
required for full PRISM training. Consult the
[official PyTorch instructions](https://pytorch.org/get-started/previous-versions/)
for other platforms. [Environment details](docs/environment.md) distinguish
historical and new measurement boundaries.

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
selection by the released consumer, after graph candidate retention; omit it to
use the original compact numerical behavior.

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

### Automatic backend selection

```python
from covet_compact.prism import load_prior
from covet_compact.selection import compute_selected_graph

# Preselect the intended genes and prepare the expression scale in float64.
graph_adata, reference, model, info = compute_selected_graph(
    adata, load_prior(), mode="auto", device="cuda", dtype="float32",
    k_spatial=6, covet_gene_num=adata.n_vars, k_env=30,
)
print(info["selection"]["selected_backend"])
```

The selector checks memory budgets and times bounded pilots before choosing
compact factors or an independent bounded dense implementation. Use `mode="compact"`
or `mode="dense"` to select a fixed backend. Pilot cost is included in the
automatic run; choosing a fixed backend can be faster when its performance is
already known. See the [selector guide](docs/AUTOMATIC_SELECTION.md).

## Results

### Fresh CUDA and complete PRISM workflow

The clean CUDA installation passed **35 tests**. Full PRISM training completed
on genuine paired spatial RNA/protein data: **3,484 locations**, 31 proteins,
1,742 held-out locations, four prior backends and three training seeds, plus a
same-seed native control. Every primary model beat both observed-only protein
baselines. The four backends supplied identical ordered donors; CUDA training
variation prevents attributing prediction differences to the representation.
See the [full PRISM report](docs/FULL_PRISM_20261111.md).

Automatic selection chose the faster fixed backend in **9/9 repeated trials**:
compact at small neighborhoods and dense in the large-neighborhood stress case.
The following are median CUDA pipeline times over three fresh processes;
automatic times include the pilot:

| N=2,048 | Bounded dense | Compact | Automatic | Choice |
|:--|--:|--:|--:|:--|
| G=243 · k=6 | 12.365 s | 0.807 s | 2.912 s | Compact |
| G=128 · k=48 | 12.600 s | 6.060 s | 8.750 s | Compact |
| G=64 · k=96 | 6.375 s | 29.306 s | 12.648 s | Dense |

Every run above passed sampled numerical checks, persistence checks and exact
ordered-consumer agreement with its bounded dense control. Pilot overhead can
outweigh automatic selection's benefit on small inputs. The
[Xenium and selection report](docs/CUDA_XENIUM_20261111.md) defines the new CUDA
construction and timing boundaries, which differ from the historical study.

All three modes also completed on **all 74,132 Xenium cells and all 243 genes**.
Single-run pipeline times were dense **639.1 s**, compact **133.3 s**, and
automatic **130.8 s** (selected compact). Peak Torch allocation was **8.21 GiB**
for dense and **0.44 GiB** for compact/automatic. Full-input numerical and
consumer outcomes are detailed in the report. Compact/automatic differ from
bounded dense on one consumer query at G64 and four at G243; these runs do
not establish exact backend interchangeability.

![Complete Xenium CUDA pipeline times and peak Torch allocation for bounded dense, compact and automatic modes](docs/assets/cuda-whole-xenium-validation.svg)

### Preserved scaling study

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
contracts. Historical whole-Xenium results retain neighbor ordering and
membership differences. The [proposal audit](docs/PROPOSAL_AUDIT.md) maps every
aim to its evidence and distinguishes the new training and selection experiments
from the preserved study.

## Code organization

| Path | Purpose |
|:--|:--|
| [`src/covet_compact/`](src/covet_compact/) | Factor construction, distances, exhaustive search, AnnData API and CLI. |
| [`src/covet_compact/selection.py`](src/covet_compact/selection.py) | Automatic or fixed compact/dense construction and search on CUDA/CPU. |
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

The fresh CUDA installation passed **35 tests**, including the archived-graph
fixture and 13 selector regressions. CUDA matrix operations, PyG forward/backward
execution and the synthetic CPU/CUDA comparison also passed. The
[installation receipt](docs/FRESH_CUDA_20261111.md) and
[current review](docs/REPOSITORY_REVIEW.md) keep these checks separate from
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
