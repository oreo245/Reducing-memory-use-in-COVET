# Examples

Install the package using the [main README](../README.md). Run the commands below
from the repository root, using new output directories.

## Synthetic PRISM workflow

```sh
python examples/run_example.py --output example-output --zero-policy
```

[`run_example.py`](run_example.py) creates 48 cells and 12 genes, builds compact
factors and an exhaustive graph, runs the bundled released PRISM consumer, and
verifies roots and pair distances after saving and reloading. No data download
is needed. Use `--device cuda` for CUDA search; omit `--zero-policy` for the
original compact numerical behavior.

```text
example-output/
├── aot_graph.npz
├── consumer.npz
├── reference/
└── summary.json
```

Saved references use original input positions. For this example, all input
cells belong to the reference:

```python
from prism_compact_io import StoredReference

stored = StoredReference("example-output/reference")
roots = stored.roots([0, 7, 47])
distances = stored.distances([[0, 1], [0, 0]])
```

## Complete MERFISH comparison

[`run_real_data.py`](run_real_data.py) compares compact float64 with the
packed-sklearn CPU reference on all cells of a prepared MERFISH section.
Follow the [complete walkthrough](../docs/REAL_DATA_REPRODUCTION.md) to download
the source, prepare `mouse1_slice1` and run the example. That guide records
the source identity, comparison gates and historical outcome.

## Factors from an AnnData file

The installed CLI builds and saves factors. It does not run the PRISM graph
example above.

```sh
compact-covet input.h5ad compact-factors --genes 64 --k 6 --log-transform
compact-covet --help
```

The input needs spatial coordinates in `obsm["spatial"]`. The default batch
column is `obs["batch"]`; if absent, the input is treated as one batch. Each
batch needs more than `k` cells. Use `--no-log-transform` if expression is
already on the intended scale. When selecting a gene subset, an existing
`highly_variable` mask takes precedence over `--genes`; preselect the intended
genes when exact panel identity matters.

The Python equivalent is `compute_covet_compact`; see the
[main README](../README.md#real-data-and-python-api) and
[numerical contract](../docs/numerical_contract.md) for the separate index
conventions of the model, adapter and saved reference.

## CUDA, automatic selection and full PRISM

The [fresh CUDA guide](../docs/FRESH_CUDA_20261111.md) records a clean installation
with the required PyTorch and PyG wheels. The [automatic-selection guide](../docs/AUTOMATIC_SELECTION.md)
provides the `compute_selected_graph` API, fixed-backend controls, pilot costs
and memory budgets. All modes retain the same declared reference statistics.

For measured real-data workflows, use the [Xenium experiment guide](../docs/CUDA_XENIUM_20261111.md)
or the [full PRISM workflow](../docs/FULL_PRISM_20261111.md). The latter uses
genuine paired RNA/protein data, masks held-out proteins, trains the released
model through early stopping and evaluates predictions against separate truth.
Xenium here supplies RNA and spatial coordinates for complete-input graph tests.
