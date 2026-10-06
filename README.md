# Compact COVET

This code stores COVET matrix square roots as compact factors and computes their
squared Frobenius distances without keeping every dense matrix. It includes a
PRISM adapter, exhaustive neighbor search, an optional shared zero-distance
policy, and saved-factor access by original input cell ID.

It is most useful with larger gene panels and small spatial neighborhoods.
Larger neighborhoods can make the factors slower or use more memory.

## Install

Python 3.12 is the version used for the reported experiments. Create a virtual
environment, activate it, then install from this folder:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[test,reproduce]"
```

For CUDA, replace the CPU Torch command with the matching command from the
[official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).
The historical CUDA benchmarks used Torch 2.7.1 with CUDA 12.8. Dependency and
verification details are in [docs/environment.md](docs/environment.md).

## Run the example and tests

```sh
python examples/run_example.py --output example-output --zero-policy
python -m pytest tests -q -p no:cacheprovider
```

The example uses 48 synthetic cells, saves a graph and factor sidecar, runs the
released PRISM consumer, and checks saved-factor access. Its output directory
must not exist. Add `--device cuda` to use a supported CUDA installation. Omit
`--zero-policy` to run the original compact numerical behavior.

The edited package passed 22 tests in the fresh Windows CPU environment,
including the optional replay of preserved archived graphs. That replay skips
when its external fixture is unavailable. The synthetic example also passed
from a separate working directory.

The [complete real-data example](docs/REAL_DATA_REPRODUCTION.md) ran from a
fresh MERFISH download: all 2,378 cells and 254 genes of `mouse1_slice1`.
Factor64 and the packed-sklearn CPU reference agreed on ordered downstream
selections for every cell under both original and shared policies. The shared
policy changes the same two query rows in both methods. Commands, checksums
and limits are in that report; [the package review](docs/PACKAGE_REVIEW.md)
and [verification records](verification/README.md) cover the remaining checks.

The installed API keeps the original names:

```python
from covet_compact import CompactCovet
from covet_compact.prism import load_prior
from prism_compact_io import StoredReference
```

## Results and reproduction

The [final CSVs](results/) retain all 201 scaling runs and 54 paired comparisons.
44 comparisons pass the shared-policy numerical, persistence and exact
downstream-selection checks; 39 are faster and five are slower. The clearest
qualified runtime gains occur at G243 with spatial k=6. These counts include
multiple baselines for the same configurations, not 54 independent workloads.

A second complete MERFISH section validated under the tested contract. Whole
Xenium retained some ordering and membership differences. A suspended Xenium
CPU attempt is preserved and excluded from timing comparisons.

See [the results](docs/results.md), [second-input validation](docs/second_input_validation.md),
[data dictionary](docs/result_data_dictionary.md), and
[reproduction commands](docs/reproduction.md). Real expression data and dense
intermediate arrays are excluded; [data instructions](docs/data.md) describe
the input sources, checksums and preparation boundary.

## Limits and attribution

The zero certificate is sufficient, not complete. It changes only retained
certified weights and does not refill neighbors or impose a common tie order.
Original sparse PRISM removes zero edges. Ties can change downstream selections
even when distances agree within the locked bounds.

Float32 controls match nominal representation/search precision and retain the
existing float64 cancellation fallback. Float64 comparisons use different
search precision from native PRISM. Adjusted process timing subtracts measured
diagnostic extras; host-memory peaks include diagnostics. These are not direct
measurements of an isolated diagnostics-free run.

[Methods](docs/methods.md) and the [numerical contract](docs/numerical_contract.md)
give the assumptions and supported API boundaries. No universal speedup,
drop-in compatibility, or biological improvement is claimed.

The bundled PRISM prior is unchanged upstream code with its MIT notice; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No license has been selected for
the project-specific code. [UPLOAD_CHECKLIST.md](UPLOAD_CHECKLIST.md) records
upload status and remaining decisions. Nothing has been pushed or published.
