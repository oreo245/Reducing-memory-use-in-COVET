# Reproducing the experiments

The original tables are historical results. The commands below reproduce their declared benchmark scope in a new workspace. For one complete real-data CPU example, use [REAL_DATA_REPRODUCTION.md](REAL_DATA_REPRODUCTION.md), which records the acquisition, preparation and reference comparison. The November work adds separate [CUDA/Xenium](CUDA_XENIUM_20261111.md) and [full PRISM](FULL_PRISM_20261111.md) experiments; it does not rerun or replace the original scaling grid.

For the November extension, follow the [fresh CUDA installation](FRESH_CUDA_20261111.md),
then the [selector/complete Xenium guide](CUDA_XENIUM_20261111.md) or
[full paired-data PRISM workflow](FULL_PRISM_20261111.md). These use separate
outputs and include CUDA construction; the historical harness below uses
CPU construction with device-specific search and consumer execution.

Install the package with its test and reproduction extras as described in the [README](../README.md). Run the commands below from this folder's root in PowerShell or a POSIX shell. Paths such as `../compact-covet-replay` are new output locations, not dependencies on an older project directory. Choose a workspace that does not exist.

## Run one complete real-data example

Follow the [acquisition and preparation commands](../data/README.md#run-the-original-complete-merfish-example) for `mouse1_slice1`. The example keeps all 2,378 cells and 254 genes, with spatial `k=6`, `k_env=30` and `k_top=5`. This uses an explicitly recorded review configuration based on the original integration manifest; it is not an extra scaling job. `--merfish-section` must be specified because historical preparation defaults to `mouse2_slice99`.

## Prepare a historical benchmark workspace

```text
python scripts/setup_workspace.py --workspace ../compact-covet-replay
```

This copies the frozen selections/settings, records installed versions and script hashes, and leaves data/run/output directories empty. Current invocations receive fresh guarded deadlines. They do not reuse the historical 48-hour start time. Historical plans and [dated amendments](evidence/README.md) remain unmodified archival text.

Acquire the complete source files following [data/README.md](../data/README.md), then supply their paths:

```text
python scripts/prepare_inputs.py --workspace ../compact-covet-replay --merfish-h5ad "/path/to/st_data.h5ad" --xenium-h5ad "/path/to/XENIUM_data.h5ad"
```

Replace each quoted path with the downloaded file's actual path. The preparation script checks the source identity and compares the selected expression and metadata to the archived boundary. The whole Xenium MD5 was not verified in the historical phase; the complete-file preparation route verifies it now and labels that as a new preparation check.

Alternatively, provide previously prepared directories containing `X.npy` and the common `metadata.npz`:

```text
python scripts/prepare_inputs.py --workspace ../compact-covet-replay --prepared-merfish "/path/to/checked-merfish" --prepared-xenium "/path/to/checked-xenium"
```

This route checks archived expression-file and metadata-array identities, including order, dtype and shape. It does not claim to reverify the complete source file. A newly serialized NPZ can have a different container checksum only when every required array matches exactly. Do not substitute the original extracted Xenium metadata container for the later common-metadata boundary without the documented conversion/checks.

Use `--platform xenium` or `--platform merfish` to prepare only that input. Preparation refuses to overwrite an existing boundary. A failed preparation records its error; preserve that record and use a new workspace for a corrected attempt.

## Run a selected CPU comparison

For one frozen scaling anchor:

```text
python scripts/run_experiments.py --workspace ../compact-covet-replay --suite scaling --device cpu --config-id xn2048_g243_k06
python scripts/run_analyses.py --workspace ../compact-covet-replay --suite scaling --config-id xn2048_g243_k06
python scripts/record_analysis_scope.py --workspace ../compact-covet-replay
python scripts/refine_consumer_records.py --workspace ../compact-covet-replay
python scripts/summarize_new_results.py --workspace ../compact-covet-replay
```

This executes only the selected CPU workers; it is not a completed reproduction of the full matrix. Summary rows for missing jobs remain explicit and do not receive invented measurements or qualified ratios. `--family` and `--repeat` can further filter execution; repeat an option to select several values. Retain the invocation records when describing a partial study.

## Run the full declared scope

After both inputs are prepared and a suitable CUDA device is available:

```text
python scripts/run_experiments.py --workspace ../compact-covet-replay --suite all
python scripts/run_analyses.py --workspace ../compact-covet-replay --suite all
python scripts/record_analysis_scope.py --workspace ../compact-covet-replay
python scripts/refine_consumer_records.py --workspace ../compact-covet-replay
python scripts/summarize_new_results.py --workspace ../compact-covet-replay
```

The full plan includes 201 scaling workers and the preferred complete-object comparison. Its MERFISH fallback is conditional on a preferred primary runtime/resource/artifact failure. To run that complete section explicitly, use a separate invocation:

```text
python scripts/run_experiments.py --workspace ../compact-covet-replay --suite fallback
python scripts/run_analyses.py --workspace ../compact-covet-replay --suite second
```

Then run the scope/refinement/summary commands again. An explicitly requested fallback is a separate selection from the original conditional trigger, so retain its invocation record. The whole-Xenium compatibility limitations remain reported regardless of MERFISH success.

Timed workers run sequentially in fresh processes. Run independent audits **after** timing workers finish, with no overlapping numerical jobs. Execution keeps existing attempt/output records on resumption. Source estimates do not establish that a worker will fit every machine; guard failures remain recorded. CPU-only execution uses `--device cpu` and leaves CUDA rows unexecuted. CUDA here describes search/consumer execution; covariance/factor construction remains CPU in this benchmark harness.

New outputs live in the external workspace. The repository's [result tables](../results/) and archival text remain unchanged. Reproduction on different libraries/hardware can change ties, ordered selections, timing and memory; re-audit the new output rather than copying historical qualification flags. See the [contract](numerical_contract.md), [environment](environment.md) and [dictionary](result_data_dictionary.md) for those boundaries.
