# Inputs and preparation

This folder contains input provenance and small selection metadata. Keep downloaded H5ADs and prepared arrays in an external workspace. The [complete real-data example](../docs/REAL_DATA_REPRODUCTION.md) uses the original MERFISH `mouse1_slice1` section; the routes below reproduce the historical second-input and scaling boundaries.

The [full PRISM workflow](../docs/FULL_PRISM_20261111.md) separately acquires
official paired spatial RNA/ADT for human lymph-node S1. Its acquisition script,
source credits, masking and released normalization are documented there. The
historical expression preparation below applies to MERFISH and Xenium.

The archived input manifests describe the boundaries used in the reported experiments. Their historical relative paths describe the original extraction and are not paths that the packaged scripts need.

| Input | Source | Measured boundary |
| --- | --- | --- |
| MERFISH original example | [ENVI spatial H5AD](https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad) | All `mouse1_slice1` rows: 2,378 cells, 254 genes, source cell/gene order. The original integration manifest records this section; its new review configuration is separate from scaling. |
| MERFISH historical fallback | Same H5AD | All `mouse2_slice99` rows: 5,235 cells, 254 genes, source cell/gene order. |
| Xenium | [Zenodo record 10712720](https://zenodo.org/records/10712720), `XENIUM_data.h5ad` | All 74,132 cells and 243 genes in source order; scaling panels use the first G source genes |

MERFISH uses processed fractional, nonnegative `X`, rather than raw counts. Xenium uses nonnegative integer-valued float32 `X`; no raw-molecule provenance is inferred. The worker selects the frozen rows and genes, casts expression to float64, and applies `np.log1p` once. It does not normalize counts or refit highly variable genes.

Coordinates come from `obsm['spatial']`. Their units are not recorded in the inspected metadata. Xenium has no available specimen or section field. Its `single_source_scope` batch is a computational placeholder, so the complete object is not called a biological section.

## Source checksums

MERFISH `st_data.h5ad` has 599,645,568 bytes and SHA256:

```text
5fb27f31971f1cb2b975276187bcd63e6db5ee1eb4d0c67bc8dce680bf893f9a
```

The published Xenium file has 4,029,209,236 bytes and MD5:

```text
44c8044103ca626c05801ba3426b2429
```

The historical Xenium extraction used checked HTTP byte ranges. The complete-file MD5 was recorded from the source and was not locally verified in that experiment. Preparing a newly downloaded complete H5AD with the packaged script checks that MD5; it does not change the historical verification claim.

Prepared-file and per-array SHA256 values are in [merfish_input_manifest.json](provenance/merfish_input_manifest.json) and [xenium_input_manifest.json](provenance/xenium_input_manifest.json). The earlier Xenium extraction receipt is [xenium_extracted_manifest.json](provenance/xenium_extracted_manifest.json).

## Run the original complete MERFISH example

Use a new external workspace. From the repository root:

```text
python scripts/setup_workspace.py --workspace ../compact-covet-real-data
python -c "from pathlib import Path; Path('../compact-covet-real-data/raw').mkdir()"
```

Download the declared source in PowerShell:

```powershell
curl.exe --fail --location --output ../compact-covet-real-data/raw/st_data.h5ad https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad
```

Use `curl` instead of `curl.exe` in a POSIX shell. Then prepare and run:

```text
python scripts/prepare_inputs.py --workspace ../compact-covet-real-data --platform merfish --merfish-h5ad ../compact-covet-real-data/raw/st_data.h5ad --merfish-section mouse1_slice1
python examples/run_real_data.py --workspace ../compact-covet-real-data
```

Preparation checks the source SHA256, complete section, ordered IDs, coordinates and expression boundary against [the original-section manifest](provenance/merfish_mouse1_slice1_manifest.json) and [per-array identities](provenance/merfish_mouse1_slice1_boundary.json). The example constructs factors and the packed-sklearn CPU reference from that same prepared input. It checks both original and shared-zero behavior using the released consumer and locked bounds. Outputs stay in the external workspace. [REAL_DATA_REPRODUCTION.md](../docs/REAL_DATA_REPRODUCTION.md) records the exact executed commands, environment and results.

## Prepare the historical benchmark inputs

From the repository root, use the installed Python environment. These commands work in PowerShell and a POSIX shell:

```text
python scripts/setup_workspace.py --workspace ../compact-covet-replay
python -c "from pathlib import Path; Path('../compact-covet-replay/raw').mkdir()"
```

Download in PowerShell with `curl.exe`, which avoids the Windows PowerShell `curl` alias:

```powershell
curl.exe --fail --location --output ../compact-covet-replay/raw/st_data.h5ad https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad
curl.exe --fail --location --output ../compact-covet-replay/raw/XENIUM_data.h5ad https://zenodo.org/api/records/10712720/files/XENIUM_data.h5ad/content
```

In a POSIX shell, use `curl` in those two commands. Then prepare both inputs:

```text
python scripts/prepare_inputs.py --workspace ../compact-covet-replay --merfish-h5ad ../compact-covet-replay/raw/st_data.h5ad --xenium-h5ad ../compact-covet-replay/raw/XENIUM_data.h5ad
```

`setup_workspace.py` requires a new directory. It copies the frozen configuration files and selections, records their hashes, and creates `data/`, `runs/`, `logs/`, and `results/`. There is no expired experimental deadline: each runner invocation gets a fresh 48-hour limit, and each worker keeps the 30-minute limit.

To prepare only MERFISH, pass `--platform merfish --merfish-h5ad PATH`. Its default section remains `mouse2_slice99`; select the original example explicitly with `--merfish-section mouse1_slice1`. To prepare only Xenium, pass `--platform xenium --xenium-h5ad PATH`. Scaling uses Xenium; its historical complete-section fallback uses `mouse2_slice99`.

If a teammate already has the measured prepared boundaries, use their explicit directories instead:

```text
python scripts/prepare_inputs.py --workspace ../compact-covet-replay --prepared-merfish /path/to/second_input --prepared-xenium /path/to/xenium_scaling
```

Each supplied directory must contain `X.npy` and `metadata.npz`. The script checks the expression-file SHA256 and every metadata array's shape, dtype, order, and contiguous-byte SHA256 against the packaged manifest. An NPZ container may have a different checksum because of compression differences; this is accepted only when all arrays match exactly and is recorded in `prepared_manifest.json`. Inputs that differ are rejected. Existing output directories are preserved, including a failed preparation and its error record.

The original example writes `WORKSPACE/data/original_merfish/`; the historical boundaries use `WORKSPACE/data/second_input/` and `WORKSPACE/data/xenium_scaling/`. Each contains the two arrays and a fresh verification manifest. The worker reads the exact selection files copied into `WORKSPACE/settings/`, rather than generating a new random split.

## Redistribution

No real dataset or real-data fixture is bundled. The archived Xenium source receipt records CC BY 4.0 for its Zenodo record; keep that record's attribution when redistributing its data. The MERFISH receipt does not establish dataset redistribution terms, and ENVI's code license does not cover the H5AD. Obtain it from the source and check its terms before redistributing it.

See [reproduction commands](../docs/reproduction.md) for the benchmark and audit steps. The source-to-package mapping and excluded bulky evidence are listed in [archived evidence guide](../docs/evidence/README.md).
