# Complete MERFISH reproduction

The fresh CPU check passed for all **2,378 cells and 254 genes** of
`mouse1_slice1`. Factor64 and the released packed-sklearn CPU reference agreed
on every ordered downstream selection under both original and shared policies.
This is a new check, separate from the historical scaling results.

## Environment and commands

The edited package was reinstalled as a regular wheel in the existing fresh
Windows Python 3.12.10 environment: Torch 2.7.1+cpu, NumPy 2.5.3, SciPy
1.18.1, scikit-learn 1.9.1, AnnData 0.13.4 and Scanpy 1.12.4. Imports came
from that environment's `site-packages`.

Use an external working folder beside `compact-covet-github` and activate the
installed environment. These are relative equivalents of the absolute path
arguments used during this execution:

```text
python ../compact-covet-github/scripts/setup_workspace.py --workspace workspace
python -c "from pathlib import Path; Path('raw').mkdir()"
curl.exe --fail --location --connect-timeout 30 --max-time 1200 --dump-header raw/source-headers.txt --output raw/st_data.h5ad https://dp-lab-data-public.s3.amazonaws.com/ENVI/st_data.h5ad
python ../compact-covet-github/scripts/prepare_inputs.py --workspace workspace --platform merfish --merfish-h5ad raw/st_data.h5ad --merfish-section mouse1_slice1
python ../compact-covet-github/examples/run_real_data.py --workspace workspace
```

Use new output directories; preparation/execution preserve existing outputs.
The POSIX download command is `curl`; that operating system was not tested.

## Source and preparation

The complete source was freshly fetched with HTTP 200: 599,645,568 bytes,
version `p1qXI4yfyXFgShYTfu2KR248fh6iuvTT`, SHA256:

```text
5fb27f31971f1cb2b975276187bcd63e6db5ee1eb4d0c67bc8dce680bf893f9a
```

No old H5AD, prepared expression, graph or factor was copied into this run.
The unchanged [original fixture manifest](../data/provenance/merfish_mouse1_slice1_manifest.json)
defines the input identity. The [boundary manifest](../data/provenance/merfish_mouse1_slice1_boundary.json)
adds per-array hashes/shapes/dtypes derived by reading archived metadata only;
actual new inputs were extracted from the fresh download.

Selection retained every `batch == 'mouse1_slice1'` row in source order and
all source genes in unchanged order. New `X.npy` and the six-key metadata NPZ
matched the archived checksums exactly, including cell names, source rows,
genes, HVG metadata, coordinates and batches. Coordinate units remain unknown.
Expression is processed fractional nonnegative float64, not raw counts.
The worker applies `log1p(float64(X))` once, with no normalization or HVG refit.

## Configuration and checks

Spatial k=6, graph k=30 and downstream k=5 match the original example.
All 2,378 source cells enter the reference. A separate seed-270927 target mask
contains 2,142 cells; it does not remove input cells or graph queries.
The same seed is independently reset for 34 sampled roots and 2,048 sampled
pairs. Requested pairs `[0,2377]` and `[458,1540]` make 2,050 pair checks.
This new configuration does not alter the 12 locked phase configurations.

Reference/gene IDs, spatial neighbors, section mean, k-1 divisor and ridge
matched. Independent mean/ridge differences were `3.33e-15` and `5.29e-23`,
within the existing `rtol=1e-12, atol=1e-14` limits. The existing SciPy `gesvd`
oracle constructed roots for all cells and checked sampled roots, all sampled
pairs and every retained edge. Both graphs were 2,378 × 2,378 with 71,340
stored edges and identical support. No disputed-support cutoff scans were needed.

| Check | Factor64 | Packed sklearn |
|---|---:|---:|
| Sampled root maximum relative error | 3.13e-15 | 2.59e-8 |
| Maximum pair error / fixed bound | 1.35e-6 | 2.13e-5 |
| Maximum saved-edge error / fixed bound | 0.0002584 | 0.0007768 |
| Ordered consumer differences, original/shared | 0 / 0 | 0 / 0 |

The factor64 root gate remains 1e-8; native float32 roots are reported
separately. Pair/edge limits are unchanged from the [contract](numerical_contract.md).
Shared-edge maximum weight difference was `3.05176e-5`, so agreement is bounded,
not bitwise weight equality. Factor64/sklearn search arithmetic differs;
this check does not establish a matched-precision speedup.

## Original and shared behavior

The shared policy changed two retained positive weights to exact zero in each
graph, preserving support and uncertified weights. Both consumers then changed
query input positions 458 and 1540 in the same way. Their source cell names
are `52702` and `181206`; source rows are 51984 and 178736.
For query 458, original neighbors were `[1540,1398,1155,1651,1547]` and shared
neighbors were `[1398,1155,1651,1547,176]`. Agreement holds within each policy;
it does not erase archived native-Torch differences or Xenium tie failures.

All four graphs passed exact CSR round trips and actual consumer replay.
Saved exports preserve input positions, cell names and source rows. Factor
sidecar reload passed mapped sampled roots and requested distances:
`229.48547789994257` and shared `0.0`; the unamended second distance was
about `1.71924e-28`.

Outputs stay under external `WORKSPACE/real_data_example/{runs,logs,results}`;
prepared input is `WORKSPACE/data/original_merfish`. Small receipts are
[source_acquisition.json](../verification/source_acquisition.json) and
[real_data_results.json](../verification/real_data_results.json).

The post-edit suite passed 22 tests, including a separately identified replay
of preserved external MERFISH graphs. That replay used historical graphs and
was not the acquisition test above; a checkout without its optional fixture
still skips that test. This particular CPU check did not run CUDA, PRISM
training, another OS or the scaling grid. Later separate checks complete
[fresh CUDA setup](FRESH_CUDA_20261111.md), [PRISM training](FULL_PRISM_20261111.md)
and [CUDA Xenium experiments](CUDA_XENIUM_20261111.md).
