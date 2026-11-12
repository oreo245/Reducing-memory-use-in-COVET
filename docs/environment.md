# Environment and measurement boundaries

The historical experiments ran in Windows Python, with WSL as the orchestration shell. The table below records that environment. Install this package using the [README](../README.md). The [fresh CUDA installation](FRESH_CUDA_20261111.md) records the separate November environment, compiled CUDA and PyG checks, installed-wheel identity and 35 passing tests.

November [selector and Xenium experiments](CUDA_XENIUM_20261111.md) and [full PRISM training](FULL_PRISM_20261111.md) have their own measurement boundaries. In particular, the new selector constructs float64 factors or bounded dense roots on CUDA; the historical adapter below constructed them on the CPU. New selector pipeline intervals include pilot and released-consumer costs but exclude loading, serialization and validation. Their values should not be substituted into the historical adjusted-process tables.

| Historical component | Recorded value |
|---|---|
| Python | 3.12.10 |
| NumPy / SciPy | 2.5.3 / 1.18.1 |
| Torch | 2.7.1+cu128, CUDA runtime 12.8 |
| scikit-learn | 1.9.1 |
| AnnData / Scanpy | 0.13.4 / 1.12.4 |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU, about 16 GiB |
| NVIDIA driver | 582.05 |
| Host | Windows 11, 16 physical / 32 logical CPUs, about 64 GiB RAM |

Workers use the first four allowed logical CPUs and four numerical threads. Torch TF32 is disabled. Construction expression/statistics are float64; native representation/search is float32; factor storage/search is float64 or float32; graph storage is float32. Native query chunks are 256; compact query/database chunks are 8/4096; construction chunks are 256. Laptop clocks, thermals and OS cache were not controlled; cache state is warm/unspecified.

The historical guards use 20 GiB working set, 24 GiB private commitment and 30 minutes per worker, within the original 48-hour phase deadline. Torch uses a 10 GiB allocator limit, distinct from exact device-wide use. New runs get fresh deadlines. Archived protocols keep their original dates.

`complete_primary_process_seconds` subtracts measured diagnostic extras from guarded process wall elapsed. The result retains interpreter startup/report/exit and polling residual. It is not a direct measurement from an independently run diagnostics-free worker. The primary task includes required graph/consumer metadata output and the shared zero rule. Original-policy diagnostics, independent checks and optional factor sidecars are reported separately.

Host working-set/private peaks cover the full guarded process, including diagnostic work and sidecars. Working set is resident host memory; private commitment is different accounting. Sampling can miss short events, and child maxima need not coincide. Windows peak-pagefile commitment is not a count of bytes physically written to disk.

Torch allocated memory counts live allocations managed by its allocator; reserved memory includes cached blocks and must not be added to allocated memory. Primary and full-worker peaks have separate boundaries. NVML reports the whole device, including graphics clients, driver/context and other processes. WDDM did not expose an exact per-worker device metric, and subtracting a baseline is not exact attribution. Logical representation/array bytes and compressed disk output are inventories, not observed process peaks.

All 201 scaling timing records have valid no-suspension flags. The incomplete whole-Xenium factor64 CPU interval records suspension and is excluded. Awake elapsed must not be substituted for CPU time or a completed benchmark. The [dictionary](result_data_dictionary.md) defines the table columns and qualification gates; the [results](results.md) keep unfavorable measurements visible.
