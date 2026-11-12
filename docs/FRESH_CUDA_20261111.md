# Fresh CUDA installation — November 11, 2026

A new isolated Windows environment passed installed-package CPU and CUDA checks on the NVIDIA GeForce RTX 5080 Laptop GPU. The existing CPU environment and NVIDIA driver were preserved.

| Component | Verified value |
|---|---|
| Environment | `../Project/.compact-covet-cuda-20261111-env` |
| Python / OS | Python 3.12.10 / Windows 11 |
| PyTorch / bundled CUDA runtime | `2.7.1+cu128` / 12.8 |
| NVIDIA driver | 582.05 |
| GPU memory / compute capability | 16,303 MiB / 12.0 |
| Compiled GPU architecture | `sm_120` included |
| Package installation | Regular wheel with `test,reproduce` extras; imports resolve to the new environment's `site-packages` |
| PyG / scatter / sparse | `2.6.1` / `2.1.2+pt27cu128` / `0.6.18+pt27cu128` |
| Dependency check | `No broken requirements found.` |

PyTorch 2.7.1 is pinned to match the historical runtime. It is not claimed to be the latest release. The [official previous-version instructions](https://pytorch.org/get-started/previous-versions/) provide Windows CUDA 12.8 wheels, and the [PyTorch 2.7 release announcement](https://pytorch.org/blog/pytorch-2-7/) documents Blackwell support. PyG's [official installation guide](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html) maps PyTorch 2.7.* to its [2.7.0 CUDA 12.8 wheel index](https://data.pyg.org/whl/torch-2.7.0+cu128.html).

## Completed checks

- **22 existing tests passed**, including replay of the archived MERFISH graph/consumer fixture. The portable baseline alone passed 21 tests and skipped that optional external fixture; a separate run supplied the real archived files and passed the remaining test. Eight AnnData/Pandas deprecation warnings were recorded.
- CUDA float64 matrix multiplication agreed with CPU arithmetic at `rtol=atol=1e-12`.
- Eight factor checks covered float32 and float64, Gram decomposition, thin SVD, zero ridge, and rank-deficient inputs. Reconstructed roots and pair distances agreed with independently formed dense covariance roots within the recorded tolerances. Self distances remained exactly zero.
- A 32-cell `CompactCovet.fit` comparison produced a maximum CPU/CUDA root difference of **9.99 × 10⁻¹⁵**.
- The 48-cell synthetic example completed on CPU and CUDA. Graph indices, all **576 graph weights**, and all saved consumer arrays were **exactly equal**. Saved roots and pair distances also passed their reload checks.
- CUDA forward and backward operations passed for `torch_scatter.scatter_add`, `torch_sparse.SparseTensor.matmul`, and PyG `GATConv`.

TF32 was disabled for the numerical checks. The small factor/matrix smoke used a peak 15,884,800 bytes of Torch allocation and 23,068,672 bytes of reservation; these are smoke-test allocator counters, not full-workflow memory measurements.

## Recreate the environment

From PowerShell at the repository root, choose a new environment directory:

```powershell
py -3.12 -m venv ..\Project\.compact-covet-cuda-env
$CudaPython = "..\Project\.compact-covet-cuda-env\Scripts\python.exe"
& $CudaPython -m pip install --upgrade pip setuptools wheel
& $CudaPython -m pip install "torch==2.7.1+cu128" --index-url https://download.pytorch.org/whl/cu128
& $CudaPython -m pip install ".[test,reproduce]" scikit-misc
& $CudaPython -m pip install "torch-geometric==2.6.1" "torch_scatter==2.1.2+pt27cu128" "torch_sparse==0.6.18+pt27cu128" --find-links https://data.pyg.org/whl/torch-2.7.0+cu128.html
& $CudaPython -m pip check
& $CudaPython -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

These commands use prebuilt wheels. The verified installation did not change the driver or system CUDA toolkit. PyG and `scikit-misc` support the full upstream PRISM model/preprocessing workflow; the compact graph package itself does not require them.

The [machine-readable record](../verification/fresh_cuda_20261111.json) includes the complete dependency freeze, device/architecture details, numerical errors, initial wheel hash, and evidence-file hashes. Raw logs, test XML, scripts, wheels, and generated arrays remain outside the repository in `../Project/fresh_cuda_20261111`.

## Recorded selector wheel refresh

After the automatic selector and its rectangular query/database pilots were finalized, a second regular wheel was built from an isolated source snapshot and installed with `--no-deps --force-reinstall`. The initial wheel and its evidence remain preserved.

- **35 installed-package tests passed in 5.56 seconds**, including all **13 selector tests**, three CUDA selector cases, and the archived MERFISH replay. Tests ran from an external directory without source-path injection.
- The installed selector and repository source had the same SHA-256: `af22a794b5932811f5155b11eb2a6ff39216fc250a2924b8107b0ddf35bd82b0`.
- The refreshed wheel SHA-256 was `51ec9d158a8dc1ee541824ff66d39e1404b32c0e3ad7886c935e71e96f096a70`.
- `pip check` remained clean. The suite reported 28 AnnData/Pandas deprecation warnings.

The refresh receipt and evidence hashes are recorded separately in the JSON. Published paths are relative to the repository or environment; exact local receipts remain in the external evidence directory.

This record establishes the fresh runtime, original baseline, and finalized selector installation. Full PRISM training and larger Xenium runs are separate validations; these small checks do not establish full-workflow speed or biological accuracy.

## Boundary-fix wheel

The later independent review corrected small-reference/batch boundaries and
unsupported integer storage. A new regular wheel installed into this same
environment passes **51 tests**, including 16 new boundary regressions, actual
CUDA cases and the optional archived MERFISH fixture. `pip check` is clean,
and CPU/CUDA synthetic graph and consumer arrays agree exactly. Its wheel and
installed-source hashes are in the separate [runtime receipt](../verification/integrity_review_20261111/runtime_audit.json).
The earlier wheel hashes and 35-test receipt above describe their original
measured snapshot. See the [current review](REPOSITORY_REVIEW.md) for fixes and
independent experiment audits.

A subsequent regular wheel adds the optional independent float64 row refiner.
Its **73 installed-package tests** pass, including all 22 new refinement cases,
actual CUDA cases and the archived MERFISH fixture. The separate
[runtime receipt](../results/agreement_precision_20261112/runtime_audit.json)
binds the wheel and 11 installed/source module hashes. The
[agreement and precision guide](AGREEMENT_AND_PRECISION.md) distinguishes this
CPU postprocess from the original CUDA graph timings.
