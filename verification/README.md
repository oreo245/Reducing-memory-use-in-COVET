# Package verification

The [fresh CUDA receipt](fresh_cuda_20261111.json) records the November isolated
installation, compiled CUDA/PyG checks, dependency freeze and 35 installed-package
tests. See the [CUDA guide](../docs/FRESH_CUDA_20261111.md),
[full PRISM report](../docs/FULL_PRISM_20261111.md) and
[Xenium extension](../docs/CUDA_XENIUM_20261111.md) for the subsequent workflows.

The complete original MERFISH example passed from a fresh source download: all 2,378 cells and 254 genes. Compact and packed-sklearn CPU outputs agree under both original and shared-zero policies. [real_data_results.json](real_data_results.json) records the checks, and [source_acquisition.json](source_acquisition.json) records the fresh fetch.

The [current repository review](../docs/REPOSITORY_REVIEW.md) records the November presentation update and checks. [REAL_DATA_REPRODUCTION.md](../docs/REAL_DATA_REPRODUCTION.md) gives the historical acquisition, preparation and comparison commands. The preserved [package review receipt](review_package_checks.json) records the earlier full-file check. Earlier records below describe the initial packaging check; they do not claim the real-data check had already run.

## Initial packaging check

This folder separates packaging checks from the historical experiment evidence.
The package was installed as a regular wheel in a new isolated Windows Python
3.12 environment, with CPU Torch 2.7.1. The environment and all example/setup
outputs were kept outside the upload folder. This checks a fresh environment
on the existing machine; it is not a clean-machine or fresh CUDA test.

[runtime_checks.json](runtime_checks.json) records versions, dependency checks,
script help checks and the fresh workspace smoke test.
[installed_checks.json](installed_checks.json) confirms imports from the
installed package. [package_checks.json](package_checks.json) records links,
source/copy hashes, CSV outcomes, selection identities and ignore rules.
[example_summary.json](example_summary.json) records the example's dimensions
and reload checks. The CPU dependency snapshot is
[requirements.verification-cpu.txt](requirements.verification-cpu.txt); its
local installation line is normalized to the package version.

The initial portable regression suite passed 21 tests. One optional test replaying
excluded archived MERFISH graphs was skipped. The 48-cell synthetic example
ran from a separate working directory with `--zero-policy`; its saved roots
and pair distances matched exactly after reload. Tests use the installed
implementation and bundled released consumer. No benchmark grid ran.

Source/comment changes are recorded in [core_packaging_changes.json](core_packaging_changes.json),
script/test changes in [repro_packaging_changes.json](repro_packaging_changes.json),
and rewritten documentation in [docs_packaging_changes.json](docs_packaging_changes.json).
[evidence_packaging_changes.json](evidence_packaging_changes.json) distinguishes
byte-identical copies from copies whose local path metadata was normalized.
Recorded numerical outcomes were preserved. [excluded_artifacts.json](excluded_artifacts.json)
inventories omitted generated evidence and records known historical hashes.

## Check a downloaded copy

For an evolving Git checkout, use the current structural checker:

```text
python -B scripts/check_repository.py
```

The command below is the historical upload-folder check. It checks old byte
inventories and rejects Git metadata, so it is not expected to pass after
documentation changes or inside a live Git checkout:

```text
python -B scripts/verify_package.py --check-installed
```

Install it first as described in the [README](../README.md). The optional
upload-folder checks expect generated build/cache folders to be removed first;
installation can create `build/` and `src/*.egg-info/`. These are ignored and
should be excluded from a manual upload. The optional
`--check-ignore` also checks ignore rules in a temporary local Git repository;
it requires Git and does not create a repository or remote in this folder.
`--source-project` accepts an explicit original Project root when it is
available, adding original-file hash and numerical-code/CSV checks. Neither
argument is needed to use the package. Run the example from another directory
by passing the script's absolute path and a new explicit output directory.

The final checklist records completed checks and remaining license/platform
decisions in [UPLOAD_CHECKLIST.md](../UPLOAD_CHECKLIST.md).
