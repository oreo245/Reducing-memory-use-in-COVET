# Repository checklist

For the current review and executed checks, see
[REPOSITORY_REVIEW.md](docs/REPOSITORY_REVIEW.md). Historical packaging receipts
are retained in [verification](verification/README.md).

- [x] Map the supplied proposal to implementation and recorded results.
- [x] Provide installation instructions and runnable synthetic/real-data examples.
- [x] Explain saved outputs, source organization and numerical boundaries.
- [x] Preserve unfavorable results and incomplete/resource-excluded attempts.
- [x] Retain the original PRISM MIT license and upstream/data attribution.
- [x] Keep real expression data and generated dense arrays outside tracked files.
- [x] Run current CPU regressions and the synthetic example.
- [x] Install a fresh isolated Windows CUDA environment and pass all 35 installed-package tests, including 13 selector tests and three actual CUDA selector cases ([receipt](verification/fresh_cuda_20261111.json)).
- [x] Implement memory-guarded compact/dense/auto modes and test matched inputs, precision, independent dense roots and released consumer behavior ([selector guide](docs/AUTOMATIC_SELECTION.md)).
- [x] Complete 27 small CUDA selector runs across three regimes; preserve numerical checks, exact consumer comparisons, pilot overhead and 9/9 faster-backend selections ([final results](results/selection_20261111/comparisons.json)).
- [x] Complete the full paired RNA/ADT PRISM comparison: all 12 primary CUDA models plus a native same-seed repeat, held-out imputation/embedding evaluation, and observed-only baselines; document identical model inputs and CUDA variability without claiming a backend accuracy ranking ([workflow](docs/FULL_PRISM_20261111.md)).
- [x] Complete all six all-cell Xenium G64/G243 compact/dense/auto CUDA runs; preserve descriptive single-run costs, memory counters and remaining support/consumer differences ([comparisons](results/selection_20261111/comparisons.json)).
- [x] Complete all five released CUDA/CPU replays, including the interrupted CPU method, and independently audit numerical/support/consumer behavior under both policies ([replay results](results/cuda_replay_20261111/released_replay.json)).
- [x] Keep whole-input CUDA failures outside exact-consumer speedup claims; record exact but slower CPU factor64 performance, sampled new-G243 limits and the unrun monolithic native G243 allocator.
- [x] Check local documentation links and render the repository overview.
- [ ] Assign a license to this project's original code if distribution for reuse is intended.

The historical study retains its 201 scaling workers and 54 paired comparisons;
new CUDA, selector and training evidence is recorded separately. Automatic
selection includes pilot costs. Its bounded dense CUDA implementation differs
from the monolithic native G243 allocation. All 38 new graph workers and 13
trained models complete, with remaining CUDA consumer differences reported.
Universal resolution of zero/tie/order changes, performance on other operating
systems/GPU combinations, and backend biological-accuracy rankings are not
claimed. See the [proposal audit](docs/PROPOSAL_AUDIT.md).
