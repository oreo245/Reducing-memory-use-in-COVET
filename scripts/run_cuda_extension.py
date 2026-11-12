"""Execute declared fresh CUDA/Xenium comparisons sequentially under resource guards.

Use the fresh CUDA environment and a newly prepared external workspace. This
adds separate runs and never overwrites the repository's historical study.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import datetime as dt
import json
from pathlib import Path
import sys

from run_guarded import run, fresh_deadline


PACKAGE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--stage", choices=["interrupted-cpu", "released-cuda", "selection", "selector-crossover", "whole-xenium"], required=True)
    parser.add_argument("--worker-seconds", type=int, default=7200)
    args = parser.parse_args()
    root = args.workspace.resolve()
    if not (root / "workspace_manifest.json").is_file():
        parser.error("Initialize and prepare a fresh reproduction workspace first")
    jobs = []
    if args.stage == "interrupted-cpu":
        for family in ("packed_sklearn", "factor64"):
            jobs.append({
                "tag": f"second_xenium_g064__{family}__cpu__r0",
                "command": [str(PACKAGE / "scripts/benchmark_worker.py"), "--workspace", str(root),
                            "--config-id", "second_xenium_g064", "--family", family, "--device", "cpu", "--repeat", "0"],
            })
    elif args.stage == "released-cuda":
        for family in ("packed", "factor64", "factor32"):
            jobs.append({
                "tag": f"second_xenium_g064__{family}__cuda__r0",
                "command": [str(PACKAGE / "scripts/benchmark_worker.py"), "--workspace", str(root),
                            "--config-id", "second_xenium_g064", "--family", family, "--device", "cuda", "--repeat", "0"],
            })
    else:
        configs = (["xn2048_g243_k06", "xn2048_g128_k48"] if args.stage == "selection"
                   else ["xn2048_g064_k06"] if args.stage == "selector-crossover"
                   else ["second_xenium_g064"])
        repeated = args.stage in ("selection", "selector-crossover")
        repeats = range(3) if repeated else range(1)
        genes = [None] if repeated else [64, 243]
        # Rotate mode order between repetitions; every job is a fresh process.
        for config in configs:
            for gene in genes:
                for repeat in repeats:
                    modes = ["dense", "compact", "auto"]
                    modes = modes[repeat % 3:] + modes[:repeat % 3]
                    for mode in modes:
                        tag = f"{config}__g{gene or 'frozen'}__{mode}__float32__cuda__r{repeat}"
                        if args.stage == "selector-crossover":
                            tag += "__spatial_k96"
                        command = [str(PACKAGE / "scripts/run_selection_benchmark.py"), "worker",
                                   "--workspace", str(root), "--config-id", config, "--tag", tag,
                                   "--mode", mode, "--dtype", "float32", "--device", "cuda",
                                   "--repeat", str(repeat), "--pilot-cells", "128"]
                        if gene is not None:
                            command += ["--gene-count", str(gene)]
                        if args.stage == "selector-crossover":
                            command += ["--spatial-k", "96"]
                        jobs.append({"tag": "selection__" + tag, "command": command})
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "stage": args.stage,
        "scope": "Three fresh repetitions per selector regime (two archived configurations and a separately declared N2048/G64/k96 neighborhood-stress case); one fresh run per method on each complete Xenium panel. Whole-input costs are descriptive single runs. The k96 case does not modify the archived grid.",
        "jobs": jobs, "worker_time_cap_seconds": args.worker_seconds,
        "host_guard": "20 GiB working set / 24 GiB private commitment",
        "cuda_guard": "10 GiB Torch allocator cap; not exact WDDM allocation",
        "order": "Sequential fresh processes; no overlapping numerical jobs.",
        "fresh_python": sys.version,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "worker_sha256": {name: hashlib.sha256((PACKAGE / "scripts" / name).read_bytes()).hexdigest()
                          for name in ("benchmark_worker.py", "run_selection_benchmark.py", "run_guarded.py")},
    }
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    manifest_path = root / "results" / f"cuda_extension_{args.stage}_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    outcomes = []
    deadline = fresh_deadline(48)
    for index, job in enumerate(jobs):
        record = root / "runs" / (job["tag"] + ".process.json")
        if record.exists():
            result = json.loads(record.read_text())
            print(f"Preserved {job['tag']}: exit {result['exit_code']}", flush=True)
        else:
            print(f"Starting {index+1}/{len(jobs)}: {job['tag']}", flush=True)
            with (root / "logs/extension_guard_records.jsonl").open("a", encoding="utf8") as stream:
                with contextlib.redirect_stdout(stream):
                    result = run(job["command"], job["tag"], workspace=root,
                                 deadline=deadline, worker_seconds=args.worker_seconds)
            print(f"Finished {job['tag']}: exit={result['exit_code']}, process={result['process_wall_seconds']:.2f}s, cap={result['cap_reason']}", flush=True)
        outcomes.append({"tag": job["tag"], "exit_code": result["exit_code"],
                         "process_wall_seconds": result["process_wall_seconds"],
                         "cap_reason": result["cap_reason"],
                         "timing_valid_no_detected_suspend": result["timing_valid_no_detected_suspend"]})
        manifest["outcomes"] = outcomes
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"stage": args.stage, "jobs": len(jobs),
                      "successful_exits": sum(item["exit_code"] == 0 for item in outcomes)}), flush=True)
    return int(any(item["exit_code"] for item in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
