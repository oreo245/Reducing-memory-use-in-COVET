"""Run selected archived jobs sequentially with fresh process limits."""
from pathlib import Path
import argparse
import contextlib
import datetime
import hashlib
import json
import sys

from run_guarded import run, fresh_deadline
from common import workspace_path

ROOT = workspace_path()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_lock():
    lock = read(ROOT / "workspace_settings_lock.json")
    for name, expected in lock.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Workspace settings changed: {name}")


def execute(jobs, suite, deadline):
    records = []
    configurations = {c["id"]: c for c in read(ROOT / "settings/configurations.json")["configurations"]}
    verified_inputs = set()
    estimates = __import__("csv").DictReader((ROOT / "settings/resource_estimates.csv").open())
    estimates = {(r["config_id"], r["family"], r["device"]): r for r in estimates}
    for index, job in enumerate(jobs):
        estimate = estimates[(job["config_id"], job["family"], job["device"])]
        tag = job["tag"]
        process_file = ROOT / "runs" / f"{tag}.process.json"
        output_file = ROOT / "runs" / tag / "result.json"
        if process_file.exists():
            record = read(process_file)
            status = read(output_file).get("status") if output_file.exists() else "artifacts_unavailable"
            records.append({"tag": tag, "action": "preserved_existing", "exit_code": record["exit_code"], "status": status})
            print(f"{suite} {index+1}/{len(jobs)} preserved {tag}: {status}", flush=True)
            continue
        if (ROOT / "runs" / tag).exists():
            records.append({"tag": tag, "status": "incomplete_existing_worker", "action": "preserved_no_overwrite"})
            print(f"{suite} {index+1}/{len(jobs)} incomplete existing worker {tag}", flush=True)
            continue
        allowed = estimate["within_host_budget"] == "True" and estimate["within_cuda_budget"] == "True"
        if not allowed:
            result = dict(job, status="resource_limited_not_run", estimate=estimate)
            (ROOT / "runs" / f"{tag}.not_run.json").write_text(json.dumps(result, indent=2))
            records.append(result)
            continue
        directory = ROOT / configurations[job["config_id"]]["fixture_path"]
        if not (directory / "prepared_manifest.json").is_file():
            raise FileNotFoundError(f"Prepare and verify input first: {directory}")
        if directory not in verified_inputs:
            from prepare_inputs import verify_prepared_files
            verify_prepared_files(directory)
            verified_inputs.add(directory)
        command = [str(Path(__file__).with_name("benchmark_worker.py")), "--workspace", str(ROOT), "--config-id", job["config_id"],
                   "--family", job["family"], "--device", job["device"],
                   "--repeat", str(job["repeat"])]
        print(f"{suite} {index+1}/{len(jobs)} starting {tag}", flush=True)
        # Keep the full resource record without flooding the orchestration log.
        with (ROOT / "logs/orchestration_resource_records.jsonl").open("a", encoding="utf8") as log:
            with contextlib.redirect_stdout(log):
                record = run(command, tag, workspace=ROOT, deadline=deadline)
        status = read(output_file).get("status") if output_file.exists() else "artifacts_unavailable"
        records.append({"tag": tag, "action": "fresh", "exit_code": record["exit_code"],
                        "status": status, "cap_reason": record["cap_reason"]})
        print(f"{suite} finished {tag}: {status}, process={record['process_wall_seconds']:.2f}s, cap={record['cap_reason']}", flush=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (ROOT / "results" / f"execution_{suite}_{stamp}.json").write_text(json.dumps(records, indent=2))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "all"], default="all")
    parser.add_argument("--config-id", action="append", help="Keep these frozen configurations; repeat the option for several.")
    parser.add_argument("--family", action="append", choices=["native_full", "packed", "packed_sklearn", "factor64", "factor32"])
    parser.add_argument("--repeat", type=int, action="append", choices=[0, 1, 2])
    parser.add_argument("--suite", choices=["initial", "second", "scaling", "fallback", "all"], default="all")
    args = parser.parse_args()
    verify_lock()
    plan = read(ROOT / "settings/job_plan.json")
    deadline = fresh_deadline()
    def selected(jobs):
        return [job for job in jobs if (args.device == "all" or job["device"] == args.device)
                and (not args.config_id or job["config_id"] in args.config_id)
                and (not args.family or job["family"] in args.family)
                and (not args.repeat or job["repeat"] in args.repeat)]
    write_selection = {"suite": args.suite, "device": args.device, "config_ids": args.config_id,
                       "families": args.family, "repeats": args.repeat, "deadline_utc": deadline.isoformat()}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (ROOT / "results" / f"invocation_{stamp}.json").write_text(json.dumps(write_selection, indent=2))
    if args.suite in ["initial", "all"]:
        execute(selected(plan["initial_planned_jobs"]), "initial", deadline)
    if args.suite in ["second", "all"]:
        records = execute(selected(plan["second_preferred_jobs"]), "second", deadline)
        primary_tags = {j["tag"] for j in plan["second_preferred_jobs"] if j["family"] in ["packed", "factor64"]}
        failed_primary = any(r["tag"] in primary_tags and (r.get("exit_code", 1) != 0 or r.get("status") == "artifacts_unavailable") for r in records)
        if failed_primary and not args.config_id:
            execute(selected(plan["fallback_jobs"]), "fallback", deadline)
    if args.suite in ["scaling", "all"]:
        execute(selected(plan["initial_planned_jobs"] + plan["scaling_remaining_jobs"]), "scaling", deadline)
    if args.suite == "fallback":
        execute(selected(plan["fallback_jobs"]), "fallback", deadline)


if __name__ == "__main__":
    main()
