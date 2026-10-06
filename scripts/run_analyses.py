"""Run bounded independent validation after timed workers, never concurrently."""
from pathlib import Path
import argparse
import contextlib
import datetime
import json

from run_guarded import run

from common import workspace_path
ROOT = workspace_path()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--suite", choices=["second", "scaling", "all"], default="all")
    parser.add_argument("--config-id")
    args = parser.parse_args()
    from run_guarded import fresh_deadline
    deadline = fresh_deadline()
    configs = json.loads((ROOT / "settings/configurations.json").read_text())["configurations"]
    selected = [c for c in configs if (args.config_id and c["id"] == args.config_id)
                or (not args.config_id and (args.suite == "all" or
                    (args.suite == "scaling" and c["suite"] == "scaling") or
                    (args.suite == "second" and c["suite"] != "scaling")))]
    if args.config_id and not selected:
        raise ValueError(f"Unknown frozen configuration: {args.config_id}")
    status = []
    for config in selected:
        config_id = config["id"]
        folders = [p for p in (ROOT / "runs").glob(config_id + "__*") if p.is_dir()]
        if not folders:
            print(f"No executed workers for {config_id}; retain as unexecuted scope", flush=True)
            continue
        analysis = ROOT / "results" / f"analysis_{config_id}.json"
        if analysis.exists():
            old = json.loads(analysis.read_text())
            newest_worker = max(((p / "result.json").stat().st_mtime for p in folders if (p / "result.json").exists()), default=0)
            if old.get("runs_analyzed") == len(folders) and analysis.stat().st_mtime >= newest_worker:
                print(f"Preserved existing analysis {config_id}", flush=True)
                continue
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        tag = f"audit_{config_id}_{stamp}"
        print(f"Independent validation starting {config_id}", flush=True)
        with (ROOT / "logs/analysis_resource_records.jsonl").open("a", encoding="utf8") as log:
            with contextlib.redirect_stdout(log):
                record = run([str(Path(__file__).with_name("analyze_outputs.py")), "--workspace", str(ROOT), "--config-id", config_id], tag, workspace=ROOT, deadline=deadline)
        status.append({"config_id": config_id, "tag": tag, "exit_code": record["exit_code"], "cap_reason": record["cap_reason"]})
        print(f"Independent validation finished {config_id}: exit={record['exit_code']}, {record['process_wall_seconds']:.2f}s, cap={record['cap_reason']}", flush=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    (ROOT / "results" / f"analysis_execution_{stamp}.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
