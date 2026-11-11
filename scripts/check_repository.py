"""Check current repository structure and recorded study data, without runtime validation.

Uses only Python's standard library. Historical upload hashes belong to
verify_package.py; this check accepts a live Git checkout and edited documents.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SKIP_NAMES = {
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "build", "dist", "node_modules", "htmlcov",
}
SKIP_PATHS = {"workspaces", "runs", "logs", "example-output", "data/raw", "data/prepared"}
TABLE_SHAPES = {
    "scaling_runs": (201, 159),
    "scaling_compatibility": (402, 62),
    "scaling_summary": (54, 243),
    "scaling_attempts": (201, 12),
    "worker_attempts": (215, 12),
    "second_input_runs": (14, 159),
    "second_input_compatibility": (29, 65),
}


def repository_files():
    for directory, folders, files in os.walk(ROOT):
        base = Path(directory)
        folders[:] = sorted(
            name for name in folders
            if name not in SKIP_NAMES and not name.endswith(".egg-info")
            and (base / name).relative_to(ROOT).as_posix() not in SKIP_PATHS
        )
        for name in sorted(files):
            yield base / name


def without_fences(source):
    """Exclude fenced examples when inspecting Markdown links and headings."""
    lines, fence = [], None
    for line in source.splitlines():
        match = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append(line if fence is None else "")
    return "\n".join(lines)


class HTMLReferences(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value is None:
                continue
            if key in {"href", "src"}:
                self.links.append(value)
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)

    handle_startendtag = handle_starttag


def markdown_anchors(source, explicit):
    anchors, duplicates, previous = set(explicit), Counter(), ""
    for line in source.splitlines():
        match = re.match(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        heading = match.group(1) if match else None
        if re.fullmatch(r" {0,3}(?:=+|-+)\s*", line) and previous.strip():
            heading = previous.strip()
        if heading:
            heading = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading)
            heading = unescape(re.sub(r"<[^>]*>", "", heading)).lower()
            slug = re.sub(r"[^\w\-\s]", "", heading)
            slug = re.sub(r"\s", "-", slug)
            suffix = duplicates[slug]
            duplicates[slug] += 1
            anchors.add(slug if not suffix else f"{slug}-{suffix}")
        previous = line
    return anchors


def check_documents(files, errors, counts):
    documents = [file for file in files if file.suffix.lower() == ".md"]
    anchors, links = {}, []
    for file in documents:
        source = without_fences(file.read_text(encoding="utf8"))
        html = HTMLReferences()
        html.feed(source)
        anchors[file.resolve()] = markdown_anchors(source, html.anchors)
        # Inline links/images and reference definitions; omit inline code examples.
        prose = re.sub(r"(`+).*?\1", "", source, flags=re.S)
        targets = [a or b for a, b in re.findall(
            r"!?\[[^\]\n]*\]\(\s*(?:<([^>\n]+)>|([^\s)]+))", prose
        )]
        targets += [a or b for a, b in re.findall(
            r"(?m)^ {0,3}\[[^\]\n]+\]:\s*(?:<([^>\n]+)>|(\S+))", prose
        )]
        links.extend((file, target) for target in targets + html.links)
    local_links, anchor_links = 0, 0
    for source, raw in links:
        try:
            target = urlsplit(unescape(raw))
        except ValueError as exc:
            errors.append(f"Invalid link in {source.relative_to(ROOT)}: {raw}: {exc}")
            continue
        if target.scheme or target.netloc:
            continue
        local_links += 1
        path = unquote(target.path)
        resolved = (
            ROOT / path.lstrip("/") if path.startswith("/")
            else source.parent / path if path else source
        ).resolve()
        label = f"{source.relative_to(ROOT)} -> {raw}"
        if not resolved.is_relative_to(ROOT) or not resolved.exists():
            errors.append(f"Broken or escaping local link: {label}")
            continue
        if target.fragment and resolved.suffix.lower() in {".md", ".html", ".svg"}:
            anchor_links += 1
            if resolved not in anchors:
                if resolved.suffix.lower() == ".svg":
                    tree = ET.parse(resolved)
                    anchors[resolved] = {node.attrib["id"] for node in tree.iter() if "id" in node.attrib}
                else:
                    html = HTMLReferences()
                    html.feed(resolved.read_text(encoding="utf8"))
                    anchors[resolved] = html.anchors
            if unquote(target.fragment) not in anchors[resolved]:
                errors.append(f"Missing local anchor: {label}")
    counts.update(markdown_documents=len(documents), local_links=local_links, anchor_links=anchor_links)


def check_selections(errors, counts):
    config_file = ROOT / "reproduction/settings/configurations.json"
    configs = json.loads(config_file.read_text(encoding="utf8"))["configurations"]
    if len(configs) != 12 or len({item["id"] for item in configs}) != 12:
        errors.append("Expected 12 distinct frozen configurations")
    if Counter(item["suite"] for item in configs) != {"scaling": 10, "second_xenium": 1, "second_merfish": 1}:
        errors.append("Frozen configuration suite counts differ")
    selections, references = {}, 0
    boundary = (ROOT / "reproduction/settings/selections").resolve()
    for config in configs:
        for key, identity in config["selection_files"].items():
            references += 1
            name = config[key].replace("\\", "/")
            path = (ROOT / "reproduction" / name).resolve()
            if not path.is_relative_to(boundary) or not path.is_file():
                errors.append(f"Missing or escaping frozen selection: {name}")
                continue
            expected = (identity["bytes"], identity["sha256"])
            if name in selections and selections[name] != expected:
                errors.append(f"Conflicting frozen selection metadata: {name}")
            if name not in selections:
                content = path.read_bytes()
                if (len(content), hashlib.sha256(content).hexdigest()) != expected:
                    errors.append(f"Frozen selection size/hash mismatch: {name}")
                selections[name] = expected
    if len(selections) != 59 or references != 72:
        errors.append("Expected 59 distinct frozen selection files and 72 references")
    counts.update(configurations=len(configs), frozen_selection_files=len(selections), selection_references=references)
    return {item["id"] for item in configs if item["suite"] == "scaling"}


def check_tables(files, scaling_ids, errors, counts):
    tables, shapes = {}, {}
    for file in files:
        if file.suffix.lower() != ".csv":
            continue
        with file.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            rows = list(reader)
        name = file.relative_to(ROOT).as_posix()
        shapes[name] = {"rows": len(rows), "columns": len(header)}
        if not header or any(not item for item in header) or len(set(header)) != len(header):
            errors.append(f"Empty or duplicate CSV column name: {name}")
        malformed = [index for index, row in enumerate(rows, 2) if len(row) != len(header)]
        if malformed:
            errors.append(f"CSV row width mismatch: {name}, first row {malformed[0]}")
        if file.parent == ROOT / "results" and file.stem in TABLE_SHAPES:
            if (len(rows), len(header)) != TABLE_SHAPES[file.stem]:
                errors.append(f"Study table shape differs: {name}")
            tables[file.stem] = [dict(zip(header, row)) for row in rows]
    for name in TABLE_SHAPES.keys() - tables.keys():
        errors.append(f"Missing study table: results/{name}.csv")
    counts["csv_tables"] = shapes
    if not {"scaling_runs", "scaling_compatibility", "scaling_summary"} <= tables.keys():
        return
    runs, compatibility, summary = (tables[name] for name in (
        "scaling_runs", "scaling_compatibility", "scaling_summary"
    ))
    if any(row["config_id"] not in scaling_ids for row in runs + compatibility + summary):
        errors.append("Scaling table references an unknown configuration")
    run_tags = {row["tag"] for row in runs}
    if len(run_tags) != 201 or len({(r["config_id"], r["family"], r["device"], r["repeat"]) for r in runs}) != 201:
        errors.append("Scaling workers have duplicate identities")
    if any(r["status"] != "complete" or r["timing_eligible_for_comparison"] != "True"
           or r["timing_valid_no_detected_suspend"] != "True" for r in runs):
        errors.append("A scaling run is incomplete or has invalid timing")
    if Counter((r["tag"], r["policy"]) for r in compatibility) != Counter(
        (tag, policy) for tag in run_tags for policy in ("original", "certified")
    ):
        errors.append("Scaling compatibility must contain both policies once per worker")
    numerical = sum(r["numerical_graph_compatibility"] == "True" for r in compatibility)
    if numerical != 402:
        errors.append("Expected all 402 recorded scaling numerical checks to pass")
    if len({(r["config_id"], r["device"], r["baseline_family"], r["compact_family"]) for r in summary}) != 54:
        errors.append("Scaling summary comparisons have duplicate identities")
    qualified, faster, slower = 0, 0, 0
    for row in summary:
        if row["complete_valid_paired_repetitions"] != "3" or row["all_three_paired_repetitions_complete"] != "True":
            errors.append(f"Incomplete paired summary: {row['config_id']}")
        raw = float(row["raw_complete_speedup"])
        ratio = float(row["baseline_complete_primary_process_seconds_median"]) / float(row["compact_complete_primary_process_seconds_median"])
        if not math.isfinite(raw) or raw <= 0 or not math.isclose(raw, ratio, rel_tol=1e-12):
            errors.append(f"Invalid summary runtime ratio: {row['config_id']}")
        passes = row["status"] == "qualified"
        if passes != (row["all_three_pairs_certified_compatible"] == "True"):
            errors.append(f"Inconsistent summary qualification: {row['config_id']}")
        if passes:
            qualified += 1
            value = float(row["qualified_complete_speedup"])
            if not math.isclose(value, raw, rel_tol=1e-12):
                errors.append(f"Qualified/raw summary ratios differ: {row['config_id']}")
            faster += value > 1
            slower += value < 1
        elif row["status"] != "unqualified_compatibility" or row["qualified_complete_speedup"]:
            errors.append(f"Unqualified comparison has a qualified ratio: {row['config_id']}")
    if (qualified, faster, slower) != (44, 39, 5):
        errors.append("Expected 44 qualified comparisons: 39 faster and 5 slower")
    counts["study"] = {"scaling_runs": len(runs), "numerical_checks_passed": numerical,
                       "paired_comparisons": len(summary), "qualified_comparisons": qualified,
                       "qualified_faster": faster, "qualified_slower": slower}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write a new JSON report outside the repository.")
    args = parser.parse_args()
    if args.report:
        args.report = args.report.resolve()
        if args.report.is_relative_to(ROOT) or args.report.exists():
            parser.error("--report must be a new path outside the repository")
    errors, counts = [], {}
    for name in ("src", "scripts", "examples", "tests", "docs", "results", "data", "reproduction"):
        if not (ROOT / name).is_dir():
            errors.append(f"Missing repository directory: {name}")
    for name in ("README.md", "pyproject.toml", ".gitignore"):
        if not (ROOT / name).is_file():
            errors.append(f"Missing repository file: {name}")
    files = list(repository_files())
    python_files, svg_files = 0, 0
    for file in files:
        try:
            if file.suffix == ".py" and file.relative_to(ROOT).parts[0] in {"src", "scripts", "examples", "tests"}:
                ast.parse(file.read_text(encoding="utf8"), filename=str(file.relative_to(ROOT)))
                python_files += 1
            elif file.suffix.lower() == ".svg":
                tree = ET.parse(file)
                if tree.getroot().tag.rsplit("}", 1)[-1] != "svg":
                    errors.append(f"SVG has no svg root element: {file.relative_to(ROOT)}")
                svg_files += 1
        except (OSError, SyntaxError, UnicodeError, ET.ParseError) as exc:
            errors.append(f"Cannot parse {file.relative_to(ROOT)}: {exc}")
    counts.update(python_files_parsed=python_files, svg_files_parsed=svg_files)
    for label, check in (
        ("documents", lambda: check_documents(files, errors, counts)),
        ("study data", lambda: check_tables(files, check_selections(errors, counts), errors, counts)),
    ):
        try:
            check()
        except (OSError, ValueError, KeyError, TypeError, csv.Error, ET.ParseError, ZeroDivisionError) as exc:
            errors.append(f"Cannot complete {label} checks: {exc}")
    report = {"all_checks_passed": not errors, "scope": "Repository structure and recorded data; no runtime or numerical recomputation.",
              "counts": counts, "errors": errors}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
