"""Check the upload folder without running experiments or downloading data."""

from pathlib import Path
import argparse
import ast
import csv
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            head = node.body[0]
            if isinstance(head, ast.Expr) and isinstance(head.value, ast.Constant):
                if isinstance(head.value.value, str):
                    node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', type=Path,
                        help='Optional original Project root for source/hash checks.')
    parser.add_argument('--check-installed', action='store_true')
    parser.add_argument('--check-ignore', action='store_true',
                        help='Test ignore rules in a temporary local Git repository.')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    errors, counts, imports = [], {}, {}
    revision_path = ROOT / 'verification/review_changes.json'
    revisions = {}
    if revision_path.is_file():
        revisions = {item['path']: item for item in json.loads(revision_path.read_text())['files']}

    def current_hash(target, historical_hash):
        change = revisions.get(target)
        if change is None:
            return historical_hash
        if historical_hash not in {change['before_sha256'], change['after_sha256']}:
            errors.append(f'Revision hash chain mismatch: {target}')
        return change['after_sha256']

    for target, change in revisions.items():
        file = ROOT / target
        if change['after_sha256'] is not None:
            if not file.is_file() or digest(file) != change['after_sha256']:
                errors.append(f'Current revision hash mismatch: {target}')
    counts['revision_files'] = len(revisions)

    for folder in ['src', 'scripts', 'tests', 'examples', 'docs', 'results', 'data']:
        if not (ROOT / folder).is_dir():
            errors.append(f'Missing directory: {folder}')
    for name in ['README.md', 'pyproject.toml', '.gitignore', 'THIRD_PARTY_NOTICES.md',
                 'UPLOAD_CHECKLIST.md']:
        if not (ROOT / name).is_file():
            errors.append(f'Missing file: {name}')

    links = 0
    for file in ROOT.rglob('*.md'):
        for raw in re.findall(r'\[[^\]\n]*\]\(([^\n]*?)\)', file.read_text()):
            target = raw.strip().strip('<>')
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
                continue
            target = target.split('#', 1)[0]
            if not target:
                continue
            links += 1
            resolved = (file.parent / target).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                errors.append(f'Broken/escaping link: {file.relative_to(ROOT)} -> {target}')
    counts['internal_links'] = links

    evidence = json.loads((ROOT / 'verification/evidence_packaging_changes.json').read_text())
    core = json.loads((ROOT / 'verification/core_packaging_changes.json').read_text())
    repro = json.loads((ROOT / 'verification/repro_packaging_changes.json').read_text())
    docs = json.loads((ROOT / 'verification/docs_packaging_changes.json').read_text())
    pairs = [(e['source_path'], e['packaged_path'], e['source_sha256'], e['packaged_sha256'])
             for e in evidence['files']]
    pairs += [(e['source_path'], e['packaged_path'], e['source_sha256'], e['packaged_sha256'])
              for e in core['owned_source_modules']]
    pairs += [(e['source'], e['destination'], e.get('source_sha256'), e['packaged_sha256'])
              for e in repro['changes']]
    for source, target, source_hash, packaged_hash in pairs:
        path = ROOT / target
        if not path.is_file() or digest(path) != current_hash(target, packaged_hash):
            errors.append(f'Packaged hash mismatch: {target}')
        if args.source_project and source and source_hash:
            original = args.source_project / source
            if not original.is_file() or digest(original) != source_hash:
                errors.append(f'Original hash mismatch: {source}')
    counts['mapped_files'] = len(pairs)
    for item in docs['docs']:
        if digest(ROOT / item['target']) != current_hash(item['target'], item['target_sha256']):
            errors.append(f'Documentation hash mismatch: {item["target"]}')
        if args.source_project:
            for source in item.get('source_evidence', []):
                if digest(args.source_project / source['path_relative_to_original_project']) != source['sha256']:
                    errors.append('Documentation source evidence changed')
    if args.source_project:
        for item in core['owned_source_modules']:
            old = ast.parse((args.source_project / item['source_path']).read_text())
            new = ast.parse((ROOT / item['packaged_path']).read_text())
            if strip_docstrings(old) != strip_docstrings(new):
                errors.append(f'Numerical code changed: {item["packaged_path"]}')
        for item in evidence['files']:
            if not item['packaged_path'].endswith('.csv'):
                continue
            original = list(csv.reader((args.source_project / item['source_path']).open(newline='')))
            packaged = list(csv.reader((ROOT / item['packaged_path']).open(newline='')))
            if not item['changes']:
                if original != packaged:
                    errors.append(f'CSV values changed: {item["packaged_path"]}')
                continue
            if len(original) != len(packaged) or original[0] != packaged[0]:
                errors.append('CSV schema/row count changed')
                continue
            column = original[0].index('command')
            for old, new in zip(original[1:], packaged[1:]):
                if old[:column] != new[:column] or old[column+1:] != new[column+1:]:
                    errors.append('A CSV outcome changed')
                if json.loads(old[column])[1:] != json.loads(new[column])[1:]:
                    errors.append('A historical command argument changed')
        counts['source_checks'] = 'hashes, nine numerical ASTs, and all CSV outcomes'

    config = json.loads((ROOT / 'reproduction/settings/configurations.json').read_text())
    objects = config['configurations'] if isinstance(config, dict) else config
    selections = set()
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for key, identity in obj.get('selection_files', {}).items():
            # Frozen paths are relative to a reproduced workspace.
            name = obj[key]
            file = ROOT / 'reproduction' / name.replace('\\', '/')
            if not file.is_file() or digest(file) != identity['sha256']:
                errors.append(f'Frozen selection mismatch: {name}')
            selections.add(name)
    counts['frozen_selections'] = len(selections)
    if len(objects) != 12 or len(selections) != 59:
        errors.append('The frozen configuration/selection scope is incomplete')

    forbidden = {'.venv', 'venv', 'env', '__pycache__', '.pytest_cache', 'build', 'dist', '.git'}
    for file in ROOT.rglob('*'):
        relative = file.relative_to(ROOT)
        if any(part in forbidden or part.endswith('.egg-info') for part in relative.parts):
            errors.append(f'Generated/local file: {relative}')
        if file.is_file() and file.suffix in {'.h5ad', '.h5', '.hdf5', '.pt', '.pth', '.npy', '.npz'}:
            if relative.parts[:3] != ('reproduction', 'settings', 'selections'):
                errors.append(f'Unexpected data/array file: {relative}')
        if file.is_file() and file.suffix in {'.py', '.md', '.json', '.csv', '.txt', '.toml'}:
            content = file.read_text(errors='replace')
            if re.search(r'[A-Za-z]:[\\/]+Users[\\/]', content, re.I):
                errors.append(f'Private absolute Windows path: {relative}')
            if re.search(r'/(?:home/[A-Za-z0-9_.-]+|mnt/[a-z]/Users)/', content):
                errors.append(f'Private absolute Unix path: {relative}')
        if file.is_file() and (file.name == '.env' or file.suffix in {'.pem', '.key'}
                               or file.name.startswith('credentials')):
            errors.append(f'Credential/local configuration file: {relative}')
    for folder in ['src', 'scripts', 'examples', 'tests']:
        for file in (ROOT / folder).rglob('*.py'):
            ast.parse(file.read_text())

    inventory = ROOT / 'verification/package_manifest.json'
    if inventory.is_file():
        for item in json.loads(inventory.read_text()).get('files', []):
            file = ROOT / item['path']
            if not file.is_file() or digest(file) != current_hash(item['path'], item['sha256']):
                errors.append(f'Final inventory mismatch: {item["path"]}')

    if args.check_ignore:
        if not shutil.which('git'):
            errors.append('Git is needed for --check-ignore')
        else:
            cases = {'.venv/pyvenv.cfg': True, 'build/file.txt': True,
                     'src/__pycache__/cache.pyc': True, '.env': True,
                     'data/raw/source.h5ad': True, 'data/prepared/X.npy': True,
                     'runs/graph.npz': True, 'example-output/summary.json': True,
                     'reproduction/settings/selections/rows.npy': False,
                     'reproduction/settings/selections/identities.npz': False,
                     'results/scaling_summary.csv': False, 'src/covet_compact/core.py': False}
            with tempfile.TemporaryDirectory(prefix='covet-ignore-') as temporary:
                work = Path(temporary)
                subprocess.run(['git', 'init', '-q', str(work)], check=True, capture_output=True)
                shutil.copyfile(ROOT / '.gitignore', work / '.gitignore')
                for name, expected in cases.items():
                    run = subprocess.run(['git', '-C', str(work), 'check-ignore', '-q', name])
                    if (run.returncode == 0) != expected:
                        errors.append(f'Ignore rule mismatch: {name}')
            counts['ignore_cases'] = len(cases)

    if args.check_installed:
        names = ['covet_compact', 'covet_compact.core', 'covet_compact.compat',
                 'covet_compact.cuda', 'covet_compact.search', 'covet_compact.prism',
                 'prism_compact_adapter', 'prism_compact_io', 'prism_zero_contract']
        for name in names:
            module = importlib.import_module(name)
            file = Path(module.__file__).resolve()
            if not file.is_relative_to(Path(sys.prefix).resolve()) or file.is_relative_to(ROOT):
                errors.append(f'Import does not resolve to installed package: {name}')
            source = ROOT / 'src' / name.replace('.', '/')
            source = source / '__init__.py' if source.is_dir() else source.with_suffix('.py')
            if digest(source) != digest(file):
                errors.append(f'Installed/source version mismatch: {name}')
            imports[name] = str(file.relative_to(Path(sys.prefix))).replace('\\', '/')
        from covet_compact.prism import load_prior
        prior = Path(load_prior().__file__).resolve()
        if digest(prior) != digest(ROOT / 'src/covet_compact/_vendor/prism/prior.py'):
            errors.append('Installed PRISM prior hash mismatch')
        imports['bundled_prior'] = str(prior.relative_to(Path(sys.prefix))).replace('\\', '/')
    report = {'all_checks_passed': not errors, 'counts': counts,
              'installed_imports_relative_to_environment': imports, 'errors': errors}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
