"""Create a new output workspace with the archived selections and job plan."""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys

PACKAGE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    if root.exists():
        raise FileExistsError('Choose a new workspace; existing results are never replaced.')
    settings = PACKAGE / 'reproduction/settings'
    if not (settings / 'configurations.json').is_file():
        raise FileNotFoundError('The packaged reproduction/settings folder is missing.')
    root.mkdir(parents=True)
    for name in ['data', 'runs', 'logs', 'results']:
        (root / name).mkdir()
    shutil.copytree(settings, root / 'settings')
    lock = {str(path.relative_to(root)): digest(path)
            for path in sorted((root / 'settings').rglob('*')) if path.is_file()}
    (root / 'workspace_settings_lock.json').write_text(json.dumps(lock, indent=2)+'\n')
    packages = {}
    for name in ['numpy', 'scipy', 'scikit-learn', 'torch', 'anndata', 'scanpy', 'pandas', 'psutil', 'h5py', 'threadpoolctl']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    manifest = {'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                'python': sys.version, 'platform': platform.platform(), 'packages': packages,
                'settings_sha256': lock,
                'script_sha256': {str(path.relative_to(PACKAGE)): digest(path)
                                  for path in sorted((PACKAGE / 'scripts').glob('*.py'))},
                'scope': 'Fresh reproduction workspace; no archived experimental deadline is reused.'}
    (root / 'workspace_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(root)


if __name__ == '__main__':
    main()
