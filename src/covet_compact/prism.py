"""Load the bundled PRISM prior without importing its training package."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import ModuleType


@lru_cache(maxsize=1)
def load_prior() -> ModuleType:
    """Return the pinned, unchanged prior.py bundled in this installation.

    PRISM's dependencies are imported when this function is called. The
    module path comes from the installed package, independent of the cwd.
    """
    source = Path(__file__).resolve().parent / "_vendor" / "prism" / "prior.py"
    name = "covet_compact._prism_prior"
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the bundled PRISM prior: {source}")
    module = importlib.util.module_from_spec(spec)
    # Dataclass definitions need their module registered while it is loaded.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
