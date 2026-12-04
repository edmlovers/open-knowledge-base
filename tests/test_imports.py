import importlib
import pkgutil

import pytest

import okb

MODULES = sorted(
    m.name for m in pkgutil.walk_packages(okb.__path__, "okb.") if m.name != "okb.__main__"
)


@pytest.mark.parametrize("module", MODULES)
def test_every_module_imports(module: str) -> None:
    """Catches import errors in modules no other test touches yet (ports, stubs)."""
    importlib.import_module(module)
