"""The core does not depend on any adapter's upstream package (spec §9).

These run in every environment, with or without ``omnitool[rydiqule]``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "omnitool"
ADAPTER = SRC / "adapters" / "rydiqule.py"


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_only_the_adapter_module_imports_rydiqule() -> None:
    assert ADAPTER.is_file()
    for path in SRC.rglob("*.py"):
        uses = {name for name in _imported_modules(path) if name.split(".")[0] == "rydiqule"}
        if path == ADAPTER:
            assert uses, "the adapter no longer imports rydiqule"
        else:
            assert not uses, f"{path} imports {sorted(uses)}"


def test_nothing_in_the_core_imports_the_adapters() -> None:
    for path in SRC.rglob("*.py"):
        if SRC / "adapters" in path.parents:
            continue
        uses = {name for name in _imported_modules(path) if name.startswith("omnitool.adapters")}
        assert not uses, f"{path} imports {sorted(uses)}"


def test_importing_omnitool_loads_no_adapter() -> None:
    code = (
        "import sys, omnitool, omnitool.adapters; "
        "bad = [m for m in sys.modules if m.split('.')[0] == 'rydiqule' "
        "or m == 'omnitool.adapters.rydiqule']; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
