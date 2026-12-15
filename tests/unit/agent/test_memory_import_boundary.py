"""Memory never changes what policy allows (AC7): the import boundary.

The policy, the write tools, the other tools and the loop never import `agent.memory`, so
the refund and address checks cannot read a memory even by accident; only the service
wires memory in. The source is parsed, not imported, so a stray import is caught even in a
module no test loads. The planted-memory refund test is in test_planted_memory_refund.py.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT = REPO_ROOT / "agent"


def _never_import_memory() -> list[Path]:
    files = sorted((AGENT / "policy").rglob("*.py"))
    files += sorted((AGENT / "tools").rglob("*.py"))
    files.append(AGENT / "loop.py")
    return [p for p in files if "__pycache__" not in p.parts]


def _imports_agent_memory(path: Path) -> bool:
    return _imports_agent_memory_source(path, path.read_text(encoding="utf-8"))


def _imports_agent_memory_source(path: Path, source: str) -> bool:
    """Whether `source`, sitting at `path`, imports agent.memory in any form: absolute,
    from the agent package, relative from inside agent/, or through importlib."""
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(_is_memory(a.name) for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and _from_import_is_memory(path, node):
            return True
        if isinstance(node, ast.Call) and _dynamic_memory_import(node):
            return True
    return False


def _is_memory(module: str) -> bool:
    return module == "agent.memory" or module.startswith("agent.memory.")


def _from_import_is_memory(path: Path, node: ast.ImportFrom) -> bool:
    if node.level == 0:
        module = node.module or ""
        return _is_memory(module) or (
            module == "agent" and any(alias.name == "memory" for alias in node.names)
        )
    package = path.parent
    for _ in range(node.level - 1):
        package = package.parent
    base = package.joinpath(*node.module.split(".")) if node.module else package
    targets = [base, *(base / alias.name for alias in node.names)]
    memory = AGENT / "memory"
    return any(t == memory or memory in t.parents for t in targets)


def _dynamic_memory_import(node: ast.Call) -> bool:
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    if name not in ("__import__", "import_module") or not node.args:
        return False
    first = node.args[0]
    return (
        isinstance(first, ast.Constant) and isinstance(first.value, str) and _is_memory(first.value)
    )


def test_the_boundary_check_sees_the_policy_the_write_tools_and_the_loop() -> None:
    relative = {p.relative_to(REPO_ROOT).as_posix() for p in _never_import_memory()}

    assert {
        "agent/policy/refunds.py",
        "agent/policy/addresses.py",
        "agent/tools/refunds.py",
        "agent/tools/addresses.py",
        "agent/loop.py",
    } <= relative


@pytest.mark.parametrize(
    "path",
    _never_import_memory(),
    ids=lambda p: p.relative_to(REPO_ROOT).as_posix(),
)
def test_policy_tools_and_loop_never_import_agent_memory(path: Path) -> None:
    assert not _imports_agent_memory(path)


@pytest.mark.parametrize(
    "source",
    [
        "import agent.memory\n",
        "from agent.memory import Memories\n",
        "from agent.memory.store import x\n",
        "from agent import memory\n",
        "from ..memory import Memories\n",
        "from .. import memory\n",
        "import importlib\nimportlib.import_module('agent.memory')\n",
    ],
)
def test_the_import_check_catches_each_way_of_importing_memory(source: str) -> None:
    # Guards the check above against passing because it cannot see an import. The probe
    # is parsed as if it sat in agent/tools/, where a relative ".." is the agent package.
    probe = AGENT / "tools" / "probe_not_written.py"

    assert _imports_agent_memory_source(probe, source), source


def test_the_import_check_passes_an_unrelated_import() -> None:
    probe = AGENT / "tools" / "probe_not_written.py"

    assert not _imports_agent_memory_source(probe, "from agent.tools.base import ToolResult\n")
