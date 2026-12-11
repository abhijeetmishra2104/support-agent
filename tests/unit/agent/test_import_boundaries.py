"""Only agent/llm.py talks to the OpenAI SDK, and the agent never imports the store (AC8).

The source is parsed, not imported, so a stray import is caught even in a module no test
loads.
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKED_PACKAGES = ("agent", "backend", "evals", "tests")
LLM_MODULE = Path("agent") / "llm.py"


def _python_files() -> list[Path]:
    files: list[Path] = []
    for package in CHECKED_PACKAGES:
        root = REPO_ROOT / package
        if root.is_dir():
            files.extend(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(files)


def _imported_top_level_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and _is_dynamic_import(node):
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                names.add(first.value.split(".")[0])
    return names


def _is_dynamic_import(node: ast.Call) -> bool:
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name in ("__import__", "import_module") and bool(node.args)


def _files_importing(name: str, files: list[Path]) -> set[Path]:
    return {p.relative_to(REPO_ROOT) for p in files if name in _imported_top_level_names(p)}


def test_only_agent_llm_imports_the_openai_sdk() -> None:
    importers = _files_importing("openai", _python_files())

    assert importers <= {LLM_MODULE}


def test_agent_llm_is_where_the_openai_sdk_is_used() -> None:
    assert (REPO_ROOT / LLM_MODULE).is_file()
    assert "openai" in _imported_top_level_names(REPO_ROOT / LLM_MODULE)


def test_agent_never_imports_the_store_backend() -> None:
    agent_files = [p for p in _python_files() if p.relative_to(REPO_ROOT).parts[0] == "agent"]

    assert _files_importing("backend", agent_files) == set()


def test_the_boundary_check_sees_the_agent_and_test_sources() -> None:
    # Guards the checks above against passing because they found no files.
    checked = {p.relative_to(REPO_ROOT).parts[0] for p in _python_files()}

    assert {"agent", "backend", "tests"} <= checked
