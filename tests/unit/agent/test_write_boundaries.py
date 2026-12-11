"""No code in agent/ reaches the store's refund or address route without the policy (AC7).

The write routes are named only in the store client. Its write methods take the policy's
Allowed decision, which only agent/policy/ creates, and each write method is called from
exactly one tool handler. The policy itself stays pure: it imports no tool, HTTP, model or
database code.

The source is parsed, not imported, so a stray call is caught even in a module no test
loads. A security reviewer still reads the code; these checks keep it from regressing.
"""

import ast
import inspect
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT = REPO_ROOT / "agent"
POLICY = AGENT / "policy"
STORE_CLIENT = Path("agent") / "tools" / "store_client.py"
REFUND_TOOL = Path("agent") / "tools" / "refunds.py"
ADDRESS_TOOL = Path("agent") / "tools" / "addresses.py"
WRITE_ROUTE_MARKERS = ("/refunds", "shipping-address")
FORBIDDEN_IN_POLICY = ("agent.tools", "httpx", "httpx2", "openai", "sqlalchemy")


def _agent_files() -> list[Path]:
    return sorted(p for p in AGENT.rglob("*.py") if "__pycache__" not in p.parts)


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _relative(path: Path) -> Path:
    return path.relative_to(REPO_ROOT)


def _calls_to(path: Path, name: str) -> list[ast.Call]:
    """Calls of `name(...)` or `something.name(...)`."""
    calls: list[ast.Call] = []
    for node in ast.walk(_tree(path)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if called == name:
            calls.append(node)
    return calls


def _method_calls(path: Path, method: str) -> list[ast.Call]:
    """Calls of `something.method(...)` only."""
    return [
        node
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
    ]


def _docstring_nodes(tree: ast.Module) -> set[int]:
    """Strings that are whole statements: docstrings, which are prose, not code."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }


def _string_constants(path: Path) -> Iterator[str]:
    """Every string literal in code, f-string pieces included, docstrings excluded."""
    tree = _tree(path)
    prose = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in prose:
            yield node.value


def _files_where(found: list[Path]) -> set[Path]:
    return {_relative(p) for p in found}


# The checks see real code


def test_the_checks_see_the_policy_and_the_write_tools() -> None:
    files = {_relative(p) for p in _agent_files()}

    assert STORE_CLIENT in files
    assert REFUND_TOOL in files
    assert ADDRESS_TOOL in files
    assert any(_relative(p).parts[:2] == ("agent", "policy") for p in _agent_files())


# Allowed is created only by the policy


def test_allowed_is_constructed_only_inside_agent_policy() -> None:
    constructing = _files_where([p for p in _agent_files() if _calls_to(p, "Allowed")])

    assert constructing
    assert all(path.parts[:2] == ("agent", "policy") for path in constructing), constructing


# The write methods are called only from their tool handler


def test_create_refund_is_called_only_from_the_refund_tool() -> None:
    callers = _files_where([p for p in _agent_files() if _method_calls(p, "create_refund")])

    assert callers == {REFUND_TOOL}


def test_change_shipping_address_is_called_only_from_the_address_tool() -> None:
    callers = _files_where(
        [p for p in _agent_files() if _method_calls(p, "change_shipping_address")]
    )

    assert callers == {ADDRESS_TOOL}


# Only the store client knows the routes or holds the HTTP client


@pytest.mark.parametrize("marker", WRITE_ROUTE_MARKERS)
def test_write_routes_are_named_only_in_the_store_client(marker: str) -> None:
    naming = _files_where(
        [p for p in _agent_files() if any(marker in s for s in _string_constants(p))]
    )

    assert naming == {STORE_CLIENT}


def test_the_http_client_is_used_only_inside_the_store_client() -> None:
    using = _files_where(
        [
            p
            for p in _agent_files()
            if any(
                isinstance(node, ast.Attribute) and node.attr == "_http"
                for node in ast.walk(_tree(p))
            )
        ]
    )

    assert using == {STORE_CLIENT}


# The policy is pure


def _imported_modules(path: Path) -> set[str]:
    """Absolute names of every module the file imports, relative imports resolved."""
    package = _relative(path).with_suffix("").parts[:-1]
    names: set[str] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[: len(package) - node.level + 1]) if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def _is_forbidden(module: str) -> bool:
    return any(module == f or module.startswith(f"{f}.") for f in FORBIDDEN_IN_POLICY)


def test_policy_imports_no_tool_http_model_or_database_code() -> None:
    policy_files = sorted(p for p in POLICY.rglob("*.py") if "__pycache__" not in p.parts)
    found = {
        str(_relative(p)): sorted(m for m in _imported_modules(p) if _is_forbidden(m))
        for p in policy_files
    }

    assert policy_files
    assert {path: mods for path, mods in found.items() if mods} == {}


# Every tool that reaches a store write is marked as a write, so run_tool refuses it while
# the conversation is escalated (feature 05, AC4).


def _store_write_methods() -> set[str]:
    """StoreClient methods that take the policy's Allowed decision: the order writes."""
    tree = _tree(REPO_ROOT / STORE_CLIENT)
    store_client = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "StoreClient"
    )
    return {
        node.name
        for node in store_client.body
        if isinstance(node, ast.FunctionDef)
        and any(arg.arg == "allowed" for arg in [*node.args.args, *node.args.kwonlyargs])
    }


def test_the_store_write_methods_are_found() -> None:
    assert _store_write_methods() == {"create_refund", "change_shipping_address"}


def _reaches_a_store_write(tool_module: Path) -> bool:
    return any(_method_calls(tool_module, method) for method in _store_write_methods())


def test_every_tool_whose_handler_reaches_a_store_write_is_marked_as_a_write() -> None:
    from agent.tools import TOOLS

    reaching = {
        tool.name: tool.writes
        for tool in TOOLS
        if _reaches_a_store_write(Path(inspect.getfile(tool.handler)))
    }

    assert set(reaching) == {"create_refund", "change_shipping_address"}
    assert all(reaching.values()), reaching
