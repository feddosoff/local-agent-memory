from pathlib import Path
import sys
import pytest

from lam.clients.llm import ToolCall
from lam.runtime.local_tools import (
    LOCAL_TOOLS_SCHEMA,
    LocalWorkspaceExecutor,
    SandboxError,
    check_shell_denylist,
    resolve_in_workspace,
)


def test_sandbox_confinement_blocks_escapes_and_agents_md(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    for bad in ("", "../outside.txt", r"C:\Windows\win.ini", "/etc/passwd", "a:stream.txt", "sub/../../x"):
        with pytest.raises(SandboxError):
            resolve_in_workspace(ws, bad)

    ex = LocalWorkspaceExecutor(ws, python_exe=sys.executable)
    res = ex.execute(ToolCall("1", "write_file", {"path": "AGENTS.md", "content": "hacked"}))
    assert res.exit_code == 1
    assert "protected" in res.stderr


def test_local_tools_lifecycle_and_diff_hash(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ex = LocalWorkspaceExecutor(ws, python_exe=sys.executable)

    # Tool schema must stay strictly sorted for Zone 0 KV cache stability
    names = [t["function"]["name"] for t in LOCAL_TOOLS_SCHEMA]
    assert names == sorted(names)

    r1 = ex.execute(ToolCall("1", "write_file", {"path": "src/app.py", "content": "VAL = 1\nVAL2 = 2\n"}))
    assert r1.exit_code == 0
    h1 = r1.diff_hash

    r2 = ex.execute(ToolCall("2", "edit_file", {"path": "src/app.py", "target": "VAL = 1", "replacement": "VAL = 42"}))
    assert r2.exit_code == 0
    assert r2.diff_hash != h1

    r3 = ex.execute(ToolCall("3", "read_file", {"path": "src/app.py", "start_line": 1, "end_line": 10}))
    assert "1: VAL = 42" in r3.stdout

    r4 = ex.execute(ToolCall("4", "search_files", {"pattern": "VAL = \\d+"}))
    assert "src/app.py:1: VAL = 42" in r4.stdout

    r5 = ex.execute(ToolCall("5", "list_files", {"path": "src"}))
    assert "src/app.py" in r5.stdout

    r6 = ex.execute(ToolCall("6", "run_shell", {"command": "python -c \"import src.app as a; print(a.VAL)\""}))
    assert r6.exit_code == 0
    assert "42" in r6.stdout


def test_shell_denylist_blocks_destructive_commands(tmp_path: Path) -> None:
    assert check_shell_denylist("rm -rf /") is not None
    assert check_shell_denylist("git push origin main") is not None
    assert check_shell_denylist(r"del /s /q C:\ai\agent-env\models") is not None
    assert check_shell_denylist("pytest -q tests/") is None

    ex = LocalWorkspaceExecutor(tmp_path / "ws", python_exe=sys.executable)
    res = ex.execute(ToolCall("1", "run_shell", {"command": "git push origin main"}))
    assert res.exit_code == 1
    assert "denylist" in res.stderr
