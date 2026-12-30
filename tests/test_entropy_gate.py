from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import random
import sys

from lam.clients.llm import ToolCall
from lam.config import TriageConfig
from lam.runtime.entropy_gate import (
    classify_noise_path,
    detect_noise_line,
    filter_high_entropy_text,
    is_binary_bytes,
    shannon_entropy,
    strip_ansi,
)
from lam.runtime.local_tools import LocalWorkspaceExecutor
from lam.runtime.triage import OutputTriager


def _random_b64_blob(num_bytes: int = 240) -> str:
    rng = random.Random(42)
    return base64.b64encode(bytes(rng.randrange(256) for _ in range(num_bytes))).decode("ascii")


def _random_hex_blob(chunks: int = 4) -> str:
    return "".join(hashlib.sha256(f"seed-{i}".encode()).hexdigest() for i in range(chunks))


def _minified_js(repeats: int = 40) -> str:
    return "".join(f"function f{i}(a,b){{return a+b*{i};}}" for i in range(repeats))


def test_classify_noise_path() -> None:
    assert classify_noise_path("package-lock.json") == "lockfile"
    assert classify_noise_path("sub/uv.lock") == "lockfile"
    assert classify_noise_path("web/app.min.js") == "minified"
    assert classify_noise_path("static/style.min.css") == "minified"
    assert classify_noise_path("dist/index.js.map") == "minified"
    assert classify_noise_path("assets/logo.png") == "binary"
    assert classify_noise_path("models/Laya-Q8_0.gguf") == "binary"
    assert classify_noise_path("src/lam/runtime/triage.py") is None
    assert classify_noise_path("README.md") is None


def test_is_binary_bytes_handles_utf8_cyrillic_and_nuls() -> None:
    assert is_binary_bytes(b"") is False
    assert is_binary_bytes("Привет, мир! Normal UTF-8 code.\n".encode("utf-8")) is False
    assert is_binary_bytes(b"hello\x00world") is True
    assert is_binary_bytes(bytes([1, 2, 3, 4]) * 100) is True


def test_entropy_gate_filters_noise_and_preserves_normal_code() -> None:
    b64 = _random_b64_blob()
    hx = _random_hex_blob()
    mini = _minified_js()

    assert shannon_entropy("aaaa") == 0.0
    assert detect_noise_line(f"token={b64}") is not None
    assert detect_noise_line(f"token={b64}")[0] == "high_entropy_blob"  # type: ignore[index]
    assert detect_noise_line(f"digest={hx}")[0] == "hex_blob"  # type: ignore[index]
    assert detect_noise_line(mini)[0] == "minified"  # type: ignore[index]

    # Normal code, repetitive filler, compact JSON, deep Unix paths, and long readable prose must NOT be gated
    assert detect_noise_line("A" * 240) is None
    assert detect_noise_line("def compute_total(items): return sum(x.price for x in items if x.active)") is None
    long_prose = " ".join(["readable error description word"] * 25)
    assert detect_noise_line(long_prose) is None
    compact_json = "{" + ",".join(f'"k{i}":"v{i}"' for i in range(60)) + "}"
    assert detect_noise_line(compact_json) is None
    deep_path = "/nix/store/" + "/".join(f"component_{i}_alpha" for i in range(12)) + "/libfoo.so"
    assert detect_noise_line(deep_path) is None

    ansi_line = "\x1b[31mError: failed\x1b[0m"
    osc_line = "\x1b]0;Window Title\x07ok"
    assert strip_ansi(ansi_line) == "Error: failed"
    assert strip_ansi(osc_line) == "ok"

    # Inline redaction preserves surrounding error text
    err_with_hex = f"AssertionError: sha512 mismatch {hx}"
    big_b64 = _random_b64_blob(600)
    wrapped_b64 = [big_b64[i : i + 72] for i in range(0, 720, 72)]
    text = "\n".join([ansi_line, "downloading 10%\rdownloading 100%", err_with_hex, mini, *wrapped_b64, "ok=true"])
    res = filter_high_entropy_text(text)
    assert res.omitted_lines >= 3
    assert "Error: failed" in res.text
    assert "downloading 100%" in res.text
    assert "downloading 10%" not in res.text
    assert "AssertionError: sha512 mismatch" in res.text
    assert "function f0(" in res.text  # minified keeps head preview
    assert "wrapped base64 lines" in res.text
    assert "ok=true" in res.text
    assert "\x1b[" not in res.text
    assert "[entropy-gate: omitted" in res.text


def test_triager_entropy_gate_preserves_archive_and_a0_baseline(tmp_path: Path) -> None:
    b64 = _random_b64_blob(220)
    raw_stdout = f"\x1b[32mstart\x1b[0m\n{b64}\nKeyError: 'session_id'\n"
    triager = OutputTriager(tmp_path / "logs", TriageConfig(passthrough_max_tokens=500, triaged_max_tokens=500))

    # A0 baseline must stay untouched
    a0 = triager.triage(run_id="r0", step_idx=1, command="run", stdout=raw_stdout, stderr="", exit_code=1, enabled=False)
    assert b64 in a0.text_for_llm
    assert a0.was_truncated is False

    # A1+ gates noise in LLM text while keeping full raw output on disk
    a1 = triager.triage(run_id="r1", step_idx=1, command="run", stdout=raw_stdout, stderr="", exit_code=1, enabled=True)
    assert b64 in a1.archive_path.read_text(encoding="utf-8")
    assert b64 not in a1.text_for_llm
    assert "KeyError: 'session_id'" in a1.text_for_llm
    assert "entropy_gated_lines=1" in a1.text_for_llm
    assert a1.entropy_gated_lines == 1
    assert a1.was_truncated is True
    assert a1.triaged_tokens < a1.raw_tokens


def test_local_tools_entropy_gate(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("SECRET_NEEDLE = 1\n", encoding="utf-8")
    (ws / "node_modules" / "pkg").mkdir(parents=True)
    (ws / "node_modules" / "pkg" / "index.js").write_text("SECRET_NEEDLE = 2\n", encoding="utf-8")
    (ws / "image.bin").write_bytes(b"\x89PNG\x00\x01\x02data")
    (ws / "raw_data.txt").write_bytes(b"abc\x00def\x00ghi")

    lock_lines = ["{", '  "name": "demo",'] + [f'  "dep_{i}": "SECRET_NEEDLE_{i}",' for i in range(180)] + ["}"]
    (ws / "package-lock.json").write_text("\n".join(lock_lines), encoding="utf-8")

    mini = _minified_js(45)
    (ws / "bundle.min.js").write_text(f"// header\n{mini}\n// footer\n", encoding="utf-8")

    ex = LocalWorkspaceExecutor(ws, python_exe=sys.executable)

    # Binary files (extension and NUL content) are skipped
    r_bin = ex.execute(ToolCall("1", "read_file", {"path": "image.bin"}))
    assert r_bin.exit_code == 0
    assert "skipped binary file" in r_bin.stdout

    r_nul = ex.execute(ToolCall("2", "read_file", {"path": "raw_data.txt"}))
    assert r_nul.exit_code == 0
    assert "skipped binary content" in r_nul.stdout

    # Broad read of large lockfile is gated; narrow slice (<= 40 lines) is allowed
    r_lock_broad = ex.execute(ToolCall("3", "read_file", {"path": "package-lock.json", "start_line": 1, "end_line": 200}))
    assert "omitted large lockfile body" in r_lock_broad.stdout
    assert "dep_150" not in r_lock_broad.stdout

    r_lock_narrow = ex.execute(ToolCall("4", "read_file", {"path": "package-lock.json", "start_line": 10, "end_line": 20}))
    assert "10: " in r_lock_narrow.stdout
    assert "dep_8" in r_lock_narrow.stdout

    # Minified file keeps line numbers while previewing/omitting minified blob line
    r_mini = ex.execute(ToolCall("5", "read_file", {"path": "bundle.min.js", "start_line": 1, "end_line": 10}))
    assert "1: // header" in r_mini.stdout
    assert "2: function f0(" in r_mini.stdout
    assert "[entropy-gate: omitted" in r_mini.stdout
    assert "3: // footer" in r_mini.stdout
    assert "entropy_gated_lines=1" in r_mini.stdout

    # Null optional int args do not crash execute()
    r_null = ex.execute(ToolCall("5b", "read_file", {"path": "src/app.py", "start_line": None, "end_line": None}))
    assert r_null.exit_code == 0
    assert "SECRET_NEEDLE = 1" in r_null.stdout

    # A0 parity: entropy_gate_enabled=False leaves binary/lockfile unfiltered
    ex_off = LocalWorkspaceExecutor(ws, python_exe=sys.executable, entropy_gate_enabled=False)
    r_off_lock = ex_off.execute(ToolCall("5c", "read_file", {"path": "package-lock.json", "start_line": 1, "end_line": 200}))
    assert "omitted large lockfile body" not in r_off_lock.stdout
    assert "dep_150" in r_off_lock.stdout

    # Workspace located under a directory named 'venv' must still be searchable (relative parts check)
    venv_ws = tmp_path / "venv" / "ws"
    venv_ws.mkdir(parents=True)
    (venv_ws / "main.py").write_text("FOUND_IN_VENV_PARENT = 1\n", encoding="utf-8")
    ex_venv = LocalWorkspaceExecutor(venv_ws, python_exe=sys.executable)
    r_venv = ex_venv.execute(ToolCall("5d", "search_files", {"pattern": "FOUND_IN_VENV_PARENT"}))
    assert "main.py:1:" in r_venv.stdout

    # list_files hides node_modules
    r_list = ex.execute(ToolCall("6", "list_files", {"path": "."}))
    assert "node_modules" not in r_list.stdout
    assert "src/" in r_list.stdout

    # search_files skips node_modules, lockfiles, minified, binary in dir walk...
    r_search = ex.execute(ToolCall("7", "search_files", {"pattern": "SECRET_NEEDLE"}))
    assert "src/app.py:1:" in r_search.stdout
    assert "node_modules" not in r_search.stdout
    assert "package-lock.json" not in r_search.stdout
    assert "skipped" in r_search.stdout

    # ...yet still allows explicit single-file search on package-lock.json
    r_search_file = ex.execute(
        ToolCall("8", "search_files", {"pattern": "SECRET_NEEDLE_50", "path": "package-lock.json"})
    )
    assert "package-lock.json:" in r_search_file.stdout
