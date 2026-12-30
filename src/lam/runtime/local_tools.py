from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
from typing import Any

from lam.clients.llm import ToolCall
from lam.config import TriageConfig
from lam.runtime.entropy_gate import (
    NOISE_DIR_NAMES,
    classify_noise_path,
    filter_high_entropy_line,
    is_binary_bytes,
)
from lam.runtime.harness import ToolExecutionResult


class SandboxError(PermissionError):
    """Raised when a tool attempts to escape the confined workspace."""


def resolve_in_workspace(workspace: Path, rel: str, must_exist: bool = False) -> Path:
    """Air-tight Windows workspace confinement (aligned with C:\\ai\\agent-env\\agent\\sandbox.py).

    Refuses empty paths, drive letters, UNC paths, rooted paths, ':', '..', NUL bytes,
    and symlink/junction escapes outside `workspace`.
    """
    if not isinstance(rel, str) or not rel.strip():
        raise SandboxError("path is empty")
    if "\x00" in rel:
        raise SandboxError("invalid NUL byte in path")
    wp = PureWindowsPath(rel)
    if wp.is_absolute() or wp.drive or wp.root or rel.startswith(("/", "\\")) or os.path.isabs(rel):
        raise SandboxError("absolute paths are not allowed; use a path relative to workspace")
    if ":" in rel:
        raise SandboxError("':' is not allowed in paths")
    parts = rel.replace("\\", "/").split("/")
    if any(p == ".." for p in parts):
        raise SandboxError("'..' is not allowed in paths")

    base = workspace.resolve()
    target = (base / rel).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise SandboxError("path escapes workspace (symlink or junction)") from None
    if must_exist and not target.exists():
        raise SandboxError(f"not found: {rel}")
    return target


# Deterministic, alphabetically ordered tool schemas (strictly required for Zone 0 KV-cache stability!)
LOCAL_TOOLS_SCHEMA: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a UTF-8 text file inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace"},
                    "target": {"type": "string", "description": "Exact existing text to replace"},
                    "replacement": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and subdirectories inside workspace (relative path).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a UTF-8 text file inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-indexed start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-indexed inclusive end line (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command inside the workspace directory (pytest, python, git, etc.).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command line to execute in workspace"},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 30, max 120)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Regex search across text files inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern"},
                    "path": {"type": "string", "description": "Relative directory or file (default '.')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file inside workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Full UTF-8 content"},
                },
                "required": ["path", "content"],
            },
        },
    },
)


_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(format|diskpart|shutdown|reboot|bcdedit|reg\s+delete)\b", re.IGNORECASE),
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f\s+(/|[a-z]:\\|~)", re.IGNORECASE),
    re.compile(r"\b(del|erase|rmdir|rd)\b[^\n]*(/[sq]|c:\\|d:\\)", re.IGNORECASE),
    re.compile(r"\bremove-item\b[^\n]*(-recurse|-force)[^\n]*([a-z]:\\|\.\.)", re.IGNORECASE),
    re.compile(r"\b(curl|wget|invoke-webrequest|iwr|irm)\b[^\n]*\|\s*(iex|sh|bash|powershell)", re.IGNORECASE),
    re.compile(r"\bgit\s+push\b", re.IGNORECASE),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    re.compile(r"c:\\ai\\agent-env", re.IGNORECASE),
)


def check_shell_denylist(command: str) -> str | None:
    """Return a denial reason if the command matches a destructive/unsafe pattern, else None."""
    if not command or not command.strip():
        return "empty command"
    for pat in _DENY_PATTERNS:
        if pat.search(command):
            return f"blocked by shell safety denylist ({pat.pattern})"
    return None


@dataclass
class LocalWorkspaceExecutor:
    """Real local tool executor confined to `workspace`, with live diff_hash & safety denylist."""

    workspace: Path
    python_exe: str = "python"
    default_timeout_s: int = 30
    max_read_bytes: int = 200_000
    allow_shell: bool = True
    entropy_gate_enabled: bool = True
    triage_config: TriageConfig | None = None

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        if self.triage_config is None:
            self.triage_config = TriageConfig(entropy_gate_enabled=self.entropy_gate_enabled)

    def _gate_enabled(self) -> bool:
        return bool(self.entropy_gate_enabled and (self.triage_config is None or self.triage_config.entropy_gate_enabled))

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        try:
            name = call.name
            args = call.arguments
            if name == "list_files":
                return self._list_files(str(args.get("path") or "."))
            if name == "read_file":
                raw_start = args.get("start_line")
                raw_end = args.get("end_line")
                return self._read_file(
                    str(args["path"]),
                    int(raw_start) if raw_start is not None else 1,
                    int(raw_end) if raw_end is not None else 200,
                )
            if name == "write_file":
                return self._write_file(str(args["path"]), str(args["content"]))
            if name == "edit_file":
                return self._edit_file(
                    str(args["path"]),
                    str(args["target"]),
                    str(args["replacement"]),
                )
            if name == "search_files":
                return self._search_files(str(args["pattern"]), str(args.get("path") or "."))
            if name == "run_shell":
                raw_timeout = args.get("timeout_s")
                return self._run_shell(
                    str(args["command"]),
                    int(raw_timeout) if raw_timeout is not None else self.default_timeout_s,
                )
            return self._error(f"Unknown tool: {name}")
        except (SandboxError, KeyError, TypeError, ValueError, OSError) as exc:
            return self._error(f"{type(exc).__name__}: {exc}")

    def workspace_fingerprint(self) -> tuple[str, str]:
        """Return (diff_hash, concise_summary) using git if available, else deterministic file tree hash."""
        if (self.workspace / ".git").exists():
            st = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            diff = subprocess.run(
                ["git", "diff"],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            digest = hashlib.sha1((st.stdout + "\n" + diff.stdout).encode("utf-8", errors="replace")).hexdigest()[:12]
            lines = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
            summary = ", ".join(lines[:10]) if lines else "clean git working tree"
            return digest, summary

        h = hashlib.sha1()
        files_count = 0
        for p in sorted(self.workspace.rglob("*")):
            if p.is_dir():
                continue
            rel_parts = p.relative_to(self.workspace).parts
            if any(part in {".git", "__pycache__", ".pytest_cache", ".venv"} for part in rel_parts):
                continue
            rel = "/".join(rel_parts)
            try:
                with p.open("rb") as f:
                    data = f.read(self.max_read_bytes)
            except OSError:
                continue
            h.update(rel.encode("utf-8"))
            h.update(hashlib.sha1(data).digest())
            files_count += 1
        return h.hexdigest()[:12], f"{files_count} workspace files"

    def _error(self, msg: str) -> ToolExecutionResult:
        dh, summary = self.workspace_fingerprint()
        return ToolExecutionResult(stdout="", stderr=msg, exit_code=1, diff_hash=dh, workspace_summary=summary)

    def _list_files(self, rel: str) -> ToolExecutionResult:
        p = resolve_in_workspace(self.workspace, rel, must_exist=True)
        if not p.is_dir():
            return self._error(f"Not a directory: {rel}")
        items = []
        for c in sorted(p.iterdir())[:400]:
            if c.name in NOISE_DIR_NAMES:
                continue
            r = str(c.relative_to(self.workspace)).replace("\\", "/")
            items.append(r + ("/" if c.is_dir() else ""))
        dh, summary = self.workspace_fingerprint()
        return ToolExecutionResult(
            stdout="\n".join(items) if items else "(empty)",
            exit_code=0,
            diff_hash=dh,
            workspace_summary=summary,
        )

    def _read_file(self, rel: str, start_line: int, end_line: int) -> ToolExecutionResult:
        p = resolve_in_workspace(self.workspace, rel, must_exist=True)
        if not p.is_file():
            return self._error(f"Not a file: {rel}")
        norm_rel = rel.replace("\\", "/")
        file_size = p.stat().st_size
        gate_on = self._gate_enabled()
        noise_kind = classify_noise_path(norm_rel) if gate_on else None
        dh, summary = self.workspace_fingerprint()

        if noise_kind == "binary":
            return ToolExecutionResult(
                stdout=f"[entropy-gate: skipped binary file {norm_rel} ({file_size} bytes)]",
                exit_code=0,
                touched_paths=(norm_rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )

        with p.open("rb") as f:
            raw = f.read(self.max_read_bytes)
        if gate_on and is_binary_bytes(raw):
            return ToolExecutionResult(
                stdout=f"[entropy-gate: skipped binary content in {norm_rel} ({file_size} bytes)]",
                exit_code=0,
                touched_paths=(norm_rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )

        lines = raw.decode("utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), max(s, end_line))

        # Gate broad reads of large lockfiles; allow narrow targeted reads (<= 40 lines)
        if gate_on and noise_kind == "lockfile" and file_size > 4096 and (e - s) >= 40:
            preview = "\n".join(f"{i}: {lines[i - 1][:120]}" for i in range(1, min(6, len(lines) + 1)))
            msg = (
                f"# {norm_rel} ({len(lines)} lines, {file_size} bytes)\n"
                f"[entropy-gate: omitted large lockfile body; use search_files or narrow start_line/end_line <= 40]\n"
                f"{preview}"
            )
            return ToolExecutionResult(
                stdout=msg,
                exit_code=0,
                touched_paths=(norm_rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )

        tcfg = self.triage_config or TriageConfig()
        # Allow narrow raw targeted reads (<= 10 lines) when agent is inspecting a specific line to patch
        allow_raw_slice = (e - s) <= 10 and noise_kind != "minified"
        numbered: list[str] = []
        gated_lines = 0
        for i in range(s, e + 1):
            if gate_on and not allow_raw_slice:
                filtered, dropped = filter_high_entropy_line(
                    lines[i - 1],
                    minified_min_chars=tcfg.minified_min_chars,
                    blob_entropy_threshold=tcfg.blob_entropy_threshold,
                    hex_entropy_threshold=tcfg.hex_entropy_threshold,
                )
                if dropped > 0:
                    gated_lines += 1
            else:
                filtered = lines[i - 1]
            numbered.append(f"{i}: {filtered}")
        gate_note = f" | entropy_gated_lines={gated_lines}" if gated_lines > 0 else ""
        header = f"# {norm_rel} (lines {s}-{e} of {len(lines)}{gate_note})\n"
        return ToolExecutionResult(
            stdout=header + "\n".join(numbered),
            exit_code=0,
            touched_paths=(norm_rel,),
            diff_hash=dh,
            workspace_summary=summary,
        )

    def _write_file(self, rel: str, content: str) -> ToolExecutionResult:
        p = resolve_in_workspace(self.workspace, rel, must_exist=False)
        if p.name.lower() == "agents.md":
            raise SandboxError("AGENTS.md is protected and cannot be overwritten by the agent")
        if p.exists() and p.is_dir():
            return self._error(f"Is a directory: {rel}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p = resolve_in_workspace(self.workspace, rel, must_exist=False)
        p.write_text(content, encoding="utf-8")
        dh, summary = self.workspace_fingerprint()
        return ToolExecutionResult(
            stdout=f"wrote {len(content.encode('utf-8'))} bytes to {rel}",
            exit_code=0,
            touched_paths=(rel.replace("\\", "/"),),
            diff_hash=dh,
            workspace_summary=summary,
        )

    def _edit_file(self, rel: str, target: str, replacement: str) -> ToolExecutionResult:
        p = resolve_in_workspace(self.workspace, rel, must_exist=True)
        if p.name.lower() == "agents.md":
            raise SandboxError("AGENTS.md is protected and cannot be edited by the agent")
        text = p.read_text(encoding="utf-8")
        count = text.count(target)
        if count == 0:
            return self._error(f"Target substring not found in {rel}")
        if count > 1:
            return self._error(f"Target substring is ambiguous ({count} matches) in {rel}; add more context")
        new_text = text.replace(target, replacement, 1)
        p.write_text(new_text, encoding="utf-8")
        dh, summary = self.workspace_fingerprint()
        return ToolExecutionResult(
            stdout=f"edited {rel} (1 replacement)",
            exit_code=0,
            touched_paths=(rel.replace("\\", "/"),),
            diff_hash=dh,
            workspace_summary=summary,
        )

    def _search_files(self, pattern: str, rel: str) -> ToolExecutionResult:
        root = resolve_in_workspace(self.workspace, rel, must_exist=True)
        rx = re.compile(pattern)
        explicit_single_file = root.is_file()
        targets = [root] if explicit_single_file else sorted(root.rglob("*"))
        matches: list[str] = []
        skipped_noise = 0
        gate_on = self._gate_enabled()
        for p in targets:
            if p.is_dir():
                continue
            rel_parts = p.relative_to(self.workspace).parts
            if not explicit_single_file and any(part in NOISE_DIR_NAMES for part in rel_parts):
                continue
            rpath = "/".join(rel_parts)
            if gate_on and not explicit_single_file and classify_noise_path(rpath) is not None:
                skipped_noise += 1
                continue
            try:
                with p.open("rb") as f:
                    raw = f.read(self.max_read_bytes)
                if gate_on and is_binary_bytes(raw):
                    skipped_noise += 1
                    continue
                text = raw.decode("utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for idx, ln in enumerate(text.splitlines(), start=1):
                if rx.search(ln):
                    matches.append(f"{rpath}:{idx}: {ln.strip()[:160]}")
                    if len(matches) >= 80:
                        break
            if len(matches) >= 80:
                break
        dh, summary = self.workspace_fingerprint()
        body = "\n".join(matches) if matches else "(no matches)"
        if skipped_noise > 0:
            body += f"\n[entropy-gate: skipped {skipped_noise} binary/lockfile/minified files]"
        return ToolExecutionResult(
            stdout=body,
            exit_code=0,
            diff_hash=dh,
            workspace_summary=summary,
        )

    def _run_shell(self, command: str, timeout_s: int) -> ToolExecutionResult:
        if not self.allow_shell:
            return self._error("Shell execution disabled in this executor")
        denied = check_shell_denylist(command)
        if denied:
            return self._error(denied)

        capped_timeout = max(1, min(120, timeout_s))
        # Ensure `python` inside shell resolves to our configured venv python when helpful
        env = dict(os.environ)
        py_dir = str(Path(self.python_exe).parent)
        if py_dir and py_dir != ".":
            env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")

        shell_cmd = (
            ["powershell", "-NoProfile", "-Command", command]
            if os.name == "nt"
            else [shutil.which("bash") or "/bin/sh", "-c", command]
        )
        try:
            proc = subprocess.run(
                shell_cmd,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=capped_timeout,
                env=env,
                check=False,
            )
            dh, summary = self.workspace_fingerprint()
            return ToolExecutionResult(
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                diff_hash=dh,
                workspace_summary=summary,
            )
        except subprocess.TimeoutExpired as exc:
            dh, summary = self.workspace_fingerprint()
            return ToolExecutionResult(
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"Command timed out after {capped_timeout}s",
                exit_code=124,
                diff_hash=dh,
                workspace_summary=summary,
            )
