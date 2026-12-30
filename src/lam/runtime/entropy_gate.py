from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import PurePosixPath
import re


# Directories skipped during recursive search/listing (not explicit single-file reads)
NOISE_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
    }
)

LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "npm-shrinkwrap.json",
        "uv.lock",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "podfile.lock",
        "flake.lock",
        "packages.lock.json",
    }
)

MINIFIED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.mjs",
    ".min.cjs",
    ".min.css",
    ".bundle.js",
    ".map",
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".so",
        ".dll",
        ".exe",
        ".pyd",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".wasm",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".safetensors",
        ".onnx",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".mp3",
        ".wav",
        ".mp4",
        ".webm",
        ".mov",
        ".mkv",
        ".avi",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
    }
)

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_HEX_BLOB_RE = re.compile(r"[0-9a-fA-F]{128,}")
_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/=_-]{160,}")
_WRAPPED_B64_LINE_RE = re.compile(r"^[A-Za-z0-9+/=]{60,80}$")
_ERROR_HINT_RE = re.compile(
    r"(Traceback|Error:|Exception:|FAILED|AssertionError|SyntaxError|ModuleNotFoundError|"
    r"TypeError|ValueError|KeyError|FileNotFoundError|PermissionError|fatal:|error\[E\d+\]|"
    r"Segmentation fault|command not found)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GateResult:
    text: str
    omitted_lines: int
    omitted_chars: int


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI and OSC terminal escape sequences."""
    if "\x1b" not in text:
        return text
    return _ANSI_CSI_RE.sub("", _ANSI_OSC_RE.sub("", text))


def _collapse_progress_cr(line: str) -> str:
    """Collapse terminal progress-bar overwrites separated by bare CR (`\\r`)."""
    if "\r" not in line:
        return line
    parts = [p for p in line.split("\r") if p.strip()]
    return parts[-1] if parts else ""


def classify_noise_path(rel_path: str) -> str | None:
    """Classify a relative path as 'binary', 'lockfile', 'minified', or None."""
    normalized = rel_path.replace("\\", "/").lower()
    name = PurePosixPath(normalized).name
    if not name:
        return None
    if name in LOCKFILE_NAMES:
        return "lockfile"
    if any(name.endswith(sfx) for sfx in MINIFIED_SUFFIXES):
        return "minified"
    ext = PurePosixPath(name).suffix
    if ext in BINARY_EXTENSIONS:
        return "binary"
    return None


def is_binary_bytes(sample: bytes) -> bool:
    """Detect binary payload using NUL byte check and non-printable control-byte ratio."""
    if not sample:
        return False
    head = sample[:4096]
    if b"\x00" in head:
        return True
    # Allow tab (9), LF (10), CR (13), FF (12), BS (8)
    control_count = sum(1 for b in head if b < 32 and b not in (8, 9, 10, 12, 13))
    return (control_count / len(head)) > 0.30


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits/character."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _is_path_like(token: str) -> bool:
    """Avoid flagging deep Unix paths (e.g. /nix/store/.../lib/...) as base64 noise."""
    return token.count("/") >= 3 and token.count("=") <= 1 and "+" not in token


def detect_noise_line(
    line: str,
    *,
    minified_min_chars: int = 600,
    blob_entropy_threshold: float = 4.7,
    hex_entropy_threshold: float = 3.3,
) -> tuple[str, float] | None:
    """Return (reason, entropy) if `line` contains high-entropy blob or minified noise, else None."""
    s = line.strip()
    if len(s) < 128:
        return None

    for m in _HEX_BLOB_RE.finditer(s):
        ent = shannon_entropy(m.group(0))
        if ent >= hex_entropy_threshold:
            return "hex_blob", ent

    for m in _BASE64_BLOB_RE.finditer(s):
        token = m.group(0)
        ent = shannon_entropy(token)
        min_ent = 5.2 if _is_path_like(token) else blob_entropy_threshold
        if ent >= min_ent:
            return "high_entropy_blob", ent

    if len(s) >= minified_min_chars:
        # Preserve error diagnostics and compact single-line JSON payloads (< 2000 chars)
        if _ERROR_HINT_RE.search(s):
            return None
        if s[0] in "{[" and len(s) < 2000:
            return None
        ws_ratio = sum(1 for ch in s if ch.isspace()) / len(s)
        if ws_ratio < 0.04 or (len(s) >= minified_min_chars * 2 and ws_ratio < 0.08):
            return "minified", shannon_entropy(s)

    return None


def filter_high_entropy_line(
    line: str,
    *,
    minified_min_chars: int = 600,
    blob_entropy_threshold: float = 4.7,
    hex_entropy_threshold: float = 3.3,
) -> tuple[str, int]:
    """Strip ANSI, collapse CR progress bars, and redact noisy blobs inline or preview minified lines.

    Never erases surrounding error keywords on the same line.
    Returns (output_line, omitted_chars).
    """
    cleaned = _collapse_progress_cr(strip_ansi(line))
    if len(cleaned) < 128:
        return cleaned, 0

    omitted_chars = 0

    def _redact_hex(m: re.Match[str]) -> str:
        nonlocal omitted_chars
        tok = m.group(0)
        ent = shannon_entropy(tok)
        if ent < hex_entropy_threshold:
            return tok
        marker = f"{tok[:12]}...[entropy-gate: omitted {len(tok) - 20} chars, H={ent:.2f}, reason=hex_blob]...{tok[-8:]}"
        omitted_chars += max(0, len(tok) - len(marker))
        return marker

    def _redact_b64(m: re.Match[str]) -> str:
        nonlocal omitted_chars
        tok = m.group(0)
        ent = shannon_entropy(tok)
        min_ent = 5.2 if _is_path_like(tok) else blob_entropy_threshold
        if ent < min_ent:
            return tok
        marker = (
            f"{tok[:12]}...[entropy-gate: omitted {len(tok) - 20} chars, H={ent:.2f}, reason=high_entropy_blob]...{tok[-8:]}"
        )
        omitted_chars += max(0, len(tok) - len(marker))
        return marker

    out = _HEX_BLOB_RE.sub(_redact_hex, cleaned)
    out = _BASE64_BLOB_RE.sub(_redact_b64, out)
    if omitted_chars > 0:
        return out, omitted_chars

    s = out.strip()
    if (
        len(s) >= minified_min_chars
        and not _ERROR_HINT_RE.search(s)
        and not (s[0] in "{[" and len(s) < 2000)
    ):
        ws_ratio = sum(1 for ch in s if ch.isspace()) / len(s)
        if ws_ratio < 0.04 or (len(s) >= minified_min_chars * 2 and ws_ratio < 0.08):
            ent = shannon_entropy(s)
            head = out[:180]
            tail = out[-80:]
            omitted = max(0, len(out) - len(head) - len(tail))
            preview = f"{head} ...[entropy-gate: omitted {omitted} chars, H={ent:.2f}, reason=minified]... {tail}"
            return preview, omitted

    return out, 0


def _collapse_wrapped_b64_blocks(lines: list[str], *, min_run: int = 8) -> tuple[list[str], int, int]:
    """Collapse multi-line 60-80 char base64/PEM runs while keeping first and last lines."""
    out: list[str] = []
    omitted_lines = 0
    omitted_chars = 0
    i = 0
    n = len(lines)
    while i < n:
        if _WRAPPED_B64_LINE_RE.match(lines[i].strip()):
            j = i + 1
            while j < n and _WRAPPED_B64_LINE_RE.match(lines[j].strip()):
                j += 1
            run_len = j - i
            if run_len >= min_run:
                mid = lines[i + 1 : j - 1]
                dropped = sum(len(ln) for ln in mid)
                ent = shannon_entropy("".join(ln.strip() for ln in mid))
                out.append(lines[i])
                out.append(
                    f"[entropy-gate: omitted {len(mid)} wrapped base64 lines ({dropped} chars), H={ent:.2f}]"
                )
                out.append(lines[j - 1])
                omitted_lines += len(mid)
                omitted_chars += dropped
                i = j
                continue
        out.append(lines[i])
        i += 1
    return out, omitted_lines, omitted_chars


def filter_high_entropy_text(
    text: str,
    *,
    minified_min_chars: int = 600,
    blob_entropy_threshold: float = 4.7,
    hex_entropy_threshold: float = 3.3,
) -> GateResult:
    """Strip ANSI/OSC escapes, collapse CR progress bars, redact blobs inline, and collapse wrapped base64 blocks."""
    if not text:
        return GateResult(text="", omitted_lines=0, omitted_chars=0)
    # Handle bare CR progress overwrites while preserving standard LF / CRLF line endings
    normalized = text.replace("\r\n", "\n")
    out_lines: list[str] = []
    omitted_lines = 0
    omitted_chars = 0
    for ln in normalized.split("\n"):
        new_ln, dropped = filter_high_entropy_line(
            ln,
            minified_min_chars=minified_min_chars,
            blob_entropy_threshold=blob_entropy_threshold,
            hex_entropy_threshold=hex_entropy_threshold,
        )
        if dropped > 0:
            omitted_lines += 1
            omitted_chars += dropped
        out_lines.append(new_ln)
    if normalized.endswith("\n") and out_lines and out_lines[-1] == "":
        out_lines.pop()

    out_lines, b64_lines, b64_chars = _collapse_wrapped_b64_blocks(out_lines)
    omitted_lines += b64_lines
    omitted_chars += b64_chars
    trailing_nl = "\n" if normalized.endswith("\n") else ""
    return GateResult(
        text="\n".join(out_lines) + trailing_nl,
        omitted_lines=omitted_lines,
        omitted_chars=omitted_chars,
    )
