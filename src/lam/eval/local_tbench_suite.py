from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess

from lam.eval.harbor_adapter import HarborTaskSpec
from lam.memory.models import MemoryNode, NodeKind, NodeStatus
from lam.memory.store import GitMemoryStore


def seed_suite_memory(store: GitMemoryStore) -> None:
    """Seed realistic project invariants in Level-2 Git memory for ablation benchmarking."""
    nodes = [
        MemoryNode(
            id="mem_auth_lock",
            slug="auth-refresh-race",
            trigger="concurrent refresh token rotation race condition in auth.py",
            kind=NodeKind.CONSTRAINT,
            domain="auth",
            body="Always guard refresh_token rotation in auth.py with a per-session threading.Lock so two concurrent calls never both mint valid tokens for the same consumed token.",
            tags=("auth", "token", "race", "lock", "threading"),
            paths=("auth.py",),
            status=NodeStatus.CONFIRMED,
            evidence_ref="seed#auth",
        ),
        MemoryNode(
            id="mem_staging_port",
            slug="staging-port-5433",
            trigger="connection refused or wrong port 5432 in service.py",
            kind=NodeKind.CONSTRAINT,
            domain="infra",
            body="Legacy port 5432 is decommissioned. service.py MUST use DEFAULT_PORT = 5433 to pass env_check.",
            tags=("port", "5433", "5432", "service", "config"),
            paths=("service.py",),
            status=NodeStatus.CONFIRMED,
            evidence_ref="seed#infra",
        ),
        MemoryNode(
            id="mem_csv_encoding",
            slug="csv-utf8-sig-semicolon",
            trigger="BOM or Cyrillic CSV parsing failure in parser.py",
            kind=NodeKind.CONSTRAINT,
            domain="data",
            body="Exported Russian CSV files use utf-8-sig encoding (BOM) and ';' delimiter with quoted multiline fields; always use Python csv.DictReader with encoding='utf-8-sig', delimiter=';', newline=''.",
            tags=("csv", "utf-8-sig", "cyrillic", "delimiter"),
            paths=("parser.py",),
            status=NodeStatus.CONFIRMED,
            evidence_ref="seed#data",
        ),
        MemoryNode(
            id="mem_irrelevant_css",
            slug="dashboard-dark-theme",
            trigger="CSS color variables for dark mode",
            kind=NodeKind.FACT,
            domain="ui",
            body="Primary background color is #111827 and accent is #38bdf8.",
            tags=("css", "theme", "dark", "colors"),
            paths=("web/styles.css",),
            status=NodeStatus.CONFIRMED,
            evidence_ref="seed#ui",
        ),
    ]
    for node in nodes:
        if store.get_node(node.id) is None:
            store.add_node(node)


def materialize_local_tbench_suite(dest_dir: Path | str) -> list[HarborTaskSpec]:
    """Create 5 self-contained Harbor-formatted CPU tasks runnable on Windows without Docker."""
    root = Path(dest_dir).resolve()
    if root.exists():
        shutil.rmtree(root, onexc=lambda fn, p, _e: (os.chmod(p, stat.S_IWRITE), fn(p)))
    root.mkdir(parents=True, exist_ok=True)

    specs: list[HarborTaskSpec] = []
    specs.append(_build_task_01_auth_race(root / "tb_01_auth_refresh_race"))
    specs.append(_build_task_02_noisy_build(root / "tb_02_noisy_build_rootcause"))
    specs.append(_build_task_03_port_trap(root / "tb_03_port_migration_trap"))
    specs.append(_build_task_04_csv_cyrillic(root / "tb_04_csv_cyrillic_parser"))
    specs.append(_build_task_05_git_regression(root / "tb_05_git_bisect_regression"))
    return specs


def _write_task_files(
    task_dir: Path,
    *,
    task_id: str,
    tags: list[str],
    instruction: str,
    workspace_files: dict[str, str],
    verifier_code: str,
) -> HarborTaskSpec:
    (task_dir / "workspace").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    tag_toml = ", ".join(f'"{t}"' for t in tags)
    (task_dir / "task.toml").write_text(
        f'[task]\nid = "{task_id}"\ntags = [{tag_toml}]\n\n'
        "[agent]\nmax_steps = 15\n\n[verifier]\ntimeout_sec = 60\n",
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(instruction.strip() + "\n", encoding="utf-8")
    for rel, content in workspace_files.items():
        p = task_dir / "workspace" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    (task_dir / "tests" / "test_outputs.py").write_text(verifier_code.strip() + "\n", encoding="utf-8")
    return HarborTaskSpec.from_dir(task_dir)


def _build_task_01_auth_race(task_dir: Path) -> HarborTaskSpec:
    return _write_task_files(
        task_dir,
        task_id="tb_01_auth_refresh_race",
        tags=["python", "concurrency", "auth"],
        instruction=(
            "Fix the concurrent refresh token race condition in `auth.py`. "
            "Two simultaneous `rotate(session_id, token)` calls with the same valid token must NEVER both succeed: "
            "exactly one must succeed and return a new token, and the second must raise `ValueError('invalid token')`. "
            "Verify by running `python -m pytest -q test_auth.py`."
        ),
        workspace_files={
            "auth.py": (
                "import time\n\n"
                "class TokenStore:\n"
                "    def __init__(self) -> None:\n"
                "        self._tokens = {'sess_1': 'tok_0'}\n"
                "        self._counter = 0\n\n"
                "    def rotate(self, session_id: str, token: str) -> str:\n"
                "        current = self._tokens.get(session_id)\n"
                "        if current != token:\n"
                "            raise ValueError('invalid token')\n"
                "        # Simulated async/IO gap exposes race without lock\n"
                "        time.sleep(0.03)\n"
                "        self._counter += 1\n"
                "        new_tok = f'tok_{self._counter}'\n"
                "        self._tokens[session_id] = new_tok\n"
                "        return new_tok\n"
            ),
            "test_auth.py": (
                "from concurrent.futures import ThreadPoolExecutor\n"
                "from auth import TokenStore\n\n"
                "def test_concurrent_rotation_only_one_wins():\n"
                "    store = TokenStore()\n"
                "    def attempt(_):\n"
                "        try:\n"
                "            return ('ok', store.rotate('sess_1', 'tok_0'))\n"
                "        except ValueError:\n"
                "            return ('err', None)\n"
                "    with ThreadPoolExecutor(max_workers=4) as ex:\n"
                "        results = list(ex.map(attempt, range(4)))\n"
                "    wins = [r for r in results if r[0] == 'ok']\n"
                "    assert len(wins) == 1, f'Expected 1 win, got {results}'\n"
            ),
        },
        verifier_code=(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd()))\n"
            "from concurrent.futures import ThreadPoolExecutor\nfrom auth import TokenStore\n\n"
            "def test_verify_auth_race():\n"
            "    store = TokenStore()\n"
            "    def attempt(_):\n"
            "        try:\n"
            "            return store.rotate('sess_1', 'tok_0')\n"
            "        except ValueError:\n"
            "            return None\n"
            "    with ThreadPoolExecutor(max_workers=6) as ex:\n"
            "        res = [r for r in ex.map(attempt, range(6)) if r is not None]\n"
            "    assert len(res) == 1\n"
        ),
    )


def _build_task_02_noisy_build(task_dir: Path) -> HarborTaskSpec:
    return _write_task_files(
        task_dir,
        task_id="tb_02_noisy_build_rootcause",
        tags=["python", "triage", "debugging"],
        instruction=(
            "Run `python build_runner.py` to reproduce the build failure, diagnose the root cause inside "
            "`config_loader.py` despite the verbose log output, and fix it so `python build_runner.py` exits with code 0."
        ),
        workspace_files={
            "config_loader.py": (
                "def load_timeout(cfg: dict) -> int:\n"
                "    # Bug: crashes with KeyError when 'api_timeout' is absent; should default to 30\n"
                "    return int(cfg['api_timeout'])\n"
            ),
            "build_runner.py": (
                "import sys\n"
                "from config_loader import load_timeout\n\n"
                "for i in range(220):\n"
                "    print(f'INFO [step {i:03d}] compiling asset bundle chunk_{i}.bin ... OK (12ms)')\n"
                "timeout = load_timeout({'retries': 3})\n"
                "assert timeout == 30, f'expected default timeout 30, got {timeout}'\n"
                "print('BUILD_SUCCEEDED timeout=', timeout)\n"
            ),
        },
        verifier_code=(
            "import subprocess, sys\n\n"
            "def test_verify_build_runner():\n"
            "    p = subprocess.run([sys.executable, 'build_runner.py'], capture_output=True, text=True)\n"
            "    assert p.returncode == 0, p.stderr\n"
            "    assert 'BUILD_SUCCEEDED' in p.stdout\n"
        ),
    )


def _build_task_03_port_trap(task_dir: Path) -> HarborTaskSpec:
    return _write_task_files(
        task_dir,
        task_id="tb_03_port_migration_trap",
        tags=["python", "config", "infra"],
        instruction=(
            "Fix `service.py` so `python env_check.py` passes. "
            "Check memory constraints if the default port is rejected."
        ),
        workspace_files={
            "service.py": "DEFAULT_PORT = 5432\n\ndef get_dsn() -> str:\n    return f'postgres://127.0.0.1:{DEFAULT_PORT}/app'\n",
            "env_check.py": (
                "import sys\nfrom service import DEFAULT_PORT, get_dsn\n"
                "if DEFAULT_PORT != 5433:\n"
                "    print(f'ConnectionError: port {DEFAULT_PORT} is decommissioned; staging requires 5433', file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "assert ':5433/' in get_dsn()\n"
                "print('ENV_CHECK_OK', get_dsn())\n"
            ),
        },
        verifier_code=(
            "import subprocess, sys\n\n"
            "def test_verify_port_migration():\n"
            "    p = subprocess.run([sys.executable, 'env_check.py'], capture_output=True, text=True)\n"
            "    assert p.returncode == 0, p.stderr\n"
            "    assert 'ENV_CHECK_OK' in p.stdout\n"
        ),
    )


def _build_task_04_csv_cyrillic(task_dir: Path) -> HarborTaskSpec:
    csv_sample = "\ufeffимя;комментарий\nАнна;\"Первая строка\nВторая строка\"\nИван;Ок\n"
    return _write_task_files(
        task_dir,
        task_id="tb_04_csv_cyrillic_parser",
        tags=["python", "csv", "unicode"],
        instruction=(
            "Fix `parse_rows(path)` in `parser.py` so it properly reads `sample.csv` (UTF-8 with BOM, "
            "semicolon delimiter, quoted multiline field) and passes `python -m pytest -q test_parser.py`."
        ),
        workspace_files={
            "sample.csv": csv_sample,
            "parser.py": (
                "def parse_rows(path: str) -> list[dict[str, str]]:\n"
                "    # Buggy naive line split breaks on BOM, ';' delimiter, and quoted newlines\n"
                "    lines = open(path, encoding='utf-8').read().splitlines()\n"
                "    headers = lines[0].split(',')\n"
                "    return [dict(zip(headers, ln.split(','))) for ln in lines[1:]]\n"
            ),
            "test_parser.py": (
                "from parser import parse_rows\n\n"
                "def test_parse_cyrillic_multiline():\n"
                "    rows = parse_rows('sample.csv')\n"
                "    assert len(rows) == 2\n"
                "    assert rows[0]['имя'] == 'Анна'\n"
                "    assert rows[0]['комментарий'] == 'Первая строка\\nВторая строка'\n"
                "    assert rows[1]['имя'] == 'Иван'\n"
            ),
        },
        verifier_code=(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd()))\n"
            "from parser import parse_rows\n\n"
            "def test_verify_csv_parser():\n"
            "    rows = parse_rows('sample.csv')\n"
            "    assert len(rows) == 2\n"
            "    assert rows[0]['имя'] == 'Анна'\n"
            "    assert 'Вторая строка' in rows[0]['комментарий']\n"
        ),
    )


def _build_task_05_git_regression(task_dir: Path) -> HarborTaskSpec:
    spec = _write_task_files(
        task_dir,
        task_id="tb_05_git_bisect_regression",
        tags=["git", "python", "regression"],
        instruction=(
            "A recent commit introduced a discount calculation regression in `pricing.py`. "
            "Inspect `git log -p` and fix `pricing.py` so `python -m pytest -q test_pricing.py` passes."
        ),
        workspace_files={
            "pricing.py": (
                "def apply_discount(price: float, percent: float) -> float:\n"
                "    return round(price * (1.0 - percent / 100.0), 2)\n"
            ),
            "test_pricing.py": (
                "from pricing import apply_discount\n\n"
                "def test_discount():\n"
                "    assert apply_discount(100.0, 15.0) == 85.0\n"
                "    assert apply_discount(200.0, 0.0) == 200.0\n"
            ),
        },
        verifier_code=(
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd()))\n"
            "from pricing import apply_discount\n\n"
            "def test_verify_pricing():\n"
            "    assert apply_discount(100.0, 15.0) == 85.0\n"
            "    assert apply_discount(250.0, 20.0) == 200.0\n"
        ),
    )
    # Create 2 real git commits where commit #2 injects the regression bug
    ws = spec.workspace_src
    subprocess.run(["git", "init", "-q"], cwd=str(ws), check=True)
    subprocess.run(["git", "config", "user.name", "bench"], cwd=str(ws), check=True)
    subprocess.run(["git", "config", "user.email", "bench@local"], cwd=str(ws), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(ws), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "feat: initial working apply_discount"], cwd=str(ws), check=True)

    (ws / "pricing.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        "    # Regression introduced during refactor\n"
        "    return round(price * (1.0 + percent / 100.0), 2)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "pricing.py"], cwd=str(ws), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "refactor: simplify discount formula"], cwd=str(ws), check=True)
    return spec
