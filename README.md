# Local Agent Memory (LAM)

[![CI](https://github.com/feddosoff/local-agent-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/feddosoff/local-agent-memory/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

A **Compound AI harness for local coding agents** designed around two hard constraints on consumer hardware: **strict KV-cache prefix immutability** and **zero-VRAM System-1 decision routing**.

Running purely offline (`--strict-local`, no cloud escalation) on a single **AMD RX 6800 (16 GB VRAM)** + **31.6 GB RAM**, LAM pairs:
- A 35B MoE main model (**`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`** via `llama-server`, `:8080`, Vulkan `-fa on -ctk q8_0 -ctv q8_0 --fit on`, `ctx_size = 32768`), and
- A prefill-only CPU decision model (**`Laya-Q8_0.gguf`**, `428.6 MB`, `:8082`, native `/v1/systemone`, `-ngl 0 -cram 0 -t 6`, **`0 MB VRAM`**, `~456 MB RAM`, **`0` generated output tokens**, `~227–271 ms`/call).

---

## Architecture

Most agent frameworks silently destroy local `llama.cpp` KV caches by mutating system prompts, injecting dynamic memory blocks near the top of the prompt, or loading 40+ tool schemas into every turn. LAM enforces a **3-zone prompt layout** verified by SHA-256 invariants on every step ([`prompt_builder.py`](src/lam/runtime/prompt_builder.py)):

```mermaid
flowchart TD
    Z0["Zone 0 — Immutable Session Prefix\nSystem prompt + sorted tool schemas (6 tools) + frozen Git HEAD index\n(SHA-256 asserted on every step)"]
    Z1["Zone 1 — Frozen Epoch State\nTask goal + overlay + failure cards + epoch handoff notes\n(cached per epoch; rewritten ONLY on Epoch Rebase)"]
    Z2["Zone 2 — Append-Only Working Tail\nCurrent epoch messages + triaged tool output\n+ dynamically routed Level-2 memory nodes"]

    GIT["Git Memory SoT\nmemory/index.md + memory/nodes/*.md\n(append-only + tombstoning)"]
    FTS["SQLite FTS5 / BM25\n(deterministically rebuilt from Git HEAD)"]
    DEC["Laya-Q8_0 Decider (CPU)\n/v1/systemone · 0 MB VRAM · 0 output tokens\nrouting · log triage · stuck detection"]

    Z0 --> Z1 --> Z2
    GIT --> Z0
    GIT --> FTS --> DEC --> Z2
```

### Core Components
1. **Strict KV-Cache Harness** ([`harness.py`](src/lam/runtime/harness.py), [`prompt_builder.py`](src/lam/runtime/prompt_builder.py), [`triage.py`](src/lam/runtime/triage.py), [`stuck.py`](src/lam/runtime/stuck.py))
   - Keeps `Zone 0` and current-epoch `Zone 1` byte-identical within an epoch; routes Level-2 notes strictly append-only at the tail of `Zone 2`.
   - Soft **Epoch Rebasing** when context hits 75% or `max_steps_per_epoch = 24`, carrying concise `epoch_handoff_notes` forward while keeping `Zone 0` KV cache hot.
   - Deterministic + decider-backed **log triage** and **stuck detection**, plus recovery from truncated/malformed tool-call JSON.
2. **Git-Backed 2-Level Memory & Sleep Consolidation** ([`src/lam/memory/`](src/lam/memory/))
   - Markdown files in Git as the single source of truth; SQLite FTS5 cache rebuilt deterministically from `git rev-parse HEAD`.
   - Append-only updates, tombstoning of superseded facts, tentative-node promotion/GC, and `Laya` `/v1/systemone` routing (short Level-1 triggers, threshold `0.55`).
3. **Minimal Sandboxed Local Executor** ([`local_tools.py`](src/lam/runtime/local_tools.py))
   - Only **6 deterministic, alphabetically sorted tools** (`edit_file`, `list_files`, `read_file`, `run_shell`, `search_files`, `write_file`) to keep standing prompt overhead minimal.
   - Workspace confinement (blocks absolute/UNC paths, `:`, `..`, symlink/junction escapes, and writes to `AGENTS.md`) + shell safety denylist + live `diff_hash`.
4. **Evaluation Suites** ([`src/lam/eval/`](src/lam/eval/))
   - Official **Terminal-Bench 2.1** plugin for **Harbor `0.30.0`** ([`harbor_plugin.py`](src/lam/eval/harbor_plugin.py), [`harbor_adapter.py`](src/lam/eval/harbor_adapter.py)).
   - 5-task local CPU Harbor-formatted suite for controlled `A0` → `A3` ablations without Docker ([`local_tbench_suite.py`](src/lam/eval/local_tbench_suite.py)).
   - **LongMemEval / LoCoMo** JSON loaders + built-in 12-question cross-session memory stress benchmark ([`memory_bench.py`](src/lam/eval/memory_bench.py)).

---

## Results

Full breakdown and raw JSON reports: [`docs/results/benchmarks.md`](docs/results/benchmarks.md).

### 1. Controlled Ablation (`A0` → `A3`, local 5-task suite, live Qwen4 + Laya)

| Ablation | Resolved | KV Hit (pre-freeze `Z1`) | KV Hit (frozen `Z1`) | Median s | p95 s | Tok/Resolved | Decider ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` (baseline) | 5/5 | 83.70% | 83.70% | 77.98 | 143.49 | 14,758 | — |
| `A1` (+ log triage) | 5/5 | 87.16% | 87.16% | 72.60 | 104.09 | **10,933** (-25.9%) | — |
| `A2` (+ Git/BM25 memory) | 5/5 | 74.04% | 86.47% (+12.43 pp) | 74.29 | 122.64 | 13,388 | — |
| `A3` (+ Laya decider) | 5/5 | 80.88% | **87.51%** (+6.63 pp) | **70.73** | **94.21** (-34.3%) | 13,077 | 271.1 |

### 2. Cross-Session Memory Benchmark (`mini-longmemeval-locomo-12`, live Laya)

| System | Overall | Fact-Update | Temporal | Multi-Session | Abstention F1 | Old-Fact Leak | Decider ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRecursiveSummary` | 2/12 (16.7%) | 0.0% | 0.0% | 66.7% | 0.000 | 75.0% | — |
| `A4_GitSleep_Laya` | **8/12 (66.7%)** | **75.0%** | 0.0% | 66.7% | **0.667** | **0.0%** | 227.3 |

### 3. Official Terminal-Bench 2.1 (Harbor `0.30.0`, local Docker, `A3`)

- **Partial full run #2 (`tbench_A3_20261229_223829`, stopped manually at `56/89`, `30 steps / 600s`):** **`16/56 (28.6%)`** pass (up ~3× from run #1's `5/51 = 9.8%`), aggregate **`KV Hit 93.05%`** (`6.33M / 6.80M` input tokens, `context_shifts = 0`, `zone0_immutable = True`), only **`1`** error (`HTTP 400`, vs. `14` in run #1).
- **Targeted 10-task slice (`harbor_slice_v2`):** **`4/10 (40.0%)`** pass (`kv-store-grpc`, `nginx-request-logging`, `overfull-hbox`, `sqlite-db-truncate`), aggregate **`KV Hit 87.07%`** (`90.26%–93.59%` on 10–30 step tasks).
- **Post-fix 3-task recheck (`harbor_recheck_3`):** **`0/3` runtime exceptions**, **`KV Hit 88.67%`** (`write-compressor` recovered from `29.59%` to `89.14%`; `sam-cell-seg` `91.01%`), `0/3` solved within the `600s` wall-clock cap.
- **Earlier partial full run #1 (`harbor_full`, interrupted at `51/89`, `30 steps / 600s`):** `5/51` (`9.8%`) resolved (`14` errors, mostly transient Docker Hub TLS/EOF), `KV Hit 86.21%`.

### Limitations & Honest Caveats
- Local ablation (`N = 5`), memory stress suite (`N = 12`), and Terminal-Bench slice (`N = 10`) are small; the `16/56 (28.6%)` run was stopped manually at `56/89`, and the subsequent harness hardening (`Entropy Gate`, `ContextOverflowError` recovery, `git diff`/`find` fingerprinting, `60 steps / 1200s` budget, `42/42` unit tests) has not yet been re-benchmarked on TB 2.1.
- `temporal-reasoning` accuracy in `A4_GitSleep_Laya` is currently `0.0%` and remains an open research item.
- Live launchers (`scripts/*.ps1`) target a local Windows `llama-server` installation configured via [`config.toml`](config.toml).

---

## Quick Verification (No GPU or Docker Required)

The entire core logic — KV-cache invariants, Git/FTS5 indexing, decider/router calibration, triage, stuck detection, sandbox confinement, Harbor plugin, and memory benchmark — is covered by unit tests:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
```

### Running with Local Models (Windows PowerShell)

1. Point `llama_server_bin` and `agent_env_root` in [`config.toml`](config.toml) to your local `llama.cpp` server (`build 13030+` with `/v1/systemone` support) and place `Laya-Q8_0.gguf` at `models\laya\Laya-Q8_0.gguf`.
2. Start and verify:

```powershell
.\scripts\lam.cmd doctor
.\scripts\lam.cmd --decider-only bench-memory
.\scripts\lam.cmd bench-local --levels A0,A1,A2,A3
.\scripts\lam.cmd run --goal "Fix the failing pytest suite and verify the result" --ablation A3
```

3. For official Terminal-Bench 2.1 via Harbor (requires Docker Desktop + WSL2 with `memory=6GB`, `processors=6` in `%USERPROFILE%\.wslconfig`):

```powershell
pip install -e ".[harbor]"
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_tbench_slice.ps1 -Ablation A3 -NTasks 10
```

---

## Краткое описание (RU)

**Local Agent Memory (LAM)** — Compound AI-харнес для локальных кодинг-агентов с двумя жёсткими инвариантами: **неизменяемость префикса KV-кэша** (`Zone 0` + замороженная на эпоху `Zone 1` + append-only `Zone 2`) и **маршрутизация решений на CPU без траты VRAM** (`Laya-Q8_0.gguf` через `/v1/systemone`, 0 МБ VRAM, 0 выходных токенов, ~227–271 мс).

- На 5-задачном локальном наборе заморозка `Zone 1` подняла `KV Hit` на `A2` с `74.04%` до `86.47%` (+12.43 п.п.) и на `A3` с `80.88%` до `87.51%` (+6.63 п.п., `p95` −34.3% к `A0`).
- На кросс-сессионном стресс-тесте `mini-longmemeval-locomo-12` связка `A4_GitSleep_Laya` показала `8/12 (66.7%)` и `Old-Fact Leak 0.0%` против `2/12 (16.7%)` и `75.0%` у `NaiveRecursiveSummary`.
- На частичном прогоне #2 официального Terminal-Bench 2.1 (`56/89`, `A3`, бюджет `30 шагов / 600s`, остановлен вручную): **`16/56 (28.6%)`** против `5/51 (9.8%)` в прогоне #1, **`KV Hit 93.05%`** (`context_shifts = 0`, `1` ошибка против `14`). На целевом срезе (`10` задач): `4/10 (40.0%)`, `KV Hit 87.07%`.
- Подробные таблицы и ограничения: [`docs/results/benchmarks.md`](docs/results/benchmarks.md). Запуск тестов без GPU/Docker: `pip install -e ".[dev]" && pytest -v` (`42/42`).

## License

[MIT](LICENSE)
