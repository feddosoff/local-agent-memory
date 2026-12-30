# Empirical Results Summary

All metrics below were collected locally (`--strict-local`, zero cloud fallback) on:

- **GPU:** AMD Radeon RX 6800 (16 GB VRAM, Vulkan)
- **CPU:** AMD Ryzen 5 7500F (6C/12T, Zen 4 AVX-512)
- **RAM:** 31.6 GB
- **Main LLM:** `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` via `llama-server` (`:8080`, `-fa on -ctk q8_0 -ctv q8_0 --fit on`, `ctx_size = 32768`)
- **System-1 Decider:** `Laya-Q8_0.gguf` (`428.6 MB`, CPU-only `-ngl 0 -cram 0 -t 6`, `:8082`, `/v1/systemone`, `0 MB VRAM`, `~456 MB RAM`, `0` generated output tokens)

Raw per-run JSON summaries for the local ablations and memory benchmark are archived alongside this file in `docs/results/`.

---

## 1. Local 5-Task Harbor-Formatted Ablation (`A0` → `A3`)

Tasks: `tb_01_auth_refresh_race`, `tb_02_noisy_build_rootcause`, `tb_03_port_migration_trap`, `tb_04_csv_cyrillic_parser`, `tb_05_git_bisect_regression`.

### Effect of freezing `Zone 1` inside each epoch

| Ablation | Pre-freeze KV Hit | Post-freeze KV Hit | Delta |
|---|---:|---:|---:|
| `A0` (baseline) | 83.70% | 83.70% | — |
| `A1` (+ log triage) | 87.16% | 87.16% | — |
| `A2` (+ Git/BM25 memory) | 74.04% | 86.47% | **+12.43 pp** |
| `A3` (+ Laya decider) | 80.88% | 87.51% | **+6.63 pp** |

### Full post-freeze metrics (`ablation_v2.json`)

| Ablation | Resolved | KV Hit | Median s | p95 s | Context Shifts | Tok/Resolved | Decider ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0` | 5/5 (100.0%) | 83.70% | 77.98 | 143.49 | 0 | 14,758 | — |
| `A1` | 5/5 (100.0%) | 87.16% | 72.60 | 104.09 | 0 | **10,933** (-25.9%) | — |
| `A2` | 5/5 (100.0%) | 86.47% | 74.29 | 122.64 | 0 | 13,388 | — |
| `A3` | 5/5 (100.0%) | **87.51%** | **70.73** | **94.21** (-34.3%) | 0 | 13,077 | 271.1 |

*Caveat:* `N = 5` deterministic tasks; all four configurations reach 100% pass rate, so this suite primarily measures KV-cache hit ratio, latency, and token efficiency rather than solve-rate separation.

---

## 2. Cross-Session Memory Stress Test (`mini-longmemeval-locomo-12`)

Built-in 12-question stress suite covering `knowledge-update`, `temporal-reasoning`, `multi-session`, and `abstention`, evaluated live against `Laya-Q8_0` (`memory_bench.json`).

| System | Overall | Fact-Update | Temporal | Multi-Session | Abstention F1 | Old-Fact Leak | Decider ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRecursiveSummary` | 2/12 (16.7%) | 0.0% | 0.0% | 66.7% | 0.000 | 75.0% | — |
| `A4_GitSleep_Laya` | **8/12 (66.7%)** | **75.0%** | 0.0% | 66.7% | **0.667** | **0.0%** | 227.3 |

*Known gap:* `temporal-reasoning` is currently `0.0%` for both systems and is the primary target for future memory-index improvements.

---

## 3. Official Terminal-Bench 2.1 via Harbor (`0.30.0`, Docker `-e docker -n 1`)

### Targeted 10-task slice (`harbor_slice_v2`, `A3`)

- **Pass rate:** `4/10` (`40.0%`) — `kv-store-grpc`, `nginx-request-logging`, `overfull-hbox`, `sqlite-db-truncate`.
- **Errors:** `2/10` (`adaptive-rejection-sampler`, `sam-cell-seg`).
- **Aggregate KV-cache hit ratio:** **`87.07%`** (`819,187` cached / `940,826` input tokens; `56,644` output tokens).
- **Long-task KV hit:** `90.26%` (`sqlite-db-truncate`, 10 steps) to `93.59%` (`overfull-hbox`, 30 steps).
- **Anomaly discovered:** `write-compressor` hit only `29.59%` KV cache due to a mid-run issue fixed before the 3-task recheck below.

### Post-fix 3-task recheck (`harbor_recheck_3`, `A3`)

After hardening Laya payload sizing and malformed tool-call JSON recovery:

- **Exceptions / errors:** **`0/3`** (down from `2` crashes).
- **Aggregate KV-cache hit ratio:** **`88.67%`** (`112,901` cached / `127,333` input tokens; `25,420` output tokens).
- **Per-task KV hit:** `adaptive-rejection-sampler` `83.29%` (8 steps, decider `242.0 ms`), `sam-cell-seg` `91.01%` (17 steps, decider `231.1 ms`), `write-compressor` `89.14%` (4 steps, up from `29.59%`).
- **Solve rate on recheck:** `0/3` (all three hit the `600s` wall-clock cap cleanly with no runtime exceptions).

### Partial full run #2 (`tbench_A3_20261229_223829`, stopped manually at `56/89`, `30 steps / 600s`)

- **Pass rate:** **`16/56` (`28.6%`)** — up ~3× vs. partial run #1 (`5/51 = 9.8%`).
  - Passed: `cancel-async-tasks`, `cobol-modernization`, `configure-git-webserver`, `extract-elf`, `hf-model-inference`, `kv-store-grpc`, `log-summary-date-ranges`, `nginx-request-logging`, `openssl-selfsigned-cert`, `overfull-hbox`, `pypi-server`, `regex-log`, `reshard-c4-data`, `sanitize-git-repo`, `sqlite-db-truncate`, `vulnerable-secret`.
- **Aggregate KV-cache hit ratio:** **`93.05%`** (`6,325,237` cached / `6,797,630` input tokens; `458,652` output tokens), `context_shifts = 0`, `zone0_immutable = True`.
- **Errors:** **`1/56`** (`password-recovery`: `HTTP 400` from `:8080`, down from `14` errors in run #1).
- **Failure breakdown (40 non-passing trials):** `19` hit the `600s` wall-clock cap (12k–19k output tokens in 5–22 steps), `16` hit the `30`-step cap (with `max_steps_per_epoch = 24`, leaving only 6 steps after rebase), `1` `HTTP 400`, and `4` short verifier failures. `StuckDetector` fired only `2` times across all 40 failures.
- **Post-run harness hardening (not yet re-benchmarked on TB 2.1):** raised unified default budgets (`max_steps_total = 60`, `wall_clock_timeout_s = 1200s`, `max_output_tokens = 2560` with 1-turn auto-bump to `4096` on truncation, `rebase_context_ratio = 0.65`), added `ContextOverflowError` rebase recovery, `Entropy Gate` (inline redaction + binary/lockfile/minified filtering, off in `A0`), startup `env_probe` (shared across `A0..A3`), and fixed `HarborEnvironmentExecutor._diff_fingerprint()` (`git diff` + recursive `find` hash). Verified by `42/42` pytest unit tests.

### Earlier partial full run #1 (`harbor_full`, interrupted at `51/89`, `30 steps / 600s`)

- **Resolved:** `5/51` (`9.8%`, `14` errors, dominated by transient Docker Hub TLS/EOF failures).
- **Aggregate KV-cache hit ratio:** `86.21%` (`1,741,177` cached / `2,019,731` input tokens; `124,548` output tokens).

*Caveat:* Full `89/89` Terminal-Bench 2.1 completion under the updated budgets (`60 steps / 1200s`) has not yet been run.
