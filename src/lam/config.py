from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import tomllib
from typing import Any


class AblationLevel(str, Enum):
    """Canonical ablation ladder for objective evaluation."""

    A0_BASELINE = "A0"          # Bare local LLM + tool loop
    A1_TRIAGE = "A1"            # + Deterministic stdout/stderr triage + disk dump
    A2_STATE_BM25 = "A2"        # + 3-zone KV prompt + Epoch Rebasing + Git/FTS5 BM25 + deterministic stuck
    A3_DECIDER_FULL = "A3"      # + System-1 /v1/systemone decider (routing, triage scoring, hybrid stuck)
    A4_SLEEP_MEMORY = "A4"      # + Offline Sleep Phase (GBNF extraction + Decider NLI + Golden Gate)


@dataclass(frozen=True)
class RuntimeConfig:
    llama_server_bin: str = r"C:\ai\agent-env\bin\current\llama-server.exe"
    agent_env_root: str = r"C:\ai\agent-env"
    strict_local: bool = True


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    server_url: str = "http://127.0.0.1:8080"
    api_key: str = "none"
    model: str = "qwen4-35b-a3b-uncensored-q4km"
    fallback_model: str = "local"
    ctx_size: int = 32768
    max_output_tokens: int = 2560
    temperature: float = 0.1
    timeout_s: float = 300.0
    thinking_policy: str = "keep_within_epoch"
    slot_save_dir: str = r"C:\ai\kv-slots"


@dataclass(frozen=True)
class DeciderConfig:
    base_url: str = "http://127.0.0.1:8082"
    endpoint: str = "/v1/systemone"
    model_hf_repo: str = "ggml-org/Laya-GGUF"
    model_filename: str = "Laya-Q8_0.gguf"
    model_path: str = r"models\laya\Laya-Q8_0.gguf"
    threads: int = 6
    ctx_size: int = 4096
    timeout_s: float = 30.0
    route_threshold: float = 0.55
    tentative_penalty: float = 0.10
    max_injected_nodes: int = 4
    max_injected_tokens: int = 1200
    max_candidates: int = 60


@dataclass(frozen=True)
class MemoryConfig:
    index_max_tokens: int = 1500
    node_min_tokens: int = 20
    node_max_tokens: int = 400
    tentative_confirmations_required: int = 2
    tentative_gc_unused_runs: int = 10
    tentative_gc_misleading_limit: int = 2


@dataclass(frozen=True)
class TriageConfig:
    passthrough_max_tokens: int = 500
    triaged_max_tokens: int = 800
    chunk_score_threshold: float = 0.50
    entropy_gate_enabled: bool = True
    minified_min_chars: int = 600
    blob_entropy_threshold: float = 4.7
    hex_entropy_threshold: float = 3.3


@dataclass(frozen=True)
class EpochConfig:
    rebase_context_ratio: float = 0.65
    max_steps_per_epoch: int = 24
    max_steps_total: int = 60
    wall_clock_timeout_s: float = 1200.0


@dataclass(frozen=True)
class StuckConfig:
    repeat_error_threshold: int = 2
    no_diff_steps_threshold: int = 3
    decider_check_every_steps: int = 3
    max_rebases_before_stop: int = 3


@dataclass(frozen=True)
class HarnessConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    decider: DeciderConfig = field(default_factory=DeciderConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    triage: TriageConfig = field(default_factory=TriageConfig)
    epoch: EpochConfig = field(default_factory=EpochConfig)
    stuck: StuckConfig = field(default_factory=StuckConfig)
    ablation: AblationLevel = AblationLevel.A3_DECIDER_FULL

    @property
    def triage_enabled(self) -> bool:
        return self.ablation != AblationLevel.A0_BASELINE

    @property
    def memory_and_epoch_enabled(self) -> bool:
        return self.ablation in {
            AblationLevel.A2_STATE_BM25,
            AblationLevel.A3_DECIDER_FULL,
            AblationLevel.A4_SLEEP_MEMORY,
        }

    @property
    def decider_enabled(self) -> bool:
        return self.ablation in {
            AblationLevel.A3_DECIDER_FULL,
            AblationLevel.A4_SLEEP_MEMORY,
        }

    @property
    def sleep_enabled(self) -> bool:
        return self.ablation == AblationLevel.A4_SLEEP_MEMORY


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {f.name: data[f.name] for f in cls.__dataclass_fields__.values() if f.name in data}
    return cls(**valid)


def load_config(
    path: Path | str | None = None,
    ablation: AblationLevel = AblationLevel.A3_DECIDER_FULL,
) -> HarnessConfig:
    if path is None:
        return HarnessConfig(ablation=ablation)
    p = Path(path)
    with p.open("rb") as f:
        raw = tomllib.load(f)
    return HarnessConfig(
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        decider=_merge_dataclass(DeciderConfig, raw.get("decider")),
        memory=_merge_dataclass(MemoryConfig, raw.get("memory")),
        triage=_merge_dataclass(TriageConfig, raw.get("triage")),
        epoch=_merge_dataclass(EpochConfig, raw.get("epoch")),
        stuck=_merge_dataclass(StuckConfig, raw.get("stuck")),
        ablation=ablation,
    )


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-agnostic estimate (accounts for Cyrillic ~2 chars/token, Latin ~3.5 chars/token)."""
    if not text:
        return 0
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    other = len(text) - cyrillic
    return max(1, int(cyrillic / 2.0 + other / 3.5 + 0.999))
