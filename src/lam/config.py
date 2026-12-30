from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import os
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
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeciderConfig:
    enabled: bool = True
    base_url: str = "http://127.0.0.1:8082"
    endpoint: str = "/v1/systemone"
    model_hf_repo: str = "ggml-org/Laya-GGUF"
    model_filename: str = "Laya-Q8_0.gguf"
    model_path: str = r"models\laya\Laya-Q8_0.gguf"
    threads: int = 6
    ctx_size: int = 4096
    state_max_chars: int = 4500
    timeout_s: float = 30.0
    # Generic prompt template formatted with {trigger}, {slug}, {kind}
    question_prompt_template: str = "Is this request about {trigger}?"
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
        return (
            self.decider.enabled
            and self.ablation in {
                AblationLevel.A3_DECIDER_FULL,
                AblationLevel.A4_SLEEP_MEMORY,
            }
        )

    @property
    def sleep_enabled(self) -> bool:
        return self.ablation == AblationLevel.A4_SLEEP_MEMORY


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {f.name: data[f.name] for f in cls.__dataclass_fields__.values() if f.name in data}
    return cls(**valid)


def apply_env_overrides(cfg: HarnessConfig, env: dict[str, str] | os._Environ[str] | None = None) -> HarnessConfig:
    """Apply runtime LAM_LLM_* / LAM_DECIDER_* / LAM_MAX_STEPS / LAM_TIMEOUT_S overrides.

    Allows swapping ANY OpenAI-compatible main LLM and ANY /v1/systemone decider without code edits.
    """
    src = os.environ if env is None else env

    def _get(key: str) -> str | None:
        v = src.get(key)
        return v.strip() if isinstance(v, str) and v.strip() != "" else None

    llm_changes: dict[str, Any] = {}
    if v := _get("LAM_LLM_URL"):
        llm_changes["base_url"] = v
        if not _get("LAM_LLM_SERVER_URL"):
            llm_changes["server_url"] = v.rstrip("/").removesuffix("/v1")
    if v := _get("LAM_LLM_SERVER_URL"):
        llm_changes["server_url"] = v.rstrip("/")
    if v := _get("LAM_LLM_API_KEY"):
        llm_changes["api_key"] = v
    if v := _get("LAM_LLM_MODEL"):
        llm_changes["model"] = v
    if v := _get("LAM_LLM_CTX_SIZE"):
        llm_changes["ctx_size"] = int(v)
    if v := _get("LAM_LLM_MAX_OUTPUT_TOKENS"):
        llm_changes["max_output_tokens"] = int(v)
    if v := _get("LAM_LLM_TEMPERATURE"):
        llm_changes["temperature"] = float(v)
    if v := _get("LAM_LLM_THINKING_POLICY"):
        llm_changes["thinking_policy"] = v

    dec_changes: dict[str, Any] = {}
    if v := _get("LAM_DECIDER_ENABLED"):
        dec_changes["enabled"] = v.lower() not in {"0", "false", "no", "off", "none"}
    if v := _get("LAM_DECIDER_URL"):
        dec_changes["base_url"] = v.rstrip("/")
    if v := _get("LAM_DECIDER_ENDPOINT"):
        dec_changes["endpoint"] = v
    if v := _get("LAM_DECIDER_MODEL_PATH"):
        dec_changes["model_path"] = v
    if v := _get("LAM_DECIDER_MODEL_FILE"):
        dec_changes["model_filename"] = v
    if v := _get("LAM_DECIDER_THRESHOLD"):
        dec_changes["route_threshold"] = float(v)
    if v := _get("LAM_DECIDER_STATE_MAX_CHARS"):
        dec_changes["state_max_chars"] = int(v)
    if v := _get("LAM_DECIDER_QUESTION_TEMPLATE"):
        dec_changes["question_prompt_template"] = v

    epoch_changes: dict[str, Any] = {}
    if v := _get("LAM_MAX_STEPS"):
        n = int(v)
        if n > 0:
            epoch_changes["max_steps_total"] = n
    if v := _get("LAM_TIMEOUT_S"):
        t = float(v)
        if t > 0:
            epoch_changes["wall_clock_timeout_s"] = t

    return replace(
        cfg,
        llm=replace(cfg.llm, **llm_changes) if llm_changes else cfg.llm,
        decider=replace(cfg.decider, **dec_changes) if dec_changes else cfg.decider,
        epoch=replace(cfg.epoch, **epoch_changes) if epoch_changes else cfg.epoch,
    )


def load_config(
    path: Path | str | None = None,
    ablation: AblationLevel = AblationLevel.A3_DECIDER_FULL,
    *,
    use_env: bool = True,
) -> HarnessConfig:
    if path is None:
        cfg = HarnessConfig(ablation=ablation)
        return apply_env_overrides(cfg) if use_env else cfg
    p = Path(path)
    with p.open("rb") as f:
        raw = tomllib.load(f)
    cfg = HarnessConfig(
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        decider=_merge_dataclass(DeciderConfig, raw.get("decider")),
        memory=_merge_dataclass(MemoryConfig, raw.get("memory")),
        triage=_merge_dataclass(TriageConfig, raw.get("triage")),
        epoch=_merge_dataclass(EpochConfig, raw.get("epoch")),
        stuck=_merge_dataclass(StuckConfig, raw.get("stuck")),
        ablation=ablation,
    )
    return apply_env_overrides(cfg) if use_env else cfg


def estimate_tokens(text: str) -> int:
    """Conservative tokenizer-agnostic estimate (accounts for Cyrillic ~2 chars/token, Latin ~3.5 chars/token)."""
    if not text:
        return 0
    cyrillic = sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")
    other = len(text) - cyrillic
    return max(1, int(cyrillic / 2.0 + other / 3.5 + 0.999))
