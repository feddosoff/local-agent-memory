from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .entropy_gate import (
        GateResult,
        classify_noise_path,
        detect_noise_line,
        filter_high_entropy_line,
        filter_high_entropy_text,
        is_binary_bytes,
        shannon_entropy,
        strip_ansi,
    )
    from .local_tools import (
        LOCAL_TOOLS_SCHEMA,
        LocalWorkspaceExecutor,
        SandboxError,
        check_shell_denylist,
        resolve_in_workspace,
    )
    from .prompt_builder import PromptPacket, ThreeZonePromptBuilder
    from .stuck import StepObservation, StuckAssessment, StuckDetector
    from .triage import OutputTriager, TriagedOutput, normalize_error_signature

_EXPORTS: dict[str, tuple[str, str]] = {
    "GateResult": (".entropy_gate", "GateResult"),
    "LOCAL_TOOLS_SCHEMA": (".local_tools", "LOCAL_TOOLS_SCHEMA"),
    "LocalWorkspaceExecutor": (".local_tools", "LocalWorkspaceExecutor"),
    "OutputTriager": (".triage", "OutputTriager"),
    "PromptPacket": (".prompt_builder", "PromptPacket"),
    "SandboxError": (".local_tools", "SandboxError"),
    "StepObservation": (".stuck", "StepObservation"),
    "StuckAssessment": (".stuck", "StuckAssessment"),
    "StuckDetector": (".stuck", "StuckDetector"),
    "ThreeZonePromptBuilder": (".prompt_builder", "ThreeZonePromptBuilder"),
    "TriagedOutput": (".triage", "TriagedOutput"),
    "check_shell_denylist": (".local_tools", "check_shell_denylist"),
    "classify_noise_path": (".entropy_gate", "classify_noise_path"),
    "detect_noise_line": (".entropy_gate", "detect_noise_line"),
    "filter_high_entropy_line": (".entropy_gate", "filter_high_entropy_line"),
    "filter_high_entropy_text": (".entropy_gate", "filter_high_entropy_text"),
    "is_binary_bytes": (".entropy_gate", "is_binary_bytes"),
    "normalize_error_signature": (".triage", "normalize_error_signature"),
    "resolve_in_workspace": (".local_tools", "resolve_in_workspace"),
    "shannon_entropy": (".entropy_gate", "shannon_entropy"),
    "strip_ansi": (".entropy_gate", "strip_ansi"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = target
    val = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
