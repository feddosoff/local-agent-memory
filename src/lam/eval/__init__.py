from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ablations import AblationRunner, AblationSummary, AblationTaskSpec
    from .harbor_adapter import DockerSandboxExecutor, HarborAgentAdapter, HarborEvalResult, HarborTaskSpec
    from .local_tbench_suite import materialize_local_tbench_suite, seed_suite_memory
    from .memory_bench import (
        MemoryBenchComparison,
        MemoryEvalDataset,
        MemoryEvalQuestion,
        MemorySessionTurn,
        build_builtin_memory_benchmark,
        load_locomo_json,
        load_longmemeval_json,
        run_memory_benchmark,
    )
    from .metrics import RunMetrics, aggregate_metrics

_EXPORTS: dict[str, tuple[str, str]] = {
    "AblationRunner": (".ablations", "AblationRunner"),
    "AblationSummary": (".ablations", "AblationSummary"),
    "AblationTaskSpec": (".ablations", "AblationTaskSpec"),
    "DockerSandboxExecutor": (".harbor_adapter", "DockerSandboxExecutor"),
    "HarborAgentAdapter": (".harbor_adapter", "HarborAgentAdapter"),
    "HarborEvalResult": (".harbor_adapter", "HarborEvalResult"),
    "HarborTaskSpec": (".harbor_adapter", "HarborTaskSpec"),
    "MemoryBenchComparison": (".memory_bench", "MemoryBenchComparison"),
    "MemoryEvalDataset": (".memory_bench", "MemoryEvalDataset"),
    "MemoryEvalQuestion": (".memory_bench", "MemoryEvalQuestion"),
    "MemorySessionTurn": (".memory_bench", "MemorySessionTurn"),
    "RunMetrics": (".metrics", "RunMetrics"),
    "aggregate_metrics": (".metrics", "aggregate_metrics"),
    "build_builtin_memory_benchmark": (".memory_bench", "build_builtin_memory_benchmark"),
    "load_locomo_json": (".memory_bench", "load_locomo_json"),
    "load_longmemeval_json": (".memory_bench", "load_longmemeval_json"),
    "materialize_local_tbench_suite": (".local_tbench_suite", "materialize_local_tbench_suite"),
    "run_memory_benchmark": (".memory_bench", "run_memory_benchmark"),
    "seed_suite_memory": (".local_tbench_suite", "seed_suite_memory"),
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
