from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

from lam.clients.decider import DeciderQuestion, QuestionType, SystemOneDeciderClient
from lam.clients.llm import LLMClient
from lam.config import AblationLevel, load_config
from lam.eval.ablations import AblationSummary
from lam.eval.harbor_adapter import HarborAgentAdapter
from lam.eval.local_tbench_suite import materialize_local_tbench_suite, seed_suite_memory
from lam.eval.memory_bench import (
    build_builtin_memory_benchmark,
    load_locomo_json,
    load_longmemeval_json,
    run_memory_benchmark,
)
from lam.eval.metrics import RunMetrics, aggregate_metrics
from lam.memory.store import GitMemoryStore
from lam.runtime.harness import CompoundAgentHarness
from lam.runtime.local_tools import LOCAL_TOOLS_SCHEMA, LocalWorkspaceExecutor


def cmd_doctor(config_path: Path) -> int:
    cfg = load_config(config_path)
    llm = LLMClient(cfg.llm)
    dec = SystemOneDeciderClient(cfg.decider)
    try:
        llm_ok = llm.health()
        dec_ok = dec.health()
        print(f"[doctor] Main LLM ({cfg.llm.server_url}): {'OK' if llm_ok else 'OFFLINE'}")
        if llm_ok:
            print(f"[doctor]   active model: {llm.resolve_model()}")
        print(f"[doctor] Decider ({dec.active_model_name} @ {cfg.decider.base_url}): {'OK' if dec_ok else 'OFFLINE'}")
        if dec_ok:
            res = dec.decide(
                state={
                    "task_goal": "Fix 401 token race condition in auth middleware",
                    "step_context": "pytest failed with 401 Unauthorized on concurrent refresh",
                },
                questions={
                    "mem_auth_race": DeciderQuestion(
                        type=QuestionType.NOUL,
                        instructions="Is memory note 'auth-refresh-race' (refresh token race condition) relevant to this step?",
                    ),
                    "mem_css_theme": DeciderQuestion(
                        type=QuestionType.NOUL,
                        instructions="Is memory note 'dark-mode-css' (CSS color variables) relevant to this step?",
                    ),
                    "progress_state": DeciderQuestion(
                        type=QuestionType.CHOICE,
                        instructions="Classify the agent progress state.",
                        criteria={
                            "progressing": "Making progress with new information",
                            "spinning": "Repeating failed commands without progress",
                        },
                    ),
                },
            )
            print(f"[doctor]   /v1/systemone latency: {res.elapsed_ms:.1f} ms")
            for qid, ans in res.answers.items():
                print(
                    f"[doctor]   {qid}: noul={ans.noul} choice={ans.choice} "
                    f"score={ans.score} probs={ans.probabilities}"
                )
        return 0 if dec_ok else 1
    finally:
        llm.close()
        dec.close()


def cmd_run(args: argparse.Namespace) -> int:
    level = AblationLevel(args.ablation)
    cfg = load_config(args.config, ablation=level)
    if args.max_steps is not None:
        cfg = replace(cfg, epoch=replace(cfg.epoch, max_steps_total=args.max_steps))

    ws = Path(args.workspace or os.environ.get("LAM_CWD") or ".").resolve()
    mem_dir = Path(args.memory).resolve() if args.memory else (ws / ".lam_memory")
    logs_dir = Path(args.logs).resolve() if args.logs else (ws / ".lam_logs")

    llm = LLMClient(cfg.llm)
    dec = SystemOneDeciderClient(cfg.decider) if cfg.decider_enabled else None
    try:
        if not llm.health():
            print(f"[run] ERROR: Qwen4 server is offline at {cfg.llm.server_url}. Start it with scripts\\start_main.ps1")
            return 2
        if dec is not None and not dec.health():
            print(f"[run] WARN: Laya decider offline at {cfg.decider.base_url}; falling back to BM25/deterministic mode")
            dec = None

        store = GitMemoryStore(mem_dir, config=cfg.memory)
        executor = LocalWorkspaceExecutor(
            workspace=ws,
            python_exe=sys.executable,
            entropy_gate_enabled=cfg.triage_enabled,
            triage_config=cfg.triage,
        )
        harness = CompoundAgentHarness(
            config=cfg,
            llm=llm,
            store=store,
            logs_root=logs_dir,
            decider=dec,
            tools_schema=LOCAL_TOOLS_SCHEMA,
        )
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
        res = harness.run_task(
            task_id=args.task_id,
            run_id=run_id,
            goal=args.goal,
            executor=executor,
        )
        zone0_stable = len(set(res.zone0_digests)) <= 1
        print("\n=== FINAL ANSWER ===")
        print(res.final_answer or "(no final message)")
        print("\n=== RUN TELEMETRY ===")
        print(
            f"ablation={res.metrics.ablation} steps={res.metrics.steps} epochs={res.metrics.epochs} "
            f"rebases={res.metrics.rebases} stuck={res.metrics.stuck_events} "
            f"wall={res.metrics.wall_clock_s:.2f}s"
        )
        print(
            f"prompt_tokens={res.metrics.prompt_tokens} cached_tokens={res.metrics.cached_tokens} "
            f"kv_hit={res.metrics.kv_cache_hit_ratio:.2%} completion_tokens={res.metrics.completion_tokens} "
            f"zone0_immutable={zone0_stable} decider_avg={res.metrics.decider_ms_per_call:.1f}ms"
        )
        return 0
    finally:
        llm.close()
        if dec is not None:
            dec.close()


def cmd_bench_local(args: argparse.Namespace) -> int:
    base_cfg = load_config(args.config)
    if args.max_steps is not None:
        base_cfg = replace(base_cfg, epoch=replace(base_cfg.epoch, max_steps_total=args.max_steps))

    levels = [AblationLevel(x.strip()) for x in args.levels.split(",") if x.strip()]
    out_dir = Path(args.out).resolve()
    suite_dir = out_dir / "suite"
    specs = materialize_local_tbench_suite(suite_dir)
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        specs = [s for s in specs if s.task_id in wanted]
    if not specs:
        print("[bench-local] No matching tasks selected.")
        return 1

    llm = LLMClient(base_cfg.llm)
    dec = SystemOneDeciderClient(base_cfg.decider)
    try:
        if not llm.health():
            print(f"[bench-local] ERROR: Qwen4 server is offline at {base_cfg.llm.server_url}")
            return 2
        dec_ok = dec.health()
        print(f"[bench-local] Running {len(specs)} Harbor-formatted local CPU tasks across {[l.value for l in levels]} (decider={'OK' if dec_ok else 'OFFLINE'})")

        rows = []
        all_runs: list[RunMetrics] = []
        for level in levels:
            cfg = replace(base_cfg, ablation=level)
            store = GitMemoryStore(out_dir / f"mem_{level.value}", config=cfg.memory)
            seed_suite_memory(store)
            adapter = HarborAgentAdapter(
                config=cfg,
                llm=llm,
                store=store,
                logs_root=out_dir / "logs" / level.value,
                decider=dec if (cfg.decider_enabled and dec_ok) else None,
                python_exe=sys.executable,
            )
            lvl_runs: list[RunMetrics] = []
            for spec in specs:
                ev = adapter.run_local_task(spec, work_root=out_dir / "runs")
                print(
                    f"  [{level.value}] {spec.task_id}: passed={ev.passed} steps={ev.metrics.steps} "
                    f"kv_hit={ev.metrics.kv_cache_hit_ratio:.2%} wall={ev.metrics.wall_clock_s:.1f}s "
                    f"decider={ev.metrics.decider_ms_per_call:.1f}ms"
                )
                lvl_runs.append(ev.metrics)
                all_runs.append(ev.metrics)
            rows.append(aggregate_metrics(level.value, lvl_runs))

        summary = AblationSummary(rows=rows, per_run=all_runs)
        md_path, json_path = summary.save(out_dir)
        print("\n" + summary.to_markdown())
        print(f"\n[bench-local] Saved: {md_path} and {json_path}")
        return 0
    finally:
        llm.close()
        dec.close()


def cmd_bench_memory(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out_dir = Path(args.out).resolve()

    if args.dataset_json:
        if args.format == "longmemeval":
            ds_list = load_longmemeval_json(args.dataset_json, max_items=args.max_items)
        else:
            ds_list = load_locomo_json(args.dataset_json, max_conversations=args.max_items)
        dataset = ds_list[0]
    else:
        dataset = build_builtin_memory_benchmark()

    dec = None if args.no_decider else SystemOneDeciderClient(cfg.decider)
    try:
        if dec is not None and not dec.health():
            print(f"[bench-memory] WARN: Laya decider offline at {cfg.decider.base_url}; running BM25 fallback")
            dec = None
        comp = run_memory_benchmark(
            dataset,
            work_dir=out_dir / "work",
            decider=dec,
            decider_config=replace(cfg.decider, tentative_penalty=0.0),
        )
        md_path, json_path = comp.save(out_dir)
        print(comp.to_markdown())
        print(f"\n[bench-memory] Saved: {md_path} and {json_path}")
        return 0
    finally:
        if dec is not None:
            dec.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lam", description="Local Agent Memory CLI")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "config.toml",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Qwen4 (:8080) and Laya /v1/systemone (:8082) live health + latency")

    p_run = sub.add_parser("run", help="Run a real task in a local workspace with Qwen4 + Laya")
    p_run.add_argument("--goal", required=True, help="Task goal / instruction")
    p_run.add_argument("--workspace", default="", help="Workspace directory (default: current dir)")
    p_run.add_argument("--memory", default="", help="Git memory repo path (default: <workspace>/.lam_memory)")
    p_run.add_argument("--logs", default="", help="Raw tool log archive path (default: <workspace>/.lam_logs)")
    p_run.add_argument("--ablation", default="A3", choices=["A0", "A1", "A2", "A3", "A4"])
    p_run.add_argument("--task-id", default="local_task")
    p_run.add_argument("--max-steps", type=int, default=None)

    p_bl = sub.add_parser("bench-local", help="Run 5-task Harbor-formatted local CPU suite across A0..A3")
    p_bl.add_argument("--levels", default="A0,A1,A2,A3", help="Comma-separated ablation levels")
    p_bl.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs")
    p_bl.add_argument("--out", default="results/tbench_local")
    p_bl.add_argument("--max-steps", type=int, default=12)

    p_bm = sub.add_parser("bench-memory", help="Run LongMemEval/LoCoMo cross-session memory benchmark (A4 vs Naive)")
    p_bm.add_argument("--out", default="results/memory_bench")
    p_bm.add_argument("--no-decider", action="store_true", help="Evaluate BM25 without Laya /v1/systemone")
    p_bm.add_argument("--dataset-json", default="", help="Optional external LongMemEval or LoCoMo JSON file")
    p_bm.add_argument("--format", default="longmemeval", choices=["longmemeval", "locomo"])
    p_bm.add_argument("--max-items", type=int, default=5)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args.config)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "bench-local":
        return cmd_bench_local(args)
    if args.command == "bench-memory":
        return cmd_bench_memory(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
