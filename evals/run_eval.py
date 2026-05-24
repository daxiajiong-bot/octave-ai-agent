"""Run Octave AI Agent evaluation experiments.

The runner measures:
- code generation success rate
- execution success rate
- automatic repair success rate
- RAG enabled versus disabled lift
- cloud versus local model latency

Example:
    python evals/run_eval.py --models qwen3.5-plus phi3:mini --limit 30
    python evals/run_eval.py --models qwen3.5-plus --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import pathlib
import statistics
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

@dataclass
class EvalRecord:
    task_id: str
    category: str
    difficulty: str
    model: str
    backend: str
    rag_enabled: bool
    dry_run: bool
    generation_success: bool
    syntax_success: bool
    execution_success: bool
    auto_fix_attempted: bool
    auto_fix_success: bool
    final_success: bool
    generation_seconds: float
    validation_seconds: float
    execution_seconds: float
    total_seconds: float
    code_chars: int
    syntax_issue_count: int
    error: str


def load_tasks(path: pathlib.Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data.get("tasks", [])
    if limit is not None:
        tasks = tasks[:limit]
    return tasks


def looks_like_code(text: str) -> bool:
    markers = ("=", "function ", "end", "for ", "while ", "if ", "plot", "disp", "fprintf")
    return bool(text and any(marker in text for marker in markers))


def backend_name(model: str) -> str:
    local_names = {"llama3.2:3b", "llama3.2:1b", "mistral:7b"}
    return "local" if ":" in model or model in local_names else "cloud"


def run_task(
    task: Dict[str, Any],
    model: str,
    rag_enabled: bool,
    octave_startup: bool,
    dry_run: bool,
    base_url: Optional[str] = None,
    rag_case_store: Optional[str] = None,
    rag_read_only: bool = False,
    disable_local_templates: bool = False,
) -> EvalRecord:
    start_total = time.perf_counter()
    generation_seconds = 0.0
    validation_seconds = 0.0
    execution_seconds = 0.0
    code = ""
    syntax_issues: List[str] = []
    generation_success = False
    syntax_success = False
    execution_success = False
    final_execution_success = False
    auto_fix_attempted = False
    auto_fix_success = False
    error = ""

    if dry_run:
        prompt = task["prompt"]
        generation_seconds = 0.001
        validation_seconds = 0.001
        execution_seconds = 0.001
        code = f"% dry run for {task['id']}\ndisp('{prompt[:40]}');"
        generation_success = True
        syntax_success = True
        execution_success = True
        return EvalRecord(
            task_id=task["id"],
            category=task["category"],
            difficulty=task["difficulty"],
            model=model,
            backend=backend_name(model),
            rag_enabled=rag_enabled,
            dry_run=True,
            generation_success=generation_success,
            syntax_success=syntax_success,
            execution_success=execution_success,
            auto_fix_attempted=False,
            auto_fix_success=False,
            final_success=True,
            generation_seconds=generation_seconds,
            validation_seconds=validation_seconds,
            execution_seconds=execution_seconds,
            total_seconds=time.perf_counter() - start_total,
            code_chars=len(code),
            syntax_issue_count=0,
            error="",
        )

    from src.octagent import OctaveAIAgent

    agent: Optional[OctaveAIAgent] = None
    try:
        agent = OctaveAIAgent(
            octave_startup=octave_startup,
            model=model,
            base_url=base_url,
            enable_rag=rag_enabled,
            rag_case_store_path=rag_case_store,
            rag_read_only=rag_read_only,
            disable_local_templates=disable_local_templates,
        )

        t0 = time.perf_counter()
        code = agent.generate_octave_code(task["prompt"])
        generation_seconds = time.perf_counter() - t0
        generation_success = looks_like_code(code) and not code.startswith("% Error generating")

        t0 = time.perf_counter()
        syntax_issues = agent.validate_syntax() if octave_startup else []
        validation_seconds = time.perf_counter() - t0
        syntax_success = not syntax_issues

        if syntax_issues:
            auto_fix_attempted = True
            agent.fix_code_with_llm(syntax_issues)

        if octave_startup:
            t0 = time.perf_counter()
            agent.execute_simulation(auto_fix=False)
            execution_seconds = time.perf_counter() - t0
            execution_success = bool(agent.simulation_results.get("success"))
            final_execution_success = execution_success

            if not execution_success:
                auto_fix_attempted = True
                runtime_error = str(agent.simulation_results.get("error") or "execution failed")
                t0 = time.perf_counter()
                agent._fix_and_retry(runtime_error)
                execution_seconds += time.perf_counter() - t0
                final_execution_success = bool(agent.simulation_results.get("success"))
                auto_fix_success = final_execution_success

            if auto_fix_attempted and execution_success:
                auto_fix_success = True

            if not final_execution_success:
                error = str(agent.simulation_results.get("error") or "execution failed")
        else:
            syntax_success = True
            final_execution_success = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if agent and hasattr(agent, "octave"):
            try:
                agent.octave.shutdown()
            except Exception:
                pass

    total_seconds = time.perf_counter() - start_total
    final_success = generation_success and final_execution_success
    return EvalRecord(
        task_id=task["id"],
        category=task["category"],
        difficulty=task["difficulty"],
        model=model,
        backend=backend_name(model),
        rag_enabled=rag_enabled,
        dry_run=False,
        generation_success=generation_success,
        syntax_success=syntax_success,
        execution_success=execution_success,
        auto_fix_attempted=auto_fix_attempted,
        auto_fix_success=auto_fix_success,
        final_success=final_success,
        generation_seconds=generation_seconds,
        validation_seconds=validation_seconds,
        execution_seconds=execution_seconds,
        total_seconds=total_seconds,
        code_chars=len(code or ""),
        syntax_issue_count=len(syntax_issues),
        error=error[:500],
    )


def _run_task_worker(
    queue: mp.Queue,
    task: Dict[str, Any],
    model: str,
    rag_enabled: bool,
    octave_startup: bool,
    dry_run: bool,
    base_url: Optional[str],
    rag_case_store: Optional[str],
    rag_read_only: bool,
    disable_local_templates: bool,
) -> None:
    try:
        queue.put(
            run_task(
                task,
                model,
                rag_enabled,
                octave_startup,
                dry_run,
                base_url=base_url,
                rag_case_store=rag_case_store,
                rag_read_only=rag_read_only,
                disable_local_templates=disable_local_templates,
            )
        )
    except Exception as exc:
        queue.put(exc)


def run_task_with_timeout(
    task: Dict[str, Any],
    model: str,
    rag_enabled: bool,
    octave_startup: bool,
    dry_run: bool,
    timeout_seconds: Optional[int],
    base_url: Optional[str] = None,
    rag_case_store: Optional[str] = None,
    rag_read_only: bool = False,
    disable_local_templates: bool = False,
) -> EvalRecord:
    if not timeout_seconds or dry_run:
        return run_task(
            task,
            model,
            rag_enabled,
            octave_startup,
            dry_run,
            base_url=base_url,
            rag_case_store=rag_case_store,
            rag_read_only=rag_read_only,
            disable_local_templates=disable_local_templates,
        )

    queue: mp.Queue = mp.Queue(maxsize=1)
    process = mp.Process(
        target=_run_task_worker,
        args=(
            queue,
            task,
            model,
            rag_enabled,
            octave_startup,
            dry_run,
            base_url,
            rag_case_store,
            rag_read_only,
            disable_local_templates,
        ),
    )
    started = time.perf_counter()
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(10)
        elapsed = time.perf_counter() - started
        return EvalRecord(
            task_id=task["id"],
            category=task["category"],
            difficulty=task["difficulty"],
            model=model,
            backend=backend_name(model),
            rag_enabled=rag_enabled,
            dry_run=False,
            generation_success=False,
            syntax_success=False,
            execution_success=False,
            auto_fix_attempted=False,
            auto_fix_success=False,
            final_success=False,
            generation_seconds=0.0,
            validation_seconds=0.0,
            execution_seconds=0.0,
            total_seconds=elapsed,
            code_chars=0,
            syntax_issue_count=0,
            error=f"task timeout after {timeout_seconds}s",
        )

    if queue.empty():
        elapsed = time.perf_counter() - started
        return EvalRecord(
            task_id=task["id"],
            category=task["category"],
            difficulty=task["difficulty"],
            model=model,
            backend=backend_name(model),
            rag_enabled=rag_enabled,
            dry_run=False,
            generation_success=False,
            syntax_success=False,
            execution_success=False,
            auto_fix_attempted=False,
            auto_fix_success=False,
            final_success=False,
            generation_seconds=0.0,
            validation_seconds=0.0,
            execution_seconds=0.0,
            total_seconds=elapsed,
            code_chars=0,
            syntax_issue_count=0,
            error=f"worker exited with code {process.exitcode}",
        )

    result = queue.get()
    if isinstance(result, Exception):
        raise result
    return result


def rate(records: Iterable[EvalRecord], attr: str) -> float:
    rows = list(records)
    if not rows:
        return 0.0
    return sum(1 for row in rows if getattr(row, attr)) / len(rows)


def mean(records: Iterable[EvalRecord], attr: str) -> float:
    values = [getattr(row, attr) for row in records]
    return statistics.mean(values) if values else 0.0


def failure_reason(record: EvalRecord) -> str:
    if record.final_success:
        return "success"

    error = (record.error or "").lower()
    if "timeout" in error:
        return "timeout"
    if not record.generation_success:
        return "generation_failed"
    if not record.syntax_success or record.syntax_issue_count > 0:
        return "syntax_failed"
    if record.auto_fix_attempted and not record.auto_fix_success:
        return "repair_failed"
    if not record.execution_success:
        return "execution_failed"
    return "unknown_failed"


def group_summary(records: List[EvalRecord], attr: str) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for value in sorted({getattr(row, attr) for row in records}):
        rows = [row for row in records if getattr(row, attr) == value]
        grouped[value] = {
            "runs": len(rows),
            "generation_success_rate": round(rate(rows, "generation_success"), 4),
            "syntax_success_rate": round(rate(rows, "syntax_success"), 4),
            "execution_success_rate": round(rate(rows, "execution_success"), 4),
            "final_success_rate": round(rate(rows, "final_success"), 4),
            "mean_total_seconds": round(mean(rows, "total_seconds"), 3),
        }
    return grouped


def example_records(records: List[EvalRecord], success: bool, limit: int = 3) -> List[Dict[str, Any]]:
    rows = [row for row in records if row.final_success == success]
    rows = sorted(rows, key=lambda row: row.total_seconds)
    examples = []
    for row in rows[:limit]:
        examples.append(
            {
                "task_id": row.task_id,
                "category": row.category,
                "difficulty": row.difficulty,
                "model": row.model,
                "rag_enabled": row.rag_enabled,
                "total_seconds": round(row.total_seconds, 3),
                "failure_reason": failure_reason(row),
                "error": row.error,
            }
        )
    return examples


def summarize(records: List[EvalRecord]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "total_runs": len(records),
        "generation_success_rate": round(rate(records, "generation_success"), 4),
        "syntax_success_rate": round(rate(records, "syntax_success"), 4),
        "execution_success_rate": round(rate(records, "execution_success"), 4),
        "final_success_rate": round(rate(records, "final_success"), 4),
        "auto_fix_attempts": sum(1 for row in records if row.auto_fix_attempted),
        "auto_fix_success_rate": round(
            rate([row for row in records if row.auto_fix_attempted], "auto_fix_success"),
            4,
        ),
        "mean_total_seconds": round(mean(records, "total_seconds"), 3),
        "by_model": {},
        "rag_lift": {},
        "backend_latency": {},
        "by_category": group_summary(records, "category"),
        "by_difficulty": group_summary(records, "difficulty"),
        "failure_distribution": dict(
            Counter(failure_reason(row) for row in records if not row.final_success)
        ),
        "example_successes": example_records(records, success=True),
        "example_failures": example_records(records, success=False),
    }

    for model in sorted({row.model for row in records}):
        rows = [row for row in records if row.model == model]
        summary["by_model"][model] = {
            "runs": len(rows),
            "backend": rows[0].backend if rows else "unknown",
            "generation_success_rate": round(rate(rows, "generation_success"), 4),
            "execution_success_rate": round(rate(rows, "execution_success"), 4),
            "final_success_rate": round(rate(rows, "final_success"), 4),
            "mean_total_seconds": round(mean(rows, "total_seconds"), 3),
        }

    for model in sorted({row.model for row in records}):
        no_rag = [row for row in records if row.model == model and not row.rag_enabled]
        yes_rag = [row for row in records if row.model == model and row.rag_enabled]
        if no_rag and yes_rag:
            before = rate(no_rag, "final_success")
            after = rate(yes_rag, "final_success")
            summary["rag_lift"][model] = {
                "before_final_success_rate": round(before, 4),
                "after_final_success_rate": round(after, 4),
                "absolute_lift": round(after - before, 4),
                "relative_lift": round((after - before) / before, 4) if before else None,
            }

    for backend in sorted({row.backend for row in records}):
        rows = [row for row in records if row.backend == backend]
        summary["backend_latency"][backend] = {
            "runs": len(rows),
            "mean_generation_seconds": round(mean(rows, "generation_seconds"), 3),
            "mean_execution_seconds": round(mean(rows, "execution_seconds"), 3),
            "mean_total_seconds": round(mean(rows, "total_seconds"), 3),
        }

    return summary


def write_outputs(records: List[EvalRecord], summary: Dict[str, Any], out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    json_path = out_dir / "records.json"
    csv_path = out_dir / "records.csv"
    summary_path = out_dir / "summary.json"
    md_path = out_dir / "summary.md"

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_lines = [
        "# Octave AI Agent Evaluation Summary",
        "",
        f"- Total runs: {summary['total_runs']}",
        f"- Code generation success rate: {summary['generation_success_rate']:.2%}",
        f"- Syntax success rate: {summary['syntax_success_rate']:.2%}",
        f"- Execution success rate: {summary['execution_success_rate']:.2%}",
        f"- Final success rate: {summary['final_success_rate']:.2%}",
        f"- Auto-fix attempts: {summary['auto_fix_attempts']}",
        f"- Auto-fix success rate: {summary['auto_fix_success_rate']:.2%}",
        f"- Mean total seconds: {summary['mean_total_seconds']}",
        "",
        "## By Model",
        "",
        "| Model | Backend | Runs | Gen Success | Exec Success | Final Success | Mean Total Seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, data in summary["by_model"].items():
        md_lines.append(
            f"| {model} | {data['backend']} | {data['runs']} | "
            f"{data['generation_success_rate']:.2%} | {data['execution_success_rate']:.2%} | "
            f"{data['final_success_rate']:.2%} | {data['mean_total_seconds']} |"
        )

    if summary["rag_lift"]:
        md_lines.extend([
            "",
            "## RAG Lift",
            "",
            "| Model | Before | After | Absolute Lift | Relative Lift |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for model, data in summary["rag_lift"].items():
            relative = data["relative_lift"]
            relative_text = "n/a" if relative is None else f"{relative:.2%}"
            md_lines.append(
                f"| {model} | {data['before_final_success_rate']:.2%} | "
                f"{data['after_final_success_rate']:.2%} | {data['absolute_lift']:.2%} | "
                f"{relative_text} |"
            )

    if summary["backend_latency"]:
        md_lines.extend([
            "",
            "## Backend Latency",
            "",
            "| Backend | Runs | Mean Gen Seconds | Mean Exec Seconds | Mean Total Seconds |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for backend, data in summary["backend_latency"].items():
            md_lines.append(
                f"| {backend} | {data['runs']} | {data['mean_generation_seconds']} | "
                f"{data['mean_execution_seconds']} | {data['mean_total_seconds']} |"
            )

    if summary["by_category"]:
        md_lines.extend([
            "",
            "## By Task Category",
            "",
            "| Category | Runs | Gen Success | Syntax Success | Exec Success | Final Success | Mean Seconds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for category, data in summary["by_category"].items():
            md_lines.append(
                f"| {category} | {data['runs']} | {data['generation_success_rate']:.2%} | "
                f"{data['syntax_success_rate']:.2%} | {data['execution_success_rate']:.2%} | "
                f"{data['final_success_rate']:.2%} | {data['mean_total_seconds']} |"
            )

    if summary["by_difficulty"]:
        md_lines.extend([
            "",
            "## By Difficulty",
            "",
            "| Difficulty | Runs | Gen Success | Syntax Success | Exec Success | Final Success | Mean Seconds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for difficulty, data in summary["by_difficulty"].items():
            md_lines.append(
                f"| {difficulty} | {data['runs']} | {data['generation_success_rate']:.2%} | "
                f"{data['syntax_success_rate']:.2%} | {data['execution_success_rate']:.2%} | "
                f"{data['final_success_rate']:.2%} | {data['mean_total_seconds']} |"
            )

    if summary["failure_distribution"]:
        md_lines.extend([
            "",
            "## Failure Distribution",
            "",
            "| Reason | Count |",
            "| --- | ---: |",
        ])
        for reason, count in sorted(summary["failure_distribution"].items()):
            md_lines.append(f"| {reason} | {count} |")

    if summary["example_successes"]:
        md_lines.extend([
            "",
            "## Example Successes",
            "",
            "| Task | Category | Model | RAG | Seconds |",
            "| --- | --- | --- | ---: | ---: |",
        ])
        for item in summary["example_successes"]:
            md_lines.append(
                f"| {item['task_id']} | {item['category']} | {item['model']} | "
                f"{item['rag_enabled']} | {item['total_seconds']} |"
            )

    if summary["example_failures"]:
        md_lines.extend([
            "",
            "## Example Failures",
            "",
            "| Task | Category | Model | RAG | Reason | Error |",
            "| --- | --- | --- | ---: | --- | --- |",
        ])
        for item in summary["example_failures"]:
            error = (item["error"] or "").replace("|", "\\|").replace("\n", " ")[:120]
            md_lines.append(
                f"| {item['task_id']} | {item['category']} | {item['model']} | "
                f"{item['rag_enabled']} | {item['failure_reason']} | {error} |"
            )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Octave AI Agent evaluation experiments.")
    parser.add_argument("--tasks", default=str(PROJECT_ROOT / "evals" / "tasks.json"))
    parser.add_argument("--models", nargs="+", default=["qwen3.5-plus", "phi3:mini"])
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N tasks.")
    parser.add_argument(
        "--rag-modes",
        nargs="+",
        choices=["on", "off"],
        default=["off", "on"],
        help="RAG modes to compare.",
    )
    parser.add_argument("--no-octave", action="store_true", help="Skip Octave startup and execution.")
    parser.add_argument("--dry-run", action="store_true", help="Validate experiment wiring without LLM or Octave.")
    parser.add_argument(
        "--task-timeout-seconds",
        type=int,
        default=None,
        help="Terminate a single task run after this many seconds and record it as a timeout.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Explicit OpenAI-compatible base URL for cloud model calls.",
    )
    parser.add_argument(
        "--rag-case-store",
        default=None,
        help="Path to the RAG case store used for retrieval.",
    )
    parser.add_argument(
        "--rag-read-only",
        action="store_true",
        help="Use RAG retrieval without writing new cases, history, or prompt rules.",
    )
    parser.add_argument(
        "--disable-local-templates",
        action="store_true",
        help="Disable deterministic local template fallback for formal model comparisons.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "output" / "evals"),
        help="Output directory root.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = load_tasks(pathlib.Path(args.tasks), args.limit)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out) / timestamp
    records: List[EvalRecord] = []

    print(f"Loaded {len(tasks)} tasks")
    print(f"Models: {', '.join(args.models)}")
    print(f"RAG modes: {', '.join(args.rag_modes)}")
    if args.base_url:
        print(f"Base URL: {args.base_url}")
    if args.rag_case_store:
        print(f"RAG case store: {args.rag_case_store}")
    print(f"RAG read-only: {args.rag_read_only}")
    print(f"Disable local templates: {args.disable_local_templates}")
    print(f"Output: {out_dir}")

    for model in args.models:
        for rag_mode in args.rag_modes:
            rag_enabled = rag_mode == "on"
            for index, task in enumerate(tasks, 1):
                print(
                    f"[{model}][rag={rag_mode}][{index}/{len(tasks)}] "
                    f"{task['id']}"
                )
                record = run_task_with_timeout(
                    task=task,
                    model=model,
                    rag_enabled=rag_enabled,
                    octave_startup=not args.no_octave,
                    dry_run=args.dry_run,
                    timeout_seconds=args.task_timeout_seconds,
                    base_url=args.base_url,
                    rag_case_store=args.rag_case_store,
                    rag_read_only=args.rag_read_only,
                    disable_local_templates=args.disable_local_templates,
                )
                records.append(record)
                summary = summarize(records)
                write_outputs(records, summary, out_dir)
                print(
                    "  "
                    f"gen={record.generation_success} "
                    f"exec={record.execution_success} "
                    f"final={record.final_success} "
                    f"time={record.total_seconds:.2f}s"
                )

    summary = summarize(records)
    write_outputs(records, summary, out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote records and summary to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
