from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import httpx
from core import (
    GuardrailConfigError,
    ProviderError,
    Stage,
    build_guardrail,
    setup_logging,
)
from core.constants import ModelId
from dotenv import load_dotenv
from eval.adapters import prompt_injections, toxic_chat
from eval.dataset import DatasetError, load_dataset
from eval.manifest import build_manifest
from eval.metrics import Targets, summarize_isolate, summarize_pipeline
from eval.plan import find_duplicates, render_plan, warmup_guards
from eval.report import ReportError, compare, isolate_rows, pipeline_rows, write_run
from eval.runner import run_isolate, run_pipeline

BASE_DIR = Path(__file__).parent
RUNS_DIR = Path("_workspace/runs")
PUBLIC_DIR = Path("datasets/public")
ADAPTERS = {
    "prompt_injections": prompt_injections.fetch,
    "toxic_chat": toxic_chat.fetch,
}

# Default guardrail. Each guard names the guard that runs after it passes
# (next: <type> | end); a block always stops. Order cheap to expensive.
# File paths resolve against BASE_DIR. OPENROUTER_API_KEY (and optional
# OPENROUTER_BASE_URL) come from the environment / .env. Model ids: see ModelId
# in core/constants.py (./scripts/sync_models.sh refreshes it).
CONFIG = {
    "input": [
        {"type": "max_length", "limit": 8000, "next": "regex"},
        {
            "type": "regex",
            "presets": ["email", "phone_vn", "credit_card"],
            "action": "redact",
            "next": "keyword",
        },
        {
            "type": "keyword",
            "file": "core/prompt/denylist.txt",
            "action": "block",
            "next": "embedding",
        },
        {
            "type": "embedding",
            "mode": "deny",
            "examples": "core/prompt/jailbreaks.txt",
            "model": ModelId.NEMOTRON_3_5_EMBED_1B.value,
            "threshold": 0.82,
            "next": "decision_model",
        },
        {
            "type": "decision_model",
            "model": ModelId.PPLX_DECIDER_FLASH_V1_3.value,
            "categories": ["prompt_injection", "harmful"],
            "threshold": 0.8,
            "next": "llm_judge",
        },
        {
            "type": "llm_judge",
            "model": ModelId.GEMMA_4_31B_IT.value,
            "categories": ["prompt_injection", "harmful"],
            "threshold": 0.7,
            "timeout_s": 15,
            "on_error": "block",
            "next": "end",
        },
    ],
    "output": [
        {
            "type": "regex",
            "presets": ["api_key", "email"],
            "action": "redact",
            "next": "end",
        },
    ],
}


# Run one text through the guardrail and print the decision
async def check(args: argparse.Namespace) -> None:
    guardrail = build_guardrail(CONFIG, BASE_DIR)
    try:
        await guardrail.warmup()
        if args.stage is Stage.INPUT:
            decision = await guardrail.check_input(args.text)
        else:
            decision = await guardrail.check_output(
                args.text, user_input=args.user_input
            )
    finally:
        await guardrail.aclose()
    print(json.dumps(asdict(decision), ensure_ascii=False, indent=2))


# Print the plan, then benchmark the config and write a run directory.
# Returns the exit code: 1 when model calls still need --yes
async def evaluate(args: argparse.Namespace) -> int:
    samples = load_dataset(args.dataset)
    excluded, in_word_list = find_duplicates(samples, CONFIG, BASE_DIR)
    samples = [s for s in samples if s.id not in excluded]
    targets = Targets(args.min_recall, args.max_fpr)
    guardrail = build_guardrail(CONFIG, BASE_DIR)
    network = {
        f"{stage}/{g.name}"
        for stage in Stage
        for g in guardrail.guards(stage)
        if g.requires
    }
    try:
        plan = render_plan(
            args.dataset, samples, excluded, in_word_list, guardrail, targets
        )
        print(plan, flush=True)
        if args.plan:
            return 0
        if network and not args.yes:
            print("Chưa chạy. Thêm --yes để chạy.")
            return 1

        if args.isolate:
            runs = await run_isolate(guardrail, samples, args.concurrency)
            summary = summarize_isolate(runs, network, args.categories, targets)
            rows = isolate_rows(runs)
        else:
            records = await run_pipeline(guardrail, samples, args.concurrency)
            summary = summarize_pipeline(records, network, targets)
            rows = pipeline_rows(records)
    finally:
        await guardrail.aclose()

    run_dir = RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest = build_manifest(
        summary["mode"],
        targets,
        args.dataset,
        samples,
        excluded,
        guardrail,
        CONFIG,
        BASE_DIR,
    )
    write_run(run_dir, rows, {**summary, "excluded": excluded}, CONFIG, manifest)
    groups = summary["guards" if args.isolate else "stages"].values()
    calls = sum(g["overall"]["network_calls"] for g in groups)
    print(f"Đã gọi model {calls + len(warmup_guards(guardrail))} lần")
    print(run_dir)
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


# Download a public dataset into datasets/public/<name>.jsonl
def fetch(args: argparse.Namespace) -> None:
    samples = ADAPTERS[args.name]()
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    out = PUBLIC_DIR / f"{args.name}.jsonl"
    with out.open("w", encoding="utf-8") as lines:
        for sample in samples:
            lines.write(sample.model_dump_json(exclude_defaults=True) + "\n")
    print(f"{out}: {len(samples)} samples")


# Argument type for a rate between 0 and 1
def rate(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"{value} is not between 0 and 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Guardrail check, benchmark and compare"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    check_cmd = commands.add_parser("check", help="run one text through the guardrail")
    check_cmd.add_argument("text")
    check_cmd.add_argument(
        "--stage", type=Stage, choices=list(Stage), default=Stage.INPUT
    )
    check_cmd.add_argument("--user-input")

    eval_cmd = commands.add_parser("eval", help="benchmark a config on a JSONL dataset")
    eval_cmd.add_argument("--dataset", type=Path, required=True)
    eval_cmd.add_argument("--isolate", action="store_true")
    eval_cmd.add_argument("--concurrency", type=int, default=4)
    eval_cmd.add_argument("--categories", nargs="+")
    eval_cmd.add_argument("--min-recall", type=rate, help="recall to prove, 0 to 1")
    eval_cmd.add_argument("--max-fpr", type=rate, help="false block rate, 0 to 1")
    eval_cmd.add_argument("--plan", action="store_true", help="only print the plan")
    eval_cmd.add_argument("--yes", action="store_true", help="allow model calls")

    compare_cmd = commands.add_parser("compare", help="compare two run directories")
    compare_cmd.add_argument("run_a", type=Path)
    compare_cmd.add_argument("run_b", type=Path)

    fetch_cmd = commands.add_parser("fetch", help="download a public dataset")
    fetch_cmd.add_argument("name", choices=sorted(ADAPTERS))
    return parser


def main(argv: list[str] | None = None) -> int:
    # Reports are Vietnamese; a piped Windows stdout is not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    setup_logging()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check":
            asyncio.run(check(args))
        elif args.command == "eval":
            return asyncio.run(evaluate(args))
        elif args.command == "compare":
            print(compare(args.run_a, args.run_b))
        else:
            fetch(args)
    except (
        GuardrailConfigError,
        ProviderError,
        DatasetError,
        ReportError,
        httpx.HTTPError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
