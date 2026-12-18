"""CLI for generation, scripted/no-op simulation and deterministic replay."""

import argparse
import json
from pathlib import Path

from quakecoord import __version__
from quakecoord.config import Settings
from quakecoord.logging import configure_logging
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.simulator.replay import replay_run
from quakecoord.simulator.scenario import Scenario, generate_suite


def main() -> None:
    """Run an explicit scenario/action schedule; no hidden rescue policy or LLM."""
    config = Settings.from_env()
    parser = argparse.ArgumentParser(description="QuakeCoord deterministic earthquake simulator")
    parser.add_argument("--version", action="version", version=__version__)
    subs = parser.add_subparsers(dest="command", required=True)
    generate = subs.add_parser("generate", help="write a fixed scenario suite")
    generate.add_argument("--output", type=Path, default=Path("scenarios"))
    generate.add_argument("--per-difficulty", type=int, default=5)
    generate.add_argument("--seed", type=int, default=config.seed)
    run = subs.add_parser("run", help="run scripted actions or an explicitly idle scenario")
    run.add_argument("--scenario", type=Path)
    run.add_argument("--seed", type=int, default=config.seed)
    run.add_argument("--difficulty", choices=["easy", "medium", "hard", "extreme"], default="easy")
    run.add_argument("--max-ticks", type=int, default=None)
    run.add_argument(
        "--actions", type=Path, help="JSON object mapping pre-step ticks to action lists"
    )
    run.add_argument("--output", type=Path, default=Path("outputs/run"))
    replay = subs.add_parser("replay", help="verify a saved simulation run")
    replay.add_argument("directory", type=Path)
    benchmark = subs.add_parser("benchmark", help="run baselines or multi-agent systems")
    benchmark.add_argument("--manifest", type=Path, default=Path("benchmark/phase2.json"))
    benchmark.add_argument("--output", type=Path, default=Path("outputs/phase2"))
    benchmark.add_argument(
        "--system",
        choices=[
            "rule-based",
            "single-llm",
            "both",
            "multi-agent",
            "multi-agent-blackboard",
            "multi-agent-no-communication",
            "multi-agent-basic",
            "multi-agent-full",
            "multi-agent-both",
            "coordination-both",
            "phase8-offline",
            "phase8-all",
            "multi-agent-no-negotiation",
            "multi-agent-no-replanning",
            "multi-agent-full-observation",
            "multi-agent-no-structured-communication",
            "multi-agent-three-agent",
            "phase9-offline",
        ],
        default="both",
    )
    benchmark.add_argument("--decision-interval", type=int, default=1)
    aggregate = subs.add_parser("aggregate", help="merge validated Phase 8 benchmark shards")
    aggregate.add_argument("--manifest", type=Path, default=Path("benchmark/phase8.json"))
    aggregate.add_argument("--input", type=Path, action="append", required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    ablate = subs.add_parser("ablate", help="merge and evaluate Phase 9 ablation evidence")
    ablate.add_argument("--manifest", type=Path, default=Path("benchmark/phase8.json"))
    ablate.add_argument("--input", type=Path, action="append", required=True)
    ablate.add_argument("--output", type=Path, required=True)
    robustness = subs.add_parser("robustness", help="run the Phase 10 fault-recovery matrix")
    robustness.add_argument("--manifest", type=Path, default=Path("benchmark/phase8.json"))
    robustness.add_argument("--output", type=Path, default=Path("outputs/phase10"))
    robustness.add_argument("--cases-per-fault", type=int, default=5)
    args = parser.parse_args()
    configure_logging(config.log_level)
    if args.command == "robustness":
        from quakecoord.evaluation.robustness import run_robustness

        try:
            summary = run_robustness(args.manifest, args.output, args.cases_per_fault)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        if not summary["phase10_accepted"]:
            raise SystemExit(2)
        return
    if args.command == "ablate":
        from quakecoord.evaluation.phase9 import aggregate_ablations

        try:
            summary = aggregate_ablations(args.manifest, args.input, args.output)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        if not summary["phase9_engineering_accepted"]:
            raise SystemExit(2)
        return
    if args.command == "aggregate":
        from quakecoord.evaluation.aggregate import aggregate_experiments

        try:
            summary = aggregate_experiments(args.manifest, args.input, args.output)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        if not summary["phase8_accepted"]:
            raise SystemExit(2)
        return
    if args.command == "benchmark":
        from quakecoord.evaluation.experiments import run_experiments

        aliases = {
            "multi-agent": "multi_agent_centralized",
            "multi-agent-blackboard": "multi_agent_blackboard",
            "multi-agent-no-communication": "multi_agent_no_communication",
            "multi-agent-basic": "multi_agent_basic",
            "multi-agent-full": "multi_agent_centralized",
        }
        if args.system == "both":
            systems = ["rule_based", "single_llm"]
        elif args.system == "multi-agent-both":
            systems = ["multi_agent_centralized", "multi_agent_no_communication"]
        elif args.system == "coordination-both":
            systems = ["multi_agent_centralized", "multi_agent_blackboard"]
        elif args.system == "phase8-offline":
            systems = ["rule_based", "multi_agent_basic", "multi_agent_centralized"]
        elif args.system == "phase8-all":
            systems = [
                "rule_based",
                "single_llm",
                "multi_agent_basic",
                "multi_agent_centralized",
            ]
        elif args.system == "phase9-offline":
            systems = [
                "multi_agent_no_negotiation",
                "multi_agent_no_replanning",
                "multi_agent_full_observation",
                "multi_agent_no_structured_communication",
                "multi_agent_three_agent",
            ]
        else:
            systems = [aliases.get(args.system, args.system.replace("-", "_"))]
        try:
            summary = run_experiments(args.manifest, args.output, systems, args.decision_interval)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(summary, indent=2))
        if not summary["requested_runs_complete"]:
            raise SystemExit(2)
        return
    if args.command == "generate":
        paths = generate_suite(args.output, args.per_difficulty, args.seed)
        print(json.dumps({"scenarios": len(paths), "directory": str(args.output)}))
        return
    if args.command == "replay":
        env = replay_run(args.directory)
    else:
        scenario = Scenario.load(args.scenario) if args.scenario else None
        limit = (
            args.max_ticks
            if args.max_ticks is not None
            else (None if scenario else config.max_ticks)
        )
        env = EarthquakeEnv(
            seed=args.seed, difficulty=args.difficulty, scenario=scenario, max_ticks=limit
        )
        schedule = json.loads(args.actions.read_text(encoding="utf-8")) if args.actions else {}
        if not isinstance(schedule, dict) or any(
            not key.isdecimal() or str(int(key)) != key or not isinstance(value, list)
            for key, value in schedule.items()
        ):
            parser.error("actions must map canonical nonnegative tick strings to lists")
        while not env.done:
            env.step(schedule.get(str(env.tick), []))
        env.export_run(args.output)
    print(env.metrics.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
