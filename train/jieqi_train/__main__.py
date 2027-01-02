"""Command line: python -m jieqi_train <command>.

    loop     [--run NAME] [--hours H] [--generations N] [--no-build] [--engine ENGINE]
             run a run's loop; stop it at any time and run it again to continue
    report   [--run NAME]
             write progress.html again
    status   [--run NAME]
             print where a run stands
    selftest [--engine ENGINE]
             a quick end-to-end check of an engine's training, on the CPU

A run's config.json says which engine it trains; --engine chooses it for a new run.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from .runs import REPO, Run

# The engines whose networks this package trains, by the name a run's config.json gives, and where
# each one's part of the training is. Only the part that is needed is loaded, so that no engine's
# training takes what only another's uses.
ENGINES = {"makojie-ab": "makojie_ab.run:MakojieAbRun"}
DEFAULT_ENGINE = "makojie-ab"
DEFAULT_RUN = "makojie-ab"


def engine_run(engine: str) -> type[Run]:
    """The part that `engine` has in its training."""
    module, name = ENGINES[engine].split(":")
    return getattr(importlib.import_module(module), name)


def open_run(name: str, engine: str | None = None, new: bool = False) -> Run:
    """The run `name`, of the engine its config.json names. If there is none and `new` is set, a new
    one of `engine`."""
    config = REPO / "runs" / name / "config.json"
    if not config.exists() and not new:
        raise SystemExit(f"there is no run {name}")
    saved = json.loads(config.read_text(encoding="utf-8")).get("engine") if config.exists() else None
    if saved and engine and saved != engine:
        raise SystemExit(f"run {name} trains {saved}, not {engine}")
    # A new run named after an engine trains that engine.
    kind = saved or engine or (name if name in ENGINES else DEFAULT_ENGINE)
    if kind not in ENGINES:
        raise SystemExit(f"no engine named {kind}; there is {', '.join(ENGINES)}")
    return engine_run(kind)(name)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m jieqi_train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    loop = sub.add_parser("loop", help="run the training loop")
    loop.add_argument("--run", default=DEFAULT_RUN)
    loop.add_argument("--engine", choices=sorted(ENGINES), default=None, help="the engine of a new run")
    loop.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    loop.add_argument("--generations", type=int, default=None, help="stop after this many generations")
    loop.add_argument("--no-build", action="store_true", help="do not run cargo build first")
    report = sub.add_parser("report", help="write progress.html again")
    report.add_argument("--run", default=DEFAULT_RUN)
    status = sub.add_parser("status", help="print where a run stands")
    status.add_argument("--run", default=DEFAULT_RUN)
    selftest = sub.add_parser("selftest", help="a quick end-to-end check of an engine's training")
    selftest.add_argument("--engine", choices=sorted(ENGINES), default=DEFAULT_ENGINE)
    args = parser.parse_args(argv)
    # Output piped or redirected on Windows is in the locale's code page, which lacks characters
    # such as → and λ: print them as "?" rather than stop the run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    if args.command == "loop":
        run = open_run(args.run, args.engine, new=True)
        if not args.no_build:
            run.build()
        run.run(hours=args.hours, generations=args.generations)
    elif args.command == "report":
        run = open_run(args.run)
        run.report()
        print(run.dir / "progress.html")
    elif args.command == "selftest":
        return engine_run(args.engine).selftest()
    elif args.command == "status":
        state = open_run(args.run).state
        print(json.dumps({**state, "matches": len(state["matches"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
