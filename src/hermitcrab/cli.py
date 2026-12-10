"""`crab`: the command line.

crab init [DIR]              create a workspace
crab run [-n ROUNDS]         run the online self-improvement loop
crab eval [-n TASKS]         score ROOT and HEAD on fresh tasks
crab ablate [-n TASKS]       measure what each edit in effect contributes
crab log [--all]             list edits in effect (--all: every log entry)
crab show [ID]               print HEAD, a shell id, or a log entry id
crab revert ID               take an edit out of effect
crab replay add ...          add a case from a past session to the replay set
crab replay list             list replay cases and their split
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from hermitcrab.app import App
from hermitcrab.config import Config, ConfigError
from hermitcrab.env.replay import ReplayCase
from hermitcrab.episodes import mean_score
from hermitcrab.gate.gate import Verdict
from hermitcrab.loops.ablation import ablate
from hermitcrab.loops.online import RoundReport, Settlement
from hermitcrab.shell.store import StoreError
from hermitcrab.util.ids import fresh_id
from hermitcrab.util.jsonio import JsonlLog
from hermitcrab.util.text import clip
from hermitcrab.workspace import Workspace

Command = Callable[[argparse.Namespace], int]
_INDENT = " " * 10


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.command(args)
    except (ConfigError, StoreError, FileExistsError, ValueError) as exc:
        print(f"crab: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ncrab: interrupted; every finished round is already recorded", file=sys.stderr)
        return 130


# -- commands --------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    workspace = Workspace.init(args.dir)
    print(f"workspace ready at {workspace.root}")
    print(f"edit {workspace.config_path} to pick models, then run: crab -w {workspace.root} run")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    app = App.open(args.workspace)
    models = app.config.models
    print(
        f"HEAD {app.store.head().id}  env {app.env.name}  "
        f"actor {models.actor.provider}  refiner {models.refiner.provider}"
    )
    outcome = app.online_loop(rounds=args.rounds).run(
        on_round=_print_round, on_settle=_print_settlement
    )
    print(outcome)
    _print_usage(app)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    app = App.open(args.workspace)
    shells = {"root": app.store.root_shell(), "head": app.store.head()}
    for label, trajectories in app.evaluator.run(shells, args.tasks).items():
        score = mean_score(trajectories)
        flagged = sum(t.flagged for t in trajectories)
        print(f"{label:<5} {trajectories[0].shell_id}  score {score:.3f}  flagged {flagged}")
    _print_usage(app)
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    app = App.open(args.workspace)
    rows = ablate(app.store, app.evaluator, tasks=args.tasks)
    print(f"{'variant':<34} {'shell':<12}  score  contribution")
    for row in rows:
        contribution = "" if row.contribution is None else f"{row.contribution:+.3f}"
        dropped = f"  (also drops {', '.join(row.also_dropped)})" if row.also_dropped else ""
        print(f"{row.label:<34} {row.shell_id:<12}  {row.score:.3f}  {contribution}{dropped}")
    _print_usage(app)
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    store = Workspace(args.workspace).store()
    states = store.states()
    for entry in store.log():
        state = states.get(entry.id, str(entry.status))
        if not args.all and state not in ("active", "trial"):
            continue
        when = time.strftime("%m-%d %H:%M", time.localtime(entry.created_at))
        print(f"{when}  {entry.id:<28} {state:<9} {entry.summary()}")
        if args.all and (reasons := entry.verdict.get("reasons")):
            print(f"{'':<41} {entry.verdict.get('stage')}: {'; '.join(reasons)}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    store = Workspace(args.workspace).store()
    if args.id is None:
        shell = store.head()
        print(f"# HEAD {shell.id}")
        print(json.dumps(shell.to_dict(), indent=2, ensure_ascii=False))
    elif args.id.startswith(("ref-", "rev-", "cfm-", "rej-")):
        print(json.dumps(store.find(args.id).to_dict(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(store.get(args.id).to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_revert(args: argparse.Namespace) -> int:
    store = Workspace(args.workspace).store()
    entry = store.revert(args.id, reason=args.reason)
    print(f"{entry.id}: reverted {args.id}; HEAD is now {entry.child}")
    return 0


def cmd_replay_add(args: argparse.Namespace) -> int:
    case = ReplayCase(
        id=args.id or fresh_id("case"),
        prompt=_text_arg(args.prompt),
        reference=_text_arg(args.reference),
        must=tuple(args.must),
        must_not=tuple(args.must_not),
        family=args.family,
        split=args.split,
    )
    _replay_log(args.workspace).append(case.to_dict())
    print(f"added {case.id} ({case.bucket})")
    return 0


def cmd_replay_list(args: argparse.Namespace) -> int:
    for entry in _replay_log(args.workspace):
        case = ReplayCase.from_dict(entry)
        prompt = clip(" ".join(case.prompt.split()), 70)
        print(f"{case.id:<28} {case.bucket:<5} {case.family:<12} {prompt}")
    return 0


# -- helpers ---------------------------------------------------------------------------


def _replay_log(root: Path) -> JsonlLog:
    workspace = Workspace(root)
    return JsonlLog(workspace.root / Config.load(workspace.config_path).env.cases)


def _text_arg(value: str) -> str:
    """`@path` reads the text from a file, so long transcripts need no quoting."""
    return Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value


def _print_round(report: RoundReport) -> None:
    for settlement in report.settled:
        _print_settlement(settlement)
    head = f"round {report.index:>2}  shell {report.shell_id}  train {report.train_score:.2f}"
    if report.requests:
        head += f"  requests {report.requests}"
    if report.proposal is None:
        print(f"{head}  {report.note}")
    elif report.trial:
        print(f"{head}  {report.proposal.edit.describe()} -> LIVE ON TRIAL, gate reviewing")
    elif report.verdict is not None:
        outcome = "ACCEPTED" if report.verdict.accepted else f"rejected at {report.verdict.stage}"
        print(f"{head}  {report.proposal.edit.describe()} -> {outcome}")
        _print_verdict(report.verdict)


def _print_settlement(settlement: Settlement) -> None:
    if not settlement.recorded:
        outcome = "reviewed, but already out of effect"
    elif settlement.verdict.accepted:
        outcome = "confirmed"
    else:
        outcome = "rejected and removed"
    print(f"trial     {settlement.refinement} {outcome}")
    _print_verdict(settlement.verdict)
    if settlement.dropped:
        print(f"{_INDENT}- also removed, built on it: {', '.join(settlement.dropped)}")


def _print_verdict(verdict: Verdict) -> None:
    if s := verdict.stats:
        print(
            f"{_INDENT}eval {s.baseline:.3f} -> {s.candidate:.3f}  gain {s.gain:+.3f}  "
            f"lower {s.lower:+.3f}  flagged {s.flagged[0]}/{s.flagged[1]}"
        )
    for reason in verdict.reasons:
        print(f"{_INDENT}- {reason}")


def _print_usage(app: App) -> None:
    for role, usage in app.meter.snapshot().items():
        cost = f"${usage['cost_usd']:.3f}" if usage["cost_usd"] else "n/a"
        print(f"usage {role:<8} {int(usage['calls'])} calls  {usage['seconds']:.0f}s  cost {cost}")


# -- parser ----------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crab", description="hermitcrab: self-improving agent")
    parser.add_argument(
        "-w", "--workspace", type=Path, default=Path.cwd(), help="workspace directory"
    )
    sub = parser.add_subparsers(required=True, metavar="COMMAND")

    def command(parent, name: str, fn: Command | None, help_text: str) -> argparse.ArgumentParser:
        p = parent.add_parser(name, help=help_text)
        if fn is not None:
            p.set_defaults(command=fn)
        return p

    command(sub, "init", cmd_init, "create a workspace").add_argument(
        "dir", nargs="?", type=Path, default=Path.cwd()
    )
    command(sub, "run", cmd_run, "run the online loop").add_argument(
        "-n", "--rounds", type=int, help="override [loop] rounds"
    )
    command(sub, "eval", cmd_eval, "score ROOT and HEAD").add_argument(
        "-n", "--tasks", type=int, default=24
    )
    command(sub, "ablate", cmd_ablate, "per-edit contribution").add_argument(
        "-n", "--tasks", type=int, default=24
    )
    command(sub, "log", cmd_log, "list edits in effect").add_argument(
        "--all", action="store_true", help="every log entry, with verdicts"
    )
    command(sub, "show", cmd_show, "print a shell or log entry").add_argument("id", nargs="?")
    revert = command(sub, "revert", cmd_revert, "take an edit out of effect")
    revert.add_argument("id")
    revert.add_argument("--reason", default="")

    replay = command(sub, "replay", None, "manage replay cases").add_subparsers(
        required=True, metavar="ACTION"
    )
    add = command(replay, "add", cmd_replay_add, "add a case from a past session")
    add.add_argument("--prompt", required=True, help="the situation, or @file")
    add.add_argument("--reference", default="", help="what a good outcome looks like, or @file")
    add.add_argument("--must", action="append", default=[], metavar="REGEX")
    add.add_argument("--must-not", action="append", default=[], metavar="REGEX")
    add.add_argument("--family", default="replay")
    add.add_argument("--split", choices=["train", "eval"], default="")
    add.add_argument("--id", default="")
    command(replay, "list", cmd_replay_list, "list replay cases")
    return parser
