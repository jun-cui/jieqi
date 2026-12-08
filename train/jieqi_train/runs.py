"""A training run of any engine of this repository: its folder, the loop over generations, the
matches that rate each generation, the strength chart, and installing the newest network where
the GUI runs it. An engine takes part by subclassing Run (Jieqifish's is in ../jieqifish), and a
run's config.json says which engine it trains ("engine").

Everything lives in `runs/<run>/`:

    config.json        settings; edit between sessions
    state.json         where the loop is; written atomically after every step
    nets/gen-N.jnn     the network of generation N (gen-0000 is the first); .jzn for JieqiZero
    matches/           match results
    progress.html      the strength chart
    log.txt            everything the loop printed

and whatever else the engine keeps there. The loop can be stopped at any moment (Ctrl+C, or the
time limit) and picks up exactly where it was: each phase continues from what it saved, or runs
again.
"""

from __future__ import annotations

import filecmp
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import report
from .rating import fit, match_elo

REPO = Path(__file__).resolve().parents[2]
EXE = ".exe" if sys.platform == "win32" else ""
# How a program stopped by Ctrl+C exits: STATUS_CONTROL_C_EXIT on Windows, SIGINT elsewhere.
CTRL_C_EXIT = (0xC000013A, -int(signal.SIGINT))

# Settings of every run, whatever its engine.
DEFAULTS = {
    "match_games": 400,
    # Every few generations a longer match against the generation that many back: 1,000 games
    # pin a five-generation step to about ±20 Elo, where the matches against the predecessor
    # (±33 each) add up to a random walk.
    "anchor_every": 5,
    "anchor_games": 1000,
    # Fixed outside engines, each played every few generations (from generation "from", until
    # "until"): yardsticks that self-play ratings cannot inflate, one chart each. Any program
    # that speaks the engine protocol can stand here, with "options" for it; "every": 0 turns
    # one off. The standard's baseline engine measures a young run.
    "outside": [
        {
            "name": "jieqi-baseline depth 2",
            "command": "node standard/reference/engine/baseline.js",
            "limits": "depth=2",
            "nodes": 5000,
            "games": 100,
            "every": 4,
            "until": 60,
            "threads": 8,
        },
    ],
    # Another run whose charts against the same outside engines are drawn faintly behind this
    # run's, to compare the two.
    "compare_with": None,
    "install": True,
    # Where the newest network is installed next to a copy of the engine, for the GUI.
    "install_to": "engines/{run}",
}


def short(value) -> str:
    """A setting's value as a chart label shows it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, dict):
        return "/".join(short(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return "/".join(short(v) for v in value)
    return f"{value:g}" if isinstance(value, float) else str(value)


def scheduled(schedule, g: int, before=None):
    """A setting's value for generation g: the setting itself, or from a schedule of
    [from, value] steps the value of the last step that has begun; before the first one,
    `before`, or else the first step's value."""
    if not isinstance(schedule, (list, tuple)):
        return schedule
    value = schedule[0][1] if before is None else before
    for start, v in schedule:
        if g >= start:
            value = v
    return value


def outside_engines(config) -> list:
    """The outside engines of a configuration, which may name one or a list."""
    outside = config.get("outside") or []
    return [outside] if isinstance(outside, dict) else list(outside)


class Stop(Exception):
    """The time is up."""


class Run:
    """A training run. A subclass gives its engine's part: the class attributes below, and the
    methods that raise NotImplementedError."""

    #: The engine, as config.json names it.
    ENGINE = ""
    #: The engine's name, as people read it.
    TITLE = ""
    #: The engine's settings, added to the shared ones.
    DEFAULTS: dict = {}
    #: Settings whose change between sessions is marked on the charts.
    TRACKED: tuple = ()
    #: The run's folders.
    FOLDERS: tuple = ("nets", "matches")
    #: The engine's program, which also plays matches against outside engines (its `arena`
    #: command, from engine/kit).
    PROGRAM: Path = Path()
    #: The Cargo packages `build` builds.
    BUILD: tuple = ()
    #: The network's name next to an installed program.
    NETWORK = ""
    #: The suffix of the engine's network files.
    NET_SUFFIX = ".jnn"
    #: Options for the engine in matches against outside engines.
    MATCH_OPTIONS = "threads=1"

    def __init__(self, name: str, root: Path | None = None):
        self.name = name
        self.dir = (root or REPO / "runs") / name
        for sub in self.FOLDERS:
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        config_path = self.dir / "config.json"
        config = {"engine": self.ENGINE, **DEFAULTS, **self.DEFAULTS}
        if config_path.exists():
            config.update(json.loads(config_path.read_text(encoding="utf-8")))
        else:
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        self.config = config
        state_path = self.dir / "state.json"
        if state_path.exists():
            self.state = json.loads(state_path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "run": name,
                "generation": 0,
                "phase": "selfplay",
                "seconds": 0.0,
                "generations": {"0": {}},
                "matches": [],
                "anchors": [],
            }
        self.log_file = open(self.dir / "log.txt", "a", encoding="utf-8")
        self.session_start = time.time()
        self.seconds_at_start = self.state.get("seconds", 0.0)

    @classmethod
    def build(cls):
        """Builds the engine's program and whatever else its training uses; quick when they are
        up to date."""
        packages = [arg for package in cls.BUILD for arg in ("-p", package)]
        subprocess.run(["cargo", "build", "--release", *packages], cwd=REPO, check=True)

    @classmethod
    def selftest(cls) -> int:
        """A quick end-to-end check of the engine's training, on the CPU."""
        raise NotImplementedError

    # --- what each engine gives ------------------------------------------------------------

    def check(self):
        """Refuses a run the engine cannot continue, such as one of another network format."""

    def signature(self) -> int | None:
        """A number that changes when the engine's play does and not when it is merely rebuilt,
        so that a new search is marked on the charts; None if the engine has none."""
        return None

    def selfplay(self, g: int, deadline: float | None):
        """Plays generation g's games, until the generation has its games."""
        raise NotImplementedError

    def train(self, g: int, deadline: float | None):
        """Trains generation g + 1 on the games so far and writes its network, net(g + 1)."""
        raise NotImplementedError

    def play_generations(self, a: int, b: int, games: int, deadline: float | None) -> dict:
        """Plays generation a against generation b; returns wins, draws and losses of a (and
        its pentanomial counts, if the engine counts them)."""
        raise NotImplementedError

    def describe_change(self, key: str, before, now, n: int) -> str | None:
        """How the charts label a change of a tracked setting from generation n on; None if,
        for generation n, nothing changes."""
        return f"{key} {short(before)} → {short(now)}"

    # --- bookkeeping ----------------------------------------------------------------------

    def log(self, text: str):
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def save(self):
        self.state["seconds"] = self.seconds_at_start + (time.time() - self.session_start)
        path = self.dir / "state.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def gen_info(self, g: int) -> dict:
        return self.state["generations"].setdefault(str(g), {})

    def net(self, g: int) -> Path:
        return self.dir / "nets" / f"gen-{g:04d}{self.NET_SUFFIX}"

    def run_engine(self, args, deadline=None) -> dict:
        """Runs the engine's program with `args` and returns its JSON summary; raises Stop if the
        deadline comes first."""
        command = [str(self.PROGRAM), *map(str, args)]
        # From the repository, where relative paths in the configuration (such as the outside
        # engine's script) are meant to start.
        process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, cwd=REPO)
        last_save = time.time()
        try:
            while True:
                try:
                    out, _ = process.communicate(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    if deadline is not None and time.time() >= deadline:
                        process.terminate()
                        process.wait()
                        raise Stop from None
                    if time.time() - last_save > 60:
                        # Keep the time spent on record even if the window is simply closed.
                        self.save()
                        last_save = time.time()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
        if process.returncode in CTRL_C_EXIT:
            # Ctrl+C reaches the engine too, and it can stop before Python notices: a stop all
            # the same, not a failure.
            raise KeyboardInterrupt
        if process.returncode != 0:
            raise RuntimeError(f"{' '.join(command)} failed with code {process.returncode}")
        lines = [line for line in (out or "").splitlines() if line.startswith("{")]
        return json.loads(lines[-1]) if lines else {}

    # --- rating ----------------------------------------------------------------------------

    def match(self, g: int, deadline: float | None):
        """Rates generation g + 1 against generation g, now and then against an older one, and
        against the outside engines that are due."""
        c = self.config
        n = g + 1
        opponents = [(g, c["match_games"])]
        if n % c["anchor_every"] == 0 and n - c["anchor_every"] >= 0 and n - c["anchor_every"] != g:
            opponents.append((n - c["anchor_every"], c["anchor_games"]))
        for opponent, games in opponents:
            self.log(f"generation {n}: match against generation {opponent}, {games} games")
            result = self.play_generations(n, opponent, games, deadline)
            record = {
                "a": f"gen-{n:04d}", "b": f"gen-{opponent:04d}",
                "wins": result["wins"], "draws": result["draws"], "losses": result["losses"],
                "pentanomial": result.get("pentanomial"),
            }
            if "nodes" in result:
                record["nodes"] = result["nodes"]
            self.state["matches"] = [
                m for m in self.state["matches"] if not (m["a"] == record["a"] and m["b"] == record["b"])
            ] + [record]
            self.log_match(f"generation {n} vs {opponent}", result)
            if opponent == g:
                self.gen_info(n)["match"] = record
        for outside in outside_engines(c):
            every = outside.get("every", 0)
            due = every > 0 and n % every == 0 and outside.get("from", 0) <= n <= outside.get("until", 10**9)
            if due and not any(
                a["generation"] == n and a.get("opponent") == outside["name"]
                for a in self.state.get("anchors", [])
            ):
                self.outside_match(n, outside, deadline)
        self.state["generation"] = n
        self.state["phase"] = "selfplay"
        self.save()
        self.report()
        if c["install"]:
            self.install(n)

    def log_match(self, label: str, result: dict) -> tuple[float, float]:
        """Logs a match's result from the first player's side; returns its Elo and the half-width
        of the 95% interval."""
        wins, draws, losses = result["wins"], result["draws"], result["losses"]
        elo, half = match_elo(wins, draws, losses)
        self.log(f"{label}: +{wins} ={draws} -{losses}  ({elo:+.0f} ± {half:.0f} Elo)")
        return elo, half

    def outside_match(self, n: int, outside: dict, deadline):
        """Plays generation n against a fixed outside engine."""
        self.log(f"generation {n}: {outside['games']} games against {outside['name']}")
        args = [
            "arena", "--a", "self", "--net-a", self.net(n), "--name-a", f"gen-{n:04d}",
            "--options-a", self.MATCH_OPTIONS, "--limits-a", f"nodes={outside['nodes']}",
            "--b", outside["command"], "--name-b", outside["name"], "--limits-b", outside["limits"],
            "--games", outside["games"], "--threads", outside.get("threads", 8),
            "--seed", f"{self.name}-outside-{n}",
        ]
        if outside.get("options"):
            # Engine options for the outside engine, such as threads=1,hash_mb=16.
            args += ["--options-b", outside["options"]]
        try:
            result = self.run_engine(args, deadline)
        except RuntimeError as error:
            self.log(f"the outside match could not run ({error}); skipping it")
            return
        elo, half = self.log_match(f"generation {n} vs {outside['name']}", result)
        self.state.setdefault("anchors", []).append({
            "generation": n, "opponent": outside["name"], "wins": result["wins"],
            "draws": result["draws"], "losses": result["losses"], "elo": elo, "error": half / 1.96,
        })

    def report(self):
        ratings = fit(self.state["matches"], "gen-0000") if self.state["matches"] else {"gen-0000": (0.0, 0.0)}
        compare = {}
        other = self.config["compare_with"]
        if other and other != self.name:
            path = self.dir.parent / other / "state.json"
            try:
                theirs = json.loads(path.read_text(encoding="utf-8"))
                compare = {"run": other, "anchors": theirs.get("anchors", []), "events": theirs.get("events", [])}
            except (OSError, ValueError):
                compare = {}
        report.write(self.dir, self.TITLE, self.state, ratings, self.state.get("anchors", []), compare)

    def install(self, g: int):
        """Puts generation g's network next to a copy of the engine (in engines/<run> unless
        `install_to` says otherwise), where the GUI can run it."""
        target = REPO / self.config["install_to"].format(run=self.name)
        install_program(self.PROGRAM, self.net(g), target, self.NETWORK, lambda text: self.log(f"generation {g}: {text}"))

    # --- the loop --------------------------------------------------------------------------

    def note_changes(self):
        """Marks a change since the last session in how training runs (a tracked setting, or the
        engine's play) on the charts, from the next network on."""
        n = self.state["generation"] + 1
        settings = {k: self.config.get(k) for k in self.TRACKED}
        signature = self.signature()
        before = self.state.get("settings")
        changes = []
        if before is not None:
            for k, v in settings.items():
                if k in before and before[k] != v:
                    label = self.describe_change(k, before[k], v, n)
                    if label:
                        changes.append(label)
        known = self.state.get("engine_signature")
        if known is not None and signature is not None and signature != known:
            changes.append("new search")
        if changes:
            label = ", ".join(changes)
            self.state.setdefault("events", []).append({"generation": n, "label": label})
            self.log(f"from generation {n} on: {label}")
        self.state["settings"] = settings
        if signature is not None:
            self.state["engine_signature"] = signature

    def run(self, hours: float | None = None, generations: int | None = None):
        self.check()
        deadline = time.time() + hours * 3600 if hours else None
        stop_generation = self.state["generation"] + generations if generations else None
        self.log(
            f"run {self.name}: generation {self.state['generation']}, next step {self.state['phase']}"
            + (f", stopping after {hours} h" if hours else "")
        )
        self.note_changes()
        self.save()
        try:
            while stop_generation is None or self.state["generation"] < stop_generation:
                if deadline is not None and time.time() >= deadline:
                    raise Stop
                g = self.state["generation"]
                phase = self.state["phase"]
                if phase == "selfplay":
                    self.selfplay(g, deadline)
                    self.state["phase"] = "train"
                elif phase == "train":
                    self.train(g, deadline)
                    self.state["phase"] = "match"
                elif phase == "match":
                    self.match(g, deadline)
                else:
                    raise RuntimeError(f"unknown phase {phase}")
                self.save()
        except Stop:
            self.log("time is up; the run continues from here next time")
        except KeyboardInterrupt:
            self.log("stopped; the run continues from here next time")
        finally:
            self.save()
            try:
                self.report()
            except Exception as error:  # a report must never lose the run
                self.log(f"could not write the report: {error}")


def install_program(program: Path, net: Path, target: Path, network: str, log=print):
    """Puts `net` in `target` as `network`, next to a copy of `program`, which plays with the
    network beside it.

    The GUI may be running that copy while training goes on, and Windows does not let a running
    program be overwritten, so the program is copied only when it differs from the one there.
    The network can always be replaced: the engine reads it whole when it starts."""
    target.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(net, target / f"{network}.tmp")
        os.replace(target / f"{network}.tmp", target / network)
    except OSError as error:
        log(f"could not install the network in {target}: {error}")
        return
    installed = target / program.name
    try:
        if not (installed.exists() and filecmp.cmp(program, installed, shallow=False)):
            shutil.copy2(program, installed)
    except OSError as error:
        log(
            f"installed the network in {target}; the rebuilt engine could not replace the old one,"
            f" which is probably running in the GUI ({error}). The next generation tries again"
        )
        return
    log(f"installed in {target}")
