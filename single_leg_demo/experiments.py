"""Named experiments: one small YAML file per training setup (see experiments/README.md).

    python -m single_leg_demo.experiments                 # list every experiment
    python -m single_leg_demo.experiments aligned_leg/v5  # show one, fully resolved

An experiment file has a description, an optional `base` (another experiment
it builds on), `env` (RigConfig fields: the leg, reward, randomization,
command; shared by both trainers) and `train_cpu` / `train_mjx` (settings
of train.py / train_mjx.py, by their command-line names, e.g. iterations or
timesteps, num_envs).  Settings in a file override its base's.
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import yaml

ROOT = Path(__file__).with_name("experiments")
TRAIN = ("train_cpu", "train_mjx")
KEYS = {"description", "base", "env", *TRAIN}


def path_of(name: str) -> Path:
    p = ROOT / f"{name}.yaml"
    if not p.exists():
        raise SystemExit(f"no experiment {name!r} (looked for {p}); "
                         f"list them with: python -m single_leg_demo.experiments")
    return p


def load(name: str, _seen: tuple = ()) -> dict:
    """The experiment with its base chain applied: {name, description, env, train_cpu, train_mjx, chain}."""
    if name in _seen:
        raise SystemExit(f"experiment base loop: {' -> '.join(_seen + (name,))}")
    raw = yaml.safe_load(path_of(name).read_text()) or {}
    unknown = set(raw) - KEYS
    if unknown:
        raise SystemExit(f"{name}: unknown top-level key(s) {sorted(unknown)}; allowed {sorted(KEYS)}")
    if "description" not in raw:
        raise SystemExit(f"{name}: add a one-line description")
    if raw.get("base"):
        exp = load(raw["base"], _seen + (name,))
    else:
        exp = {"env": {}, "chain": [], **{t: {} for t in TRAIN}}
    exp = copy.deepcopy(exp)
    for part in ("env", *TRAIN):
        exp[part].update(raw.get(part) or {})
    exp["name"], exp["description"] = name, raw["description"]
    exp["chain"] = exp["chain"] + [name]
    return exp


def apply_env(cfg, exp: dict) -> None:
    """Set the experiment's env settings on a RigConfig (reward preset first)."""
    from single_leg_demo import rewards
    env = dict(exp["env"])
    if "reward_preset" in env:
        rewards.apply_preset(cfg, env.pop("reward_preset"))
    names = {f.name for f in fields(cfg)}
    bad = sorted(set(env) - names)
    if bad:
        raise SystemExit(f"{exp['name']}: env has no RigConfig field(s) {bad}")
    for key, value in env.items():
        current = getattr(cfg, key)
        if isinstance(current, tuple) and isinstance(value, list):
            value = tuple(value)
        elif isinstance(current, float) and isinstance(value, (int, str)):
            value = float(value)          # YAML reads 3 as int and 2e8 as str
        setattr(cfg, key, value)


def apply_train(args, parser, exp: dict, section: str) -> list[str]:
    """Set the experiment's `section` (train_cpu or train_mjx) on parsed args,
    unless given on the command line.  Returns the settings the command line overrode."""
    defaults = vars(parser.parse_args([] if not _required(parser) else _required_stub(parser)))
    overridden = []
    for key, value in exp[section].items():
        if key not in defaults:
            raise SystemExit(f"{exp['name']}: train setting {key!r} is not an option of this trainer")
        if getattr(args, key) != defaults[key]:
            overridden.append(key)             # the command line wins, and the run is marked
            continue
        default = defaults[key]
        if isinstance(default, float) or (default is None and isinstance(value, str)):
            try:
                value = float(value)
            except (TypeError, ValueError):
                pass
        if isinstance(default, int) and not isinstance(default, bool) and isinstance(value, (float, str)):
            value = int(float(value))
        setattr(args, key, value)
    return overridden


def _required(parser) -> list:
    return [a for a in parser._actions if a.required]


def _required_stub(parser) -> list[str]:
    out = []
    for a in _required(parser):
        out += [a.option_strings[0], "x"]
    return out


def git_info() -> dict:
    """Commit the code is at, and whether it has uncommitted changes (a run
    from uncommitted code cannot be reproduced from its commit)."""
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                capture_output=True, text=True, check=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        # inside a container built from the repo there may be no .git; the
        # Dockerfile passes the commit in instead
        return {"commit": os.environ.get("GIT_COMMIT", "unknown"), "dirty": False}


def all_names() -> list[str]:
    return sorted(str(p.relative_to(ROOT).with_suffix("")) for p in ROOT.rglob("*.yaml"))


def main() -> None:
    if len(sys.argv) > 1:
        exp = load(sys.argv[1])
        print(yaml.safe_dump({k: exp[k] for k in ("name", "description", "chain", "env", *TRAIN)},
                             sort_keys=False))
        return
    for n in all_names():
        print(f"{n:32s} {load(n)['description']}")


if __name__ == "__main__":
    main()
