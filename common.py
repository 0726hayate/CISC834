"""Shared by every stage: per-unit records under data/, the drawn sample, the test and scratch file patterns, line keys.

usage: imported by every stage and the report
"""

import glob
import hashlib
import json
import os
import random
import re

import pandas as pd

DATA = "data/"
RAW = DATA + "raw/"
MAIN6 = ["claude-opus-4.5", "claude-opus-4.6", "claude-sonnet-4.5", "claude-sonnet-4.6", "gpt-5.3-codex", "gpt-5.4"]
NEWER = ["claude-opus-4.7", "claude-opus-4.8", "claude-opus-5", "claude-sonnet-5", "gpt-5.5", "gpt-5.6-sol"]
# File names that start with a scratch word, such as reproduce_issue.py, debug.py or check_fix.java
SCRATCH = re.compile(
    r"(^|/)(repro|reproduce|debug|demo|verify|check|scratch|final|trace|inspect|simple|edge|comprehensive)[^/]*\.(py|java)$",
    re.I,
)
# Test folders and files, such as tests/x.py, test_api.py, api_test.py, conftest.py, ParserTest.java, ParserIT.java, src/test/
TEST = re.compile(
    r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|Tests?\.java$|IT\.java$|(^|/)src/test/",
    re.I,
)


def put(stage: str, unit: str, rec: dict) -> None:
    """Write one unit's record to data/<stage>/<unit>.json atomically."""
    path = f"{DATA}{stage}/{unit}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(rec, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)


def get(stage: str, unit: str) -> dict | None:
    """One unit's record, or None when the stage has not written it."""
    path = f"{DATA}{stage}/{unit}.json"
    return json.load(open(path)) if os.path.exists(path) else None


def rows(stage: str) -> list[dict]:
    """Every record a stage wrote."""
    return [json.load(open(path)) for path in sorted(glob.glob(f"{DATA}{stage}/**/*.json", recursive=True))]


def sample() -> pd.DataFrame:
    """The 7,490 cap5 pull requests: at most five per model and repository from inputs/pool.csv, earlier parts first."""
    pool, keep = pd.read_csv("inputs/pool.csv", keep_default_na=False), []
    # Per model and repository, shuffle the earlier parts and the top18 part with fixed seeds, keep the first five, earlier first
    for (model, repo), group in pool.groupby(["model", "repo"], sort=False):
        early, late = group[group.part != "top18"].id.tolist(), group[group.part == "top18"].id.tolist()
        random.Random(f"1617|{model}|{repo}").shuffle(early)
        random.Random(f"1617|late|{model}|{repo}").shuffle(late)
        keep += (early + late)[:5]
    return pool[pool.id.isin(keep)]


def norm(line: str) -> str:
    """A source line as compared: whitespace removed, ' made ", trailing , and ; dropped."""
    return re.sub(r"\s+", "", line).replace("'", '"').rstrip(",;")


def key(line: str) -> str:
    """Key of a source line: its norm, sha1 to 12 hex digits."""
    return hashlib.sha1(norm(line).encode()).hexdigest()[:12]


def names(pairs: list) -> dict:
    """Each path renamed in a list of commits' [(old, new)] changes -> its last name, in commit order."""
    nxt, out = {old: new for changes in pairs for old, new in changes if old and new and old != new}, {}
    # Follow each path's renames to its last name, stopping if a name comes round again
    for path in set(nxt) | set(nxt.values()):
        out[path], seen = path, {path}
        while out[path] in nxt and nxt[out[path]] not in seen:
            out[path] = nxt[out[path]]
            seen.add(out[path])
    return out


def role(commit: dict) -> str:
    """agent for a commit by a coding agent's account (GitHub login, else author name), otherwise developer."""
    agent = (
        commit["login"] in ("Copilot", "Claude", "Codex")
        if commit["login"]
        else commit["name"] in ("copilot-swe-agent[bot]", "anthropic-code-agent[bot]", "openai-code-agent[bot]")
    )
    return "agent" if agent else "developer"
