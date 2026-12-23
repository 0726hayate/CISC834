"""How each removed problem went: the refactoring ring, the compare API's class of its file, and the T1 identity check.

usage: imported by place
"""

import collections
import difflib
import json
import os
import re

from common import key
from fetch import download
from measure.files import show, write
from measure.tools import miner, span
from place.lines import BLANK


def simple(name: str) -> str:
    """The last part of a dotted class name, empty for a module."""
    return "" if (name or "").split(".")[-1] in ("__module__", "module") else (name or "").split(".")[-1]


def diff_class(entry: dict) -> str:
    """How GitHub's compare diff shows a file: deleted, renamed, no patch, whitespace only, layout only or changed."""
    old, new = (
        "".join(row[1:] for row in (entry.get("patch") or "").splitlines() if row.startswith(sign)) for sign in "-+"
    )
    if entry["status"] == "removed":
        return "deleted"
    if entry["status"] == "renamed" and not entry.get("changes"):
        return "renamed"
    if entry.get("patch") is None:
        return "no patch"
    if re.sub(r"\s+", "", old) == re.sub(r"\s+", "", new):
        return "whitespace only"
    if re.sub(r"[\s'\",()\\]+", "", old) == re.sub(r"[\s'\",()\\]+", "", new):
        return "layout only"
    return "changed"


def ring_of(unit: dict, found: list, root: str) -> tuple | None:
    """Ring and refactoring types of a removed problem from RefactoringMiner's left-side locations in its file."""
    if not any(loc["filePath"] == unit["file"] for ref in found for loc in ref["leftSideLocations"]):
        return None
    before = f"{root}/{unit['file']}"
    source = open(before, encoding="utf-8", errors="replace").read().split("\n") if os.path.isfile(before) else []
    hits = [row for row, code in enumerate(source, 1) if key(code) == unit["where"]]
    if unit["kind"] == "smell":
        located = [
            block
            for block in [span(root, unit["file"], unit["where"])]
            if unit["where"] != "|" and block[0] is not None
        ]
    else:
        located = [(row, row) for row in hits] if 0 < len(hits) <= 5 and unit["where"] != BLANK else []
    locs = [
        (loc, ref["type"])
        for ref in found
        for loc in ref["leftSideLocations"]
        if loc["filePath"] == unit["file"]
        and not (unit["file"].endswith(".py") and loc["startLine"] <= 1 and loc["endLine"] >= len(source) - 1)
    ]
    # Refactoring types whose location overlaps the problem's lines, first of other locations, then of declarations
    hit = [
        [
            kind
            for loc, kind in locs
            if (loc["codeElementType"] in ("METHOD_DECLARATION", "TYPE_DECLARATION")) == decl
            and any(loc["startLine"] <= last and first <= loc["endLine"] for first, last in located)
        ]
        for decl in (False, True)
    ]
    # unlocated without lines, none without locations, ring 1 or ring 2 by what overlaps, else file
    ring = (
        "unlocated" if not located else "none" if not locs else "ring 1" if hit[0] else "ring 2" if hit[1] else "file"
    )
    return ring, sorted(set(hit[0] or hit[1])) if ring in ("ring 1", "ring 2") else []


def rings(
    clone: str, shas: list, states: list, units: list, trace: dict, repo: str, tmp: str
) -> tuple[dict, dict, dict]:
    """Per removed problem: its ring, the refactoring types of that ring, and the compare API's class of its file."""
    ring, rtypes, how = {}, {}, {}
    for state in sorted({unit["removed"] for unit in units if unit["removed"] is not None}):
        gone, merge = [number for number, unit in enumerate(units) if unit["removed"] == state], states[state][2]
        ring |= {number: "merge commit" if merge else "none" for number in gone}
        rtypes |= {number: [] for number in gone}
        body = (
            None
            if merge
            else download(f"https://api.github.com/repos/{repo}/compare/{shas[state - 1]}...{shas[state]}")
        )
        entries = json.loads(body).get("files") or [] if body else []
        classes = {entry["filename"]: diff_class(entry) for entry in entries}
        # Each problem's file class by its name or old name, gone if the compare call failed, else file not in diff
        how |= {
            number: "gone"
            if body is None
            else classes.get(units[number]["file"])
            or next(
                (
                    classes[entry["filename"]]
                    for entry in entries
                    if entry.get("previous_filename") == units[number]["file"]
                ),
                "file not in diff",
            )
            for number in gone
            if not merge
        }
        if states[state][1] == "agent":
            refd = {row[3] for row in trace["refs"]["data"] if row[0] == state}
        else:
            refd = {units[member]["file"] for member in gone}
        need = [number for number in gone if units[number]["file"] in refd and not merge]
        if not need:
            continue
        sides = {
            file: (show(clone, shas[state - 1], file), show(clone, shas[state], file))
            for file in sorted(refd | {units[member]["file"] for member in need})
        }
        sides = {
            file: pair for file, pair in sides.items() if all(blob is None or len(blob) <= 400_000 for blob in pair)
        }
        write(f"{tmp}/r{state}/b", {file: pair[0] for file, pair in sides.items()})
        write(f"{tmp}/r{state}/a", {file: pair[1] for file, pair in sides.items()})
        found = miner(f"{tmp}/r{state}/b", f"{tmp}/r{state}/a")
        for number in need:
            placed = ring_of(units[number], found, f"{tmp}/r{state}/b")
            if placed:
                ring[number], rtypes[number] = placed
    return ring, rtypes, how


def renames(clone: str, shas: list, paths: list, tmp: str, state: int) -> tuple[set, set]:
    """RefactoringMiner's method moves ((class, method) to (class, method)) and class moves at a commit."""
    for side in (state - 1, state):
        if not os.path.isdir(f"{tmp}/s{side}"):
            write(
                f"{tmp}/s{side}",
                {
                    path: blob
                    for path in paths
                    for blob in [show(clone, shas[side], path)]
                    if blob is None or len(blob) <= 400_000
                },
            )
    methods, classes = set(), set()
    for ref in miner(f"{tmp}/s{state - 1}", f"{tmp}/s{state}"):
        said = ref["description"][:300]
        # Method names and owner classes in a description such as Rename Method run() renamed to go() in class a.B
        called = re.findall(r"\b([A-Za-z_$][\w$]*)\(", said)
        owners = [simple(name) for name in re.findall(r"(?:from|in) class ([\w.$]+)", said)] or ["", ""]
        if re.match(r"(Rename|Move|Move And Rename|Pull Up|Push Down) Method ", said) and len(called) >= 2:
            methods.add(((owners[0], called[0]), (owners[-1], called[1])))
        # Old and new class in a description such as Rename Class a.B renamed to a.C or Move Class a.B moved to c.B
        moved = re.match(
            r"(?:Rename|Move|Move And Rename) Class ([\w.$]+) (?:renamed to|moved to|moved and renamed to) ([\w.$]+)",
            said,
        )
        classes |= {(simple(moved[1]), simple(moved[2]))} if moved else set()
    return methods, classes


def same_smell(first: dict, second: dict, moves: tuple, carried: bool) -> bool:
    """Whether a new smell continues a removed one: class and method equal or moved, in the same or a renamed file."""
    (old_cls, old_meth), (new_cls, new_meth) = (
        (simple(unit["where"].split("|", 1)[0]), unit["where"].split("|", 1)[1]) for unit in (first, second)
    )
    methods, classes = moves
    if ((old_cls, old_meth), (new_cls, new_meth)) in methods:
        return True
    if not old_meth and not new_meth and (old_cls, new_cls) in classes:
        return True
    return (
        (old_meth == new_meth or any(before[1] == old_meth and after[1] == new_meth for before, after in methods))
        and (old_cls == new_cls or (old_cls, new_cls) in classes)
        and (first["file"] == second["file"] or carried)
    )


def identity(unit: dict) -> tuple:
    """What a continuing problem must share: kind, rule (none for duplicates) and tool (lint only)."""
    return (
        unit["kind"],
        None if unit["kind"] == "duplicate" else unit["rule"],
        unit["tool"] if unit["kind"] == "lint" else None,
    )


def t1(
    clone: str,
    shas: list,
    paths: list,
    units: list,
    ids: list,
    fates: list,
    named: list,
    line: dict,
    text: dict,
    tmp: str,
) -> list:
    """T1 pairs [removed, new]: a removed problem continued by one introduced at its removing commit, closest first."""
    born, candidates = collections.defaultdict(list), []
    for number, unit in enumerate(units):
        born[(*identity(unit), unit["intro"])].append(number)
    for old, unit in enumerate(units):
        if unit["removed"] is not None:
            candidates += [(old, new) for new in born[(*identity(unit), unit["removed"])]]
    moves = {
        state: renames(clone, shas, paths, tmp, state)
        for state in sorted({units[old]["removed"] for old, _ in candidates if units[old]["kind"] == "smell"})
    }
    scored = []
    for old, new in candidates:
        first, second, state = units[old], units[new], units[old]["removed"]
        if first["kind"] == "smell":
            was, now = named[state - 1].get(first["file"]), named[state].get(second["file"])
            carried = bool(was and now and was != now and set(ids[state - 1][was]) & set(ids[state][now]))
            ok = same_smell(first, second, moves[state], carried)
        else:
            ok = bool(
                line[old] and line[new] and (line[old] == line[new] or line[new] in fates[state].get(line[old], []))
            )
        ratio = difflib.SequenceMatcher(
            None,
            *[
                unit["where"].replace("|", ".", 1) if unit["kind"] == "smell" else text[number]
                for number, unit in ((old, first), (new, second))
            ],
        ).ratio()
        scored += [(-ratio, old, new)] if ok and (first["kind"] == "smell" or ratio >= 0.5) else []
    pairs, used = [], set()
    for _, old, new in sorted(scored):
        if old not in used and ("new", new) not in used:
            used |= {old, ("new", new)}
            pairs.append([old, new])
    return pairs
