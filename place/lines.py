"""Lines through a pull request's states: identity, problem anchors, where comments and annotations land, reviewability.

usage: imported by place
"""

import collections
import functools
import re

from common import key, norm
from measure.files import run, show

BLANK = key("")


@functools.lru_cache(maxsize=4096)
def lines(clone: str, sha: str, path: str) -> list | None:
    """A file's lines at a commit, None when the commit has no such file."""
    blob = show(clone, sha, path)
    return None if blob is None else blob.decode("utf-8", "replace").removesuffix("\n").split("\n") if blob else []


def declaration(text: list, where: str, added: set) -> int | None:
    """Line of a smell's method declaration (after its class's, added lines first), or its class's if it names none."""
    cls, meth = where.split("|", 1)
    found = (
        [
            number
            for number, line in enumerate(text, 1)
            if re.search(rf"\b(class|interface|enum|record)\s+{re.escape(cls.split('.')[-1])}\b", line)
        ]
        if cls
        else []
    )
    if not meth:
        return found[0] if found else None
    name = re.escape(meth.split("(")[0].split(".")[-1])
    # Lines of the first pattern with any, such as def run(self), List<String> run(int x) { or public run(
    hits = next(
        (
            hits
            for pattern in (
                rf"\bdef\s+{name}\s*\(",
                rf"^\s*(?!return\b|new\b|throw\b|else\b)[\w<>\[\],.?@ ]+\s{name}\s*\([^;]*$",
                rf"^\s*(public|protected|private)\s+{name}\s*\(",
            )
            for hits in [[number for number, line in enumerate(text, 1) if re.search(pattern, line)]]
            if hits
        ),
        [],
    )
    # With the class found, keep the hits below its line if any, else all hits
    hits = [number for number in hits if number > found[0]] or hits if found else hits
    return next((number for number in hits if number in added), hits[0] if hits else None)


def anchor(text: list, group: list, added: set) -> list:
    """Line numbers (or None) of one file's problems of one kind, tool and rule: smells by declaration, else by key."""
    if group[0]["kind"] == "smell":
        return [declaration(text, unit["where"], added) for unit in group]
    at = collections.defaultdict(list)
    for number, line in enumerate(text, 1):
        at[key(line)].append(number)
    # Per key, its line numbers with new lines first, then lines holding spaces before empty ones for the blank key
    left = {
        where: sorted(
            at[where],
            key=lambda number: (
                number not in added,
                where == BLANK and any(text[other - 1] for other in at[where]) and not text[number - 1],
                number,
            ),
        )
        for where in {unit["where"] for unit in group}
    }
    return [left[unit["where"]].pop(0) if left[unit["where"]] else None for unit in group]


def hunks(clone: str, old: str, new: str, paths: list) -> list:
    """(first, count, start, length) of each -U0 hunk of git's diff between two commits on some paths."""
    diff = run(
        ["git", "-C", clone, "diff", "-U0", "-M", "--no-color", old, new, "--", *(f"./{path}" for path in paths)]
    )
    # Old start, old count, new start and new count of each header such as @@ -12,3 +14 @@, a missing count being 1
    return [
        (int(old_at), int(old_n or 1), int(new_at), int(new_n or 1))
        for old_at, old_n, new_at, new_n in re.findall(
            r"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", diff.stdout.decode("utf-8", "replace")
        )
    ]


def carry(before: list, blocks: list, index: int, path: str) -> tuple[list, dict]:
    """A file's line ids after one commit's hunks (new ids for its new lines), and what each replaced id became."""
    kept, fate, pos = [], {}, 0
    for first, count, start, length in blocks:
        cut, minted = first - 1 if count else first, [(index, path, start + step) for step in range(length)]
        kept += before[pos:cut] + minted
        fate.update({line: minted for line in before[cut : cut + count]})
        pos = cut + count
    return kept + before[pos:], fate


def identities(clone: str, shas: list, pairs: list, renamed: dict, files: list, paths: list) -> tuple:
    """Line ids per state and file, what replaced ids became, new lines per state and file, and names per state."""
    ids = [
        {
            path: [(0, path, number) for number in range(1, len(text) + 1)]
            for path in paths
            for text in [lines(clone, shas[0], path)]
            if text is not None
        }
    ]
    fates, added = [{}], collections.defaultdict(set)
    for index, changes in enumerate(pairs, 1):
        now, fresh, fate = dict(ids[-1]), {}, {}
        for old, new in changes:
            if renamed.get(new or old, new or old) not in files:
                continue
            if new is None:
                fate.update({line: [] for line in ids[-1].get(old, [])})
                now.pop(old, None)
                continue
            before = ids[-1].get(old, []) if old else []
            kept, moved = carry(
                before, hunks(clone, shas[index - 1], shas[index], sorted({old, new} - {None})), index, new
            )
            fate.update(moved)
            if len(kept) != len(lines(clone, shas[index], new)):
                kept = [(index, new, number) for number in range(1, len(lines(clone, shas[index], new)) + 1)]
                fate.update({line: [] for line in before})
            fresh[new] = kept
            added[index, new] |= {line[2] for line in kept if line[:2] == (index, new)}
            if old and old != new:
                now.pop(old, None)
        ids.append({**now, **fresh})
        fates.append(fate)
    named = [{renamed.get(path, path): path for path in reversed(list(state))} for state in ids]
    return ids, fates, added, named


def group_key(unit: dict) -> tuple:
    """What problems are anchored together: smells per file, others per file, kind, tool and rule."""
    return (unit["file"], *((None,) if unit["kind"] == "smell" else (unit["kind"], unit["tool"], unit["rule"])))


def anchors(clone: str, shas: list, units: list, ids: list, named: list, added: dict) -> tuple[dict, dict]:
    """Each problem's line id at its introducing state (None if not found) and that line's text as compared."""
    groups, line, text = collections.defaultdict(list), {}, {}
    for number, unit in enumerate(units):
        groups[unit["intro"], *group_key(unit)].append(number)
    for (intro, file, *_), members in groups.items():
        path = named[intro].get(file)
        text_at = lines(clone, shas[intro], path) or [] if path else []
        for number, found in zip(members, anchor(text_at, [units[member] for member in members], added[intro, path])):
            line[number] = ids[intro][path][found - 1] if found and 0 < found <= len(ids[intro][path]) else None
            text[number] = norm(lines(clone, shas[intro], path)[found - 1]) if line[number] else ""
    return line, text


def landing(comments: list, notes: list, files: list, shas: list, ids: list) -> tuple[dict, set]:
    """Inline comments by the line id they were made on; line ids CI annotations mark (spans of at most 20 lines)."""
    spot = {sha: index for index, sha in enumerate(shas)}
    land, marked = collections.defaultdict(list), set()
    for note in comments:
        if (
            note["user_type"] in ("User", "Bot")
            and note["original_commit"] in spot
            and note["side"] == "RIGHT"
            and note["original_line"]
        ):
            found = ids[spot[note["original_commit"]]].get(note["path"], [])
            land[found[note["original_line"] - 1] if note["original_line"] <= len(found) else None].append(note)
    for note in notes:
        if note["path"] in files and note["start"] and note["sha"] in spot:
            found, last = ids[spot[note["sha"]]].get(note["path"], []), note["end"] or note["start"]
            marked |= {
                found[number - 1]
                for number in (range(note["start"], last + 1) if last - note["start"] < 20 else [note["start"]])
                if 0 < number <= len(found)
            }
    return land, marked


def changes(clone: str, base: str, sha: str, files: list) -> tuple[dict, dict]:
    """Per file of the pull request's -U3 diff from the base to a state: the lines of its hunks and its added lines."""
    blocks, plus, path, position = collections.defaultdict(set), collections.defaultdict(set), None, 0
    diff = run(
        [
            "git",
            "-C",
            clone,
            "diff",
            "-U3",
            "-M",
            "--no-color",
            "--no-ext-diff",
            base,
            sha,
            "--",
            *(f"./{file}" for file in files),
        ]
    )
    for row in diff.stdout.decode("utf-8", "replace").split("\n"):
        # Rows such as +++ b/x.py set the file and headers such as @@ -5,2 +7,4 @@ set the new start 7 and length 4
        found = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", row)
        if row.startswith("+++ ") or found:
            path = (row[6:] if row.startswith("+++ b/") else None) if row.startswith("+++ ") else path
            position = int(found[1]) if found else position
            blocks[path] |= set(range(int(found[1]), int(found[1]) + int(found[2] or 1))) if found and path else set()
        elif path and row[:1] in (" ", "+"):
            plus[path] |= {position} if row[0] == "+" else set()
            position += 1
    return blocks, plus


def reviewable(clone: str, shas: list, units: list, comments: list, size: int) -> dict:
    """Per problem of known survival: 1 if its anchor is in the diff when introduced, last present or commented on."""
    spot = {sha: index for index, sha in enumerate(shas)}
    shown = sorted({spot[note["original_commit"]] for note in comments if note["original_commit"] in spot})
    states, want, spans = {}, collections.defaultdict(set), {}
    for number, unit in enumerate(units):
        if unit["survives"] is None:
            continue
        end = unit["removed"] or size
        states[number] = [unit["intro"], end - 1] + [state for state in shown if unit["intro"] <= state < end]
        for state in states[number]:
            want[state].add(number)
    for state, members in sorted(want.items()):
        blocks, plus = changes(clone, shas[0], shas[state], sorted({units[member]["file"] for member in members}))
        group = collections.defaultdict(list)
        for number in members:
            group[group_key(units[number])].append(number)
        for (file, *_), numbers in group.items():
            text_at = lines(clone, shas[state], file)
            if text_at is None:
                continue
            for number, found in zip(numbers, anchor(text_at, [units[member] for member in numbers], plus[file])):
                spans[number, state] = None if found is None else int(found in blocks[file])
    return {
        number: max([spans[number, state] for state in wanted if spans.get((number, state)) in (0, 1)], default=None)
        for number, wanted in states.items()
    }
