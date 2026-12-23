"""Stage 1: what a change does to code quality.

A unit is a Copilot pull request, from the parent of the agent's first commit to its last commit, on the .py/.java files
that changed and that the agent's single-parent commits touched (sorted, at most 40, none over 400 kB), or a benchmark
run <sub>/<task> of inputs/subs.csv: its patch (gold: the developer's fix) on the task's base commit. Both trees go
through the tool battery and RefactoringMiner. Record data/measure/<unit>.json, tables in pandas split form:
  id, status              ok | no patch | patch failed | no .py/.java change
  base, end, added, deleted   Copilot: the change's first and last commit and its changed lines
  resolved, blank         runs: the task was resolved; an edit command of the run's trajectory typed a line of only
                          spaces or tabs (None without a trajectory)
  churn {file, n}         runs: lines added or deleted per patch file
  counts {kind, tool, rule, file, n}   problems introduced. Copilot: by (kind, tool, rule, file, where) outside every
                          file a tool could not parse, file kept for smells, rule dropped for duplicates. Runs
                          (benchmark key): smells by (file, class, method) outside DPy's unparsed files, lint by
                          (file, rule), duplicates by CPD block (its files joined by ;, its size)
  bad {side, tool, file}  files a tool could not parse (runs: DPy only; RefactoringMiner when a run was not measured)
  refs {ref, type, side, file, a, b, what}   RefactoringMiner 3.1.6: a row per location (runs: a row per
                          refactoring, no location)
  found {side, kind, tool, rule, file, where, a, b, blk, hit}, lines {file, deleted, added, deleted_left, added_right}
                          only when RefactoringMiner found a refactoring: problems removed (side before) and introduced
                          (after), smells at their declaration's lines, hit = the refactorings whose ranges on that side
                          overlap them; changed lines per file and those inside a refactoring's before or after ranges

usage: python -m measure [units...] -> data/measure/<unit>.json (with units, printed instead)
"""

import collections
import csv
import json
import os
import re
import shutil
import sys
import tempfile
from multiprocessing import Pool

from common import RAW, SCRATCH, TEST, get, put, role, sample
from measure.files import LANG, changed, repo, run, show, tab, write
from measure.tools import battery, rm, span


def surplus(mine: list, other: list) -> list:
    """Rows of mine beyond other's copies of the same (kind, tool, rule, file, where), earliest lines matched first."""
    left, out = collections.Counter(tuple(row[:5]) for row in other), []
    for row in sorted(mine, key=lambda found: (found[3], found[5] or 0)):
        left[tuple(row[:5])] -= 1
        if left[tuple(row[:5])] < 0:
            out.append(row)
    return out


def bench(found: list, drop: set) -> collections.Counter:
    """One tree's problems under the benchmark key: smells by (file, class, method), lint by (file, rule), CPD block."""
    blocks = collections.defaultdict(set)
    for kind, _, rule, file, *_, blk in found:
        if kind == "duplicate":
            blocks[rule, blk].add(file)
    return collections.Counter(
        [
            (kind, tool, rule, file, where if kind == "smell" else None)
            for kind, tool, rule, file, where, *_ in found
            # Every lint row, and smell rows outside the dropped files
            if kind == "lint" or kind == "smell" and file not in drop
        ]
        + [
            ("duplicate", "CPD", rule, ";".join(sorted(files)), blk.split(":", 1)[1])
            for (rule, blk), files in blocks.items()
        ]
    )


def pull(unit: str, before: str, after: str) -> dict:
    """Write a Copilot pull request's two trees to before and after; return its base and end commits."""
    raw = json.load(open(f"{RAW}commits/{unit}.json"))
    clone = RAW + "clones/" + raw["repo"].replace("/", "__")
    agent = [commit for commit in raw["commits"] if role(commit) == "agent"]
    base, end = agent[0]["parents"][0], agent[-1]["sha"]
    touched = {
        path
        for commit in agent
        if len(commit["parents"]) == 1
        for pair in changed(clone, commit["parents"][0], commit["sha"])
        for path in pair
        if path and LANG.search(path)
    }
    files = sorted({path for pair in changed(clone, base, end) if touched & set(pair) for path in pair if path})[:40]
    blobs = [(path, show(clone, base, path), show(clone, end, path)) for path in files]
    kept = [blob for blob in blobs if all(side is None or len(side) <= 400_000 for side in blob[1:])]
    write(before, {path: old for path, old, _ in kept})
    write(after, {path: new for path, _, new in kept})
    return {"base": base, "end": end}


def commands(trajectory: str) -> list:
    """The shell commands of a run's trajectory: function calls, tool calls and bash blocks of the assistant."""
    messages = json.loads(trajectory).get("messages") or []
    found = [
        json.loads(item["arguments"]).get("command") or ""
        for message in messages
        if isinstance(message.get("output"), list)
        for item in message["output"]
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]
    found += [
        json.loads(call["function"]["arguments"]).get("command") or ""
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]
    found += [
        command
        for message in messages
        if message.get("role") == "assistant" and isinstance(message.get("content"), str)
        for command in re.findall(r"```bash\n(.*?)```", message["content"], re.S)
    ]
    return found


def blank(command: str) -> bool:
    """Whether a shell command edits a source file and types a line of only spaces or tabs."""
    lines = command.split("\n")
    if len(lines) <= 2 or not any(line and not line.strip() for line in lines[1:-1]):
        return False
    # In-place edits, such as sed -i, perl -i -pe, patch -p1, git apply or python3 fix.py a.py <<EOF
    if re.search(
        r"\b(sed|perl)\s+(-\w*\s+)*-i|\bpatch\b\s+-|\bgit\s+apply\b|\bpython3?\s+(\S+\.py)\s+\S+\.py\b.*<<",
        command,
        re.S,
    ):
        return True
    # A heredoc written to a .py file, such as cat <<'EOF' > src/a.py, cat > src/a.py <<EOF or tee src/a.py <<EOF
    heredoc = re.search(
        r"<<-?\s*['\"]?\w+['\"]?.*?(>|\btee\b)\s*(\S+\.py)\b|(>|\btee\b)\s*(\S+\.py)\s*<<", command, re.S
    )
    if heredoc:
        target = (heredoc[2] or heredoc[4]).replace("/testbed/", "")
        if not (TEST.search(target) or SCRATCH.search(target)):
            return True
    # Inline Python, such as python -c or python3 - <<EOF, that writes a file with .write(, write_text( or open(f, "w")
    return bool(
        re.search(r"\bpython3?\s+(-c\b|-\s*<<|<<)", command)
        and re.search(r"\.write\(|write_text\(|open\([^)]*['\"][wa]\+?['\"]", command)
    )


def benchmark(unit: str, before: str, after: str) -> tuple[str, dict]:
    """Write a benchmark run's base and patched trees; return its benchmark, resolved, blank, status and churn."""
    sub, task = unit.rsplit("/", 1)
    bench_name, repo_name, base = json.load(open(RAW + "tasks.json"))[task]
    patch, report, trajectory = (
        open(path, encoding="utf-8", errors="replace", newline="").read() if os.path.exists(path) else ""
        for path in (f"{RAW}runs/{unit}/{name}" for name in ("patch.diff", "report.json", "traj.json"))
    )
    resolved = json.loads(report or "{}")
    fields = {
        "resolved": {"gold/swe": True, "gold/mswe": None}.get(sub, bool(resolved.get(task, resolved).get("resolved"))),
        "blank": int(any(blank(command) for command in commands(trajectory))) if trajectory else None,
    }
    paths = re.findall(r"^diff --git a/(\S+) b/\S+", patch, re.M)
    assert all(re.fullmatch(r"(?!/)(?!(.*/)?\.\.(/|$)).+", path) for path in paths), (
        "a patch path leaves the scratch tree"
    )
    write(before, {path: show(RAW + "clones/" + repo_name.replace("/", "__"), base, path) for path in paths})
    shutil.copytree(before, after)
    if not patch.strip():
        fields["status"] = "no patch"
    elif bench_name == "swe" and not any(path.endswith(".py") for path in paths):
        fields["status"] = "no .py/.java change"
    elif run(
        ["patch", "-p1", "-s", "-f", "-d", after], (patch + "\n" * (not patch.endswith("\n"))).encode()
    ).returncode:
        fields["status"] = "patch failed"
    else:
        fields["status"] = "ok"
    churn, file = {}, None
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            file = line.split(" b/")[-1]
            churn.setdefault(file, 0)
        elif file and line[:1] in "+-" and not line.startswith(("+++", "---")):
            churn[file] += 1
    fields["churn"] = tab("file n", churn.items() if fields["status"] == "ok" or bench_name == "mswe" else [])
    return bench_name, fields


def line_level(
    old: list, new: list, drop: set, lint_bad: set, copilot: bool, trees: tuple, located: list, path: str
) -> dict:
    """Removed and introduced problems with the refactorings they overlap; changed lines, also inside refactorings."""
    # Smells outside dropped files (with a file for runs), other rows outside files a non-DPy tool could not parse
    keep = [
        [
            row
            for row in rows
            if (row[3] not in drop and (copilot or row[3]) if row[0] == "smell" else row[3] not in lint_bad)
        ]
        for rows in (old, new)
    ]
    events = [
        (side, root, row)
        for side, root, mine, other in (("before", trees[0], keep[0], keep[1]), ("after", trees[1], keep[1], keep[0]))
        for row in surplus(mine, other)
    ]
    found = []
    for side, root, (kind, tool, rule, file, where, start, end, _) in events:
        lines = span(root, file, where) if kind == "smell" else (start, end)
        hit = sorted(
            {
                ref
                for ref, _, at, place, first, last in located
                if at == side and place == file and lines[0] is not None and first <= lines[1] and lines[0] <= last
            }
        )
        found.append([side, kind, tool, rule, file, where if kind == "smell" else None, *lines, None, hit])
    hunks, file = {}, None
    for line in (
        run(["git", "-C", path, "diff", "-U0", "-M", "--no-color", "HEAD~1", "HEAD"])
        .stdout.decode("utf-8", "replace")
        .split("\n")
    ):
        if line.startswith("+++ "):
            file = None if line[4:] == "/dev/null" else line[6:]
        elif line.startswith("@@") and file is not None:
            # A hunk header such as @@ -12,3 +12,4 @@ or @@ -5 +5 @@, a missing size meaning one line
            start, size, start2, size2 = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line).groups()
            sides = hunks.setdefault(file, (set(), set()))
            sides[0].update(range(int(start), int(start) + int(size or 1)))
            sides[1].update(range(int(start2), int(start2) + int(size2 or 1)))
    return {
        "found": tab("side kind tool rule file where a b blk hit", found),
        "lines": tab(
            "file deleted added deleted_left added_right",
            [
                (
                    file,
                    len(gone),
                    len(added),
                    # Changed lines on each side that fall inside a refactoring's range on that side of the file
                    *(
                        sum(
                            any(
                                at == side and place == file and first <= line <= last
                                for _, _, at, place, first, last in located
                            )
                            for line in lines
                        )
                        for side, lines in (("before", gone), ("after", added))
                    ),
                )
                for file, (gone, added) in hunks.items()
            ],
        ),
    }


def one(unit: str) -> dict:
    """Measure one unit and return its record."""
    tmp = tempfile.mkdtemp()
    before, after, rec, copilot = f"{tmp}/b", f"{tmp}/a", {"id": unit, "status": "ok"}, "/" not in unit
    bench_name, fields = (None, pull(unit, before, after)) if copilot else benchmark(unit, before, after)
    rec |= fields
    empty = {
        name: tab(cols, [])
        for name, cols in (
            ("counts", "kind tool rule file n"),
            ("bad", "side tool file"),
            ("refs", "ref type side file a b what"),
            ("found", "side kind tool rule file where a b blk hit"),
            ("lines", "file deleted added deleted_left added_right"),
        )
    }
    if rec["status"] != "ok":
        shutil.rmtree(tmp)
        return {
            **rec,
            **empty,
            "bad": tab("side tool file", [(None, "RefactoringMiner", None)] * (bench_name == "swe")),
        }
    path, located = repo(before, after), rm(before, after)
    for top in [] if copilot else (before, after):
        # Every file under the tree except hidden ones, without entering hidden or linked folders, kept if Python or Java
        for folder, dirs, names in os.walk(top):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            for name in names:
                leftover = os.path.join(folder, name)
                if (
                    not name.startswith(".")
                    and os.path.isfile(leftover)
                    and not name.endswith(".py" if bench_name == "swe" else ".java")
                ):
                    os.remove(leftover)
    (old, old_bad), (new, new_bad) = battery(before), battery(after)
    drop = {file for tool, file in old_bad + new_bad if copilot or tool == "DPy"}
    if copilot:
        rows = [
            line.split("\t")
            for line in run(["git", "-C", path, "diff", "--numstat", "-M", "HEAD~1", "HEAD"])
            .stdout.decode(errors="replace")
            .splitlines()
        ]
        rec["added"], rec["deleted"] = (sum(int(row[col]) for row in rows if row[col].isdigit()) for col in (0, 1))
        counts = collections.Counter(
            (kind, tool, None if kind == "duplicate" else rule, file if kind == "smell" else None)
            for kind, tool, rule, file, *_ in surplus(
                [row for row in new if row[3] not in drop], [row for row in old if row[3] not in drop]
            )
        )
    else:
        counts = collections.Counter()
        for problem, num in (bench(new, drop) - bench(old, drop)).items():
            counts[problem[:4]] += num
    rec |= {
        **empty,
        "counts": tab("kind tool rule file n", [(*problem, num) for problem, num in counts.items()]),
        "bad": tab(
            "side tool file",
            [
                (None, tool, file)
                for tool, file in sorted(set(map(tuple, old_bad + new_bad)))
                if copilot or tool == "DPy"
            ],
        ),
        "refs": tab(
            "ref type side file a b what",
            [row + [None] for row in located]
            if copilot
            else [
                (ref, kind, None, None, None, None, None)
                for ref, kind in dict.fromkeys((row[0], row[1]) for row in located)
            ],
        ),
    }
    if located:
        lint_bad = {file for tool, file in old_bad + new_bad if tool != "DPy"}
        rec |= line_level(old, new, drop, lint_bad, copilot, (before, after), located, path)
    shutil.rmtree(tmp)
    shutil.rmtree(path)
    return rec


if __name__ == "__main__":
    tasks = json.load(open(RAW + "tasks.json"))
    units = sys.argv[1:] or list(sample().id) + [
        f"{row['sub']}/{task}"
        for row in csv.DictReader(open("inputs/subs.csv"))
        for task, (bench_name, *_) in tasks.items()
        if bench_name == row["bench"]
    ]
    with Pool(16) as pool:
        for rec in pool.imap_unordered(one, [unit for unit in units if sys.argv[1:] or get("measure", unit) is None]):
            if sys.argv[1:]:
                print(json.dumps(rec), flush=True)
            else:
                put("measure", rec["id"], rec)
