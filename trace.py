"""Stage 2: the life of each problem in a Copilot pull request.

States are the base (parent of the agent's first commit) and every commit from that commit on, each measured with
measure.tools.battery on the .py/.java files the agent's single-parent commits touched (sorted, at most 40, none over
400 kB at that state), followed through renames under their last name; a state that changes none of them reuses the
one before. A problem (kind, tool, rule, file, where) is introduced where its count rises at a single-parent agent
commit, one unit per new copy, unless a tool could not parse its file on either side; it is removed at the first state
from which that copy stays absent, states where its file did not parse giving no evidence (survives None when the last
state did not parse). An agent commit belongs to the latest AgentLogs session of the pull request's tasks created at
most two minutes after it. Record data/trace/<id>.json, tables in pandas split form:
  id, status      ok
  states {sha, role, merge, session, event, date}   base, then every commit from the agent's first
  files {file, new}   traced files; new = absent at the base under that name
  units {kind, tool, rule, file, where, intro, survives, removed, who, later, ss}
                  rule "<n> tokens" for duplicates; who = merge commit | developer | agent, same session | agent, after
                  a developer comment | agent, after CI | agent, other session (also an agent commit without a
                  session); later = introduced after the first session's last commit; ss = what started the
                  introducing session (comment | CI | other)
  refs {intro, ref, type, file}   RefactoringMiner at each single-parent agent commit, a row per file of each
                  refactoring (ref numbers them over the pull request)

usage: python trace.py [ids...] -> data/trace/<id>.json (with ids, printed instead)
"""

import collections
import json
import re
import shutil
import sys
import tempfile
from multiprocessing import Pool

import pandas as pd
import pyarrow.compute as compute
import pyarrow.dataset as dataset

from common import RAW, get, names, put, role, sample
from measure.files import changed, show, write
from measure.tools import battery, rm


def event(state: list) -> str:
    """What started a state's session: comment, CI or other."""
    return (
        "comment"
        if re.match(
            r"pull_request_comment|pull_request_review|code_review_fix_with_copilot|agent_task_post_session_steering",
            state[4] or "",
        )
        else "CI"
        if (state[4] or "").startswith("fix_failed_workflow")
        else "other"
    )


def one(pr: str) -> dict:
    """Trace one pull request and return its record."""
    raw, tmp = json.load(open(f"{RAW}commits/{pr}.json")), tempfile.mkdtemp()
    clone = RAW + "clones/" + raw["repo"].replace("/", "__")
    commits = raw["commits"][[role(commit) for commit in raw["commits"]].index("agent") :]
    shas, own = (
        [commits[0]["parents"][0]] + [commit["sha"] for commit in commits],
        [role(commit) == "agent" and len(commit["parents"]) == 1 for commit in commits],
    )
    pairs = [changed(clone, old, new) for old, new in zip(shas, shas[1:])]
    renamed = names(pairs)
    files = sorted(
        {
            renamed.get(path, path)
            for changes, mine in zip(pairs, own)
            if mine
            for pair in changes
            for path in pair
            if path
        }
    )[:40]
    paths = [path for path in sorted(set(renamed) | set(files)) if renamed.get(path, path) in files]
    sessions = (
        dataset.dataset(RAW + "agentlogs/agent_sessions")
        .to_table(
            columns={
                "id": compute.field("id"),
                "created": compute.field("created_at"),
                "event": compute.field("event", "type"),
            },
            filter=compute.field("task", "id").isin(sample().set_index("id").tasks[pr].split(";")),
        )
        .to_pandas()
        .sort_values("created", kind="stable")
    )
    states = [[shas[0], "base", None, None, None, None]]
    for commit in commits:
        last = sessions[
            sessions.created <= pd.Timestamp(commit["date"]).tz_localize(None) + pd.Timedelta(minutes=2)
        ].tail(1)
        states.append(
            [
                commit["sha"],
                role(commit),
                len(commit["parents"]) > 1,
                *(last[["id", "event"]].values[0].tolist() if role(commit) == "agent" and len(last) else [None, None]),
                commit["date"],
            ]
        )
    counts, unknown, dirs = [], [], []
    for index, sha in enumerate(shas):
        # A state that changes none of the traced files reuses the previous state's counts, unparsed files and tree
        if index and not any(renamed.get(path, path) in files for pair in pairs[index - 1] for path in pair if path):
            counts.append(counts[-1]), unknown.append(unknown[-1]), dirs.append(dirs[-1])
            continue
        write(
            f"{tmp}/{index}",
            {path: blob for path in paths for blob in [show(clone, sha, path)] if blob is None or len(blob) <= 400_000},
        )
        found, bad = battery(f"{tmp}/{index}")
        counts.append(
            collections.Counter(
                (kind, tool, rule, renamed.get(file, file), where) for kind, tool, rule, file, where, *_ in found
            )
        )
        unknown.append({renamed.get(file, file) for _, file in bad}), dirs.append(f"{tmp}/{index}")
    units, refs, total, end = [], [], 0, len(shas) - 1
    for index in range(1, len(shas)):
        if not own[index - 1] or dirs[index] == dirs[index - 1]:
            continue
        for key, now in counts[index].items():
            known = [state for state in range(index + 1, end + 1) if key[3] not in unknown[state]]
            # One unit per copy added at this commit, skipped when its file did not parse on either side or is untraced
            for level in range(counts[index - 1][key] + 1, now + 1):
                if key[3] in unknown[index] | unknown[index - 1] or key[3] not in files:
                    continue
                held, survives = (
                    [state for state in known if counts[state][key] >= level],
                    None if key[3] in unknown[end] else counts[end][key] >= level,
                )
                units.append(
                    [
                        *key,
                        index,
                        survives,
                        min(state for state in known if not held or state > held[-1]) if survives is False else None,
                    ]
                )
        located = rm(dirs[index - 1], dirs[index])
        refs += [
            [index, total + ref, kind, file]
            for ref, kind in dict.fromkeys((row[0], row[1]) for row in located)
            for file in sorted({row[3] for row in located if row[0] == ref} - {None})
        ]
        total += len({row[0] for row in located})
    shutil.rmtree(tmp)
    agent = [index for index, mine in enumerate([False] + own) if mine]
    # The last agent commit in the first agent commit's session, else the first agent commit, else past the last state
    first = (
        max(index for index in agent if states[index][3] == states[agent[0]][3])
        if agent and states[agent[0]][3]
        else agent[0]
        if agent
        else len(states)
    )
    rows = [
        [
            kind,
            tool,
            rule,
            file,
            where,
            intro,
            survives,
            removed,
            # Who removed the copy, by merge flag, role, same session as the introduction, then what started the session
            None
            if removed is None
            else "merge commit"
            if states[removed][2]
            else "developer"
            if states[removed][1] == "developer"
            else "agent, same session"
            if states[removed][3] and states[removed][3] == states[intro][3]
            else {
                "comment": "agent, after a developer comment",
                "CI": "agent, after CI",
                "other": "agent, other session",
            }[event(states[removed])],
            intro > first,
            event(states[intro]),
        ]
        for kind, tool, rule, file, where, intro, survives, removed in units
    ]
    return {
        "id": pr,
        "status": "ok",
        "states": {"columns": "sha role merge session event date".split(), "data": states},
        "files": {"columns": ["file", "new"], "data": [[file, show(clone, shas[0], file) is None] for file in files]},
        "units": {"columns": "kind tool rule file where intro survives removed who later ss".split(), "data": rows},
        "refs": {"columns": ["intro", "ref", "type", "file"], "data": refs},
    }


if __name__ == "__main__":
    with Pool(16) as pool:
        for rec in pool.imap_unordered(
            one, [pr for pr in sys.argv[1:] or list(sample().id) if sys.argv[1:] or get("trace", pr) is None]
        ):
            if sys.argv[1:]:
                print(json.dumps(rec), flush=True)
            else:
                put("trace", rec["id"], rec)
