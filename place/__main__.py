"""Stage 3: what touched each traced problem's line, for the RQ2 base.

The RQ2 base is the merged traced pull requests of the main and newer models whose repository was measured, with a
problem of known survival. Lines are followed from the base through every state by git's -U0 hunks (a line keeps its
identity until a hunk replaces it). A problem is anchored at its introducing state on the line whose key is its where
(lint and duplicates: the copies in order, that state's new lines first, a blank line holding spaces first for the
empty key) or on its method's or class's declaration line (smells). Record data/place/<id>.json, tables in pandas
split form:
  id, status     ok
  cfg, ci        linters the repository configures at the base (ruff, flake8, pylint, pmd, checkstyle) and those a
                 CI workflow runs
  setup          .github/workflows/copilot-setup-steps at the base names a linter or formatter: lint | other | none
                 (None: not read)
  t1 [[k_removed, k_new]]   a removed problem continued by a new one at its removing commit: same kind and rule (any
                 token count for duplicates), and for lint and duplicates the -U0 hunk maps the one's line onto the
                 other's and their lines are at least .5 similar (difflib), for smells the class and method map
                 through RefactoringMiner's rename and move records there; one to one, most similar first
  units {k, loc, diff, ring, rtypes, how, ann, rl, cover, enkind, enhit}
    loc          anchored (None in pull requests without an inline comment)
    diff         the anchor lies in a hunk of the pull request's diff (base to state, -U3) at the introducing state,
                 at the last state it is present, or at a state an inline comment was made on (None: unknown
                 survival or never anchored)
    ring         for removed problems: merge commit | ring 1 (a RefactoringMiner left-side location other than a
                 method or type declaration overlaps the problem's lines before its removing commit) | ring 2 (only
                 such declarations do) | file | none | unlocated; rtypes = the refactoring types of that ring
    how          for removals not by a merge commit, GitHub's compare diff of the removing commit, the problem's
                 file: deleted | renamed | whitespace only | layout only | changed | no patch | file not in diff | gone
    ann          a CI annotation (a span of at most 20 lines, else its first line) lands on the anchor
    rl           lint problems the repository's own Ruff, flake8, pylint or PMD configuration flags at the
                 introducing state (rule, file, key)
    cover, enkind, enhit   design and complexity smells of known survival: an introduced lint problem of a mapped
                 rule on a line naming the smell's method or class while both are present; the configuration
                 enables a mapped rule; one enabled at a threshold no looser than the default covers it
  comments {k, who, before}   each inline comment on an anchored problem's line at any time: person | instruction
                 (@copilot) | reviewer (Copilot's review) | agent (Copilot's reply) | bot; before = posted before the
                 removing commit

usage: GITHUB_TOKEN=... python -m place [ids...] -> data/place/<id>.json (with ids, printed instead)
"""

import json
import re
import shutil
import sys
import tempfile
from multiprocessing import Pool

import pandas as pd

from common import MAIN6, NEWER, RAW, get, names, put, sample
from measure.files import changed
from place.lines import anchors, identities, landing, reviewable
from place.linters import check
from place.removals import rings, t1


def one(pr: str) -> dict:
    """Place one pull request's problems and return its record."""
    trace, hub, pool = get("trace", pr), get("github", pr) or {}, sample().set_index("id").loc[pr]
    # The repository reads as owner/name such as octo-org/my.repo, and each state is a 40-digit hex sha
    assert re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", pool.repo)
    assert all(re.fullmatch(r"[0-9a-f]{40}", row[0]) for row in trace["states"]["data"])
    states = trace["states"]["data"]
    units = [dict(zip(trace["units"]["columns"], row)) for row in trace["units"]["data"]]
    files = [row[0] for row in trace["files"]["data"]]
    comments, notes = (
        [dict(zip(hub[name]["columns"], row)) for row in hub[name]["data"]] if hub else []
        for name in ("comments", "ann")
    )
    clone, shas, tmp, size = (
        RAW + "clones/" + pool.repo.replace("/", "__"),
        [row[0] for row in states],
        tempfile.mkdtemp(),
        len(states),
    )
    pairs = [changed(clone, old, new) for old, new in zip(shas, shas[1:])]
    renamed = names(pairs)
    paths = [path for path in sorted(set(renamed) | set(files)) if renamed.get(path, path) in files]
    ids, fates, added, named = identities(clone, shas, pairs, renamed, files, paths)
    line, text = anchors(clone, shas, units, ids, named, added)
    land, marked = landing(comments, notes, files, shas, ids)
    review = reviewable(clone, shas, units, comments, size)
    ring, rtypes, how = rings(clone, shas, states, units, trace, pool.repo, tmp)
    pairs_t1 = t1(clone, shas, paths, units, ids, fates, named, line, text, tmp)
    fields, columns = check(clone, pool.tooling, shas, size, text, tmp, units)
    shutil.rmtree(tmp)
    rows = [
        [
            number,
            None if not comments else bool(line[number]),
            review.get(number),
            ring.get(number),
            rtypes.get(number),
            how.get(number),
            line[number] in marked,
            *columns[number],
        ]
        for number in range(len(units))
    ]
    return {
        "id": pr,
        "status": "ok",
        **fields,
        "t1": pairs_t1,
        "units": {"columns": "k loc diff ring rtypes how ann rl cover enkind enhit".split(), "data": rows},
        "comments": {
            "columns": ["k", "who", "before"],
            "data": [
                [
                    number,
                    # reviewer or agent (a reply) for Copilot, then bot, instruction (a mention), else person
                    ("reviewer" if note["reply_to"] in (None, "None") else "agent")
                    if note["user"] in ("Copilot", "copilot-pull-request-reviewer[bot]")
                    else "bot"
                    if note["user_type"] == "Bot"
                    else "instruction"
                    if note["mention"]
                    else "person",
                    unit["removed"] is None or pd.Timestamp(note["at"]) < pd.Timestamp(states[unit["removed"]][5]),
                ]
                for number, unit in enumerate(units)
                if comments and line[number]
                for note in land[line[number]]
            ],
        },
    }


if __name__ == "__main__":
    pool = sample().set_index("id")
    # Merged pull requests of the main and newer models with tooling ok and a traced problem of known survival
    ready = [
        pr
        for pr in pool.index[pool.merged & pool.tooling.eq("ok") & pool.model.isin(MAIN6 + NEWER)]
        if (trace := get("trace", pr))
        and trace["status"] == "ok"
        and any(row[6] is not None for row in trace["units"]["data"])
    ]
    with Pool(16) as workers:
        for rec in workers.imap_unordered(
            one, [pr for pr in sys.argv[1:] or ready if sys.argv[1:] or get("place", pr) is None]
        ):
            if sys.argv[1:]:
                print(json.dumps(rec), flush=True)
            else:
                put("place", rec["id"], rec)
