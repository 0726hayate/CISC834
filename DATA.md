# Data

What each folder under `data/` holds. Every record is one JSON file per unit; tables are in pandas split form
(`{"columns": [...], "data": [[...], ...]}`).

## data/raw/ (not shipped; `fetch.py` downloads it)

```
Pinned: AgentLogs sessions (risenlab/agentlogs @26d873c4), SWE-bench Verified (@c104f840), Multi-SWE-bench Java
(@56ff018c), the predictions and results of multi-swe-bench/experiments @6a7d5566 (MopenHands Gemini-2.5-Pro's
predictions are a Git LFS object, fetched from GitHub's LFS host and checked by sha256). Not pinned: GitHub
(pull-request commit lists, blobless clones; blobs are fetched when a stage first reads them) and the SWE-bench
submissions bucket (patches, reports, trajectories). Layout:
  raw/agentlogs/agent_sessions/*.parquet
  raw/commits/<pr>.json         {repo, commits: [{sha, parents, login, name, date}]}, oldest first (GitHub lists at
                                most 250)
  raw/clones/<owner>__<name>/   every commit a pull request or a task needs
  raw/hf/swe, raw/hf/mswe       the two benchmarks' task files
  raw/mswe/<sub>.jsonl, .results.json   a Multi-SWE-bench submission's predictions and results
  raw/tasks.json                {task: [bench, repo, base commit]}
  raw/runs/<unit>/patch.diff, report.json, traj.json   a run's patch (gold: the developer's fix), its result, its
                                trajectory
With units only those are fetched; files already there are kept. --github holds the code that made data/github/ once
(people's logins blanked, bot logins kept); it is kept to show how, never to be run again: GitHub has deleted older
check records, so a new fetch would lose data.
```

## data/measure/ (`python -m measure`)

```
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
```

## data/trace/ (`python trace.py`)

```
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
```

## data/github/ (shipped, never refetched)

```
Built once by `fetch.py --github` from GitHub's API for the merged pull requests of the sample; it is shipped and must
not be refetched, because GitHub has deleted older check records. People's logins are blanked (None); bot logins are
kept. No comment, review or annotation text is stored. Tables in pandas split form:
  id, status     ok | gone (GitHub returned no record)
  reviews {user, user_type, state, at, text, mention}   each review: the reviewer's login if a bot, its account type,
                 its state, when it was submitted, whether it has a body, whether the body mentions @copilot
  comments {id, path, line, original_line, side, original_commit, user, user_type, at, reply_to, mention}
                 each inline review comment and where it sits; mention only for people's comments
  conv {at, mention, text}   each conversation comment: when, whether it mentions @copilot, whether it has a body
  checks {sha, name, app, conclusion, at}   each check run on the commits from the agent's first commit on
  ann {sha, path, start, end, level, rule}   annotations of lint or quality runs, of quality apps, and of security runs
                 that are not GitHub Actions or that failed; rule = the first rule id in the title or message
```

## data/place/ (`python -m place`)

```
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
```

## Tables the report builds (`report/frames.py`)

```
states    one row per trace state: id, i, sha, role, merge, session, event, date; lf, pyf, jvf, tf = a lint or quality,
          Python linter, Java linter, or tests or build check failed at that commit.
changes   one row per measured change (Copilot PR, benchmark run, developer fix): id, src, sub, task, language, status,
          lines, ll, l2, lp, smells, lint, dup, problems, any, refd, w293; Copilot: pool columns, level, ok, traced, first,
          last, month, kept, cfg, ci, setup and, for PRs with a GitHub record, rev, chg, subst, appr, ins, conv, cop, lran,
          lfail, tfail, pyl, inline, tsub; runs: subs.csv columns, resolved, scratch, blank. Run counts and lines are over
          production files (of the run's language) only.
problems  one row per problem a measured change introduced: id, kind, tool, rule, name, group, file.
units     one row per problem in a trace: the trace and place unit, comment flags cp, cin, crv, cag, cbo (person,
          @copilot instruction, Copilot reviewer, agent reply, other bot on the line) and cpb, cinb, crvb, cagb, cbob (the
          same, posted before its removal), fb (flagged before removal), t1, t1r and t1who (fate, removing state and
          remover when removed problems continued by a new one at the same commit are chained), pf and qf (present while a
          linter check of its language, or any lint or quality check, failed), name, group, ws (removed by its writing
          session), fnew, and the PR's columns.
refs      one row per refactoring: id, ref, type; for changes with line-level data, ni, nl, ns, nd (a new problem, lint,
          smell or duplicate on its after-side lines), nr (an existing problem removed from its before-side lines), rn (its
          after-side lines), size (log of 1 + the change's changed lines in that data, all files).
measured  the Copilot PRs with a measured change; python, java: the benchmark runs of agents.
rq2       the RQ2 base: units of merged, measured PRs of the seven model levels whose survival is known; prs: their PRs.
```
