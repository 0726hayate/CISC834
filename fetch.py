"""Stage 0: download into data/raw/ what the later stages read; none of it ships.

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

usage: GITHUB_TOKEN=... python fetch.py [units...] -> data/raw/
"""

import collections
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

from common import RAW, get, put, role, sample

WEB = httpx.Client(transport=httpx.HTTPTransport(retries=3), follow_redirects=True, timeout=300)


def headers(url: str) -> dict:
    """The GitHub token, for api.github.com only; it goes into this header and nowhere else."""
    return (
        {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"]} if url.startswith("https://api.github.com/") else {}
    )


def download(url: str, dest: str = None) -> bytes | None:
    """The body of url, None unless the server answers 200; with dest, read from there if present, else saved there."""
    if dest and os.path.exists(dest):
        return open(dest, "rb").read()
    response = WEB.get(url, headers=headers(url))
    if response.status_code == 200 and dest:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest + ".tmp", "wb").write(response.content)
        os.replace(dest + ".tmp", dest)
    return response.content if response.status_code == 200 else None


def pages(url: str) -> list:
    """Every item of a paginated GitHub list, 100 a page."""
    items = []
    while url:
        response = WEB.get(url, headers=headers(url), params={"per_page": 100} if "per_page" not in url else None)
        items += response.json()["check_runs"] if "/check-runs?" in str(response.url) else response.json()
        url = response.links.get("next", {}).get("url")
    return items


def clone(repo: str, depth: int, refs: list) -> None:
    """Fetch commits or pull-request heads of github.com/<repo>, trees but no blobs, into raw/clones/."""
    # A repository name such as octo/my.repo, and refs that are a full commit sha or a pull request head refspec
    assert re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", repo) and all(
        re.fullmatch(r"[0-9a-f]{40}|\+refs/pull/\d+/head:refs/pull/\d+", ref) for ref in refs
    )
    path = RAW + "clones/" + repo.replace("/", "__")
    subprocess.run(["git", "init", "-q", path])
    subprocess.run(["git", "-C", path, "remote", "add", "origin", f"https://github.com/{repo}"], capture_output=True)
    subprocess.run(["git", "-C", path, "config", "extensions.partialClone", "origin"])
    subprocess.run(
        ["git", "-C", path, "fetch", "-q", "--filter=blob:none", f"--depth={depth}", "origin", *refs],
        capture_output=True,
    )


if __name__ == "__main__":
    snapshot_download(
        "risenlab/agentlogs",
        repo_type="dataset",
        revision="26d873c4774c19038b3bfe53acf5931bf5d5798f",
        local_dir=RAW + "agentlogs",
        allow_patterns="agent_sessions/*",
    )
    swe = pd.read_parquet(
        hf_hub_download(
            "princeton-nlp/SWE-bench_Verified",
            "data/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision="c104f840cc67f8b6eec6f759ebc8b2693d585d4a",
            local_dir=RAW + "hf/swe",
        )
    )
    # Every task line of the Java files of Multi-SWE-bench, files in name order
    mswe = [
        json.loads(line)
        for path in sorted(
            os.scandir(
                snapshot_download(
                    "ByteDance-Seed/Multi-SWE-bench",
                    repo_type="dataset",
                    revision="56ff018c04a38e27ada1e9d0a6d5839a51f88f0d",
                    local_dir=RAW + "hf/mswe",
                    allow_patterns="java/*.jsonl",
                )
                + "/java"
            ),
            key=lambda entry: entry.name,
        )
        for line in open(path)
    ]
    tasks = {
        **{row.instance_id: ["swe", row.repo, row.base_commit] for row in swe.itertuples()},
        **{task["instance_id"]: ["mswe", f"{task['org']}/{task['repo']}", task["base"]["sha"]] for task in mswe},
    }
    json.dump(tasks, open(RAW + "tasks.json", "w"))
    subs = {row["sub"]: row for row in csv.DictReader(open("inputs/subs.csv"))}
    pool = sample().set_index("id")
    units = [unit for unit in sys.argv[1:] if unit != "--github"] or list(pool.index) + [
        f"{sub}/{task}" for sub, row in subs.items() for task, (bench, *_) in tasks.items() if bench == row["bench"]
    ]
    prs, runs = [unit for unit in units if "/" not in unit], [unit for unit in units if "/" in unit]

    todo = [pr for pr in prs if get("raw/commits", pr) is None]
    with ThreadPoolExecutor(8) as threads:
        for pr, commits in zip(
            todo,
            threads.map(
                pages, [f"https://api.github.com/repos/{pool.repo[pr]}/pulls/{pool.number[pr]}/commits" for pr in todo]
            ),
        ):
            put(
                "raw/commits",
                pr,
                {
                    "repo": pool.repo[pr],
                    "commits": [
                        {
                            "sha": commit["sha"],
                            "parents": [parent["sha"] for parent in commit["parents"]],
                            "login": (commit["author"] or {}).get("login"),
                            "name": commit["commit"]["author"]["name"],
                            "date": commit["commit"]["committer"]["date"],
                        }
                        for commit in commits
                    ],
                },
            )
    # Per repository, the clone depth (its longest pull request plus five commits) and the refs to fetch
    wanted = collections.defaultdict(lambda: [1, []])
    for pr in prs:
        wanted[pool.repo[pr]][0] = max(wanted[pool.repo[pr]][0], len(get("raw/commits", pr)["commits"]) + 5)
        wanted[pool.repo[pr]][1].append(f"+refs/pull/{pool.number[pr]}/head:refs/pull/{pool.number[pr]}")
    for _, task in (unit.rsplit("/", 1) for unit in runs):
        wanted[tasks[task][1]][1] += [tasks[task][2]] * (tasks[task][2] not in wanted[tasks[task][1]][1])
    with ThreadPoolExecutor(8) as threads:
        list(threads.map(clone, wanted, *zip(*wanted.values())))

    fixes = {**dict(zip(swe.instance_id, swe.patch)), **{task["instance_id"]: task["fix_patch"] or "" for task in mswe}}
    for unit in runs:
        if unit.startswith("gold/"):
            os.makedirs(f"{RAW}runs/{unit}", exist_ok=True)
            open(f"{RAW}runs/{unit}/patch.diff", "w", newline="").write(fixes[unit.rsplit("/", 1)[1]])
    jobs = [
        [
            (
                f"https://swe-bench-submissions.s3.amazonaws.com/{unit[4:].rsplit('/', 1)[0]}/logs/{unit.rsplit('/', 1)[1]}/{name}",
                f"{RAW}runs/{unit}/{name}",
            )
        ]
        for unit in runs
        if unit.startswith("swe/")
        for name in ("patch.diff", "report.json")
    ]
    # For each SWE-bench run of a submission with trajectories, the three places its trajectory may be
    jobs += [
        [
            (
                f"{subs[sub]['traj'].replace('s3://swe-bench-submissions/', 'https://swe-bench-submissions.s3.amazonaws.com/')}/{name}",
                f"{RAW}runs/{unit}/traj.json",
            )
            for name in (f"{task}/{task}.traj.json", f"{task}.traj.json", f"{task}.json")
        ]
        for unit in runs
        if unit.startswith("swe/")
        for sub, task in [unit.rsplit("/", 1)]
        if subs[sub]["traj"]
    ]
    with ThreadPoolExecutor(16) as threads:
        # Per job, download its URLs in turn and stop at the first that answers
        list(threads.map(any, [(download(url, dest) for url, dest in options) for options in jobs]))

    for sub in sorted({unit.rsplit("/", 1)[0] for unit in runs if unit.startswith("mswe/")}):
        name, lfs = sub[5:], sub == "mswe/20250426_MopenHands_Gemini-2.5-Pro"
        at = f"multi-swe-bench/experiments/6a7d5566f62fa76f4192302cf763051b98e4facc/evaluation/java/verified/{name}/"
        body = download(
            ("https://media.githubusercontent.com/media/" if lfs else "https://raw.githubusercontent.com/")
            + at
            + "all_preds.jsonl",
            f"{RAW}mswe/{name}.jsonl",
        )
        assert (
            not lfs
            or hashlib.sha256(body).hexdigest() == "d60d481e36e0a22ef79a92145d0dff76946ee24f6ee45b447ffc1cc13a5cb3a2"
        )
        preds = {
            pred["instance_id"]: pred["model_patch"] or ""
            for pred in map(json.loads, filter(str.strip, body.decode("utf-8", "replace").split("\n")))
        }
        resolved = set(
            json.loads(
                download(
                    f"https://raw.githubusercontent.com/{at}results/results.json", f"{RAW}mswe/{name}.results.json"
                )
            )["resolved"]
        )
        for unit in runs:
            if unit.rsplit("/", 1)[0] == sub:
                os.makedirs(f"{RAW}runs/{unit}", exist_ok=True)
                open(f"{RAW}runs/{unit}/patch.diff", "w", newline="").write(preds.get(unit.rsplit("/", 1)[1], ""))
                json.dump({"resolved": unit.rsplit("/", 1)[1] in resolved}, open(f"{RAW}runs/{unit}/report.json", "w"))

    if "--github" in sys.argv:
        # A mention such as @copilot or @Copilot, but not inside a word or path like me@copilot.com or x/@copilot
        mention = re.compile(r"(?<![\w/])@copilot\b", re.I)
        kinds = [
            (
                "lint or quality",
                r"lint|ruff|flake8|pylint|black|isort|mypy|pmd|checkstyle|spotless|spotbugs|sonar|code ?quality|codacy|deepsource"
                r"|codeclimate|pre-commit|format|style|typecheck|type-check|pyright",
            ),
            (
                "security",
                r"codeql|analyze \(|security|gitguardian|snyk|dependency"
                r"|secret|trivy|semgrep|bandit|scorecard",
            ),
        ]
        for pr in pool.index[pool.merged]:
            api, number, commits = (
                f"https://api.github.com/repos/{pool.repo[pr]}",
                pool.number[pr],
                get("raw/commits", pr)["commits"],
            )
            reviews, comments, conv = (
                pages(f"{api}/{path}")
                for path in (f"pulls/{number}/reviews", f"pulls/{number}/comments", f"issues/{number}/comments")
            )
            checks = {
                commit["sha"]: pages(f"{api}/commits/{commit['sha']}/check-runs")
                for commit in commits[[role(note) for note in commits].index("agent") :]
            }
            kind = {
                run["id"]: next(
                    (name for name, pattern in kinds if re.search(pattern, (run["name"] or "").lower())), "other"
                )
                for runs_of in checks.values()
                for run in runs_of
            }
            # A row per annotation of lint runs, quality app runs, and failed or non-Actions security runs
            ann = [
                [
                    sha,
                    item["path"],
                    item["start_line"],
                    item["end_line"],
                    item["annotation_level"],
                    # The first rule id in the title or message, such as E501, [MissingDocstring] or (UnusedImportCheck)
                    next(
                        (
                            group
                            for text in (item["title"], item["message"])
                            for found in [
                                re.search(
                                    r"\b([A-Z]{1,4}\d{3,4})\b|\[([A-Z][A-Za-z]+)\]|\(([A-Z][A-Za-z]+(?:Rule|Check)?)\)",
                                    text or "",
                                )
                            ]
                            if found
                            for group in found.groups()
                            if group
                        ),
                        None,
                    ),
                ]
                for sha, runs_of in checks.items()
                for run in runs_of
                if (run["output"] or {}).get("annotations_count")
                and (
                    kind[run["id"]] == "lint or quality"
                    or (run["app"] or {}).get("slug")
                    in {
                        "sonarqubecloud",
                        "sonarcloud",
                        "codacy-production",
                        "deepsource-io",
                        "codefactor-io",
                        "codeclimate",
                        "github-advanced-security",
                        "qodana-cloud",
                    }
                    or kind[run["id"]] == "security"
                    and ((run["app"] or {}).get("slug") != "github-actions" or run["conclusion"] == "failure")
                )
                for item in pages(f"{api}/check-runs/{run['id']}/annotations")
            ]
            put(
                "github",
                pr,
                {
                    "id": pr,
                    "status": "ok",
                    "reviews": {
                        "columns": ["user", "user_type", "state", "at", "text", "mention"],
                        "data": [
                            [
                                None
                                if (review["user"] or {}).get("type") == "User"
                                else (review["user"] or {}).get("login"),
                                (review["user"] or {}).get("type"),
                                review["state"],
                                review["submitted_at"],
                                bool((review["body"] or "").strip()),
                                bool(mention.search(review["body"] or "")),
                            ]
                            for review in reviews
                        ],
                    },
                    "comments": {
                        "columns": [
                            "id",
                            "path",
                            "line",
                            "original_line",
                            "side",
                            "original_commit",
                            "user",
                            "user_type",
                            "at",
                            "reply_to",
                            "mention",
                        ],
                        "data": [
                            [
                                note["id"],
                                note["path"],
                                note["line"],
                                note["original_line"],
                                note["side"],
                                note["original_commit_id"],
                                None
                                if (note["user"] or {}).get("type") == "User"
                                else (note["user"] or {}).get("login"),
                                (note["user"] or {}).get("type"),
                                note["created_at"],
                                note.get("in_reply_to_id"),
                                bool(mention.search(note["body"] or ""))
                                if (note["user"] or {}).get("type") == "User"
                                else None,
                            ]
                            for note in comments
                        ],
                    },
                    "conv": {
                        "columns": ["at", "mention", "text"],
                        "data": [
                            [
                                note["created_at"],
                                bool(mention.search(note["body"] or "")),
                                bool((note["body"] or "").strip()),
                            ]
                            for note in conv
                        ],
                    },
                    "checks": {
                        "columns": ["sha", "name", "app", "conclusion", "at"],
                        "data": [
                            [sha, run["name"], (run["app"] or {}).get("slug"), run["conclusion"], run["completed_at"]]
                            for sha, runs_of in checks.items()
                            for run in runs_of
                        ],
                    },
                    "ann": {"columns": ["sha", "path", "start", "end", "level", "rule"], "data": ann},
                },
            )
