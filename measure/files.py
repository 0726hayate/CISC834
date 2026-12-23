"""Commands, git reads and written trees: what every stage uses to rebuild the files before and after a change.

usage: imported by measure, trace and place
"""

import os
import re
import subprocess
import tempfile

LANG = re.compile(r"\.(java|py)$")


def run(cmd: list, data: bytes = None, cwd: str = None, env: dict = None) -> subprocess.CompletedProcess:
    """A command run to completion (at most 15 minutes), output captured, without the TOKEN and KEY variables."""
    return subprocess.run(
        cmd,
        input=data,
        capture_output=True,
        timeout=900,
        cwd=cwd,
        env=env or {name: value for name, value in os.environ.items() if not re.search("TOKEN|KEY", name, re.I)},
    )


def tab(cols: str, rows) -> dict:
    """A table in pandas split form."""
    return {"columns": cols.split(), "data": [list(row) for row in rows]}


def show(clone: str, sha: str, path: str) -> bytes | None:
    """A file at a commit of a clone, None when the commit has no such file."""
    done = run(["git", "-C", clone, "show", f"{sha}:{path}"])
    return None if done.returncode else done.stdout


def write(root: str, files: dict) -> None:
    """Write {path: bytes} under root, leaving out files absent (None) at that revision."""
    os.makedirs(root, exist_ok=True)
    for path, blob in files.items():
        if blob is not None:
            os.makedirs(os.path.dirname(f"{root}/{path}"), exist_ok=True)
            open(f"{root}/{path}", "wb").write(blob)


def changed(clone: str, old: str, new: str) -> list:
    """(old path, new path) of each .py/.java file changed between two commits, outside vendored and generated paths."""
    out = run(["git", "-C", clone, "diff", "--name-status", "-M", old, new]).stdout.decode(errors="replace")
    pairs = []
    for line in out.splitlines():
        kind, *paths = line.split("\t")
        # Old and new path by status letter (R100 becomes R), None for an added or deleted side, copies skipped
        pair = {"R": paths[:2], "A": [None, *paths], "D": [*paths, None], "M": paths * 2}.get(kind.rstrip("0123456789"))
        if not pair or not LANG.search(pair[1] or pair[0]):
            continue
        # Vendored and generated paths, such as lib/vendor/six.py, proto/api_pb2.py or src/Schema.generated.java
        if not re.search(
            r"\.min\.js$|/vendor/|/node_modules/|/third_party/|/dist/|/build/|\.pb\.|_pb2\.py$|\.generated\.",
            pair[1] or pair[0],
        ):
            pairs.append(pair)
    return pairs


def repo(before: str, after: str) -> str:
    """A scratch git repository whose two commits hold tree before, then tree after; returns its path."""
    path = tempfile.mkdtemp()
    run(["git", "init", "-q", path])
    for tree in (before, after):
        run(["git", f"--git-dir={path}/.git", f"--work-tree={tree}", "add", "-A"])
        run(
            ["git", f"--git-dir={path}/.git", "-c", "user.name=x", "-c", "user.email=x@x"]
            + ["commit", "-q", "--allow-empty", "-m", tree]
        )
    return path
