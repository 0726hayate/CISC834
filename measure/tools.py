"""The analysis tools, one function each (DPy, Ruff, DesigniteJava, PMD, CPD, RefactoringMiner), and smell spans.

usage: imported by measure, trace and place
"""

import ast
import csv
import glob
import json
import os
import re
import shutil
import sys

from common import key
from measure.files import repo, run

csv.field_size_limit(sys.maxsize)


def miner(before: str, after: str) -> list:
    """RefactoringMiner 3.1.6's refactorings from tree before to tree after, as its JSON reports them."""
    path = repo(before, after)
    head = run(["git", "-C", path, "rev-parse", "HEAD"]).stdout.decode().strip()
    run(
        ["java", "-Xmx3g", "-jar", "/opt/refactoring-miner-3.1.6-all.jar", "-c", path, head, "-json", path + "/rm.json"]
    )
    refs = [ref for commit in json.load(open(path + "/rm.json"))["commits"] for ref in commit["refactorings"]]
    shutil.rmtree(path)
    return refs


def rm(before: str, after: str) -> list:
    """A row [ref, type, side, file, a, b] per RefactoringMiner location; a refactoring with none gets an empty row."""
    rows = []
    for ref, found in enumerate(miner(before, after)):
        located = [
            [ref, found["type"], side, loc["filePath"], loc["startLine"], loc["endLine"]]
            for side, locs in (("before", "leftSideLocations"), ("after", "rightSideLocations"))
            for loc in found[locs]
        ]
        rows += located or [[ref, found["type"], None, None, None, None]]
    return rows


def dpy(root: str, py: list) -> tuple[list, list]:
    """DPy's smells under root, and the non-blank Python files it could not parse (module LOC 0)."""
    run(["DPy", "analyze", "-i", root, "-o", root + "_dpy"])
    out = {os.path.basename(path): json.load(open(path)) for path in glob.glob(root + "_dpy/*.json")}
    # Files with a module row (no class) of more than zero lines of code in DPy's metrics
    parsed = {
        os.path.relpath(row["File"], root)
        for name, rows in out.items()
        if name.endswith("_class_module_metrics.json")
        for row in rows
        if not row.get("Class") and int(row.get("LOC") or 0) > 0
    }
    bad = [
        ["DPy", os.path.relpath(path, root)]
        for path in py
        if open(path, "rb").read().strip() and os.path.relpath(path, root) not in parsed
    ]
    found = [
        [
            "smell",
            "DPy",
            row.get("Smell", ""),
            os.path.relpath(row["File"], root) if row.get("File") else "",
            f"{row.get('Class', '')}|{row.get('Method', '') or row.get('Function', '')}",
            None,
            None,
            None,
        ]
        for name, rows in out.items()
        if "smells" in name
        for row in rows
    ]
    return found, bad


def ruff(root: str) -> tuple[list, list]:
    """Ruff 0.15.12's lint (rules E, F, W, C90, PL, SIM, B, RET, ARG, ERA) under root, and its invalid-syntax files."""
    items = json.loads(
        run(
            ["ruff", "check", "--isolated", "--no-cache", "--exit-zero", "--output-format", "json"]
            + ["--select", "E,F,W,C90,PL,SIM,B,RET,ARG,ERA", root]
        ).stdout
    )
    bad = [["ruff", os.path.relpath(item["filename"], root)] for item in items if item["code"] == "invalid-syntax"]
    found = [
        [
            "lint",
            "ruff",
            item["code"],
            os.path.relpath(item["filename"], root),
            None,
            item["location"]["row"],
            item["end_location"]["row"],
            None,
        ]
        for item in items
    ]
    return found, bad


def designite(root: str) -> list:
    """DesigniteJava's implementation, design and testability smells under root."""
    run(["java", "-jar", "/opt/DesigniteJava.jar", "-i", root, "-o", root + "_dj", "-d"])
    return [
        [
            "smell",
            "DesigniteJava" if row["File"] else "DPy",
            row["Smell"],
            os.path.relpath(row["File"], root) if row["File"] else "",
            f"{row['Class']}|{row.get('Method', '')}",
            None,
            None,
            None,
        ]
        for name in ("ImplementationSmells", "DesignSmells", "TestabilitySmells")
        for path in glob.glob(f"{root}_dj/{name}.csv")
        for row in csv.DictReader(open(path, encoding="utf-8", errors="replace"))
    ]


def pmd(root: str) -> tuple[list, list]:
    """PMD 7.28.0's quickstart rules plus eight design rules under root, and the files it could not process."""
    design = [
        "CognitiveComplexity",
        "CyclomaticComplexity",
        "NPathComplexity",
        "ExcessiveParameterList",
        "GodClass",
        "TooManyMethods",
        "CouplingBetweenObjects",
        "DataClass",
    ]
    rules = ",".join(["rulesets/java/quickstart.xml"] + [f"category/java/design.xml/{rule}" for rule in design])
    report = json.loads(
        run(["pmd", "check", "-d", root, "-f", "json", "--no-progress", "--no-cache", "-R", rules]).stdout
    )
    bad = [["PMD", os.path.relpath(error["filename"], root)] for error in report["processingErrors"]]
    found = [
        [
            "lint",
            "PMD",
            hit["rule"],
            os.path.relpath(item["filename"], root),
            None,
            hit["beginline"],
            hit["endline"],
            None,
        ]
        for item in report["files"]
        for hit in item["violations"]
    ]
    return found, bad


def cpd(root: str, py: list, java: list) -> list:
    """CPD's duplicates of 50 or more tokens under root, per language: a row per copy, its block "n:lines:tokens"."""
    blocks = []
    for lang, files in (("python", py), ("java", java)):
        if not files:
            continue
        out = run(
            ["pmd", "cpd", "--minimum-tokens", "50", "--language", lang, "--dir", root]
            + ["--format", "xml", "--no-fail-on-violation"]
        ).stdout.decode(errors="replace")
        # Each duplication in CPD's XML, such as <duplication lines="12" tokens="80"> up to </duplication>
        blocks += re.findall(r'<duplication lines="(\d+)" tokens="(\d+)">(.*?)</duplication>', out, re.S)
    return [
        [
            "duplicate",
            "CPD",
            f"{tokens} tokens",
            os.path.relpath(attrs["path"], root),
            None,
            int(attrs["line"]),
            int(attrs["endline"]),
            f"{index}:{lines}:{tokens}",
        ]
        for index, (lines, tokens, body) in enumerate(blocks)
        # A row per <file line="3" endline="14" path="/r/a.py"/> tag of each duplication, its attributes as a dict
        for tag in re.findall(r"<file\b[^>]*>", body)
        for attrs in [dict(re.findall(r'(\w+)="([^"]*)"', tag))]
    ]


def battery(root: str) -> tuple[list, list]:
    """Every tool on the tree at root: rows [kind, tool, rule, file, where, a, b, blk] and [tool, file] unparsed."""
    found, bad = [], []
    py, java = glob.glob(root + "/**/*.py", recursive=True), glob.glob(root + "/**/*.java", recursive=True)
    if py:
        for rows, unparsed in (dpy(root, py), ruff(root)):
            found += rows
            bad += unparsed
    if java:
        found += designite(root)
        rows, unparsed = pmd(root)
        found += rows
        bad += unparsed
    found += cpd(root, py, java)
    source = {
        file: open(f"{root}/{file}", encoding="utf-8", errors="replace").read().splitlines()
        for file in {row[3] for row in found if row[0] != "smell"}
    }
    keyed = []
    for row in found:
        if row[0] == "smell":
            keyed.append(row)
            continue
        lines = source[row[3]]
        keyed.append([*row[:4], key(lines[row[5] - 1] if 0 < row[5] <= len(lines) else ""), *row[5:]])
    return keyed, bad


def decls(node: ast.AST, cls: str, out: dict) -> dict:
    """(class, name) -> (first, last line) of every class and function under a Python node, the first of a name kept."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            out.setdefault((child.name, ""), (child.lineno, child.end_lineno))
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault((cls, child.name), (child.lineno, child.end_lineno))
        decls(child, child.name if isinstance(child, ast.ClassDef) else cls, out)
    return out


def py_span(source: str, name: str, meth: str) -> tuple:
    """First and last line of a Python method (in its class, at module level, then anywhere) or class."""
    found = decls(ast.parse(source), "", {})
    if not meth:
        return found.get((name, "")) or (None, None)
    return (
        found.get((name, meth))
        or found.get(("", meth))
        or next((lines for (_, function), lines in found.items() if function == meth), None)
        or (None, None)
    )


def java_span(source: str, name: str, meth: str) -> tuple:
    """First and last line of a Java method or class, by brace matching from the first line declaring it."""
    lines = source.split("\n")
    # A call such as save( for a method, else a declaration such as public class Parser or record Parser
    pattern = rf"\b{re.escape(meth)}\s*\(" if meth else rf"\b(class|interface|enum|record)\s+{re.escape(name)}\b"
    for first, line in enumerate(lines):
        stripped = line.strip()
        if not re.search(pattern, line) or stripped.startswith(("//", "*", "return ", "new ")):
            continue
        if meth and stripped.endswith(";"):
            continue
        depth, opened = 0, False
        for last in range(first, min(len(lines), first + 3000)):
            # The line without string and char literals such as "a{" or '}', cut at //
            code = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "", lines[last]).split("//")[0]
            if meth and not opened and ";" in code and "{" not in code:
                break
            depth, opened = depth + code.count("{") - code.count("}"), opened or "{" in code
            if opened and depth <= 0:
                return first + 1, last + 1
    return None, None


def span(root: str, file: str, where: str) -> tuple:
    """First and last line of a smell's method (or class if it names none) in a file under root, else (None, None)."""
    cls, meth = where.split("|")
    name = "" if cls.split(".")[-1] in ("__module__", "module") else cls.split(".")[-1]
    if not os.path.isfile(f"{root}/{file}"):
        return None, None
    source = open(f"{root}/{file}", encoding="utf-8", errors="replace").read()
    return py_span(source, name, meth) if file.endswith(".py") else java_span(source, name, meth)
