"""The repository's own linters: what it configures and runs in CI at the base, and what its configuration flags.

usage: imported by place
"""

import collections
import configparser
import json
import os
import re
import tomllib

from common import key
from measure.files import run, show, write
from place.lines import BLANK

COMPLEX_JAVA = {"CyclomaticComplexity", "CognitiveComplexity", "NPathComplexity"}
CLASS_RULES = {"GodClass", "TooManyMethods", "CouplingBetweenObjects", "DataClass"}
DEFAULTS = {
    "C901": ("max_complexity", 10),
    "PLR0912": ("max_branches", 12),
    "PLR0915": ("max_statements", 50),
    "PLR0911": ("max_returns", 6),
}


def configs(clone: str, sha: str) -> tuple[list, dict, dict, dict]:
    """The base's file listing, linter and build files, the linters it configures, and Ruff's files (with extends)."""
    listing = (
        run(["git", "-C", clone, "ls-tree", "-r", "--name-only", sha]).stdout.decode(errors="replace").splitlines()
    )
    # Ruleset files such as pmd.xml, config/pmd-rules.xml or build/custom-ruleset.xml
    rulesets = re.compile(r"(^|/)(pmd[^/]*|[^/]*ruleset[^/]*)\.xml$")
    # Rulesets anywhere, and root files such as tox.ini, .pylintrc, build.gradle.kts or .github/workflows/ci.yml
    base = {
        path: show(clone, sha, path) or b""
        for path in listing
        if rulesets.search(path)
        or re.fullmatch(
            r"pyproject\.toml|\.?ruff\.toml|\.flake8|setup\.cfg|tox\.ini|\.?pylintrc|\.pre-commit-config\.yaml|pom\.xml"
            r"|build\.gradle(\.kts)?|\.github/workflows/[^/]+\.ya?ml",
            path,
        )
    }
    cfg = {
        "ruff": {
            path: base[path]
            for path in ("pyproject.toml", "ruff.toml", ".ruff.toml")
            if path in base and (path != "pyproject.toml" or b"[tool.ruff" in base[path])
        },
        "flake8": {
            path: base[path]
            for path in (".flake8", "setup.cfg", "tox.ini")
            if path in base and (path == ".flake8" or b"[flake8" in base[path])
        },
        "pylint": {
            path: base[path]
            for path in (".pylintrc", "pylintrc", "pyproject.toml", "setup.cfg")
            if path in base
            and (
                path in (".pylintrc", "pylintrc")
                or path == "pyproject.toml"
                and b"[tool.pylint" in base[path]
                or path == "setup.cfg"
                and b"[pylint" in base[path]
            )
        },
        "pmd": {path: base[path] for path in base if rulesets.search(path) and b"<ruleset" in base[path]},
        "checkstyle": any(re.search(r"(^|/)checkstyle[^/]*\.xml$", path) for path in listing),
    }
    # Ruff's files without required-version lines, plus the files that lines such as extend = "configs/ruff.toml" name
    ruff = {path: re.sub(rb"(?m)^\s*required-version\s*=.*$", b"", blob) for path, blob in cfg["ruff"].items()}
    for blob in list(ruff.values()):
        ruff |= {
            extend.decode(): show(clone, sha, extend.decode())
            for extend in re.findall(rb'(?m)^\s*extend\s*=\s*"([^"]+)"', blob)
            if extend.decode() in listing and extend.decode() not in ruff
        }
    return listing, base, cfg, ruff


def ci(base: dict) -> dict:
    """Which of Ruff, flake8, pylint and PMD a CI workflow runs: directly, by pre-commit, or PMD by Maven or Gradle."""
    # Workflow files that name a lint tool, such as ruff check . or pre-commit run, joined and lowercased
    flows = b"\n".join(
        blob
        for path, blob in base.items()
        if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", path)
        and re.search(
            r"\b(ruff|flake8|pylint|black --check|pmd|checkstyle|spotbugs|spotless|pre-commit|mypy|lint)\b",
            blob.decode(errors="replace")[:200_000],
            re.I,
        )
    ).lower()
    build = b"\n".join(base.get(path, b"") for path in ("pom.xml", "build.gradle", "build.gradle.kts")).lower()
    # A tool runs when a workflow names it, or a workflow names pre-commit and .pre-commit-config.yaml names the tool
    runs = {
        name: bool(re.search(rb"\b" + name.encode() + rb"\b", flows))
        or b"pre-commit" in flows
        and name.encode() in base.get(".pre-commit-config.yaml", b"").lower()
        for name in ("ruff", "flake8", "pylint")
    }
    return runs | {
        "pmd": b"pmd" in flows or b"pmd" in build and bool(re.search(rb"\b(mvn|mvnw|gradle|gradlew)\b", flows))
    }


def setup_steps(clone: str, sha: str, listing: list, tooling: str) -> str | None:
    """Whether copilot-setup-steps at the base names a linter or formatter: lint, other, none (None: repo not read)."""
    steps = sorted(path for path in listing if re.fullmatch(r"\.github/workflows/copilot-setup-steps\.ya?ml", path))
    if tooling != "ok":
        return None
    if not steps:
        return "none"
    body = "\n".join(
        row
        for row in (show(clone, sha, steps[0]) or b"").decode(errors="replace").splitlines()
        if not row.strip().startswith("#")
    )
    return (
        "lint"
        if re.search(
            r"\b(ruff|flake8|pylint|pyflakes|pre-commit|prek|lintrunner|pmd|checkstyle|spotbugs|eslint|biome|golangci|rubocop|lint"
            r"|black|isort|ruff format|prettier|spotless|gofmt|google-java-format|format)\b",
            body,
            re.I,
        )
        else "other"
    )


def own_ruff(root: str, py: list) -> list:
    """(rule, path, line) of each hit of Ruff run with the repository's configuration."""
    out = run(["ruff", "check", "--no-cache", "--exit-zero", "--output-format", "json", *py], cwd=root).stdout.decode()
    return [
        (hit["code"], hit["filename"], hit["location"]["row"])
        for hit in (json.loads(out) if out.strip().startswith("[") else [])
        if hit.get("code")
    ]


def own_flake8(files: dict, root: str, py: list, folder: str, env: dict, codes: set) -> list:
    """(rule, path, line) of each hit of flake8 run with the repository's [flake8] options that change its report."""
    section = next(
        (
            parser["flake8"]
            for path in ("setup.cfg", "tox.ini", ".flake8")
            if path in files
            for parser in [configparser.RawConfigParser(strict=False)]
            if parser.read_string(files[path].decode("utf-8-sig", "replace")) or parser.has_section("flake8")
        ),
        {},
    )
    rebuilt = configparser.RawConfigParser()
    rebuilt["flake8"] = {
        name: value
        for name, value in section.items()
        if "\r" not in value
        and name.replace("_", "-").lower()
        in (
            "select ignore extend-select extend-ignore per-file-ignores exclude extend-exclude filename "
            "max-line-length max-doc-length max-complexity hang-closing indent-size builtins doctests disable-noqa"
        ).split()
    }
    with open(f"{folder}/flake8.cfg", "w") as handle:
        rebuilt.write(handle)
    out = run(
        ["flake8", "--config", f"{folder}/flake8.cfg", "--exit-zero", "--format=%(path)s|%(row)d|%(code)s", *py],
        cwd=root,
        env=env,
    ).stdout.decode()
    # Each row such as ./x.py|12|E501 as (E501, ./x.py, 12), keeping Ruff's codes and C901
    return [
        (code, path, int(row))
        for path, row, code in (
            hit.rsplit("|", 2) for hit in out.splitlines() if hit.count("|") >= 2 and hit.rsplit("|", 2)[1].isdigit()
        )
        if code in codes or code == "C901"
    ]


def headed(text: str) -> str:
    """A pylint configuration's text, or nothing when it has no section header (pylint cannot read it either)."""
    return text if re.search(r"(?m)^\s*\[", text) else ""


def pylint_options(path: str, blob: bytes) -> dict:
    """The pylint options of one configuration file (rc file, setup.cfg pylint sections, or pyproject tool.pylint)."""
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None, strict=False)
    parser.read_string("" if path == "pyproject.toml" else headed(blob.decode("utf-8-sig", "replace")))
    table = (
        tomllib.loads(blob.decode("utf-8-sig", "replace")).get("tool", {}).get("pylint", {})
        if path == "pyproject.toml"
        else {}
    )
    return {
        name: ",".join(map(str, value))
        if isinstance(value, list)
        else ("yes" if value else "no")
        if isinstance(value, bool)
        else str(value)
        for part in (table.values() if all(isinstance(value, dict) for value in table.values()) else [table])
        if isinstance(part, dict)
        for name, value in part.items()
    } | {
        name: value
        for part in parser.sections()
        if path != "setup.cfg" or part.startswith("pylint")
        for name, value in parser[part].items()
    }


def own_pylint(files: dict, root: str, py: list, folder: str, env: dict, codes: set) -> list:
    """(rule, path, line) of each pylint hit with a Ruff equivalent, run with the repository's allowlisted options."""
    path = next(path for path in (".pylintrc", "pylintrc", "pyproject.toml", "setup.cfg") if path in files)
    rebuilt = configparser.ConfigParser(interpolation=None)
    rebuilt["MAIN"] = {
        name: value
        for name, value in pylint_options(path, files[path]).items()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name)
        and "\r" not in value
        and name.replace("_", "-").lower()
        in (
            "additional-builtins allow-any-import-level allow-global-unused-variables allow-reexport-from-package "
            "allow-wildcard-with-all allowed-redefined-builtins analyse-fallback-blocks argument-naming-style "
            "argument-rgx attr-naming-style attr-rgx bad-names bad-names-rgxs callbacks "
            "check-protected-access-in-special-methods check-quote-consistency check-str-concat-over-line-jumps "
            "class-attribute-naming-style class-attribute-rgx class-const-naming-style class-naming-style class-rgx "
            "confidence const-naming-style const-rgx contextmanager-decorators defining-attr-methods "
            "deprecated-modules disable docstring-min-length dummy-variables-rgx enable exclude-protected "
            "exclude-too-few-public-methods expected-line-ending-format function-naming-style function-rgx "
            "generated-members good-names good-names-rgxs ignore ignore-comments ignore-docstrings ignore-imports "
            "ignore-long-lines ignore-mixin-members ignore-none ignore-on-opaque-inference ignore-paths "
            "ignore-patterns ignore-signatures ignored-argument-names ignored-checks-for-mixins ignored-classes "
            "ignored-modules ignored-parents include-naming-hint indent-after-paren indent-string init-import "
            "inlinevar-naming-style inlinevar-rgx known-standard-library known-third-party limit-inference-results "
            "logging-format-style logging-modules max-args max-attributes max-bool-expr max-branches max-line-length "
            "max-locals max-module-lines max-nested-blocks max-parents max-positional-arguments max-public-methods "
            "max-returns max-spelling-suggestions max-statements method-naming-style method-rgx min-public-methods "
            "min-similarity-lines missing-member-hint missing-member-hint-distance missing-member-max-choices "
            "mixin-class-rgx module-naming-style module-rgx name-group never-returning-functions no-docstring-rgx "
            "notes notes-rgx overgeneral-exceptions prefer-stubs preferred-modules property-classes py-version "
            "redefining-builtins-modules signature-mutators single-line-class-stmt single-line-if-stmt source-roots "
            "spelling-dict spelling-ignore-comment-directives spelling-ignore-words "
            "suggest-join-with-non-empty-separator timeout-methods valid-classmethod-first-arg "
            "valid-metaclass-classmethod-first-arg variable-naming-style variable-rgx"
        ).split()
    }
    with open(f"{folder}/pylintrc", "w") as handle:
        rebuilt.write(handle)
    out = run(
        ["pylint", "--rcfile", f"{folder}/pylintrc", "--output-format=json", "--exit-zero"]
        + ["--persistent=n", "--jobs=1", *py],
        cwd=root,
        env=env,
    ).stdout.decode()
    ruff_names = {
        "C0301": "E501",
        "W0611": "F401",
        "W0612": "F841",
        "E0602": "F821",
        "W0401": "F403",
        "W0614": "F405",
        "W0613": "ARG",
        "W0702": "E722",
        "W0102": "B006",
        "C0321": "E701",
        "C0303": "W291",
        "C0304": "W292",
        "C0305": "W391",
        "R1705": "RET505",
        "R1720": "RET506",
        "R1724": "RET507",
        "R1723": "RET508",
        "W0106": "B018",
        "C0410": "E401",
        "C0413": "E402",
        "W0104": "B018",
        "E0102": "F811",
        "W0404": "F811",
        "R1260": "C901",
    }
    # Each hit under its Ruff code, PL plus its message id if Ruff has it, else the mapped code, ARG as ARG001 to 005
    return [
        (code, hit["path"], hit["line"])
        for hit in (json.loads(out) if out.strip().startswith("[") else [])
        for rule in [
            "PL" + hit["message-id"] if "PL" + hit["message-id"] in codes else ruff_names.get(hit["message-id"])
        ]
        if rule
        for code in ([f"ARG00{number}" for number in range(1, 6)] if rule == "ARG" else [rule])
    ]


def own_pmd(rulesets: dict, root: str, java: list) -> list:
    """(rule, path, line) of each hit of PMD run with the repository's own rulesets."""
    out = run(
        ["pmd", "check", "-d", *java, "-R", ",".join(f"./{path}" for path in rulesets)]
        + ["-f", "json", "--no-progress", "--no-cache"],
        cwd=root,
    ).stdout.decode()
    return [
        (hit["rule"], item["filename"], hit["beginline"])
        for item in (json.loads(out).get("files", []) if out.strip().startswith("{") else [])
        for hit in item["violations"]
    ]


def flagged_by(clone: str, shas: list, units: list, cfg: dict, ruff: dict, tmp: str) -> dict:
    """Per lint problem, the repository's own linters that flag its (rule, file, key) at its introducing state; none when its pylint rc cannot be read."""
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "LANG": "C.UTF-8"}
    flagged, codes = (
        collections.defaultdict(list),
        {rule["code"] for rule in json.loads(run(["ruff", "rule", "--all", "--output-format", "json"]).stdout)},
    )
    if not (cfg["ruff"] or cfg["flake8"] or cfg["pylint"] or cfg["pmd"]) or any(
        not headed(blob.decode("utf-8-sig", "replace"))
        for path, blob in cfg["pylint"].items()
        if path in (".pylintrc", "pylintrc")
    ):
        return flagged
    for intro in sorted({unit["intro"] for unit in units if unit["kind"] == "lint"}):
        mine = [number for number, unit in enumerate(units) if unit["kind"] == "lint" and unit["intro"] == intro]
        got = {
            file: blob
            for file in sorted({units[member]["file"] for member in mine})
            for blob in [show(clone, shas[intro], file)]
            if blob is not None and len(blob) <= 400_000
        }
        root, folder = f"{tmp}/l{intro}/s", f"{tmp}/l{intro}/cfg"
        py, java = (
            [f"./{file}" for file in got if file.endswith(".py")],
            [f"./{file}" for file in got if file.endswith(".java")],
        )
        write(root, {**got, **ruff, **cfg["pmd"]})
        os.makedirs(folder)
        source = {file: open(f"{root}/{file}", encoding="utf-8", errors="replace").read().splitlines() for file in got}
        found = {}
        if py and ruff:
            found["ruff"] = own_ruff(root, py)
        if py and cfg["flake8"] and not ruff:
            found["flake8"] = own_flake8(cfg["flake8"], root, py, folder, env, codes)
        if py and cfg["pylint"] and not ruff:
            found["pylint"] = own_pylint(cfg["pylint"], root, py, folder, env, codes)
        if java and cfg["pmd"]:
            found["pmd"] = own_pmd(cfg["pmd"], root, java)
        for tool, hits in found.items():
            left = collections.Counter(
                (rule, file, key(source[file][row - 1]) if file in source and 0 < row <= len(source[file]) else BLANK)
                for rule, path, row in hits
                for file in [os.path.relpath(os.path.join(root, path), root)]
            )
            for number in mine:
                problem = (units[number]["rule"], units[number]["file"], units[number]["where"])
                if left[problem] > 0:
                    left[problem] -= 1
                    flagged[number].append(tool)
    return flagged


def coverage(units: list, text: dict, size: int) -> dict:
    """Per mapped smell of known survival: its mapped lint rules on a line naming it while both live, and all mapped."""
    complex_py = {"C901", "PLR0912", "PLR0915", "PLR0911"}
    smells = {
        "Complex method": (complex_py, COMPLEX_JAVA, "method"),
        "Complex conditional": (complex_py, COMPLEX_JAVA, "method"),
        "Long method": ({"PLR0915"}, set(), "method"),
        "Multifaceted abstraction": (set(), CLASS_RULES, "class"),
        "Insufficient modularization": (set(), CLASS_RULES, "class"),
        "Deficient encapsulation": (set(), {"DataClass"}, "class"),
        "Global state": ({"PLW0603"}, set(), "file"),
        "Feature envy": (set(), set(), "method"),
        "Long message chain": (set(), set(), "method"),
        "Broken hierarchy": (set(), set(), "class"),
        "Broken modularization": (set(), set(), "class"),
        "Cyclically-dependent modularization": (set(), set(), "class"),
    }
    lint, cover = collections.defaultdict(list), {}
    for number, unit in enumerate(units):
        if unit["kind"] == "lint":
            lint[unit["file"]].append((unit["rule"], text[number], unit["intro"], unit["removed"] or size))
    for number, unit in enumerate(units):
        if unit["kind"] != "smell" or unit["survives"] is None or unit["rule"].capitalize() not in smells:
            continue
        (py, java, scope), (cls, meth) = smells[unit["rule"].capitalize()], unit["where"].split("|", 1)
        # Lines naming the method such as defrun(self) in Python or voidrun( in Java, or the class such as classParser
        if scope == "method" and meth:
            pattern = re.compile(
                rf"^(async)?def{re.escape(meth)}\(" if unit["file"].endswith(".py") else rf"{re.escape(meth)}\("
            )
        elif scope == "class" and cls:
            pattern = re.compile(rf"class{re.escape(cls.split('.')[-1])}\b")
        else:
            pattern = None
        rules = py if unit["file"].endswith(".py") else java if unit["file"].endswith(".java") else set()
        hits = {
            rule
            for rule, said, start, stop in lint[unit["file"]]
            if rule in rules
            and start < (unit["removed"] or size)
            and unit["intro"] < stop
            and (pattern is None or pattern.search(said))
        }
        cover[number] = (hits, py if unit["file"].endswith(".py") else java)
    return cover


def ruff_settings(ruff: dict, tmp: str) -> tuple[set, dict]:
    """The rules Ruff's resolved settings enable, and its complexity limits."""
    write(f"{tmp}/settings", {**ruff, "x.py": b""})
    done = run(["ruff", "check", "--no-cache", "--show-settings", "x.py"], cwd=f"{tmp}/settings")
    dump = done.stdout.decode()
    # Codes such as (E501) in Ruff's enabled list, and limits such as linter.mccabe.max_complexity = 10
    listed = re.search(r"linter\.rules\.enabled\s*=\s*\[(.*?)\n\]", dump, re.S)
    enabled = set(re.findall(r"\(([A-Z]+[0-9]+)\)", listed[1])) if listed and not done.returncode else set()
    limit = {
        code: int(value[1])
        for code, (option, _) in DEFAULTS.items()
        if not done.returncode
        for value in [re.search(rf"linter\.(?:mccabe|pylint)\.{option}\s*=\s*(\d+)", dump)]
        if value
    }
    return enabled, limit


def legacy_settings(cfg: dict) -> tuple[set, dict]:
    """The mapped rules flake8's max-complexity and pylint's configuration enable, and their limits."""
    pylint = {
        "PLR0912": ("R0912", "too-many-branches", "max-branches"),
        "PLR0915": ("R0915", "too-many-statements", "max-statements"),
        "PLR0911": ("R0911", "too-many-return-statements", "max-returns"),
        "PLW0603": ("W0603", "global-statement", None),
    }
    enabled, limit = set(), {}
    for blob in cfg["flake8"].values():
        parser = configparser.RawConfigParser(strict=False)
        parser.read_string(blob.decode("utf-8", "replace"))
        depth = (
            int(parser.get("flake8", "max-complexity").strip()) if parser.has_option("flake8", "max-complexity") else 0
        )
        if depth > 0:
            enabled.add("C901")
            limit.update(C901=depth)
            break
    enabled |= set(pylint) if cfg["pylint"] else set()
    for path, blob in cfg["pylint"].items():
        parser = configparser.RawConfigParser(strict=False)
        parser.read_string("" if path.endswith(".toml") else headed(blob.decode("utf-8", "replace")))
        table = (
            tomllib.loads(blob.decode("utf-8", "replace")).get("tool", {}).get("pylint", {})
            if path.endswith(".toml")
            else {}
        )
        options = (
            {
                name.replace("_", "-"): value
                for part in (table.values() if isinstance(table, dict) else [])
                if isinstance(part, dict)
                for name, value in part.items()
            }
            | {name: value for name, value in table.items() if not isinstance(value, dict)}
            | {
                name: value
                for part in parser.sections()
                if "pylint" in part.lower() or part.upper() in ("MESSAGES CONTROL", "DESIGN", "MASTER")
                for name, value in parser.items(part)
            }
        )
        off = options.get("disable", "")
        off = {
            name.strip().lower()
            for name in re.split(r"[,\s]+", ",".join(off) if isinstance(off, list) else str(off))
            if name.strip()
        }
        for code, (message, label, option) in pylint.items():
            enabled -= {code} if off & {"all", message.lower(), label, "r", "design"} else set()
            if option and option in options and str(options[option]).strip().isdigit():
                limit[code] = int(str(options[option]).strip())
    return enabled, limit


def enabled_rules(cfg: dict, ruff: dict, tmp: str) -> tuple[set, set]:
    """The mapped rules the configuration enables, and those enabled at a threshold no looser than the default."""
    if ruff:
        enabled, limit = ruff_settings(ruff, tmp)
    elif cfg["flake8"] or cfg["pylint"]:
        enabled, limit = legacy_settings(cfg)
    else:
        enabled, limit = set(), {}
    for blob in cfg["pmd"].values():
        rules = blob.decode("utf-8", "replace")
        # Rules named such as ref="category/java/design.xml/GodClass", or by design.xml with no exclude name="GodClass"
        enabled |= {
            rule
            for rule in COMPLEX_JAVA | CLASS_RULES
            if re.search(rf'ref="[^"]*/{rule}"', rules)
            or re.search(r'ref="category/java/design\.xml"', rules)
            and rule not in re.findall(r'<exclude\s+name="([^"]+)"', rules)
        }
    strict = {
        rule for rule in enabled if rule not in DEFAULTS or limit.get(rule, DEFAULTS[rule][1]) <= DEFAULTS[rule][1]
    }
    return enabled, strict


def check(clone: str, tooling: str, shas: list, size: int, text: dict, tmp: str, units: list) -> tuple[dict, dict]:
    """The record's cfg, ci and setup, and per problem its rl, cover, enkind and enhit columns."""
    listing, base, cfg, ruff = configs(clone, shas[0])
    fields = {
        "cfg": sorted(name for name, value in cfg.items() if value),
        "ci": sorted(name for name, value in ci(base).items() if value),
        "setup": setup_steps(clone, shas[0], listing, tooling),
    }
    flagged = flagged_by(clone, shas, units, cfg, ruff, tmp)
    cover = coverage(units, text, size)
    enabled, strict = enabled_rules(cfg, ruff, tmp) if cover else (set(), set())
    columns = {
        number: [bool(flagged.get(number))]
        + (
            [int(bool(cover[number][0])), int(bool(cover[number][1] & enabled)), int(bool(cover[number][0] & strict))]
            if number in cover
            else [None] * 3
        )
        for number in range(len(units))
    }
    return fields, columns
