"""Shared tables and statistics: the trace states, measured changes, problems, traced problems, refactorings and the RQ2 base.

usage: imported by report.data, report.rq1, report.rq2 and report.rq3 (run from the package folder)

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
"""

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import MAIN6, NEWER, SCRATCH, TEST, rows, sample

OUT = Path(__file__).resolve().parent / "results"
LEVELS = MAIN6 + ["newer releases"]
CODE = {
    "LI": "Long identifier",
    "DE": "Deficient encapsulation",
    "FE": "Feature envy",
    "MA": "Multifaceted abstraction",
    "IM": "Insufficient modularization",
    "UA": "Unutilized abstraction",
    "CM": "Complex method",
    "LM": "Long method",
    "LP": "Long parameter list",
    "CC": "Complex conditional",
    "LS": "Long statement",
    "MN": "Magic number",
    "EC": "Empty catch block",
    "DB": "Duplicated block",
    "CD": "Cyclically-dependent modularization",
    "BM": "Broken modularization",
    "GS": "Global state",
    "BH": "Broken hierarchy",
    "MC": "Long message chain",
}
NAMES = "LI DE FE MA IM UA CM LM LP CC LS MN EC DB".split()
DCS = [CODE[code] for code in "CD IM BM MA DE FE GS BH MC CM LM CC".split()]


class Tables(NamedTuple):
    """The shared tables every RQ reads."""

    states: pd.DataFrame
    changes: pd.DataFrame
    problems: pd.DataFrame
    units: pd.DataFrame
    refs: pd.DataFrame
    measured: pd.DataFrame
    python: pd.DataFrame
    java: pd.DataFrame
    rq2: pd.DataFrame
    prs: pd.DataFrame


def concern(frame: pd.DataFrame) -> np.ndarray:
    """Problem group of each row from its kind and rule (duplicated code, a rule pattern, else design smells or style)."""
    # Rule patterns of each group, matched whole and in any case, such as E501, PLR0913, UnusedPrivateField or SIM108
    groups = [
        ("Long lines and names", r"^(?:E501|Long statement|Long identifier)$"),
        ("Magic numbers", r"^(?:Magic number|PLR2004)$"),
        (
            "Complex or large code",
            r"^(?:Complex method|Complex conditional|CC>10|C901|PLR091[1-5]|CognitiveComplexity|CyclomaticComplexity"
            r"|Long method|Long parameter list|TooManyMethods|GodClass|Long message chain)$",
        ),
        (
            "Error handling",
            r"^(?:Empty catch (?:block|clause)|B904|E722|PreserveStackTrace|SIM105|Missing default|B011|EmptyCatchBlock)$",
        ),
        ("Imports", r"^(?:E402|F403|F405|PLC0415|PLR0402|NoPackage)$"),
        (
            "Unused or commented-out code",
            r"^(?:F401|F841|ARG00\d|B007|ERA001|UnnecessaryImport|UnusedPrivate\w+|UnnecessaryConstructor|B018|PLW0127"
            r"|PLR0124)$",
        ),
        (
            "Simplifiable code",
            r"^(?:SIM\d+|PLR5501|PLR1730|E712|PLW0108|PLC020[78]|RET50\d|F541|UselessParentheses|UnnecessarySemicolon"
            r"|PLR1722)$",
        ),
        ("Design smells", r"^(?:CouplingBetweenObjects|LooseCoupling)$"),
        (
            "Bug-prone constructs",
            r"^(?:F821|F507|B008|B905|W605|PLW1510|PLW2901|E741|CompareObjectsWithEquals|AssignmentInOperand"
            r"|AvoidUsingVolatile|AvoidAccessibilityAlteration|MissingOverride|PLW0603)$",
        ),
    ]
    return np.select(
        [frame.kind.eq("duplicate").values]
        + [frame.rule.fillna("").str.contains(pattern, case=False).values for _, pattern in groups],
        ["Duplicated code"] + [name for name, _ in groups],
        np.where(frame.kind.eq("smell"), "Design smells", "Style and conventions"),
    )


def problem_name(frame: pd.DataFrame) -> np.ndarray:
    """Name of each problem: Duplicated block, the capitalized smell, or the lint rule."""
    return np.where(
        frame.kind.eq("duplicate"),
        "Duplicated block",
        np.where(frame.kind.eq("smell"), frame.rule.str.capitalize(), frame.rule),
    )


def pc(flags: pd.Series, cluster: pd.Series = None):
    """Percent of flags; with clusters, also its 95% CI from a cluster-robust sandwich, clipped to 0-100."""
    flags = np.asarray(flags, float)
    share = flags.mean()
    if cluster is None:
        return 100 * share
    se = np.sqrt((pd.Series(flags - share).groupby(np.asarray(cluster)).sum() ** 2).sum()) / len(flags)
    return 100 * share, 100 * max(0, share - 1.96 * se), 100 * min(1, share + 1.96 * se)


def fit(frame: pd.DataFrame, formula: str, cluster: str, fe: str = None, by: str = None, varies: bool = True):
    """Modified Poisson fit clustered by cluster: GEE, or with fe a Poisson GLM with fe fixed effects; with by, sparse levels dropped."""
    # Outcome name, and the test that keeps a fixed-effect group whose outcome varies, or else whose sum is above 0
    out, (rule, cut) = formula.split("~")[0].strip(), ("nunique", 1) if varies else ("sum", 0)
    frame = frame[frame.groupby(fe)[out].transform(rule) > cut] if fe else frame
    if by:
        # Per level of by, the events, or for a 0 or 1 outcome the rarer of events and non-events, kept at 10 or more
        events = (frame[out] > 0).groupby(frame[by]).agg(["sum", "size"])
        events = (
            np.minimum(events["sum"], events["size"] - events["sum"])
            if set(frame[out].dropna().unique()) <= {0, 1}
            else events["sum"]
        )
        frame = frame[frame[by].isin(events.index[events >= 10])]
        frame = frame[frame.groupby(fe)[out].transform(rule) > cut] if fe else frame
        if frame[by].nunique() < 2 or frame[cluster].nunique() < 10:
            return None
    frame = frame.reset_index(drop=True)
    if fe:
        return smf.glm(f"{formula} + C({fe})", frame, family=sm.families.Poisson()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(frame[cluster])[0]}
        )
    return smf.gee(formula, cluster, frame, family=sm.families.Poisson(), cov_struct=sm.cov_struct.Independence()).fit()


def rr(model, level: str, other: str = None, factor: str = None) -> tuple:
    """RR and 95% CI of a coefficient, or of a factor level against another level or the average; NaN when not fitted."""
    coef = model.params
    fitted = set(model.model.data.frame[factor]) if factor else set()
    # Weights pick the coefficient, or the level minus the other level, or minus the mean of every fitted level
    if factor is None:
        weight = (coef.index == level).astype(float)
    else:
        unit = np.stack(
            [coef.index == f"C({factor})[T.{name}]" for name in [level, other or level] + sorted(fitted)]
        ).astype(float)
        weight = unit[0] - (unit[1] if other else unit[2:].mean(0))
    est, se = weight @ coef.values, np.sqrt(weight @ model.cov_params().values @ weight)
    out = np.exp([est, est - 1.96 * se, est + 1.96 * se])
    ok = {level, other or level} <= fitted if factor else True
    # Keep the RR only when both levels were fitted, it lies between 0.01 and 100 and its CI between 0.001 and 1000
    return tuple(out) if ok and 0.01 < out[0] < 100 and out[1] > 0.001 and out[2] < 1000 else (np.nan,) * 3


def has(ids: pd.Series, sub: pd.DataFrame) -> pd.Series:
    """1 where the change or PR has at least one row in sub, else 0."""
    return ids.isin(set(sub.id)).astype(int)


def flat(recs: dict, field: str) -> pd.DataFrame:
    """One table of a split-form field over records, with the record id and the row's position j (id becomes cid)."""
    cols = next(rec[field]["columns"] for rec in recs.values() if rec[field] and rec[field]["data"])
    return pd.DataFrame(
        [(key, pos, *row) for key, rec in recs.items() if rec[field] for pos, row in enumerate(rec[field]["data"])],
        columns=["id", "j"] + ["cid" if col == "id" else col for col in cols],
    )


def check_runs(trace: dict, hub: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The trace states with their failed-check flags, and every CI check run classified by its name."""
    states = flat(trace, "states").rename(columns={"j": "i"})
    checks = flat(hub, "checks")
    low = checks.name.fillna("").str.lower()
    # Check kinds by name, the first match winning, such as ruff lint, codeql analyze (python) and build (ubuntu, 3.11)
    kinds = [
        (
            "lint or quality",
            r"lint|ruff|flake8|pylint|black|isort|mypy|pmd|checkstyle|spotless|spotbugs|sonar|code ?quality|codacy"
            r"|deepsource|codeclimate|pre-commit|format|style|typecheck|type-check|pyright",
        ),
        ("security", r"codeql|analyze \(|security|gitguardian|snyk|dependency|secret|trivy|semgrep|bandit|scorecard"),
        ("tests or build", r"test|build|ci\b|compile|pytest|junit|maven|gradle|check|coverage|e2e|integration|unit"),
    ]
    checks["kind"] = np.select(
        [low.eq("copilot")] + [low.str.contains(pattern) for _, pattern in kinds],
        ["copilot"] + [kind for kind, _ in kinds],
        "other",
    )
    lint, fail = checks.kind.eq("lint or quality"), checks.conclusion.eq("failure")
    checks = checks.assign(
        lint=lint,
        py=low.str.contains("ruff|flake8|pylint|pyflakes|pre-commit"),
        lf=lint & fail,
        tf=checks.kind.eq("tests or build") & fail,
        pyf=lint & fail & low.str.contains("ruff|flake8|pylint|pyflakes|pre-commit"),
        jvf=lint & fail & low.str.contains("pmd|checkstyle|spotbugs|error.?prone"),
    )
    flags = ["lf", "pyf", "jvf", "tf"]
    states = states.merge(checks.groupby(["id", "sha"])[flags].any().reset_index(), on=["id", "sha"], how="left")
    return states.fillna(dict.fromkeys(flags, False)), checks


def problem_rows(meas: dict) -> pd.DataFrame:
    """One row per problem a measured change introduced, without the test and scratch files of benchmark runs."""
    counts = flat(meas, "counts").drop(columns="j")
    # Keep Copilot rows, and run rows whose semicolon-separated files include one outside tests and scratch files
    counts = counts[
        ~counts.id.str.contains("/")
        | [
            any(not TEST.search(part) and not SCRATCH.search(part) for part in str(file or "").split(";") if part)
            for file in counts.file
        ]
    ]
    problems = counts.loc[counts.index.repeat(counts.n)].drop(columns="n").reset_index(drop=True)
    problems["name"] = problem_name(problems)
    problems["group"] = concern(problems)
    return problems


def change_rows(meas: dict, trace: dict, hub: dict, place: dict, states, checks, problems) -> pd.DataFrame:
    """One row per measured change with its size, problem counts, sample and run columns, trace and review exposure."""
    changes = pd.DataFrame(
        [
            {
                "id": key,
                "status": rec["status"],
                "resolved": rec.get("resolved"),
                "blank": rec.get("blank"),
                "refd": np.nan
                if ["RefactoringMiner"] in [bad[1:2] for bad in rec["bad"]["data"]]
                else float(bool(rec["refs"]["data"])),
                # Copilot lines are added plus deleted, run lines the churn of production files of the run's language
                "lines": rec["added"] + rec["deleted"]
                if "added" in rec
                else sum(
                    cnt
                    for file, cnt in rec["churn"]["data"]
                    if file.endswith(".java" if "mswe/" in key else ".py")
                    and not TEST.search(file)
                    and not SCRATCH.search(file)
                ),
                "scratch": int(any(SCRATCH.search(file) for file, _ in rec.get("churn", {"data": []})["data"])),
            }
            for key, rec in meas.items()
        ]
    )
    changes = changes.join(
        problems.groupby(["id", "kind"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={"smell": "smells", "duplicate": "dup"}),
        on="id",
    )
    changes = changes.fillna({"smells": 0, "lint": 0, "dup": 0})
    changes = changes.assign(
        problems=changes.smells + changes.lint + changes.dup,
        w293=has(changes.id, problems[problems.rule.eq("W293")]),
        ll=np.log(changes.lines),
        l2=np.log2(changes.lines),
        lp=np.log1p(changes.lines),
    )
    changes["any"] = (changes.problems > 0).astype(int)
    changes["sub"] = changes.id.str.rsplit("/", n=1).str[0].where(changes.id.str.contains("/"))
    changes["task"] = changes.id.str.rsplit("/", n=1).str[1]
    changes = changes.merge(sample(), on="id", how="left").merge(
        pd.read_csv("inputs/subs.csv"), on="sub", how="left", suffixes=("", "_run")
    )
    changes["src"] = np.where(changes.bench.isna(), "copilot", changes.bench)
    changes["language"] = changes.language.fillna(changes.src.map({"swe": "Python", "mswe": "Java"}))
    changes["model"] = changes.model.fillna(changes.model_run)
    changes["w293"] = changes.w293.where(changes.language.eq("Python"))
    changes["level"] = np.where(changes.model.isin(NEWER), "newer releases", changes.model)
    changes["ok"], changes["traced"] = changes.tooling.eq("ok") & (changes.lines > 0), changes.id.isin(set(trace))
    agent = states[states.role.eq("agent")]
    changes = changes.join(agent.groupby("id").date.first().rename("first"), on="id").join(
        agent[agent["merge"].ne(True)].groupby("id").date.last().rename("last"), on="id"
    )
    changes["month"], changes["kept"] = changes["first"].str[:7], changes["last"].str[:10] >= changes.cut
    changes = changes.join(
        pd.DataFrame(
            [{"id": key, "cfg": rec["cfg"], "ci": rec["ci"], "setup": rec["setup"]} for key, rec in place.items()]
        ).set_index("id"),
        on="id",
    )
    revs, comms, conv = flat(hub, "reviews"), flat(hub, "comments"), flat(hub, "conv")
    people = revs.user_type.eq("User")
    # Inline comments and reviews with text or a change request, without @copilot, plus a person's change request
    subst = pd.concat(
        [
            comms[comms.mention.eq(False)],
            revs[
                revs.mention.eq(False) & (revs.text.eq(True) | revs.state.eq("CHANGES_REQUESTED"))
                | people & revs.state.eq("CHANGES_REQUESTED")
            ],
        ]
    )
    ids, ran = pd.Series(list(hub)), checks[checks.conclusion.isin(["success", "failure"])]
    expo = pd.DataFrame(
        {
            "id": ids,
            "rev": has(ids, revs[people]),
            "chg": has(ids, revs[people & revs.state.eq("CHANGES_REQUESTED")]),
            "subst": has(ids, subst),
            "ins": has(
                ids,
                pd.concat([comms[comms.mention.eq(True)], revs[revs.mention.eq(True)], conv[conv.mention.eq(True)]]),
            ),
            "conv": has(ids, conv[conv.mention.eq(False) & conv.text.eq(True)]),
            "cop": has(ids, revs[revs.user.eq("copilot-pull-request-reviewer[bot]")]),
            "lran": has(ids, ran[ran.lint]),
            "lfail": has(ids, ran[ran.lf]),
            "tfail": has(ids, ran[ran.tf]),
            "inline": has(ids, comms),
        }
    )
    expo["appr"] = has(ids, revs[people & revs.state.eq("APPROVED")]) * (1 - expo.subst)
    expo["pyl"] = np.where(
        has(ids, ran[ran.lf & ran.py]), "failed", np.where(has(ids, ran[ran.lint & ran.py]), "passed", "none")
    )
    return changes.merge(expo, on="id", how="left").join(subst.groupby("id").at.min().rename("tsub"), on="id")


def unit_rows(trace: dict, place: dict, states: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """One row per traced problem with its comments, chained T1 fate, failing checks, file and PR columns."""
    units = (
        flat(trace, "units")
        .rename(columns={"j": "k"})
        .merge(flat(place, "units").drop(columns="j"), on=["id", "k"], how="left")
    )
    keys, notes = pd.MultiIndex.from_frame(units[["id", "k"]]), flat(place, "comments")
    for col, who in (("cp", "person"), ("cin", "instruction"), ("crv", "reviewer"), ("cag", "agent"), ("cbo", "bot")):
        units[col], units[col + "b"] = (
            keys.isin(pd.MultiIndex.from_frame(notes[notes.who.eq(who) & when][["id", "k"]])).astype(int)
            for when in (True, notes.before)
        )
    units["fb"] = units[["cpb", "cinb", "crvb", "cbob"]].max(axis=1)
    units["t1"], units["t1r"] = units.survives, units.removed
    row = pd.Series(units.index, index=keys)
    # For each chain of continued problems, the head takes the fate of the last link and the later links get no T1 fate
    for key, rec in place.items():
        nxt = dict(map(tuple, rec["t1"]))
        for head in set(nxt) - set(nxt.values()):
            tail = head
            while tail in nxt:
                tail = nxt[tail]
            units.loc[row[key, head], ["t1", "t1r"]] = units.loc[row[key, tail], ["survives", "removed"]].values
        units.loc[[row[key, cont] for cont in nxt.values()], "t1"] = None
    by_state = states.set_index(["id", "i"])
    gone = by_state.reindex(pd.MultiIndex.from_arrays([units.id, units.t1r.fillna(-1).astype(int)]))
    born = by_state.reindex(pd.MultiIndex.from_arrays([units.id, units.intro]))
    event = pd.Series(gone.event.fillna("").values)
    units["t1who"] = np.where(
        units.t1r.isna(),
        None,
        np.select(
            [
                gone["merge"].eq(True).values,
                gone.role.eq("developer").values,
                gone.session.notna().values & (gone.session.values == born.session.values),
                event.str.match(
                    "pull_request_comment|pull_request_review|code_review_fix_with_copilot"
                    "|agent_task_post_session_steering"
                ).values,
                event.str.startswith("fix_failed_workflow").values,
            ],
            ["merge commit", "developer", "agent, same session", "agent, after a developer comment", "agent, after CI"],
            "agent, other session",
        ),
    )
    end = units.removed.fillna(units.id.map(states.groupby("id").i.max() + 1)).astype(int)
    pyth = states.id.map(changes.set_index("id").language).eq("Python")
    # Flag a problem when its check failed at any state from its introduction to the one before its removal
    for col, fails in (("pf", states.pyf.where(pyth, states.jvf)), ("qf", states.lf)):
        cum = pd.Series(
            fails.astype(int).groupby(states.id).cumsum().values, index=pd.MultiIndex.from_frame(states[["id", "i"]])
        )
        units[col] = (
            cum.reindex(pd.MultiIndex.from_arrays([units.id, end - 1])).values
            - cum.reindex(pd.MultiIndex.from_arrays([units.id, units.intro - 1])).fillna(0).values
            > 0
        ).astype(int)
    units = units.join(
        flat(trace, "files")
        .drop(columns="j")
        .rename(columns={"new": "fnew"})
        .drop_duplicates(["id", "file"])
        .set_index(["id", "file"]),
        on=["id", "file"],
    )
    units["name"] = problem_name(units)
    units["group"], units["ws"] = concern(units), units.who.eq("agent, same session")
    return units.merge(
        changes[["id", "repo", "level", "language", "merged", "ok", "kept", "inline", "cfg", "ci", "setup"]],
        on="id",
        how="left",
    )


def ref_rows(meas: dict) -> pd.DataFrame:
    """One row per refactoring with the new and removed problems on its lines and its size."""
    lined = {
        key: sum(row[1] + row[2] for row in rec["lines"]["data"]) for key, rec in meas.items() if rec["lines"]["data"]
    }
    locs, found = flat(meas, "refs"), flat(meas, "found").explode("hit").dropna(subset=["hit"])
    refs = locs.drop_duplicates(["id", "ref"])[["id", "ref", "type"]]
    after = found.side.eq("after")
    for col, sel in (
        ("ni", after),
        ("nl", after & found.kind.eq("lint")),
        ("ns", after & found.kind.eq("smell")),
        ("nd", after & found.kind.eq("duplicate")),
        ("nr", found.side.eq("before")),
    ):
        refs[col] = np.where(
            refs.id.isin(lined),
            pd.MultiIndex.from_frame(refs[["id", "ref"]]).isin(
                pd.MultiIndex.from_arrays([found.id[sel], found.hit[sel].astype(int)])
            ),
            np.nan,
        )
    span = locs[locs.side.eq("after")].assign(rn=lambda loc: loc.b - loc.a + 1)
    refs = refs.join(span.groupby(["id", "ref"]).rn.sum(), on=["id", "ref"]).reset_index(drop=True)
    refs["size"] = np.log1p(refs.id.map(lined))
    return refs


@cache
def tables() -> Tables:
    """Build every shared table from the stage records under data/."""
    meas, trace = (
        {rec["id"]: rec for rec in rows("measure")},
        {rec["id"]: rec for rec in rows("trace") if rec["status"] == "ok"},
    )
    hub, place = {rec["id"]: rec for rec in rows("github")}, {rec["id"]: rec for rec in rows("place")}
    states, checks = check_runs(trace, hub)
    problems = problem_rows(meas)
    changes = change_rows(meas, trace, hub, place, states, checks, problems)
    units = unit_rows(trace, place, states, changes)
    runs = changes[changes.src.ne("copilot") & changes.status.eq("ok") & changes.harness.ne("developer")]
    rq2 = units[units.merged.eq(True) & units.ok & units.level.isin(LEVELS) & units.survives.notna()]
    return Tables(
        states=states,
        changes=changes,
        problems=problems,
        units=units,
        refs=ref_rows(meas),
        measured=changes[changes.src.eq("copilot") & changes.ok],
        python=runs[runs.src.eq("swe")],
        java=runs[runs.src.eq("mswe")],
        rq2=rq2,
        prs=changes[changes.id.isin(set(rq2.id))],
    )


def with_ci(description: str, values: tuple) -> dict:
    """Rows for an estimate and its 95% CI."""
    return dict(zip((description, f"{description}, lower 95% CI", f"{description}, upper 95% CI"), values))


def save(name: str, table: pd.DataFrame | dict) -> None:
    """Write one listing, or a dict of numbers as description and value rows, to results/<name>.csv."""
    OUT.mkdir(exist_ok=True)
    if isinstance(table, dict):
        table = pd.Series(table, dtype=object).rename_axis("description").to_frame("value")
        table.to_csv(OUT / f"{name}.csv")
    else:
        table.to_csv(OUT / f"{name}.csv", index=False)
