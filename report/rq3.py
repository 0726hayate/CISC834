"""RQ3, how many introduced problems review and CI catch, with the lint rule-set and rule-coverage implications:
results/rq3.csv and the listings behind the text.

usage: python -m report.rq3 -> report/results/rq3.csv, commented.csv, comment_groups.csv, exposures.csv, unflagged.csv,
lint_cells.csv, smells.csv, pmd_rules.csv
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from report import frames
from report.frames import DCS, fit, pc, rr

TERMS = ["pc_rv", "person", "in_rv", "instruction", "reviewer", "bot"]
FIXABLE = {
    "B009", "B010", "B011", "B028", "B905", "E703", "E711", "E712", "E713", "F541", "PLC0207", "PLC1802", "PLR1711",
    "PLR1714", "RET501", "RET502", "RET503", "RET504", "SIM109", "SIM118", "SIM201", "SIM202", "SIM212", "SIM910",
    "W291", "W292", "W293", "W605",
}  # fmt: skip


def grouped(placed: pd.DataFrame, end: str) -> pd.Series:
    """Each placed problem's comment group (person or instruction with or without the reviewer, reviewer, bot, none)."""
    return pd.Series(
        np.select(
            [
                placed[["cp" + end, "crv" + end]].all(axis=1),
                placed["cp" + end].eq(1),
                placed[["cin" + end, "crv" + end]].all(axis=1),
                placed["cin" + end].eq(1),
                placed["crv" + end].eq(1),
                placed["cbo" + end].eq(1),
            ],
            TERMS,
            "none",
        ),
        placed.index,
    )


def within(placed: pd.DataFrame, groups: pd.Series):
    """Removal by comment group with PR fixed effects, over the PRs with more than one group."""
    return fit(
        placed.assign(**{name: groups.eq(name).astype(int) for name in TERMS})[
            groups.ne("none").groupby(placed.id).transform("nunique").gt(1)
        ],
        "gone ~ " + " + ".join(TERMS),
        "repo",
        fe="id",
        varies=False,
    )


def review_timing(states: pd.DataFrame, units: pd.DataFrame, prs: pd.DataFrame) -> tuple:
    """RR of the removal rate per commit after the first substantive review against before it, per problem still alive."""
    lead = states[states.role.eq("agent")].drop_duplicates("id").set_index("id")
    # Per pull request, the last step of the first agent session, or the first agent step when it has no session
    cut = (
        states[states.session.notna() & states.session.eq(states.id.map(lead.session))]
        .groupby("id")
        .i.max()
        .reindex(lead.index)
        .fillna(lead.i)
    )
    # Steps after that session in pull requests with a substantive review, without the merge and undated steps
    steps = states[
        states.id.isin(set(prs.id[prs.tsub.notna()]))
        & states.i.gt(states.id.map(cut))
        & states["merge"].ne(True)
        & states.date.notna()
    ]
    links = steps[steps.groupby("id").i.transform("size").ge(2)].merge(
        units[units.intro.le(units.id.map(cut)) & ~units.removed.le(units.id.map(cut))][["id", "intro", "removed"]],
        on="id",
    )
    timing = (
        links.assign(alive=~links.removed.lt(links.i), removes=links.removed.eq(links.i))
        .groupby(["id", "i", "date"])[["alive", "removes"]]
        .sum()
        .reset_index()
        .query("alive > 0")
        .merge(prs[["id", "tsub", "repo"]], on="id")
        .assign(after=lambda frame: (pd.to_datetime(frame.date) > pd.to_datetime(frame.tsub)).astype(int))
    )
    # Pull requests with steps both before and after the first substantive review and at least one removal
    spread = timing[
        timing.groupby("id").after.transform("nunique").gt(1) & timing.groupby("id").removes.transform("sum").gt(0)
    ].reset_index(drop=True)
    model = smf.glm("removes ~ after + C(id)", spread, family=sm.families.Poisson(), offset=np.log(spread.alive)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(spread.repo)[0]}
    )
    return rr(model, "after")


def review(prs: pd.DataFrame, over: pd.DataFrame) -> dict:
    """Review coverage of the problems that remained after their writing session, and removal by comment group."""
    commented = over[["cp", "cin", "crv", "cbo"]].any(axis=1)
    placed = over[over["loc"].eq(True)]
    other = placed.kind.eq("lint") & ~placed.group.isin(["Long lines and names", "Style and conventions", "Imports"])
    frames.save(
        "commented",
        placed.assign(both=placed.person & placed.crv)
        .groupby(["kind", "name"])
        .agg(problems=("id", "size"), reviewer=("crv", "sum"), person=("person", "sum"), both=("both", "sum"))
        .reset_index(),
    )
    groups = grouped(placed, "")
    fits, before = within(placed, groups), within(placed, grouped(placed, "b"))
    frames.save(
        "comment_groups",
        pd.DataFrame(
            [
                (
                    name,
                    groups.eq(name).sum(),
                    pc(placed.gone[groups.eq(name)]),
                    *(rr(fits, name) if name in TERMS else (np.nan,) * 3),
                    *(rr(before, name) if name in TERMS else (np.nan,) * 3),
                )
                for name in TERMS + ["none"]
            ],
            columns=["group", "problems", "removed", "rr", "lo", "hi", "rr_before", "lo_before", "hi_before"],
        ),
    )
    # Per reviewer and person, the % removed of uncommented problems in pull requests where they commented
    quiet = {
        who: pc(placed.gone[groups.eq("none") & placed.id.isin(set(placed.id[mask]))])
        for who, mask in (("reviewer", groups.eq("reviewer")), ("person", placed.person.eq(1)))
    }
    duplicate = placed.kind.eq("duplicate")
    return {
        **frames.with_ci("% of merged pull requests a person reviewed", pc(prs.rev, prs.repo)),
        **frames.with_ci("% of merged pull requests where a person requested changes", pc(prs.chg, prs.repo)),
        **frames.with_ci("% of merged pull requests Copilot's reviewer reviewed", pc(prs.cop, prs.repo)),
        "% of problems remaining after their writing session with a review comment on their line": pc(commented),
        "Merged pull requests with an inline comment": prs.inline.sum(),
        **frames.with_ci(
            "% of placed problems in pull requests with an inline comment that had a review comment",
            pc(commented[placed.index], placed.repo),
        ),
        "% of those placed problems with a comment from Copilot's reviewer": pc(placed.crv),
        "% of those placed problems with a comment from a person": pc(placed.person),
        "% of problems remaining after their writing session on lines in the diff": pc(over["diff"].dropna()),
        "% of problems on lines in the diff with a review comment": pc(commented[over["diff"].eq(1)]),
        "% of the problems Copilot's reviewer commented on that are lint findings outside style rules": pc(
            other[placed.crv.eq(1)]
        ),
        "% of placed problems that are lint findings outside style rules": pc(other),
        "% of placed problems that are duplicated blocks": pc(duplicate),
        "% of the problems Copilot's reviewer commented on that are duplicated blocks": pc(duplicate[placed.crv.eq(1)]),
        "% of the problems a person commented on that are duplicated blocks": pc(duplicate[placed.person.eq(1)]),
        "Problems with a person's comment that also had a comment from Copilot's reviewer": (
            placed.person & placed.crv
        ).sum(),
        "Problems with a person's comment": placed.person.sum(),
        "% of problems with a person's review comment removed before the merge": pc(placed.gone[groups.eq("person")]),
        "% of problems with an @copilot instruction removed before the merge": pc(
            placed.gone[groups.eq("instruction")]
        ),
        "% of problems without a comment removed before the merge": pc(placed.gone[groups.eq("none")]),
        **frames.with_ci("RR of removal for a person's comment within the pull request", rr(fits, "person")),
        **frames.with_ci("RR of removal for an @copilot instruction within the pull request", rr(fits, "instruction")),
        **frames.with_ci("RR of removal for a person's comment posted before the removal", rr(before, "person")),
        **frames.with_ci(
            "RR of removal for an @copilot instruction posted before the removal", rr(before, "instruction")
        ),
        "% of problems with only a comment from Copilot's reviewer removed before the merge": pc(
            placed.gone[groups.eq("reviewer")]
        ),
        **frames.with_ci("RR of removal for only a comment from Copilot's reviewer", rr(fits, "reviewer")),
        "% of problems without a comment removed in pull requests where Copilot's reviewer commented": quiet[
            "reviewer"
        ],
        "% of problems without a comment removed in pull requests where a person commented": quiet["person"],
        "% of problems with a person's comment removed when the agent replied on the line": pc(
            placed.gone[placed.person.eq(1) & placed.cag.eq(1)]
        ),
        "% of problems with a person's comment removed when the agent did not reply": pc(
            placed.gone[placed.person.eq(1) & placed.cag.eq(0)]
        ),
    }


def follow_up(tab: frames.Tables, over: pd.DataFrame) -> dict:
    """Comment-started sessions, removal by the review and CI a PR received, and removal after the first review."""
    started = tab.rq2[tab.rq2.who.eq("agent, after a developer comment")]
    exposures = fit(
        over.merge(
            tab.changes[["id", "appr", "subst", "conv", "ins", "cop", "chg", "lran", "lfail", "tfail", "ll"]], on="id"
        ),
        "gone ~ appr + subst + conv + ins + cop + chg + lran + lfail + tfail + C(level) + language + ll",
        "repo",
    )
    frames.save(
        "exposures",
        pd.DataFrame(
            [(term, *rr(exposures, term)) for term in exposures.params.index if term != "Intercept"],
            columns=["term", "rr", "lo", "hi"],
        ),
    )
    return {
        "Problems removed by agent sessions started by a comment": len(started),
        "% of those not flagged on their line before the removal": pc(started.fb.eq(0)),
        "% of those in pull requests without an inline comment": pc(started.inline.ne(1)),
        **frames.with_ci("RR of removal for an @copilot instruction in the pull request", rr(exposures, "ins")),
        **frames.with_ci("RR of removal for a request for changes", rr(exposures, "chg")),
        **frames.with_ci("RR of removal for a substantive review", rr(exposures, "subst")),
        **frames.with_ci("RR of removal for an approval without substantive comments", rr(exposures, "appr")),
        **frames.with_ci("RR of removal for a review by Copilot's reviewer", rr(exposures, "cop")),
        **frames.with_ci("RR of removal for failing tests or builds", rr(exposures, "tfail")),
        **frames.with_ci(
            "RR of the removal rate per commit after the first substantive review",
            review_timing(tab.states, tab.units, tab.prs),
        ),
    }


def ci_checks(tab: frames.Tables, over: pd.DataFrame) -> dict:
    """CI on the introduced problems: lint checks, annotations, failing checks, the repositories' own linters."""
    states, changes, rq2, prs = tab.states, tab.changes, tab.rq2, tab.prs
    # Share of each rule among lint findings the repositories' linters missed, where a config besides checkstyle exists
    unflagged = rq2.rule[
        rq2.kind.eq("lint") & rq2.rl.eq(False) & [bool(set(cfg) - {"checkstyle"}) for cfg in rq2.cfg]
    ].value_counts(normalize=True)
    frames.save("unflagged", (100 * unflagged).rename_axis("rule").reset_index(name="share"))
    pylint = over[over.kind.eq("lint") & over.language.eq("Python") & over.kept.eq(True)].merge(
        changes[["id", "pyl"]], on="id"
    )
    pyfit = fit(pylint, "gone ~ C(pyl, Treatment('none')) + C(level)", "repo")
    failing = {(key, "py") for key in changes.id[changes.pyl.eq("failed")]} | {
        (key, "java") for key in states.id[states.jvf]
    }
    kept = over[over.kept.eq(True)]
    # Failed when the repository's rules flag it and its language's check failed, then covered, other, off or none
    cells = pd.Series(
        np.select(
            [
                kept.rl.eq(True)
                & [(key, str(name).rsplit(".", 1)[-1]) in failing for key, name in zip(kept.id, kept.file)],
                kept.rl.eq(True),
                kept.kind.ne("lint"),
                [bool(set(cfg) - {"checkstyle"}) for cfg in kept.cfg],
            ],
            ["failed", "covered", "other", "off"],
            "none",
        ),
        kept.index,
    )
    outside = [pc(kept.gone[cells.eq(cell)]) for cell in ("other", "off", "none")]
    frames.save(
        "lint_cells",
        pd.DataFrame(
            [
                (cell, cells.eq(cell).sum(), pc(kept.gone[cells.eq(cell)]))
                for cell in ("failed", "covered", "other", "off", "none")
            ],
            columns=["cell", "problems", "removed"],
        ),
    )
    tail = states.drop_duplicates("id", keep="last").set_index("id").lf
    return {
        "% of merged pull requests where a lint or quality check ran": pc(prs.lran),
        "% of those where it failed": pc(prs.lfail[prs.lran.eq(1)]),
        "Introduced problems whose lines check annotations flagged": rq2.ann.eq(True).sum(),
        "% of introduced problems whose lines check annotations flagged": pc(rq2.ann.eq(True)),
        "Pull requests of the problems check annotations flagged": rq2.id[rq2.ann.eq(True)].nunique(),
        **frames.with_ci(
            "% of introduced problems present when a linter check of their language failed", pc(rq2.pf, rq2.repo)
        ),
        **frames.with_ci(
            "% of introduced problems present when any lint or quality check failed", pc(rq2.qf, rq2.repo)
        ),
        **frames.with_ci(
            "% of introduced problems the repositories' own linters flagged", pc(rq2.rl.eq(True), rq2.repo)
        ),
        # Among problems whose CI lint step runs one of the repository's configured linters other than checkstyle
        "% of introduced problems the repositories' own linters flagged where a CI lint step ran the linter": pc(
            rq2.rl.eq(True)[[bool(set(cfg) & set(ci) - {"checkstyle"}) for cfg, ci in zip(rq2.cfg, rq2.ci)]]
        ),
        **{
            f"% of lint findings not flagged by a configuration that are {rule}": 100 * unflagged[rule]
            for rule in ("E501", "PLR2004", "W293", "PLC0415")
        },
        "% of Python lint findings removed when a Python linter check failed": pc(pylint.gone[pylint.pyl.eq("failed")]),
        "% of Python lint findings removed without a Python linter check": pc(pylint.gone[pylint.pyl.eq("none")]),
        **frames.with_ci(
            "RR of removal for a failed Python linter check", rr(pyfit, "C(pyl, Treatment('none'))[T.failed]")
        ),
        **frames.with_ci(
            "RR of removal for a passed Python linter check", rr(pyfit, "C(pyl, Treatment('none'))[T.passed]")
        ),
        "Problems flagged by the repository's rules in pull requests where the check failed": cells.eq("failed").sum(),
        "Repositories of those problems": kept.repo[cells.eq("failed")].nunique(),
        "% of those problems removed": pc(kept.gone[cells.eq("failed")]),
        "Lowest % removed of the problems outside those rules": min(outside),
        "Highest % removed of the problems outside those rules": max(outside),
        **frames.with_ci(
            "% of merged pull requests whose lint check failed that still failed it at the merge",
            pc(prs.id.map(tail)[prs.lfail.eq(1)], prs.repo[prs.lfail.eq(1)]),
        ),
        "Problems removed by agent sessions started by a failing check": rq2.who.eq("agent, after CI").sum(),
    }


def smell_flags(rq2: pd.DataFrame) -> dict:
    """How often review, CI and the repositories' rules flagged the design and complexity smells and duplicated blocks."""
    dcs, dup = rq2[rq2.name.isin(DCS)], rq2.kind.eq("duplicate")
    caught = rq2[["cp", "cin", "crv", "cbo", "ann"]].astype(int).any(axis=1)
    flagged = dcs.cp | dcs.cin
    frames.save(
        "smells",
        dcs.assign(
            language=np.where(dcs.file.str.endswith(".py"), "Python", "Java"),
            caught=caught[dcs.index],
            person=flagged,
            annotation=dcs.ann.eq(True),
            cover=dcs.cover.astype(float),
            enkind=dcs.enkind.astype(float),
        )
        .groupby(["language", "name"])
        .agg(
            smells=("id", "size"),
            flagged=("caught", "sum"),
            person=("person", "sum"),
            annotation=("annotation", "sum"),
            reviewer=("crv", "sum"),
            cover=("cover", "mean"),
            enabled_kind=("enkind", "mean"),
            enabled_hit=("enhit", "sum"),
        )
        .assign(cover=lambda frame: 100 * frame.cover, enabled_kind=lambda frame: 100 * frame.enabled_kind)
        .reset_index(),
    )
    return {
        "Design and complexity smells flagged by a comment or annotation on their line": caught[dcs.index].sum(),
        "% of design and complexity smells flagged by a comment or annotation on their line": pc(caught[dcs.index]),
        "Design and complexity smells a person flagged": flagged.sum(),
        "Design and complexity smells CI annotations flagged": dcs.ann.eq(True).sum(),
        "Design and complexity smells Copilot's reviewer flagged": dcs.crv.sum(),
        "Design and complexity smells a person flagged that were removed before the merge": flagged.astype(bool)[
            dcs.who.notna()
        ].sum(),
        "% of design and complexity smells without a person's comment removed after the writing session": pc(
            dcs.survives.eq(False)[~dcs.ws & flagged.eq(0)]
        ),
        "Duplicated blocks flagged by a comment or annotation on their line": caught[dup].sum(),
        "Duplicated blocks": dup.sum(),
        **frames.with_ci(
            "% of design and complexity smells existing rules at default thresholds would flag", pc(dcs.cover, dcs.repo)
        ),
        "% of design and complexity smells in repositories with their own linter configuration": pc(
            dcs.cfg.str.len().gt(0)
        ),
        **frames.with_ci(
            "% of design and complexity smells in repositories that enabled a rule covering that kind",
            pc(dcs.enkind, dcs.repo),
        ),
        "Design and complexity smells the repositories' enabled rules flagged": dcs.enhit.sum(),
        "% of design and complexity smells the repositories' enabled rules flagged": pc(dcs.enhit),
    }


def rule_sets(rq2: pd.DataFrame, prs: pd.DataFrame) -> dict:
    """Implications: findings a required rule set would report, and rule coverage of the smells in each language."""
    dcs = rq2[rq2.name.isin(DCS)]
    pysmells, jvsmells = dcs[dcs.file.str.endswith(".py")], dcs[dcs.file.str.endswith(".java")]
    pyprs = prs[prs.language.eq("Python")]
    pyprobs = rq2[rq2.file.fillna("").str.endswith(".py")]
    # % of Python PRs merged with a finding Ruff cannot fix, in the default rules (such as E402, F401) and in all rules
    blocked = {
        name: pc(
            pyprs.id.isin(
                set(pyprobs.id[sel & pyprobs.kind.eq("lint") & pyprobs.survives.eq(True) & ~pyprobs.rule.isin(FIXABLE)])
            ),
            pyprs.repo,
        )
        for name, sel in (("default", pyprobs.rule.str.match(r"(E4|E7|E9|F)\d")), ("all", True))
    }
    # Java lint findings that remained at the merge, without the complexity and size rules
    javaprobs = rq2[
        rq2.file.fillna("").str.endswith(".java")
        & rq2.kind.eq("lint")
        & rq2.survives.eq(True)
        & ~rq2.rule.isin(
            [
                "CognitiveComplexity",
                "CyclomaticComplexity",
                "NPathComplexity",
                "ExcessiveParameterList",
                "GodClass",
                "TooManyMethods",
                "CouplingBetweenObjects",
                "DataClass",
            ]
        )
    ]
    pmd = 100 * javaprobs.groupby("rule").id.nunique() / len(prs[prs.language.eq("Java")])
    frames.save("pmd_rules", pmd.sort_values(ascending=False).rename_axis("rule").reset_index(name="share_of_prs"))
    return {
        **frames.with_ci(
            "implications: % of merged Python pull requests with a finding of Ruff's default rules after fixes",
            blocked["default"],
        ),
        "implications: % of merged Python pull requests with a finding of any measured rule after fixes": blocked[
            "all"
        ][0],
        "implications: highest % of merged Java pull requests affected by one PMD quickstart rule": pmd.max(),
        **{
            f"implications: % of Python {name.lower()}s the study's rules flagged": pc(
                pysmells.cover[pysmells.name.eq(name)]
            )
            for name in ("Complex method", "Long method", "Complex conditional")
        },
        "implications: % of Java complex methods PMD's rules flagged": pc(
            jvsmells.cover[jvsmells.name.eq("Complex method")]
        ),
        "implications: % of Java complex conditionals PMD's rules flagged": pc(
            jvsmells.cover[jvsmells.name.eq("Complex conditional")]
        ),
        **{
            f"implications: Python {name.lower()} smells": pysmells.name.eq(name).sum()
            for name in (
                "Multifaceted abstraction",
                "Deficient encapsulation",
                "Feature envy",
                "Insufficient modularization",
            )
        },
    }


def numbers(tab: frames.Tables) -> dict:
    """RQ3 in the order of its paragraphs, then the rule-set implications."""
    handed = tab.rq2[~tab.rq2.ws]
    over = handed.assign(gone=1 - handed.survives.astype(int), person=handed.cp | handed.cin)
    return {
        **review(tab.prs, over),
        **follow_up(tab, over),
        **ci_checks(tab, over),
        **smell_flags(tab.rq2),
        **rule_sets(tab.rq2, tab.prs),
    }


def main() -> None:
    """Write the RQ3 numbers and the listings behind the text."""
    frames.save("rq3", numbers(frames.tables()))


if __name__ == "__main__":
    main()
