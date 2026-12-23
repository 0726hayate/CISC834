"""RQ2, which problems remain at the merge and what removes the others, with Figure 3 and the matching check of the
threats: results/rq2.csv, fig3.png and the listings behind the text.

usage: python -m report.rq2 -> report/results/rq2.csv, fig3.png, fig3.csv, rq2_names.csv, rq2_kinds.csv, removers.csv,
removals.csv, removal_refs.csv, t1.csv
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import offset_copy

from report import frames
from report.frames import CODE, DCS, pc

GROUPS = ["Writing session", "Agent sessions after the writing session", "Developer commits", "Merge commits"]
SESSIONS = ["agent, after a developer comment", "agent, other session", "agent, after CI"]
STRICT = ["ring 1", "ring 2"]
DESIGN = {
    "broken hierarchy",
    "broken modularization",
    "cyclic hierarchy",
    "cyclically-dependent modularization",
    "cyclic-dependent modularization",
    "deficient encapsulation",
    "feature envy",
    "imperative abstraction",
    "insufficient modularization",
    "missing hierarchy",
    "multifaceted abstraction",
    "multipath hierarchy",
    "unnecessary abstraction",
    "unutilized abstraction",
    "feature concentration",
    "wide hierarchy",
    "deep hierarchy",
    "rebellious hierarchy",
    "hub-like modularization",
    "unexploited encapsulation",
}


def deleted(frame: pd.DataFrame) -> tuple:
    """% of removals that deleted the problem's file, with its 95% CI clustered by repository."""
    return pc(frame.how.eq("deleted"), frame.repo)


def fixes(frame: pd.DataFrame, kinds: list) -> float:
    """% of removals whose commit had a refactoring of one of the kinds on the problem's lines or enclosing unit."""
    return pc(frame.ring.isin(STRICT).values & [bool(set(kinds) & set(types or [])) for types in frame.rtypes])


def figure3(cells: pd.DataFrame) -> None:
    """Draw Figure 3, the share of problems still present after each group of removing commits, to results/fig3.png."""
    cells = cells.set_index(["name", "group"])
    plt.rcParams.update({"font.size": 6, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(7.0, 1.0))
    # One grey bar for all problems, then a blue bar per design or complexity smell and for duplicated blocks
    bars = [("All problems", "All", "#555555")] + [
        (name, next(code for code, full in CODE.items() if full == name), "#3b6ea5")
        for name in DCS + ["Duplicated block"]
    ]
    width = len(bars)
    # For each removing group, draw every bar with its 95% CI and its value above it
    for grp, title in enumerate(GROUPS):
        for pos, (name, _, color) in enumerate(bars):
            est, low, high = cells.loc[(name, title)]
            ax.bar(grp * width + pos, est, 0.64, color=color)
            ax.errorbar(
                grp * width + pos,
                est,
                yerr=[[est - low], [high - est]],
                fmt="none",
                ecolor="#111111",
                elinewidth=0.5,
                capsize=1.0,
                capthick=0.5,
            )
            ax.text(
                grp * width + pos,
                high + 1.2,
                f"{est:.0f}",
                ha="center",
                va="bottom",
                fontsize=5,
                color="#333333",
                rotation=90,
            )
        ax.annotate(
            title,
            xy=(grp * width + (width - 1) / 2, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=5.6,
        )
        ax.axvline(grp * width - 0.5, color="black", lw=0.7 * bool(grp))
    ax.axhline(100, color="#999999", lw=0.5, ls=(0, (3, 2)))
    # Repeat the bar codes under each of the four groups
    ax.set_xticks(range(4 * width), [code for _ in range(4) for _, code, _ in bars], fontsize=5, rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.tick_params(axis="y", colors="#555555", labelsize=5.6)
    ax.set(ylim=(0, 128), yticks=[0, 50, 100], xlim=(-0.7, 4 * width - 0.3))
    ax.set_ylabel("Still\npresent (%)", fontsize=5.6, linespacing=1.1)
    ax.yaxis.grid(True, color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color="#999999", linewidth=0.6)
    ax.legend(
        [plt.Line2D([], [], lw=0)] * (width - 1),
        [f"{code}  {name[0].lower() + name[1:]}" for name, code, _ in bars[1:]],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-21, units="points"),
        frameon=False,
        fontsize=5.6,
        handlelength=0,
        handletextpad=0,
        columnspacing=2.2,
        labelspacing=0.3,
    )
    frames.OUT.mkdir(exist_ok=True)
    fig.savefig(frames.OUT / "fig3.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


def present(rq2: pd.DataFrame) -> pd.DataFrame:
    """Figure 3's cells: % of each problem name still present after each removing group, with 95% CIs."""
    step = rq2.who.map(
        {
            "agent, same session": 0,
            "agent, after a developer comment": 1,
            "agent, other session": 1,
            "agent, after CI": 1,
            "developer": 2,
            "merge commit": 3,
        }
    )
    # Per problem name and group, the % whose remover comes after that group or that were never removed
    return pd.DataFrame(
        [
            (name, title, *pc(~step[sel].le(grp), rq2.repo[sel]))
            for name, sel in [("All problems", rq2.id.notna())]
            + [(name, rq2.name.eq(name)) for name in DCS + ["Duplicated block"]]
            for grp, title in enumerate(GROUPS)
        ],
        columns=["name", "group", "est", "lo", "hi"],
    )


def persistence(rq2: pd.DataFrame, cells: pd.DataFrame) -> dict:
    """How many problems remained at the merge, by kind and by design and complexity smell."""
    # Design and complexity smells, and the smells that are neither
    dcs, rest = rq2[rq2.name.isin(DCS)], rq2[rq2.kind.eq("smell") & ~rq2.name.isin(DCS)]
    merged = cells[cells.group.eq("Merge commits")].set_index("name").est
    frames.save(
        "rq2_names",
        rq2.astype({"survives": float})
        .groupby(["kind", "name"])
        .agg(problems=("id", "size"), remained=("survives", "mean"), writing_session=("ws", "mean"))
        .assign(remained=lambda frame: 100 * frame.remained, writing_session=lambda frame: 100 * frame.writing_session)
        .reset_index(),
    )
    return {
        "Problems agents introduced in merged pull requests": len(rq2),
        "Merged pull requests with an introduced problem": rq2.id.nunique(),
        "% of introduced problems that remained at the merge": pc(rq2.survives),
        "% of introduced problems removed by the writing session": pc(rq2.ws),
        "% of introduced problems removed by later commits": pc(rq2.survives.eq(False) & ~rq2.ws),
        "Design and complexity smells": len(dcs),
        "% of design and complexity smells that remained at the merge": pc(dcs.survives),
        "% of design and complexity smells removed by the writing session": pc(dcs.ws),
        "% of the other smells that remained at the merge": pc(rest.survives),
        "% of lint findings that remained at the merge": pc(rq2.survives[rq2.kind.eq("lint")]),
        "% of duplicated blocks that remained at the merge": pc(rq2.survives[rq2.kind.eq("duplicate")]),
        "% of cyclically-dependent modularizations that remained at the merge": merged[
            "Cyclically-dependent modularization"
        ],
        "% of multifaceted abstractions that remained at the merge": merged["Multifaceted abstraction"],
    }


def later_sessions(rq2: pd.DataFrame) -> dict:
    """The problems later agent sessions introduced and removed, overall, per kind and for two class-level smells."""
    dup = rq2.kind.eq("duplicate")
    # Each problem's kind, with design and complexity smells as a kind of their own
    kinds = pd.Series(np.where(rq2.name.isin(DCS), "design and complexity smell", rq2.kind), rq2.index)
    frames.save(
        "rq2_kinds",
        pd.DataFrame(
            {
                "problems": kinds.value_counts(),
                "remained": 100 * rq2.survives.astype(float).groupby(kinds).mean(),
                "writing_session": 100 * rq2.ws.groupby(kinds).mean(),
                "later_commits": 100 * (rq2.survives.eq(False) & ~rq2.ws).groupby(kinds).mean(),
                "from_later_sessions": 100 * rq2.later.groupby(kinds).mean(),
            }
        )
        .rename_axis("kind")
        .reset_index(),
    )
    split_rows = {}
    for group, frame in (
        ("all problems", rq2),
        ("design and complexity smells", rq2[rq2.name.isin(DCS)]),
        ("Multifaceted abstraction", rq2[rq2.name.eq("Multifaceted abstraction")]),
        ("Feature envy", rq2[rq2.name.eq("Feature envy")]),
    ):
        removed, left = pc(frame.who.isin(SESSIONS)), pc(frame.later & frame.survives.eq(True))
        split_rows[f"% removed by later sessions after an earlier session wrote them ({group})"] = removed
        split_rows[f"% written by later sessions that remained at the merge ({group})"] = left
        split_rows[f"Later-session problems left per earlier problem removed ({group})"] = left / removed
    return {
        "Problems introduced by later agent sessions": rq2.later.sum(),
        **frames.with_ci("% of introduced problems from later agent sessions", pc(rq2.later, rq2.repo)),
        "% of merged pull requests with a problem from a later session": pc(rq2.groupby("id").later.any()),
        "Problems introduced by sessions started by a developer's comment": (rq2.later & rq2.ss.eq("comment")).sum(),
        "% of later-session problems that remained at the merge": pc(rq2.survives[rq2.later]),
        "% of first-session problems that remained at the merge": pc(rq2.survives[~rq2.later]),
        **split_rows,
        "% of later-session problems that are duplicated blocks": pc(dup[rq2.later]),
        "% of first-session problems that are duplicated blocks": pc(dup[~rq2.later]),
        **frames.with_ci("implications: % of duplicated blocks from later sessions", pc(rq2.later[dup], rq2.repo[dup])),
    }


def removers(rq2: pd.DataFrame, hows: pd.DataFrame, rings: pd.DataFrame) -> dict:
    """Who removed the problems after the writing session."""
    # Problems removed before the merge by a commit after the writing session
    after = rq2[rq2.survives.eq(False) & ~rq2.ws]
    frames.save(
        "removers",
        pd.DataFrame(
            {
                "removals": rq2.who.value_counts(),
                "share_after_writing": 100 * after.who.value_counts(normalize=True),
                "share_after_writing_dcs": 100 * after.who[after.name.isin(DCS)].value_counts(normalize=True),
                "deleted_file": 100 * hows.how.eq("deleted").groupby(hows.who).mean(),
                "refactoring": 100 * rings.ring.isin(STRICT).groupby(rings.who).mean(),
            }
        )
        .rename_axis("remover")
        .reset_index(),
    )
    return {
        "Removals after the writing session": len(after),
        **frames.with_ci(
            "% of removals after the writing session by developers' commits", pc(after.who.eq("developer"), after.repo)
        ),
        **frames.with_ci(
            "% of removals after the writing session by sessions started by a developer's comment",
            pc(after.who.eq("agent, after a developer comment"), after.repo),
        ),
        "% of design and complexity smell removals after the writing session by developers": pc(
            after.who[after.name.isin(DCS)].eq("developer")
        ),
        "% of design and complexity smell removals after the writing session by comment-started sessions": pc(
            after.who[after.name.isin(DCS)].eq("agent, after a developer comment")
        ),
        "% of removals after the writing session by other agent sessions": pc(after.who.eq("agent, other session")),
        "% of removals after the writing session by merge commits": pc(after.who.eq("merge commit")),
        "% of removals after the writing session by developers or comment-started sessions": pc(
            after.who.isin(["developer", "agent, after a developer comment"])
        ),
    }


def how_removed(hows: pd.DataFrame, rings: pd.DataFrame) -> dict:
    """How the removing commit changed the problem's code, and how often it had a refactoring on it."""
    strict = rings.ring.isin(STRICT)
    deletes = {who: pc(hows.how[hows.who.eq(who)].eq("deleted")) for who in ["developer"] + SESSIONS[:2]}
    byring = {who: pc(strict[rings.who.eq(who)]) for who in ["agent, same session", "developer"] + SESSIONS[:2]}
    smelly = rings[rings.kind.eq("smell")]
    rows = []
    for name in DCS + ["Duplicated block"]:
        ringed, gone = rings[rings.name.eq(name)], hows[hows.name.eq(name)]
        rows.append(
            (
                name,
                len(gone),
                *deleted(gone),
                len(ringed),
                *pc(ringed.ring.isin(STRICT), ringed.repo),
                fixes(ringed, ["Extract Method", "Extract Variable"]),
                fixes(ringed, ["Move Method"]),
            )
        )
    frames.save(
        "removals",
        pd.DataFrame(
            rows,
            columns=["name", "removals_how", "deleted_file", "deleted_lo", "deleted_hi", "removals_ring"]
            + ["refactoring", "refactoring_lo", "refactoring_hi", "extract_method_or_variable", "move_method"],
        ),
    )
    return {
        "% of removals whose commit changed the problem's code": pc(hows.how.eq("changed")),
        "% of removals whose commit deleted the problem's file": pc(hows.how.eq("deleted")),
        "% of removals whose commit changed only whitespace or layout": pc(
            hows.how.isin(["whitespace only", "layout only"])
        ),
        **frames.with_ci("% of smell removals that deleted the file", deleted(hows[hows.kind.eq("smell")])),
        **frames.with_ci(
            "% of duplicated block removals that deleted the file", deleted(hows[hows.kind.eq("duplicate")])
        ),
        **frames.with_ci(
            "% of multifaceted abstraction removals that deleted the file",
            deleted(hows[hows.name.eq("Multifaceted abstraction")]),
        ),
        "% of developers' removals that deleted the file": deletes["developer"],
        "Lowest % of removals that deleted the file for agent sessions after the writing session": min(
            deletes[who] for who in SESSIONS[:2]
        ),
        "Highest % of removals that deleted the file for agent sessions after the writing session": max(
            deletes[who] for who in SESSIONS[:2]
        ),
        **frames.with_ci(
            "% of removals with a refactoring on the problem's lines or enclosing unit", pc(strict, rings.repo)
        ),
        "% of removals with a refactoring anywhere in the problem's file": pc(rings.ring.isin(STRICT + ["file"])),
        "Lowest % of removals with a refactoring for agent sessions after the writing session": min(
            byring[who] for who in SESSIONS[:2]
        ),
        "Highest % of removals with a refactoring for agent sessions after the writing session": max(
            byring[who] for who in SESSIONS[:2]
        ),
        "% of the writing session's removals with a refactoring": byring["agent, same session"],
        "% of developers' removals with a refactoring": byring["developer"],
        **frames.with_ci(
            "% of smell removals with a refactoring under Shetty and Sharma's rule",
            pc(
                # A refactoring on the smell's lines or unit, or anywhere in its file for a design smell
                smelly.ring.isin(STRICT) | smelly.rule.str.lower().isin(DESIGN) & smelly.ring.eq("file"),
                smelly.repo,
            ),
        ),
    }


def refactoring_types(rings: pd.DataFrame) -> dict:
    """Which refactoring types appeared in the removals with a refactoring on the problem's code."""
    close = rings[rings.ring.isin(STRICT)]
    frames.save(
        "removal_refs",
        close[["name", "rtypes"]]
        .explode("rtypes")
        .dropna()
        .groupby(["name", "rtypes"])
        .size()
        .rename_axis(["name", "type"])
        .reset_index(name="refactorings")
        .sort_values(["name", "refactorings"], ascending=[True, False]),
    )
    return {
        "% of removals with a refactoring on the code that had Rename Method": fixes(close, ["Rename Method"]),
        "% of method-naming violation removals with a refactoring on the code that had Rename Method": fixes(
            close[close.rule.eq("MethodNamingConventions")], ["Rename Method"]
        ),
        "% of removals with a refactoring on the code that had Move Method": fixes(close, ["Move Method"]),
        "% of multifaceted abstraction removals with a refactoring on the code that had Move Method": fixes(
            close[close.name.eq("Multifaceted abstraction")], ["Move Method"]
        ),
        "% of duplicated block removals with a refactoring on the code that had Extract Method": fixes(
            close[close.name.eq("Duplicated block")], ["Extract Method"]
        ),
        "% of removals with a refactoring on the code that had Extract Method": fixes(close, ["Extract Method"]),
        "Removals of insufficient modularization": rings.name.eq("Insufficient modularization").sum(),
    }


def matching_check(rq2: pd.DataFrame) -> dict:
    """Threats: the share remaining, the order of kinds and the order of removers with the second matching step."""
    kinds = pd.Series(np.where(rq2.name.isin(DCS), "design", rq2.kind), rq2.index)
    frames.save(
        "t1",
        pd.concat(
            [
                pd.DataFrame(
                    {
                        "trace": 100 * rq2.survives.astype(float).groupby(kinds).mean(),
                        "matched": 100 * rq2.t1.astype(float).groupby(kinds).mean(),
                    }
                ).assign(by="% remaining by kind"),
                pd.DataFrame(
                    {
                        "trace": rq2.who[rq2.who.ne("agent, same session")].value_counts(),
                        "matched": rq2.t1who[rq2.t1who.ne("agent, same session")].value_counts(),
                    }
                ).assign(by="removals after the writing session by remover"),
            ]
        )
        .rename_axis("group")
        .reset_index()[["by", "group", "trace", "matched"]],
    )
    return {
        "threats: % of introduced problems that remained at the merge with the second matching step": pc(
            rq2.t1.dropna()
        )
    }


def numbers(rq2: pd.DataFrame) -> dict:
    """RQ2 in the order of its paragraphs, then the matching check of the threats."""
    cells = present(rq2)
    frames.save("fig3", cells)
    figure3(cells)
    hows, rings = rq2[rq2.how.notna()], rq2[rq2.ring.notna()]
    return {
        **persistence(rq2, cells),
        **later_sessions(rq2),
        **removers(rq2, hows, rings),
        **how_removed(hows, rings),
        **refactoring_types(rings),
        **matching_check(rq2),
    }


def main() -> None:
    """Write the RQ2 numbers, Figure 3 and the listings behind the text."""
    frames.save("rq2", numbers(frames.tables().rq2))


if __name__ == "__main__":
    main()
