"""RQ1, how models and harnesses differ in the problems and refactorings they introduce, with Figure 2 and the setup-step
implications: results/rq1.csv, fig2.png and the listings behind the text.

usage: python -m report.rq1 -> report/results/rq1.csv, fig2.png, fig2.csv, releases.csv, mini.csv, files.csv,
copilot_refs.csv, ref_types.csv, ref_lines.csv, harness_rr.csv, java_design.csv, sonnet4_scratch.csv, carryover.csv,
gold_combos.csv
"""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap, Normalize

from common import MAIN6
from report import frames
from report.frames import CODE, NAMES, fit, has, pc, rr

MODELS = [
    ("gpt-5.4", "GPT-5.4"),
    ("gpt-5.3-codex", "GPT-5.3 Codex"),
    ("claude-opus-4.6", "Opus 4.6"),
    ("claude-opus-4.5", "Opus 4.5"),
    ("claude-sonnet-4.6", "Sonnet 4.6"),
    ("claude-sonnet-4.5", "Sonnet 4.5"),
    ("newer releases", "Newer releases"),
]


def levels(model, factor: str) -> dict:
    """RR and 95% CI of every fitted level of the factor against the average of the levels; empty when not fitted."""
    return (
        {level: rr(model, level, factor=factor) for level in sorted(set(model.model.data.frame[factor]))}
        if model
        else {}
    )


def differ(ratios: dict) -> list:
    """The levels whose CI excludes 1."""
    return sorted(level for level, (_, low, high) in ratios.items() if low > 1 or high < 1)


def sound(ratios: dict) -> bool:
    """Whether every level's RR was estimated."""
    return not np.isnan(list(ratios.values())).any()


def listing(ratios: dict, column: str, **keys) -> pd.DataFrame:
    """One row per level of a fit: the keys, the level, its RR and 95% CI."""
    return pd.DataFrame(
        [{**keys, column: level, "rr": est, "lo": low, "hi": high} for level, (est, low, high) in ratios.items()]
    )


def copilot_fit(frame: pd.DataFrame, sub: pd.DataFrame) -> dict:
    """Each model level's RR for a Copilot PR with at least one row in sub, at equal size and language."""
    return levels(
        fit(frame.assign(hit=has(frame.id, sub)), "hit ~ C(level) + language + l2", "repo", by="level"), "level"
    )


def mini_fit(frame: pd.DataFrame, sub: pd.DataFrame) -> dict:
    """Each model's RR under mini-SWE-agent for a patch with at least one row in sub, with task fixed effects."""
    return levels(
        fit(frame.assign(hit=has(frame.id, sub)), "hit ~ C(model) + lp", "task", fe="task", by="model"), "model"
    )


def crossed(frame: pd.DataFrame) -> pd.DataFrame:
    """The runs of models evaluated with more than one harness, with model-harness cell and model-task pair."""
    return frame[frame.groupby("model").harness.transform("nunique") > 1].assign(
        cell=lambda rows: rows.model + rows.harness, pair=lambda rows: rows.model + rows.task
    )


def harness_fit(frame: pd.DataFrame, formula: str):
    """Fit with model-task fixed effects, clustered by task, sparse harnesses dropped."""
    return fit(frame, formula, "task", fe="pair", by="harness")


def lr_terms(frame: pd.DataFrame, out: str) -> tuple:
    """Likelihood-ratio statistic per degree of freedom of the model, the harness and their interaction."""
    cells = crossed(frame)
    varied = cells[cells.groupby("task")[out].transform("nunique") > 1]
    terms = []
    for full, reduced in (
        ("C(model) + C(harness)", "C(harness)"),
        ("C(model) + C(harness)", "C(model)"),
        ("C(cell)", "C(model) + C(harness)"),
    ):
        big, small = [
            smf.glm(f"{out} ~ {form} + lp + C(task)", varied, family=sm.families.Poisson()).fit()
            for form in (full, reduced)
        ]
        # Deviance drop, divided by the dispersion when it is above 1, per added degree of freedom
        terms.append(
            (small.deviance - big.deviance)
            / max(1.0, big.pearson_chi2 / big.df_resid)
            / max(big.df_model - small.df_model, 1)
        )
    return tuple(terms)


def versus(refs: pd.DataFrame, agents: pd.DataFrame, devfixes: pd.DataFrame) -> pd.DataFrame:
    """The line-level refactorings of the agents' runs and of the developers' fixes of the same benchmark."""
    return (
        refs[refs.ni.notna()]
        .merge(pd.concat([agents, devfixes[devfixes.src.eq(agents.src.iloc[0])]])[["id", "task", "harness"]], on="id")
        .assign(who=lambda frame: np.where(frame.harness.eq("developer"), "developers", "agents"))
    )


def paired(frame: pd.DataFrame, out: str) -> tuple:
    """Percent of agents' and developers' refactorings with the outcome, and the agents' RR with task fixed effects."""
    return (
        pc(frame[out][frame.who.eq("agents")]),
        pc(frame[out][frame.who.eq("developers")]),
        *rr(fit(frame, out + " ~ C(who) + size", "task", fe="task", by="who"), "agents", "developers", "who"),
    )


def golden(agents: pd.DataFrame, devfixes: pd.DataFrame) -> pd.DataFrame:
    """The agents' runs and the developers' fixes of the same benchmark, with agent = 1 for a run."""
    return pd.concat([agents, devfixes[devfixes.src.eq(agents.src.iloc[0])]]).assign(
        agent=lambda frame: frame.harness.ne("developer").astype(int)
    )


def against(frame: pd.DataFrame, sub: pd.DataFrame) -> tuple:
    """The agents' RR against the developers for a patch with at least one row in sub, with task fixed effects."""
    return rr(fit(frame.assign(hit=has(frame.id, sub)), "hit ~ agent + lp", "task", fe="task"), "agent")


def figure2(cells: pd.DataFrame) -> None:
    """Draw Figure 2, each model's RR for each smell against the average, to results/fig2.png."""
    cells = cells.set_index(["smell", "level"])
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
    cmap = LinearSegmentedColormap.from_list("bo", ["#3b6ea5", "#f2f2f2", "#c26a35"])
    norm = Normalize(-np.log(2.2), np.log(2.2))
    fig = plt.figure(figsize=(3.5, 2.25))
    ax = fig.add_axes([0.235, 0.31, 0.755, 0.603])
    # One cell per smell and model, colored by log RR, outlined with a bold label when its CI excludes 1
    for col, code in enumerate(NAMES):
        for line, (mod, _) in enumerate(MODELS):
            est, low, high = cells.loc[(code, mod)]
            bold = low > 1 or high < 1
            ax.add_patch(
                plt.Rectangle(
                    (col, line),
                    1,
                    1,
                    fc="white" if np.isnan(est) else cmap(norm(np.log(est))),
                    ec="#dddddd" if np.isnan(est) else "white",
                    lw=0.5,
                )
            )
            ax.add_patch(plt.Rectangle((col + 0.07, line + 0.07), 0.86, 0.86, fc="none", ec="#222222", lw=0.7 * bold))
            ax.text(
                col + 0.5,
                line + 0.5,
                "–" if np.isnan(est) else f"{est:.2f}",
                ha="center",
                va="center",
                fontsize=4.3,
                color="#111111",
                fontweight="bold" if bold else "normal",
            )
    ax.set(xlim=(0, len(NAMES)), ylim=(len(MODELS), 0))
    ax.set_yticks([line + 0.5 for line in range(len(MODELS))], [label for _, label in MODELS])
    ax.set_xticks([col + 0.5 for col in range(len(NAMES))], NAMES, fontsize=5.8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=1.5)
    ax.spines[:].set_visible(False)
    legend = "   ".join(f"{code}\u00a0{CODE[code].lower()}".replace(" ", "\u00a0") for code in NAMES)
    fig.text(
        0.235,
        0.29,
        "\n".join(textwrap.wrap(legend, 90)).replace("\u00a0", " "),
        fontsize=4.3,
        va="top",
        ha="left",
        color="#333333",
        linespacing=1.45,
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.035, 0.268, 0.15, 0.015]),
        orientation="horizontal",
    )
    bar.set_ticks(np.log([0.5, 1, 2]))
    bar.set_ticklabels(["0.5", "1", "2"])
    bar.ax.tick_params(labelsize=3.8, length=1.2, pad=0.6, width=0.5)
    bar.outline.set_visible(False)
    fig.text(
        0.035,
        0.232,
        "RR vs the average\nOutlined, bold:\nCI excludes 1",
        fontsize=3.8,
        va="top",
        ha="left",
        linespacing=1.3,
        color="#333333",
    )
    frames.OUT.mkdir(exist_ok=True)
    fig.savefig(frames.OUT / "fig2.png", dpi=300, bbox_inches="tight", pad_inches=0.02)


def profiles(tab: frames.Tables, mini: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Figure 2 with its listing, the overall problem rates per model, the release comparisons and the mini-SWE-agent smell fits: rows, smell and mini fits."""
    prs = tab.changes[tab.changes.ok & tab.changes.traced & tab.changes.level.isin(frames.LEVELS)]
    smellfits = {
        code: fit(
            prs.assign(hit=has(prs.id, tab.units[tab.units.name.eq(CODE[code])])),
            "hit ~ C(level) + language + l2",
            "repo",
            by="level",
        )
        for code in NAMES
    }
    # One row per smell and model with the model's RR and CI against the average of the models
    cells = pd.DataFrame(
        [(code, mod, *rr(smellfits[code], mod, factor="level")) for code in NAMES for mod, _ in MODELS],
        columns=["smell", "level", "rr", "lo", "hi"],
    )
    frames.save("fig2", cells)
    figure2(cells)
    measured = tab.measured[tab.measured.level.isin(frames.LEVELS)]
    frames.save(
        "overall",
        pd.concat(
            [
                listing(levels(fit(measured, formula, "repo"), "level"), "level", outcome=outcome)
                for outcome, formula in (
                    ("a PR with a problem, equal size", "any ~ C(level) + language + l2"),
                    ("problems per PR, equal size", "problems ~ C(level) + language + ll"),
                )
            ]
        ),
    )
    frames.save(
        "releases",
        # One row per smell for Sonnet 4.6 against Sonnet 4.5 and Opus 4.6 against Opus 4.5
        pd.DataFrame(
            [
                (code, new, old, *rr(smellfits[code], new, old, factor="level"))
                for code in NAMES
                for new, old in (("claude-sonnet-4.6", "claude-sonnet-4.5"), ("claude-opus-4.6", "claude-opus-4.5"))
            ],
            columns=["smell", "release", "against", "rr", "lo", "hi"],
        ),
    )
    smells = {code: levels(smellfits[code], "level") for code in NAMES}
    minis = {code: mini_fit(mini, tab.problems[tab.problems.name.eq(CODE[code])]) for code in NAMES}
    minils, miniec = minis["LS"], minis["EC"]
    rows = {
        "Largest % distance of any model from the average for long statements and magic numbers": 100
        * max(abs(est - 1) for code in ("LS", "MN") for est, _, _ in smells[code].values()),
        "mini-SWE-agent models that differed from the average for long statements": len(differ(minils)),
        "mini-SWE-agent models compared for long statements": len(minils),
        "mini-SWE-agent models with no difference for long statements": len(minils) - len(differ(minils)),
        "RR of GPT-5.2 for long statements under mini-SWE-agent": minils["GPT-5.2"][0],
        "RR of Gemini 2.0 Flash for long statements under mini-SWE-agent": minils["Gemini 2.0 Flash"][0],
        **{
            f"RR of {name} for empty catch blocks under mini-SWE-agent": miniec[name][0]
            for name in ("GPT-5 mini", "GPT-5", "GPT-5.2", "Claude Opus 4.5", "Claude Sonnet 4.5")
        },
        "RR of GPT-5.2 for duplicated blocks under mini-SWE-agent": minis["DB"]["GPT-5.2"][0],
    }
    return rows, smells, minis


def design_files(traced: pd.DataFrame, traceunits: pd.DataFrame) -> dict:
    """Where the models added design smells: shares in files present at the base and RRs in existing and new files."""
    # Per design smell and model, the share of its smells that sit in files present at the base
    existing = {
        (code, level): pc(traceunits.fnew[traceunits.name.eq(CODE[code]) & traceunits.level.eq(level)].eq(False))
        for code in ("DE", "FE", "MA")
        for level in frames.LEVELS
    }
    # Per design smell, the model RRs for the smell in existing files and in new files
    filed = {
        (code, new): copilot_fit(traced, traceunits[traceunits.name.eq(CODE[code]) & traceunits.fnew.eq(new)])
        for code in ("DE", "FE", "MA")
        for new in (False, True)
    }
    frames.save(
        "files",
        pd.DataFrame(
            [
                (code, level, existing[code, level], *filed[code, False].get(level, (np.nan,) * 3))
                + filed[code, True].get(level, (np.nan,) * 3)
                for code in ("DE", "FE", "MA")
                for level in frames.LEVELS
            ],
            columns=["smell", "level", "existing_share", "existing_rr", "existing_lo", "existing_hi"]
            + ["new_rr", "new_lo", "new_hi"],
        ),
    )
    claude = [level for level in MAIN6 if level.startswith("claude")]
    return {
        "% of GPT-5.4's deficient encapsulation in files present at the base": existing["DE", "gpt-5.4"],
        "% of GPT-5.4's feature envy in files present at the base": existing["FE", "gpt-5.4"],
        "Lowest % of a Claude model's deficient encapsulation in files present at the base": min(
            existing["DE", level] for level in claude
        ),
        "Highest % of a Claude model's deficient encapsulation in files present at the base": max(
            existing["DE", level] for level in claude
        ),
        "Lowest % of a Claude model's feature envy in files present at the base": min(
            existing["FE", level] for level in claude
        ),
        "Highest % of a Claude model's feature envy in files present at the base": max(
            existing["FE", level] for level in claude
        ),
        "RR of GPT-5.4 for deficient encapsulation in existing files": filed["DE", False]["gpt-5.4"][0],
        "RR of GPT-5.4 for feature envy in existing files": filed["FE", False]["gpt-5.4"][0],
        "RR of Opus 4.6 for deficient encapsulation in new files": filed["DE", True]["claude-opus-4.6"][0],
        "RR of Opus 4.6 for feature envy in new files": filed["FE", True]["claude-opus-4.6"][0],
        "RR of Opus 4.6 for multifaceted abstraction in new files": filed["MA", True]["claude-opus-4.6"][0],
    }


def refactorings(tab: frames.Tables, acc: pd.DataFrame, mini: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Refactoring types by model, new problems on refactored lines, and agents against developers: rows and fits."""
    changes, refs = tab.changes, tab.refs
    sevenprs = changes[changes.src.eq("copilot") & changes.level.isin(frames.LEVELS)]
    coptop = list(refs.type[refs.id.isin(sevenprs.id)].value_counts().index[:10])
    copfits = {kind: copilot_fit(sevenprs, refs[refs.type.eq(kind)]) for kind in coptop}
    extract = copfits["Extract Method"]
    codex = {kind: copfits[kind]["gpt-5.3-codex"] for kind in coptop if kind != "Extract Method"}
    codexup = [kind for kind, (_, low, _) in codex.items() if low > 1]
    refmini = mini[mini.refd.notna()]
    minirefs = {
        kind: mini_fit(refmini, refs[refs.type.eq(kind)]) for kind in dict.fromkeys(coptop + ["Extract Variable"])
    }
    # RRs of the GPT-5 models whose CI for Extract Variable under mini-SWE-agent lies above 1
    gpt5 = [est for name, (est, low, _) in minirefs["Extract Variable"].items() if name.startswith("GPT-5") and low > 1]
    frames.save("copilot_refs", pd.concat([listing(ratios, "level", type=kind) for kind, ratios in copfits.items()]))
    frames.save(
        "ref_types",
        pd.concat(
            [
                refs.type[refs.id.isin(sevenprs.id)].value_counts().rename("copilot"),
                refs.type[refs.id.isin(acc.id)].value_counts().rename("benchmark"),
            ],
            axis=1,
        )
        .fillna(0)
        .astype(int)
        .rename_axis("type")
        .reset_index(),
    )
    measured = tab.measured
    lined = refs[refs.id.isin(measured.id[measured.level.isin(frames.LEVELS)]) & refs.ni.notna()].merge(
        changes[["id", "repo", "language"]], on="id"
    )
    reftop = list(lined.type.value_counts().index[:10])
    bytype = [pc(lined.ni[lined.type.eq(kind)]) for kind in reftop]
    sized = levels(
        fit(
            lined[lined.type.isin(reftop)].assign(own=np.log1p(lined.rn.fillna(0))),
            "ni ~ C(type) + language + size + own",
            "repo",
            by="type",
        ),
        "type",
    )
    frames.save(
        "ref_lines",
        pd.DataFrame(
            [
                (kind, lined.type.eq(kind).sum(), share, *sized.get(kind, (np.nan,) * 3))
                for kind, share in zip(reftop, bytype)
            ],
            columns=["type", "refactorings", "new_problem", "rr", "lo", "hi"],
        ),
    )
    devfixes = changes[changes.harness.eq("developer") & changes.status.eq("ok")]
    versus_rows = {}
    # For each benchmark and outcome, the agents' share, the developers' share and the agents' RR with its CI
    for bench, agents in (("SWE-bench Verified", acc), ("Multi-SWE-bench Java", tab.java)):
        pairs = versus(refs, agents, devfixes)
        for out, what in (("ni", "had a new problem"), ("nr", "removed a problem")):
            agent_share, developer_share, *ratio = paired(pairs, out)
            versus_rows[f"{bench}: % of agents' refactorings that {what}"] = agent_share
            versus_rows[f"{bench}: % of developers' refactorings that {what}"] = developer_share
            versus_rows |= frames.with_ci(f"{bench}: RR of agents' refactorings that {what}", ratio)
    rows = {
        "RR of GPT-5.4 for Extract Method": extract["gpt-5.4"][0],
        "RR of GPT-5.3 Codex for Extract Method": extract["gpt-5.3-codex"][0],
        "RR of Sonnet 4.5 for Extract Method": extract["claude-sonnet-4.5"][0],
        "RR of Sonnet 4.6 for Extract Method": extract["claude-sonnet-4.6"][0],
        "Lowest RR of GPT-5.3 Codex among the other top-ten types it made more often": min(
            codex[kind][0] for kind in codexup
        ),
        "Highest RR of GPT-5.3 Codex among the other top-ten types it made more often": max(
            codex[kind][0] for kind in codexup
        ),
        "Lowest RR of a GPT-5 model above the average for Extract Variable under mini-SWE-agent": min(gpt5),
        "Highest RR of a GPT-5 model above the average for Extract Variable under mini-SWE-agent": max(gpt5),
        "Copilot refactorings with line-level data": len(lined),
        "% of Copilot refactorings with a new problem on their lines": pc(lined.ni),
        "Lowest % with a new problem among the ten most frequent types": min(bytype),
        "Highest % with a new problem among the ten most frequent types": max(bytype),
        "% of refactorings with a new problem that are of the ten most frequent types": pc(
            lined.type[lined.ni.eq(1)].isin(reftop)
        ),
        **{
            f"RR of {kind} for a new problem at equal size": sized[kind][0]
            for kind in (
                "Rename Method",
                "Extract Variable",
                "Rename Variable",
                "Add Parameter",
                "Change Return Type",
                "Add Method Annotation",
            )
        },
        **versus_rows,
    }
    return rows, copfits, minirefs


def harnesses(tab: frames.Tables, acc: pd.DataFrame) -> dict:
    """Model and harness terms, harness RRs for smells, Java design smells, Java refactorings and scratch files."""
    problems, java = tab.problems, tab.java
    anyterms, countterms = lr_terms(tab.python, "any"), lr_terms(tab.python, "problems")
    # Accepted runs of harnesses used by more than one model, then of models run under more than one harness
    shared = crossed(acc[acc.harness.isin(acc.groupby("harness").model.nunique().loc[lambda counts: counts > 1].index)])
    harnesssmells = {
        code: harness_fit(
            shared.assign(hit=has(shared.id, problems[problems.name.eq(CODE[code])])), "hit ~ C(harness) + lp"
        )
        for code in NAMES
    }
    # Harness RRs per smell, kept when the smell was fitted and every harness got an RR
    compared = {
        code: levels(model, "harness")
        for code, model in harnesssmells.items()
        if model and sound(levels(model, "harness"))
    }
    jvdesign = levels(
        harness_fit(
            crossed(java).assign(hit=has(java.id, problems[problems.group.eq("Design smells")])),
            "hit ~ C(harness) + lp",
        ),
        "harness",
    )
    jvrefd = java[java.refd.notna()]
    jvterms = lr_terms(jvrefd, "refd")
    jvextract = levels(
        harness_fit(
            crossed(jvrefd.assign(hit=has(jvrefd.id, tab.refs[tab.refs.type.eq("Extract Variable")]))),
            "hit ~ C(harness) + lp",
        ),
        "harness",
    )
    scratched = levels(harness_fit(shared, "scratch ~ C(harness)"), "harness")
    sonnet = acc[acc.model.eq("Claude Sonnet 4")].groupby("harness").scratch.mean() * 100
    fewest = sonnet[["Artemis Agent", "EPAM AI/Run", "Harness AI", "Lingxi"]]
    frames.save(
        "harness_rr",
        pd.concat(
            [listing(ratios, "harness", outcome=CODE[code]) for code, ratios in compared.items()]
            + [
                listing(jvdesign, "harness", outcome="Java: DesigniteJava design smell"),
                listing(jvextract, "harness", outcome="Java: Extract Variable"),
                listing(scratched, "harness", outcome="test or scratch file"),
            ]
        ),
    )
    frames.save(
        "java_design",
        problems.name[problems.id.isin(java.id) & problems.group.eq("Design smells")]
        .value_counts()
        .rename_axis("smell")
        .reset_index(name="problems"),
    )
    frames.save("sonnet4_scratch", sonnet.rename("scratch_share").reset_index())
    return {
        # An entry per outcome and term, for the model, the harness and their interaction
        **{
            f"LR per df of the {term} for {outcome}": value
            for outcome, terms in (
                ("a patch with a problem", anyterms),
                ("problems per patch", countterms),
                ("a Java patch with a refactoring", jvterms),
            )
            for term, value in zip(("model", "harness", "interaction"), terms)
        },
        "Smells that could be compared between harnesses": len(compared),
        "RR of mini-SWE-agent for complex methods": compared["CM"]["mini-SWE-agent"][0],
        "RR of Tools for duplicated blocks": compared["DB"]["Tools"][0],
        "RR of MopenHands for a Java design smell": jvdesign["MopenHands"][0],
        "RR of MSWE-agent for a Java design smell": jvdesign["MSWE-agent"][0],
        "RR of MagentLess for a Java design smell": jvdesign["MagentLess"][0],
        "RR of MagentLess for Java Extract Variable": jvextract["MagentLess"][0],
        **{
            f"RR of {name} for test or scratch files": scratched[name][0]
            for name in ("Tools", "OpenHands", "mini-SWE-agent", "SWE-agent", "EPAM AI/Run")
        },
        "% of Claude Sonnet 4 patches with test or scratch files under Bloop": sonnet["Bloop"],
        "Lowest % of Claude Sonnet 4 patches with test or scratch files under the four other harnesses": fewest.min(),
        "Highest % of Claude Sonnet 4 patches with test or scratch files under the four other harnesses": fewest.max(),
    }


def carryover(smells: dict, minis: dict, copfits: dict, minirefs: dict) -> dict:
    """The comparisons of the three Claude models present both in Copilot and under mini-SWE-agent."""
    carry = [(CODE[code], smells[code], minis[code]) for code in NAMES] + [
        (kind, ratios, minirefs[kind]) for kind, ratios in copfits.items()
    ]
    # Each Copilot level and its mini-SWE-agent name, such as claude-opus-4.5 and Claude Opus 4.5, if both are sound
    crossings = [
        (item, level, ours[level], theirs["Claude " + level[7:].replace("-", " ").title()])
        for item, ours, theirs in carry
        if sound(ours) and sound(theirs)
        for level in ours
        if "Claude " + level[7:].replace("-", " ").title() in theirs
    ]
    frames.save(
        "carryover",
        pd.DataFrame(
            [(item, level, *ours, *theirs) for item, level, ours, theirs in crossings],
            columns=["outcome", "level", "copilot_rr", "copilot_lo", "copilot_hi", "mini_rr", "mini_lo", "mini_hi"],
        ),
    )
    return {
        "Comparisons possible for the models present in Copilot and mini-SWE-agent": len(crossings),
        "RR of Sonnet 4.5 for Extract Method under mini-SWE-agent": minirefs["Extract Method"]["Claude Sonnet 4.5"][0],
        "RR of Opus 4.5 for long statements in Copilot": smells["LS"]["claude-opus-4.5"][0],
        "RR of Opus 4.5 for long statements under mini-SWE-agent": minis["LS"]["Claude Opus 4.5"][0],
    }


def developers(tab: frames.Tables, acc: pd.DataFrame) -> dict:
    """The agents' patches against the developers' fixes: overall, per model and harness, and by lint rule."""
    changes, problems = tab.changes, tab.problems
    devfixes = changes[changes.harness.eq("developer") & changes.status.eq("ok")]
    pygold = golden(acc, devfixes)
    # Per model and harness, the RR of a problem against the developers' fixes of the same tasks
    combos = [
        (
            model,
            harness,
            *rr(
                fit(
                    pd.concat([rows, pygold[pygold.agent.eq(0) & pygold.task.isin(rows.task)]]),
                    "any ~ agent + lp",
                    "task",
                ),
                "agent",
            ),
        )
        for (model, harness), rows in pygold[pygold.agent.eq(1)].groupby(["model", "harness"])
    ]
    frames.save("gold_combos", pd.DataFrame(combos, columns=["model", "harness", "rr", "lo", "hi"]))
    ruled = {
        rule: [pc(has(pygold.id[pygold.agent.eq(flag)], problems[problems.rule.eq(rule)])) for flag in (1, 0)]
        for rule in ("E501", "W293")
    }
    return {
        **frames.with_ci(
            "RR of agents' Python patches for a problem against the developers' fixes",
            rr(fit(pygold, "any ~ agent + lp", "task", fe="task"), "agent"),
        ),
        "Model and harness combinations whose CI excludes 1 against the developers": sum(
            low > 1 or high < 1 for _, _, _, low, high in combos
        ),
        "Model and harness combinations compared with the developers": len(combos),
        "% of agents' Python patches with E501": ruled["E501"][0],
        "% of developers' Python fixes with E501": ruled["E501"][1],
        "RR of agents' Python patches for E501": against(pygold, problems[problems.rule.eq("E501")])[0],
        "% of agents' Python patches with W293": ruled["W293"][0],
        "% of developers' Python fixes with W293": ruled["W293"][1],
        "RR of agents' Python patches for a problem other than E501, W293 and W291": against(
            pygold, problems[~problems.rule.isin(["E501", "W293", "W291"])]
        )[0],
        **frames.with_ci(
            "RR of agents' Python patches for a smell or duplicated block",
            against(pygold, problems[problems.kind.ne("lint")]),
        ),
        **frames.with_ci(
            "RR of agents' Java patches for a problem against the developers' fixes",
            rr(fit(golden(tab.java, devfixes), "any ~ agent + lp", "task", fe="task"), "agent"),
        ),
    }


def setup_steps(tab: frames.Tables) -> dict:
    """Implications: whitespace and long lines in merged Python PRs, and whitespace with and without setup steps."""
    rq2 = tab.rq2
    pyprobs = rq2[rq2.file.fillna("").str.endswith(".py")]
    spaces = ["W191", "W291", "W293", "W391"]
    pyprs = tab.prs[tab.prs.language.eq("Python")].assign(
        spaces=lambda frame: frame.id.isin(set(rq2.id[rq2.kind.eq("lint") & rq2.rule.isin(spaces)]))
    )
    linted, plain = pyprs[pyprs.setup.eq("lint")], pyprs[pyprs.setup.eq("none")]
    return {
        "implications: % of problems in merged Python PRs that are whitespace (W191, W291, W293, W391)": pc(
            pyprobs.kind.eq("lint") & pyprobs.rule.isin(spaces)
        ),
        "implications: % of problems in merged Python PRs that are long lines (E501)": pc(
            pyprobs.kind.eq("lint") & pyprobs.rule.eq("E501")
        ),
        "implications: merged Python PRs whose setup steps installed a linter or formatter": len(linted),
        "implications: repositories of those PRs": linted.repo.nunique(),
        "implications: those PRs that introduced whitespace": linted.spaces.sum(),
        **frames.with_ci(
            "implications: % of merged Python PRs without setup steps that introduced whitespace",
            pc(plain.spaces, plain.repo),
        ),
    }


def numbers(tab: frames.Tables) -> dict:
    """RQ1 in the order of its paragraphs, then the setup-step implications."""
    acc = tab.python[tab.python.accepted.eq(True)]
    mini = acc[acc.harness.eq("mini-SWE-agent")]
    traced = tab.measured[tab.measured.traced & tab.measured.level.isin(frames.LEVELS)]
    traceunits = tab.units[tab.units.id.isin(traced.id)]
    edits = tab.python[tab.python.blank.notna()].assign(blank=tab.python.blank.astype(float))
    profile_rows, smells, minis = profiles(tab, mini)
    refactoring_rows, copfits, minirefs = refactorings(tab, acc, mini)
    frames.save(
        "mini",
        pd.concat(
            [listing(ratios, "model", outcome=CODE[code]) for code, ratios in minis.items()]
            + [listing(ratios, "model", outcome=kind) for kind, ratios in minirefs.items()]
        ),
    )
    return {
        **profile_rows,
        **design_files(traced, traceunits),
        "% of Sonnet 4.5's traced problems in style and conventions": pc(
            traceunits.group[traceunits.level.eq("claude-sonnet-4.5")].eq("Style and conventions")
        ),
        **frames.with_ci(
            "RR of W293 in the patch for runs whose edit commands had whitespace on blank lines",
            rr(fit(edits, "w293 ~ blank + C(sub) + lp", "task", fe="task", by="sub"), "blank"),
        ),
        **refactoring_rows,
        **harnesses(tab, acc),
        **carryover(smells, minis, copfits, minirefs),
        **developers(tab, acc),
        **setup_steps(tab),
    }


def main() -> None:
    """Write the RQ1 numbers, Figure 2 and the listings behind the text."""
    frames.save("rq1", numbers(frames.tables()))


if __name__ == "__main__":
    main()
