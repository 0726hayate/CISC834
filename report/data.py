"""The numbers on the data, Figure 1 and the size exponent: results/data.csv, models.csv and benchmarks.csv.

usage: python -m report.data -> report/results/data.csv, models.csv, benchmarks.csv
"""

import numpy as np
import pandas as pd

from common import MAIN6
from report import frames


def numbers(changes: pd.DataFrame, measured: pd.DataFrame, python: pd.DataFrame, java: pd.DataFrame) -> dict:
    """The Copilot sample, the benchmark runs and the exponent of problems in changed lines."""
    first = pd.to_datetime(measured["first"].dropna())
    start, end = first.quantile(0.01), first.quantile(0.99)
    others = measured[~measured.level.isin(frames.LEVELS)].model.value_counts()
    gold = changes[changes["sub"].eq("gold/swe")]
    harnesses = python.groupby("model").harness.nunique()
    return {
        "Copilot pull requests drawn": len(changes[changes.src.eq("copilot")]),
        "Copilot pull requests with a measured change": len(measured),
        "Repositories of the pull requests with a measured change": measured.repo.nunique(),
        "Benchmark runs": len(python) + len(java),
        "SWE-bench Verified runs (Figure 1)": len(python),
        "Multi-SWE-bench Java runs (Figure 1)": len(java),
        "1st percentile of the agent's first commit dates": start,
        "99th percentile of the agent's first commit dates": end,
        "Year of the 1st percentile of the agent's first commit dates": start.year,
        "Year of the 99th percentile of the agent's first commit dates": end.year,
        "% of the agent's first commits between the 1st and 99th percentiles": frames.pc(first.between(start, end)),
        "Pull requests of the six most used models": measured.level.isin(MAIN6).sum(),
        "Pull requests of the newer models": measured.level.eq("newer releases").sum(),
        "Pull requests of the remaining models": others.sum(),
        "Fewest pull requests of a remaining model": others.min(),
        "Most pull requests of a remaining model": others.max(),
        "SWE-bench Verified issues (developer fixes)": len(gold),
        "Repositories of the SWE-bench Verified issues": gold.task.str.rsplit("-", n=1).str[0].nunique(),
        "SWE-bench Verified submissions": python["sub"].nunique(),
        "SWE-bench Verified submissions that are accepted entries": python.drop_duplicates("sub")
        .accepted.eq(True)
        .sum(),
        "SWE-bench Verified tasks with a run": python.task.nunique(),
        "SWE-bench Verified models with more than one harness": (harnesses > 1).sum(),
        "SWE-bench Verified models under mini-SWE-agent": python[python.harness.eq("mini-SWE-agent")].model.nunique(),
        "Multi-SWE-bench Java tasks with a run": java.task.nunique(),
        "statistics: exponent of changed lines in the number of problems per Copilot pull request": frames.fit(
            measured[measured.level.isin(frames.LEVELS)], "problems ~ C(level) + language + ll", "repo"
        ).params["ll"],
    }


def main() -> None:
    """Write the data numbers, the model listing of the Copilot sample and the benchmark run listing."""
    tab = frames.tables()
    frames.save("data", numbers(tab.changes, tab.measured, tab.python, tab.java))
    frames.save("models", tab.measured.groupby(["level", "model"]).size().rename("prs").reset_index())
    runs = pd.concat([tab.python, tab.java])
    frames.save(
        "benchmarks",
        runs.assign(
            accepted=runs.accepted.eq(True),
            benchmark=np.where(runs.src.eq("swe"), "SWE-bench Verified", "Multi-SWE-bench"),
        )
        .groupby(["benchmark", "model", "harness", "sub", "accepted"], dropna=False)
        .size()
        .rename("runs")
        .reset_index(),
    )


if __name__ == "__main__":
    main()
