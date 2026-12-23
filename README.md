# Replication package

Reproduces every number and figure in the report from the stored data in `data/`: tool results per pull request and
benchmark run (`measure/`), problems traced to the merge (`trace/`), where they were removed and whether review or CI
could catch them (`place/`), and GitHub records with people's logins blanked (`github/`). `DATA.md` describes every
record.

## Reproduce the results

Needs Python 3.13.

```
pip install -r requirements.txt
python -m report
```

This needs about 13 GB of memory, and writes `report/results/`:

- `data.csv`, `rq1.csv`, `rq2.csv`, `rq3.csv`: every number in the report, one row each with a description and the
  unrounded value, in the file of the section it comes from.
- the other CSV files: the full listings behind each table, figure and word claim, named after what they list.
- `fig2.png`, `fig3.png`: Figures 2 and 3.

One section can be run alone, for example `python -m report.rq2`. `inputs/pool.csv` lists the AgentLogs pull requests
the sample is drawn from, and `inputs/subs.csv` the benchmark submissions included.

## Rebuilding the data

`data/` was built from public sources in four steps. Each step skips units it has already written, so a stopped run
resumes. To rebuild a step from scratch, first delete its folder under `data/` (never `data/github/`, see below).

```
GITHUB_TOKEN=... python fetch.py                                      # into data/raw/
docker run --rm -v $PWD:/work -w /work cisc834 python -m measure     # the image below
docker run --rm -v $PWD:/work -w /work cisc834 python trace.py
docker run --rm -v $PWD:/work -w /work -e GITHUB_TOKEN cisc834 python -m place
```

The image holds the measurement tools at the study's versions. It needs the two Designite builds the study used, which
are checked by sha256:

```
docker build --build-context designite=<folder with DesigniteJava.jar and DPy-linux.zip> -t cisc834 .
```

Rebuilding can differ slightly. GitHub has deleted older CI records, so `data/github/` is shipped, not refetched; pull
requests whose trace failed in the original run may now succeed or fail; and lines the original clones could not read
are now checked against the pull request's diff.

## License and sources

Code under MIT, data under CC BY 4.0 (`LICENSE`). The data is derived from AgentLogs ("AgentLogs dataset by RISEN Lab,
licensed under CC BY 4.0", https://huggingface.co/datasets/risenlab/agentlogs); SWE-bench Verified
(https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) and its submissions
(https://github.com/SWE-bench/experiments); Multi-SWE-bench (https://huggingface.co/datasets/ByteDance-Seed/Multi-SWE-bench)
and its submissions (https://github.com/multi-swe-bench/experiments); and public GitHub pull requests.
