"""Write every result of the report: the data numbers, then RQ1, RQ2 and RQ3.

usage: python -m report -> report/results/*.csv, fig2.png, fig3.png
"""

from report import data, rq1, rq2, rq3

for script in (data, rq1, rq2, rq3):
    script.main()
