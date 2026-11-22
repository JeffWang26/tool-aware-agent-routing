# ACL Report Package

The English report uses the official ACL style. The main text includes limitations, ethics, and contributions. References and appendix are separate. The package includes LaTeX source, BibTeX, vector figures, the supplemental analysis script, official style files, and dependency provenance.

## Draft status

The draft uses a team label in `authorinfo.tex`. Before submission, confirm the author list, affiliation, individual contributions, and any disclosures required by the course.

## Build

From this folder:

```bash
./build.sh
```

The script uses Tectonic or latexmk and writes `tool_aware_routing_report_draft.pdf`. Alternatively, upload the folder to Overleaf and select `main.tex` as the main document. `main.bbl` is included for environments without a working bibliography runner; the authoritative entries are in `references.bib`.

The temporary compiler used during preparation is not a project dependency. Its version and the exact official ACL style revision are in `dependency_provenance.json`.

## Reproduce supplemental analyses

From the projectv2 root, using its Python environment:

```bash
python report/supplement.py
```

The script uses the saved model responses to reproduce the primary tradeoff figure and the matched-cost random control. It writes the paired bootstrap intervals and the routing error counts to `supplementary_results.json`.

## Interpreting the results

The report summarizes cost efficiency as correct task responses per dollar of estimated active inference, calculated from the recorded accuracy and unrounded costs. Tool-aware B yields 410.5 correct responses per dollar versus 338.4 for Always Large, an improvement of 21.31%, alongside a 3.55-percentage-point accuracy loss. The metric is descriptive and is interpreted alongside the accuracy a workload requires.

The paper reports the primary comparison, the cost-matched random control, and AIQ across the budget range bounded by Always Small and Always Large. The archived baseline curves and sensitivity outputs are in `artifacts/routerbench_full/`. The text kNN AIQ of 68.53% comes from a separate run by the authors.

## Submission checks

1. Confirm the author names, affiliation, individual contributions, and required disclosures.
2. Rebuild and verify the main-text page limit.
3. Verify that course staff can open any repository link included in the submission.

## Private repository

The project is hosted at https://github.com/JeffWang26/tool-aware-agent-routing. It is private. The owner must explicitly grant course-staff access before using this as a submission link. The report does not claim public accessibility.
