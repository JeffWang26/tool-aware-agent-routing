# ACL Report Package

The English report uses the official ACL style. Main text: 9 pages, including limitations, ethics, and contributions. References and appendix are separate. The package includes LaTeX source, BibTeX, vector figures, the supplemental analysis script, official style files, and dependency provenance.

## Draft status

The report is an evidence-based draft, not yet ready for submission. Verified author names, affiliation/course information, individual team contributions, and the course's AI-assistance disclosure requirements were not supplied. `authorinfo.tex` uses a neutral project-team label. The contributions section records only roles supported by the workflow and explicitly requires confirmation before submission. Do not submit the draft unchanged if those fields remain unresolved. No Canvas upload has been performed.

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

This command only reads recorded responses and results. It does not call Modal or a model API. It regenerates vector figures and `supplementary_results.json`, including paired tool-group bootstrap intervals for random routing at equal expected mean cost and the routing rescue/harm decomposition. These analyses were designed after the original test was inspected and are exploratory.

## Evidence and wording

The report distinguishes relative cost reduction from percentage points of savings, observed equal test accuracy from statistical noninferiority, and active compute estimates from total deployment expense. It does not claim robust superiority where the paired intervals or simultaneous checks do not support it.

Section 5.2 adds a post-hoc comparison of Extended A with text kNN, MLP, Zero Router, and a schema cascade. The comparison retains the original one-point validation-selected operating points and separately asks which displayed policy costs least while matching Always Large's observed test accuracy. Extended A meets this empirical constraint with 1.04% savings. Appendix B records baseline details, the MLP convergence limit, environment differences, and AIQ results. The underlying comparison files are in `artifacts/routerbench_full/tol_0.01/`.

## Submission checks

1. Replace the author line with verified names and affiliation/course information.
2. Confirm every named member's actual contribution and the AI-assistance disclosure.
3. Rebuild and verify the main-text page count remains at most nine pages.
4. If a repository link is added, verify course-staff access. No public repository URL has been invented.
5. Reconcile actual Modal spending if invoice-level cost is reported; the present report labels its costs as estimates.
6. Upload the intended final PDF to Canvas yourself according to course policy.

## Private repository

The project is hosted at https://github.com/JeffWang26/tool-aware-agent-routing. It is private. The owner must explicitly grant course-staff access before using this as a submission link. The report does not claim public accessibility.
