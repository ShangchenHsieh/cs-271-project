# Final paper (draft)

IEEE conference format (`IEEEtran`). Every number comes from the Phase 2 and Phase 3 docs and `runs/*/report.md`.

## Build

```bash
cd paper
latexmk -pdf main.tex        # needs TeX Live with IEEEtran, pgfplots, booktabs
```

Overleaf: upload the whole `paper/` folder and set `main.tex` as the main document.

## Files

| File | Content |
|---|---|
| `main.tex` | Preamble, title, abstract, and section includes |
| `sections/1-introduction.tex` | Introduction (includes the prior-work paragraph) |
| `sections/2-methodology.tex` | Methodology |
| `sections/3-experiments.tex` | Experiments (includes reproducibility) |
| `sections/4-results.tex` | Results (includes why ranking is not enough and why allocation fails near the cap) |
| `sections/5-conclusion.tex` | Conclusion (includes practical use, limitations, future work) |
| `references.bib` | The 10 cited references (check against dblp before submission) |
| `unused/` | Earlier Related Work, Discussion, and Appendix drafts; not included |

Figures are drawn with TikZ/pgfplots from the numbers in the tables, so they are edited in the `.tex` files.
The RQ2 table rows were generated from Phase 3 Tables 5 and 6.

## Open items

- Phase 3 code (probe tuning, allocation on val, `frozen.json`, the MATH-500 run) and the MLflow logs are not in this repository yet. Section III-E says the repository holds the code and reports for every number, so push them before submission.
- Page limit: the PDF is 7 pages with references.
