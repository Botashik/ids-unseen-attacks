# AI-use log (for Appendix B of the report)

The course does not restrict AI tools; the instructor requires disclosure of what AI was used for.
Tool used: **Claude (Anthropic), model Claude Opus 5.5**, through claude.ai (Claude Code).

| Task | What the AI did | What I did / checked |
|------|-----------------|----------------------|
| Planning | Read the assignment brief and proposed a 4-day plan following the rubric order. | Approved the plan, set the deadline. |
| Data | Advised which archive to use (MachineLearningCSV, not PCAP / GeneratedLabelledFlows). | Filled in the CIC registration form and downloaded the CSVs myself. |
| Task 1 | Wrote `notebooks/01_audit.ipynb` and the loading helpers in `src/dlc.py`. | _to fill: re-ran notebook, checked numbers, wrote answers in my own words_ |
| Task 2 | Wrote `02_clean_split.ipynb` (column removal, dedup, split, train-only preprocessing, overlap check, manifest). Proposed the decisions (drop port, drop conflicting vectors, flag + clip negatives). | _to fill_ |
| Task 3 | Wrote `03_baselines.ipynb` (LR and HistGB search on validation PR-AUC). | _to fill_ |
| Task 4 | Wrote the MLP class and training loop (`src/mlp.py`) and `04_mlp.ipynb`. | _to fill_ |
| Task 5 | Wrote `05_evaluation.ipynb` (thresholds on val, single test evaluation, per-label recall, error analysis). | _to fill_ |
| Task 6 | Wrote `06_leakage.ipynb` (naive pipeline, copy count, comparison). | _to fill_ |
| Report | Drafted the IEEE report text and tables from the notebook outputs. | _to fill: revised wording, checked every number against the notebooks_ |
| Defence | Prepared defence notes and likely questions. | Rehearsed. |

All numbers in the report come from executed notebook outputs; none were typed in by the AI or by me.
