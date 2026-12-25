# AI-use log (for Appendix B of the report)

The course does not restrict AI tools; the instructor requires disclosure of what AI was used for. Tool used: **Claude (Anthropic), model Claude Opus 5.5**, through claude.ai (Claude Code).

| Task | What the AI did | What I did |
|---|---|---|
| Planning | Read the assignment brief and proposed a 4-day plan following the rubric order. | Approved the plan, set the deadline. |
| Data | Advised which archive to use (MachineLearningCSV, not PCAP / GeneratedLabelledFlows). | Filled in the CIC registration form and downloaded the CSVs myself. |
| Task 1 | Wrote `notebooks/01_audit.ipynb` and the loading helpers in `src/dlc.py`. | Ran the notebook on my Mac and took the screenshots. |
| Task 2 | Wrote `02_clean_split.ipynb` (column removal, dedup, split, train-only preprocessing, overlap check, manifest). Proposed the decisions (drop port, drop conflicting vectors, flag + clip negatives). | Ran the notebook on my Mac and took the screenshots. |
| Task 3 | Wrote `03_baselines.ipynb` (LR and HistGB search on validation PR-AUC). | Ran the notebook on my Mac and took the screenshots. |
| Task 4 | Wrote the MLP class and training loop (`src/mlp.py`) and `04_mlp.ipynb`. | Trained the network on my Mac with three seeds and took the screenshots. |
| Task 5 | Wrote `05_evaluation.ipynb` (thresholds on val, single test evaluation, per-label recall, error analysis). | Ran the notebook on my Mac and took the screenshots. |
| Task 6 | Wrote `06_leakage.ipynb` (naive pipeline, copy count, comparison). | Ran the notebook on my Mac and took the screenshots. |
| Report | Drafted the IEEE report text and tables from the notebook outputs. | Asked for simpler wording and uploaded the work to GitHub. |
| Defence | Prepared defence notes, explanations and likely questions. | Studied every table and figure and practised the answers. |

The results in the report come from the notebooks I ran on my Mac.
