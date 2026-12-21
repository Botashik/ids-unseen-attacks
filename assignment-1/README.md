# DLC Assignment 1: Leakage-free data preparation and MLP-based intrusion detection (CIC-IDS2017)

Course: Deep Learning in Cybersecurity, Assignment 1. Author: Botakoz Berikkyzy (individual submission).

We build a binary intrusion detector (BENIGN = 0, any attack = 1) on CIC-IDS2017. The pipeline is
leakage-free: columns are cleaned first, then the data is deduplicated, then split 70/15/15, and
preprocessing is fitted on train only. We compare a PyTorch MLP with logistic regression and
HistGradientBoosting, and then measure how much a naive, leaky pipeline changes the results.

## 1. Data (not in this repository)
1. Go to <https://www.unb.ca/cic/datasets/ids-2017.html>, click "Download this dataset" and fill in the form.
   Then open `CIC-IDS-2017/CSVs/` and download `MachineLearningCSV.zip` and `MachineLearningCSV.md5`.
2. Check the archive: `md5sum MachineLearningCSV.zip` (on macOS: `md5 MachineLearningCSV.zip`).
   Compare the result with the `.md5` file.
3. Unzip the archive so that the 8 CSV files are in:
   ```
   data/raw/MachineLearningCVE/*.pcap_ISCX.csv
   ```
   The data can also live somewhere else: set `export CICIDS_DIR=/path/to/MachineLearningCVE`.
   Put the zip and the `.md5` in `data/raw/` and notebook 01 checks the md5 for you.

`data/` is listed in `.gitignore`. The dataset and all derived arrays are never committed.

## 2. Environment
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions (Python 3.13)
```

## 3. Run order
Run the notebooks in this order, each one top to bottom (`Kernel → Restart & Run All`), or from a shell:
```bash
cd notebooks
for nb in 01_audit 02_clean_split 03_baselines 04_mlp 05_evaluation 06_leakage; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 $nb.ipynb
done
```

| Notebook | Task | Writes |
|---|---|---|
| `01_audit.ipynb` | 1: data audit | `results/t1_audit_table.csv`, `figures/t1_label_per_day.png` |
| `02_clean_split.ipynb` | 2: cleaning, splits, overlap check | `results/split_manifest.csv.gz` (in the repo as two parts, see below), `data/processed/{train,val,test}.npz` |
| `03_baselines.ipynb` | 3: LogReg + HistGB, tuned on val | `results/t3_*.csv/json`, models in `data/processed/` |
| `04_mlp.ipynb` | 4: PyTorch MLP, 3 seeds | `results/t4_*`, `figures/t4_mlp_curves.png` |
| `05_evaluation.ipynb` | 5: single test evaluation, error analysis | `results/t5_*`, `figures/t5_confusion_best.png` |
| `06_leakage.ipynb` | 6: naive vs clean pipeline | `results/t6_naive_vs_clean.csv` |

Shared code is in `src/dlc.py` (loading, cleaning, preprocessing, metrics) and `src/mlp.py` (model and training loop).

## 4. Reproducibility
* **Seeds:** `SEED = 42` for NumPy, scikit-learn and the split. The MLP uses seeds 42, 43 and 44.
  `torch.use_deterministic_algorithms(True)` is set.
* **Split manifest:** GitHub's web upload accepts files up to 25 MB, so the manifest is stored as two parts:
  `results/split_manifest_part1.csv.gz` and `results/split_manifest_part2.csv.gz`. Read both and join them with
  `pd.concat([pd.read_csv(p1), pd.read_csv(p2)])`. Notebook 02 writes the full file `results/split_manifest.csv.gz`.
  The manifest has one row per cleaned flow:
  `raw_index` (the row number in the 8 CSVs, concatenated in the order of `dlc.FILES`), `row_hash`,
  `label`, `day` and `split`. You can rebuild the exact splits from it without re-running the split code.
* **No hard-coded results:** every number in the report is printed by a notebook cell.

## 5. Hardware and run time (reference run)
Reference machine: Apple-silicon MacBook Pro (arm64, macOS 15.3), CPU only, Python 3.13.12, PyTorch 2.16.

| Notebook | Wall time |
|---|---|
| 01_audit | 65 s |
| 02_clean_split | 47 s |
| 03_baselines | 2.4 min |
| 04_mlp (3 seeds) | 6.8 min |
| 05_evaluation | 11 s |
| 06_leakage | about 2–3 min |
| **Total** | **≈ 14 min** |

On a 4-vCPU Linux machine the same run took about 22 min.

Peak RAM is about 6 GB (notebook 06 holds two copies of the raw data). 16 GB is recommended.
No GPU is needed.

## 6. Main decisions (details in the report)
* Duplicated columns (14, incl. `Fwd Header Length.1`) and `Destination Port` are dropped **before** deduplication.
* Conflicting feature vectors (same features, different labels) are dropped entirely. Exact duplicates keep their first copy.
* `±Inf` becomes NaN and is imputed with a train-only median. `Init_Win_bytes_* = -1` gets a flag column. Negatives are clipped at 0.
* The preprocessing is `SimpleImputer → VarianceThreshold → log1p → StandardScaler`, fitted on train only.
* Each model's threshold is chosen on validation (max F1), and the test set is used once (notebook 05).

## 7. AI use
See `AI_USE_LOG.md` (summarised in Appendix B of the report).
