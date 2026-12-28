# DLC Assignment 2: Operation Night Shift

Course: Deep Learning in Cybersecurity. Author: Botakoz Berikkyzy (individual submission).

Two detectors: a character-level **CNN for phishing URLs** and an **LSTM for HDFS log blocks**.
In all files 1 = phishing or anomaly, 0 = legitimate or normal.

## 1. Data (not in this repository)
| Dataset | Where to get it | Where to put it |
|---|---|---|
| PhiUSIIL Phishing URL | <https://archive.ics.uci.edu/dataset/967> | `data/PhiUSIIL_Phishing_URL_Dataset.csv` |
| Loghub HDFS_v1 | <https://zenodo.org/records/8196385>, file `HDFS_v1.zip` | `data/preprocessed/` (the `preprocessed` folder from the zip) |

URLs are only text. Never open a URL from the data or from `redteam_urls.csv`.

## 2. Install
```bash
cd assignment-2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Run order
Open the notebooks and use *Restart and Run All*, in this order:
1. `notebooks/part1_phishing.ipynb` trains TF-IDF and the CNN, and scores the red-team URLs.
2. `notebooks/part2_logs.ipynb` trains the count baseline and the LSTM, and does the order test.
3. `notebooks/part3_handover.ipynb` runs `predict.py` and makes the forecast table. It needs the files from 1 and 2.

Each of the first two takes about 3 minutes on a 4-core CPU. No GPU is needed.

## 4. Score new data
```bash
python predict.py redteam_urls.csv results/redteam_scored.csv
python predict.py results/test_blocks_20.csv results/test_blocks_20_scored.csv
```
The input CSV needs a column `url` or a column `events` (for example `E5 E22 E5 E11 E9`).
The output has two new columns: `score` and `alert`. This works without the datasets.

## 5. Files
| Path | Content |
|---|---|
| `models/` | `cnn.pt`, `rnn.pt`, both baselines, thresholds (about 3 MB) |
| `manifests/` | which row or block is in train, validation and test |
| `results/`, `figures/` | tables and figures from the notebooks |
| `redteam_urls.csv` | 10 red-team URLs with made-up domains |
| `report/` | report source and screenshots |
| `AI_USE_LOG.md` | what AI was used for |

## 6. Reproducibility
Seed 42 is used everywhere. The URL manifest has row numbers of the original CSV. The log manifest has block IDs.
On another computer the last digits can be a little different.
