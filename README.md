# Detecting Unseen Attacks: Deep Learning Intrusion Detection under Distribution Shift

Course: Deep Learning in Cybersecurity (DLC), Astana IT University, 2026–2027
Author: Botakoz Berikkyzy (240313), group CS-2431
Track: Intrusion detection under distribution shift

## Research question
Can deep learning intrusion detection models detect attack types that they never saw during training?

## Hypothesis
A supervised MLP will detect known attacks well but miss many unseen attack types.
An autoencoder trained only on normal traffic will detect more unseen attacks,
but with a higher false positive rate.

## Dataset
CIC-IDS2017 (network flow features). Raw data is not stored in this repo. See `data/README.md`.

## Experimental design
- Split by attack type / day: some attack types are held out and appear only in the test set.
- No leakage: preprocessing (scaling) is fitted on training data only.

## Models
- Baselines: Logistic Regression, Random Forest
- MLP (supervised, PyTorch)
- Autoencoder (trained on normal traffic only, PyTorch)

## Evaluation
PR-AUC, F1, precision, recall, false positive rate; 3 random seeds;
recall per unseen attack type; ablation of one design choice; threshold chosen on validation data.

## Repository structure
```
data/        dataset notes (no raw data)
notebooks/   Jupyter notebooks for experiments
src/         reusable code (data, models, training, evaluation)
results/     metrics and figures
report/      paper-style report, model card, slides
```

## How to run
```
pip install -r requirements.txt
jupyter notebook
```
