# Medical Appointment No-Show Prediction

A reproducible, patient-aware study of whether a scheduled appointment is likely to be missed. The original implementation's exploratory analysis, feature engineering, KNN methodology, and XGBoost feature-importance analysis are preserved, while reversed class interpretations and patient-level leakage are corrected.

## Dataset and license

- Source: Kaggle [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments), version 5.
- 110,527 appointments and 14 original variables.
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0).
- The raw dataset is not committed. Download it with `python src/download_data.py`.
- `PatientId` and `AppointmentID` are removed from model features and generated artifacts.

## Interpretation

The target is 1 for `No-show=Yes`: the patient did not attend. It is 0 for `No-show=No`: the patient attended.

## Method

1. Split patients, not appointments, into 80% training and 20% held-out test groups.
2. Fit encoding and scaling only inside training folds.
3. Apply SMOTE only inside cross-validation training folds.
4. Tune KNN and select a threshold using training-set out-of-fold probabilities.
5. Evaluate once on the held-out patient group.
6. Compare against a majority-class baseline.
7. Use XGBoost only for supplementary feature-importance analysis.

The final report includes accuracy, precision, recall, F1, balanced accuracy, PR-AUC, and confusion matrices. This project is not clinically validated.

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py --output data/raw
python src/train.py --data data/raw/KaggleV2-May-2016.csv --output results
pytest -q
```

## Development provenance

This repository was initialized from the reviewed source at original commit `000c37ca5740c38bd032ff18af727360d30a300b`. The original history records GitHub Copilot assistance. Dataset attribution, licensing, and evaluation limitations are preserved.
