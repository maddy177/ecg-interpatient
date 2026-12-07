# ecg-interpatient

Heartbeat classification on the MIT-BIH Arrhythmia Database with an **inter-patient split**: no patient appears
in more than one of train, validation or test. Educational project, not a medical device.

## Why this exists

Beats from the same person look alike. If one patient's beats land in both training and testing, a model can score
highly by recognising *people* instead of *arrhythmias*. This repo splits by patient (the standard de Chazal DS1/DS2
protocol), and the code checks that no patient crosses a split.

## Results

### Final test: 22 unseen patients, evaluated once
| Method | Accuracy | F1 N | F1 S | F1 V | Mean F1 (N, S, V) |
|---|---|---|---|---|---|
| Always predict N | 0.890 | 0.942 | 0.000 | 0.000 | 0.314 |
| Timing only (4 numbers) | 0.795 | 0.894 | 0.340 | 0.548 | 0.594 |
| **CNN + timing + patient-relative beats** | 0.932* | 0.966 | 0.269 | 0.892 | **0.709** |

*Accuracy from seed 0; F1 values are averaged over 3 seeds. Accuracy is misleading here: "always N" scores 0.89.

Per class for the final model (seed 0):

| Class | Precision | Recall | F1 | Test beats |
|---|---|---|---|---|
| N | 0.964 | 0.968 | 0.966 | 44,245 |
| S | 0.283 | 0.250 | 0.266 | 1,837 |
| V | 0.871 | 0.935 | 0.902 | 3,220 |
| F | 0.289 | 0.111 | 0.160 | 388 |
| Q | 0.000 | 0.000 | 0.000 | 7 |

Per-patient accuracy was 0.90 or higher for 20 of 22 test patients. The exceptions are patient 232 (0.32) and 222 (0.69).

### Development: 5-fold patient-wise cross-validation on 22 patients
| Method | Accuracy | F1 N | F1 S | F1 V | Mean F1 |
|---|---|---|---|---|---|
| Always predict N | 0.899 | 0.947 | 0.000 | 0.000 | 0.316 |
| Timing only | 0.803 | 0.901 | 0.241 | 0.548 | 0.563 |
| CNN + timing + patient-relative beats | 0.918 | 0.960 | 0.186 | 0.798 | 0.648 |

Fold accuracy of the final method ranges from 0.82 to 0.97.

### Exploration (notebook, approximate)
Earlier variants on the same development folds, from `notebooks/ecg-interpatient.ipynb`:

| Method | Mean F1 (N, S, V) | Fold accuracy range |
|---|---|---|
| CNN, shape only | 0.42 | 0.37 to 0.95 |
| CNN + timing | 0.50 | 0.47 to 0.96 |
| CNN + timing + patient-relative beats | 0.67 | 0.85 to 0.97 |

## What I found
- A CNN on a single beat's shape fails on patients whose "normal" beats look unusual (bundle-branch patients), with
  accuracy as low as 0.01 for individual patients.
- Four numbers about **timing** (gap since the previous beat, gap to the next, and how they compare to the recent
  average) beat the shape-only CNN, and are best at finding S beats.
- Subtracting each patient's own typical beat removed most of the cross-patient failures and brought the worst
  fold from 0.37 up to above 0.8.

## Limitations
- **Patient-relative normalisation assumes most of a patient's beats are normal for that patient.** It fails on
  test patient 232, where 78% of beats are S: only 178 of 1,382 S beats were caught there. That one patient holds
  75% of all test S beats, so S results mostly reflect it.
- The normalisation uses a patient's whole recording (offline). A real-time version would need a rolling window.
- S, F and Q remain hard; F and Q have too few examples to learn.
- One database, one lead, 47 patients. No external validation yet.
- The test set was evaluated once in the exploration notebook and then reproduced with this repo's runner; the
  numbers agree within about 0.01 to 0.02. No settings were changed after looking at test results.
- Not for clinical use.

## Reproduce
```
pip install -r requirements.txt
python -m pytest -q
python -m src.run_experiment --stage cv --data-dir data/mitdb       # about 10 min on CPU
python -m src.run_experiment --stage final --data-dir data/mitdb    # runs once; blocked if results/final_test.json exists
```
`configs/final.yaml` defaults the data folder to Kaggle's temporary storage, so pass `--data-dir` elsewhere.
Add `--quick` for a tiny pipeline check (results are meaningless).

## Layout
```
configs/final.yaml        experiment settings
src/data.py               loading, patient-wise split lists, timing features, patient-relative beats
src/model.py              1D CNN + timing features
src/engine.py             training and prediction
src/metrics.py            per-class report
src/run_experiment.py     cross-validation and the guarded final test
tests/                    split-leakage, model, metric and runner tests
results/                  saved results (cv_results.json, final_test.json)
notebooks/                the exploration notebook
```

## Credits
MIT-BIH Arrhythmia Database (Moody and Mark, 2001), hosted on PhysioNet (Goldberger et al., 2000).
Split protocol: de Chazal et al., 2004. Beat classes: AAMI EC57.
