# ecg-interpatient

Heartbeat classification on MIT-BIH with an inter-patient split: no patient appears in more than one of train / validation / test.
Educational project, not a medical device.

## Setup
- Standard de Chazal DS1/DS2 split, paced records excluded. 22 development patients (DS1), 22 test patients (DS2).
- Test set evaluated once, after all choices were made on 5-fold patient-wise cross-validation of the development patients.

## Development results (5-fold patient-wise CV, 22 patients)
| Method | F1 N | F1 S | F1 V | mean F1 |
|---|---|---|---|---|
| CNN, shape only | 0.79 | 0.09 | 0.37 | 0.42 |
| Timing only (4 numbers) | 0.90 | 0.22 | 0.53 | 0.55 |
| CNN + timing | 0.89 | 0.18 | 0.44 | 0.50 |
| CNN + timing + patient-relative beats | 0.96 | 0.20 | 0.85 | 0.67 |

Fold accuracy of the final method: 0.86 to 0.97. Shape-only CNN ranged from 0.37 to 0.95.

## Final test results (22 unseen patients, 3 seeds)
| Method | F1 N | F1 S | F1 V | mean F1 |
|---|---|---|---|---|
| Always N | 0.94 | 0.00 | 0.00 | 0.31 |
| Timing only | 0.89 | 0.32 | 0.54 | 0.58 |
| CNN + timing + relative beats | 0.97 | 0.29 | 0.89 | 0.72 |

## What I learned
- Splitting by patient exposes a failure that random splits hide: the same "normal" label looks different from patient to patient (bundle-branch patients).
- Four timing numbers beat a CNN on shape alone.
- Subtracting each patient's own typical beat fixed most of the cross-patient failures.

## Limitations
- S, F and Q beats remain hard; F and Q have too few examples to learn.
- Relative-beat normalisation uses the patient's whole recording (offline). A real-time version needs a rolling window.
- One database, one lead, 47 patients. No external validation yet.
-  Patient-relative normalisation assumes most of a patient's beats are normal for that patient. It fails on
  patient 232, where 78% of beats are S: 178 of 1,382 S beats were caught there, versus roughly two thirds
  elsewhere. A rolling window or robust alternative is future work.
- Test S-class recall is dominated by that single patient (75% of all test S beats).
- Not for clinical use.
