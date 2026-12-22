# Imaging wait time ranges

Patient-specific waiting-time ranges for four imaging departments (MRI, ultrasound, CT and X-ray), built only from information known when the patient arrives. Each range is meant to be right 80% of the time.

![System architecture](figures/Fig1.png)

## Results on the last 20% of exams

| | MRI | Ultrasound | CT | X-ray |
|---|---|---|---|---|
| Average error, always guessing the average wait (min) | 20.3 | 12.6 | 32.2 | 5.3 |
| Average error, XGBoost (min) | 15.8 | 6.6 | 19.9 | 4.2 |
| Waits inside the range, one width for all | 79.6% | 81.1% | 82.9% | 75.3% |
| Waits inside the range, patient-specific | 79.7% | 82.6% | 81.9% | 79.2% |
| Worst-covered fifth of patients, one width for all | 63% | 62% | 70% | 45% |
| Worst-covered fifth of patients, patient-specific | 78% | 81% | 80% | 74% |

![Coverage by group](figures/Fig5.png)

Known limits: a quantile regression forest scored slightly better for X-ray, very long waits are still often missed (only 11% of X-ray waits over 30 minutes fell inside the range), and all four departments belong to one institution.

## Try the app

The app replays past exams. It is a prototype and is not connected to a hospital.

```
pip install -r requirements.txt
python app/server.py
```

Then open http://127.0.0.1:5050. On Windows you can also double-click `app/start_app.bat`.

## Repeat the study

Download `WaitData_Published.xlsx` from [Harvard Dataverse](https://doi.org/10.7910/DVN/X4SJWS) (CC0) and run these from this folder, for each of F1, F2, F3 and F4:

```
python 1_prepare_data.py F1 WaitData_Published.xlsx
python 2_final_experiments.py F1 .
python 4_supporting_analyses.py F1 . WaitData_Published.xlsx
```

Prepare all four sheets before running step 4, because the transfer test uses the other departments. Then run:

```
python 3_build_app_data.py .
python 4b_delaycount_check.py WaitData_Published.xlsx .
python 5_make_figures.py
```

`results/` holds the numbers, `models/` the trained models and `figures/` the figures. Fig9 is a set of app screenshots, so step 5 does not make it.

## Department names

The data file does not name its sheets. F2 (22 exams a day) is taken as MRI and F1 (62 a day) as ultrasound, because the source paper gives about 25 visits a day for MRI. This is an inference. F3 is CT and F4 is X-ray.
