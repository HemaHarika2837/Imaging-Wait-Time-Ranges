# Imaging wait time ranges

Patient-specific waiting-time ranges for four imaging departments (MRI, ultrasound, CT and X-ray), built only from information known when the patient arrives. Each range is meant to be right 80% of the time.

![System architecture](figures/Fig1.png)

## Results on the last 20% of exams

| | MRI | Ultrasound | CT | X-ray |
|---|---|---|---|---|
| Average error, always guessing the average wait (min) | 20.3 | 12.6 | 32.2 | 5.3 |
| Average error, XGBoost (min) | 15.8 | 6.6 | 19.9 | 4.2 |
| Waits inside the range, one width for all | 79.6% | 81.1% | 82.9% | 75.3% |
| Waits inside the range, combined range | 81.4% | 81.0% | 81.4% | 78.7% |
| Worst-covered fifth of patients, one width for all | 63% | 62% | 70% | 45% |
| Worst-covered fifth of patients, combined range | 79% | 79% | 79% | 74% |
| Still waiting after 30 min, range set at arrival | 61% | 41% | 58% | 13% |
| Still waiting after 30 min, updated range | 76% | 78% | 78% | 88% |

The combined range averages boosted trees and a quantile regression forest and corrects each limit separately. The 30 minutes count from the scheduled time, and for X-ray from arrival.

![Coverage by group](figures/Fig5.png)

![Updating the range during the wait](figures/Fig6.png)

Known limits: a quantile regression forest scored slightly better for X-ray, long waits are often missed until the range is updated, and all four departments belong to one institution. The app has not been tested with patients.

## Ablation and error analysis

Time to the appointment is the most important input in the three scheduled departments. Patients who arrive very early are the hardest to predict there. In X-ray, large errors come with long queues. All numbers are in `results/extended/`.

![Input ablation](figures/Fig7.png)

![Error analysis](figures/Fig8.png)

## Updating at any minute, and missing inputs

One model that takes the minutes waited as an input can renew the range at any minute. It scored better than keeping the most recent range at 47 of the 48 minutes tested between the fixed update times.

| Waits inside the range, lowest to highest over those minutes | MRI | Ultrasound | CT | X-ray |
|---|---|---|---|---|
| Keeping the most recent range | 81% to 90% | 53% to 87% | 82% to 90% | 62% to 81% |
| Any-minute model | 77% to 84% | 75% to 88% | 75% to 84% | 72% to 89% |

When inputs are missing, correcting the range again for the same missing inputs brought coverage back to 77% to 83%. Without the time to the appointment, the worst-covered fifth of patients still reached only 57% to 60%. The app does not use the any-minute model yet.

## Try the app

The app replays past exams and gives a new range to patients who are still waiting. It uses the combined range, with 50 trees in each forest to keep the files small (the paper uses 200). It is a prototype and is not connected to a hospital.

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
```

The ablations, error analysis and other extra analyses run one part at a time, for example `python 6_extended_analyses.py F1 errors .`. The parts are `inputs`, `training`, `ranges`, `waiting`, `models`, `sequence`, `stability`, `transfer` (not F4) and `errors`. Then run `clevels`, `cstability` and `cwaiting`, which repeat three of the tests with the combined range and need the results of `ranges` and `stability`. `cminutes` (updates at any minute, needs `cwaiting`) and `cmissing` (missing inputs) come last. Some parts take over 10 minutes.

Last, build the app's models with `python 7_build_update_models.py .`, time them with `python 8_time_app_models.py`, and draw the figures with `python 5_make_figures.py`.

`results/` holds the numbers, `models/` the trained models and `figures/` the figures. Fig13 is a set of app screenshots, so step 5 does not make it.

## Department names

The data file does not name its sheets. F2 is taken as MRI: almost every arrival finds someone waiting for an exam with and without contrast, and brain, joint and heart exams are common. F1 is taken as ultrasound: it has no contrast, brain or chest exams, and many abdominal and vascular ones. Daily volumes agree. F3 is CT and F4 is X-ray.
