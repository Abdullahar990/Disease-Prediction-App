# Disease-Prediction-App

A student machine learning demo. You tick symptoms and a k-nearest neighbours (KNN) model shows which condition label in its training data they sit closest to.

**Not medical advice and not a diagnosis.** If you feel unwell, contact a doctor or local emergency services.

Live: https://abdullah-disease-demo.vercel.app

## Run it

Needs Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m flask --app app run
```

Tests: `.venv/bin/python -m unittest discover -s tests -v`

## How the model works

- KNN with 10 neighbours, trained on 4,920 rows, using 74 yes/no symptoms (listed in `features.json`, order matters) and 41 condition labels.
- Your selection becomes a list of 74 zeros and ones. The model finds the 10 most similar training rows and returns the most common label among them, with the number of those rows that had it.
- Nothing you select is stored or logged by the app.

## Limits

- No accuracy figure is saved in the repo, so none is claimed.
- `Training.csv` and `Testing.csv` are not in the repo, so the model cannot be retrained or re-evaluated from it.
- The features were chosen using the test set (see `Training_and_testing.py`), so a score on that test set would not be an independent measure.
- It always returns one of the 41 labels, even when none of them fits.
