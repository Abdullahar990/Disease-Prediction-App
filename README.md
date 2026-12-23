# Disease-Prediction-App

A student machine learning demo. You tick symptoms and a k-nearest neighbours (KNN) model shows which condition label in its training data they sit closest to.

**Not medical advice and not a diagnosis.** If you feel unwell, contact a doctor or local emergency services.

Live: https://abdullah-disease-demo.vercel.app

![Symptom list in three columns with an example selected in the bar at the bottom](public/og.png)

Symptoms are grouped by body area (`groups.json`) and can be searched. Ticked ones collect in a bar at the bottom, and the answer opens in a sheet showing how many of the 10 nearest rows had that label. Light and dark follow the system until you choose.

## Run it

Needs Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m flask --app app run
```

## Tests

```sh
.venv/bin/python -m unittest discover -s tests -v
npm install && npx playwright test   # browser tests, need Node and Google Chrome
```

GitHub Actions also runs the browser tests in Chromium, Firefox and WebKit at 390 and 1440 px, and Lighthouse. Icon and font licences are in `CREDITS.md`.

## How the model works

- KNN with 10 neighbours, trained on 4,920 rows, using 74 yes/no symptoms (listed in `features.json`, order matters) and 41 condition labels.
- Your selection becomes a list of 74 zeros and ones. The model finds 10 nearest training rows and returns the most common label among them, with the number of those rows that had it. Ties, which are common, are broken arbitrarily.
- If none of the winning label's training rows contain any symptom you ticked, the app says "No clear match" instead of showing the label.
- Nothing you select is stored or logged by the app.

## Limits

- No accuracy figure is saved in the repo, so none is claimed.
- `Training.csv` and `Testing.csv` are not in the repo, so the model cannot be retrained or re-evaluated from it.
- The features were chosen using the test set (see `Training_and_testing.py`), so a score on that test set would not be an independent measure.
- The model only knows 41 labels, so the closest one can still be wrong.
- The 4,920 training rows contain only 152 distinct ones, so the data is much smaller than it looks.
