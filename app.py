import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).parent

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

model = joblib.load(BASE / "model_filtered.pkl")
symptom_list = json.loads((BASE / "features.json").read_text())
groups = json.loads((BASE / "groups.json").read_text())  # how the page lists them

# The model was fitted on a DataFrame; we pass plain lists in the same column order.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# For each label: which symptoms appear in at least one of its training rows. With few
# symptoms ticked, the nearest rows can share none of them, and such a label is meaningless.
label_symptoms = [np.asarray(model._fit_X)[model._y == i].any(axis=0) for i in range(len(model.classes_))]

# Display spelling only; the model keeps its own class names.
SPELLING = {
    "(vertigo) Paroymsal  Positional Vertigo": "(Vertigo) Paroxysmal Positional Vertigo",
    "Dimorphic hemmorhoids(piles)": "Dimorphic hemorrhoids (piles)",
    "Osteoarthristis": "Osteoarthritis",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "hepatitis A": "Hepatitis A",
}

# Display names that the underscore rule in readable() would get wrong.
NAMES = {
    "fluid_overload.1": "Fluid overload",
    "extra_marital_contacts": "Extramarital contacts",
    "scurring": "Skin scarring",
}

# style-src keeps 'unsafe-inline' for the style elements the browser tests add.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


def display_name(label):
    return SPELLING.get(label, label).strip()


def readable(symptom):
    text = NAMES.get(symptom) or re.sub(r"[_\s]+", " ", symptom)
    return text[0].upper() + text[1:]


def error(message, status=400):
    return jsonify({"error": message}), status


@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.path == "/predict":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def too_large(_):
    return error("The request is too large.", 413)


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


@app.route("/")
def index():
    return render_template("index.html", groups={
        title: [(s, readable(s)) for s in names] for title, names in groups.items()
    })


# Vercel serves public/ from "/" by itself; this does the same when run locally.
@app.route("/<any('app.css', 'app.js', 'glass.css', 'glass.js', 'theme.js', 'inter.woff2', 'og.png'):name>")
def public_file(name):
    return send_from_directory(BASE / "public", name)


@app.route("/predict", methods=["POST"])
def predict():
    request.get_data()  # enforces the size limit for every content type
    try:
        data = request.get_json(silent=True)
    except RecursionError:  # deeply nested JSON
        data = None
    if not isinstance(data, dict):
        return error("Send a JSON object with Content-Type: application/json.")

    symptoms = data.get("symptoms")
    if not isinstance(symptoms, list) or not 1 <= len(symptoms) <= len(symptom_list):
        return error(f'"symptoms" must be a list of 1 to {len(symptom_list)} symptom names.')
    if not all(isinstance(s, str) and s in symptom_list for s in symptoms):
        return error('"symptoms" contains an unknown symptom name.')

    selected = set(symptoms)
    vector = [int(s in selected) for s in symptom_list]
    probabilities = model.predict_proba([vector])[0]
    best = probabilities.argmax()
    if not label_symptoms[best][np.array(vector, dtype=bool)].any():
        return jsonify({"prediction": None})
    return jsonify({
        "prediction": display_name(model.classes_[best]),
        "neighbours": round(float(probabilities[best]) * model.n_neighbors),
        "of": model.n_neighbors,
    })
