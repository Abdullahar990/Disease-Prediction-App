import json
import re
import unittest
import warnings

import numpy as np

from app import BASE, app, display_name, model, symptom_list

LABELS = {
    "(Vertigo) Paroxysmal Positional Vertigo", "AIDS", "Acne", "Alcoholic hepatitis", "Allergy",
    "Arthritis", "Bronchial Asthma", "Cervical spondylosis", "Chicken pox", "Chronic cholestasis",
    "Common Cold", "Dengue", "Diabetes", "Dimorphic hemorrhoids (piles)", "Drug Reaction",
    "Fungal infection", "GERD", "Gastroenteritis", "Heart attack", "Hepatitis A", "Hepatitis B",
    "Hepatitis C", "Hepatitis D", "Hepatitis E", "Hypertension", "Hyperthyroidism",
    "Hypoglycemia", "Hypothyroidism", "Impetigo", "Jaundice", "Malaria", "Migraine",
    "Osteoarthritis", "Paralysis (brain hemorrhage)", "Peptic ulcer disease", "Pneumonia",
    "Psoriasis", "Tuberculosis", "Typhoid", "Urinary tract infection", "Varicose veins",
}


class AppTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        # unittest resets the filter app.py sets, so repeat it here.
        warnings.filterwarnings("ignore", message="X does not have valid feature names")

    def predict(self, symptoms):
        return self.client.post("/predict", json={"symptoms": symptoms})

    def assert_json_error(self, response, status=400):
        self.assertEqual(response.status_code, status)
        self.assertTrue(response.is_json)
        self.assertEqual(list(response.json), ["error"])

    def test_page_has_notice_and_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Student machine learning demo. Not medical advice.", response.text)
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["Referrer-Policy"], "no-referrer")

    def test_unknown_address_gets_a_page_with_the_notice_and_a_way_back(self):
        response = self.client.get("/nothing-here")
        self.assertEqual(response.status_code, 404)
        self.assertIn("Student machine learning demo. Not medical advice.", response.text)
        self.assertIn('<a class="btn btn-primary" href="/">', response.text)
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])

    def test_groups_hold_every_symptom_exactly_once(self):
        groups = json.loads((BASE / "groups.json").read_text())
        grouped = [s for names in groups.values() for s in names]
        self.assertEqual(sorted(grouped), sorted(symptom_list))

    def test_page_lists_every_symptom_as_a_checkbox(self):
        page = self.client.get("/").text
        self.assertEqual(sorted(re.findall(r'type="checkbox" name="symptom" value="([^"]+)"', page)),
                         sorted(symptom_list))
        for name in ["Fluid overload", "Extramarital contacts", "Skin scarring", "Foul smell of urine"]:
            self.assertIn(f"<span>{name}</span>", page)

    def test_scripts_are_files_and_inline_scripts_are_blocked(self):
        response = self.client.get("/")
        self.assertIn("script-src 'self';", response.headers["Content-Security-Policy"])
        self.assertNotRegex(response.text, r"<script(?![^>]*\bsrc=)|\son[a-z]+=")
        for path in ["/app.js", "/theme.js", "/glass.js", "/glass.css", "/app.css", "/inter.woff2", "/og.png"]:
            with self.subTest(path=path), self.client.get(path) as file:
                self.assertEqual(file.status_code, 200)

    def test_predict_still_refuses_get(self):
        self.assertEqual(self.client.get("/predict").status_code, 405)

    def test_valid_prediction(self):
        response = self.predict(["bladder_discomfort", "foul_smell_of urine", "continuous_feel_of_urine"])
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json["prediction"], LABELS)
        self.assertIn(response.json["neighbours"], range(1, 11))
        self.assertEqual(response.json["of"], 10)
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_duplicates_are_collapsed(self):
        self.assertEqual(self.predict(["nausea"] * 3).json, self.predict(["nausea"]).json)

    def test_a_label_is_only_shown_when_its_rows_share_a_ticked_symptom(self):
        names = {display_name(c): i for i, c in enumerate(model.classes_)}
        shown = 0
        for i, symptom in enumerate(symptom_list):
            with self.subTest(symptom=symptom):
                label = self.predict([symptom]).json["prediction"]
                if label is not None:
                    shown += 1
                    rows = np.asarray(model._fit_X)[model._y == names[label]]
                    self.assertGreater(rows[:, i].sum(), 0)
        self.assertGreater(shown, 0)

    def test_no_clear_match(self):
        response = self.predict(["nausea"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"prediction": None})

    def test_all_labels_are_cleaned(self):
        self.assertEqual({display_name(c) for c in model.classes_}, LABELS)

    def test_bad_symptoms(self):
        for symptoms in [None, "nausea", {}, [], [1], [["nausea"]], [None], ["nope"],
                         ["nausea", "nope"], ["nausea"] * 75]:
            with self.subTest(symptoms=symptoms):
                self.assert_json_error(self.predict(symptoms))

    def test_bad_bodies(self):
        for body in ["", "{", "[]", "null", '"x"', "{}", "[" * 15000, b"\xff\xfe\x00"]:
            with self.subTest(body=body[:10]):
                self.assert_json_error(self.client.post(
                    "/predict", data=body, content_type="application/json"))

    def test_wrong_content_type(self):
        body = json.dumps({"symptoms": ["nausea"]})
        self.assert_json_error(self.client.post("/predict", data=body, content_type="text/plain"))

    def test_body_too_large(self):
        for content_type in ["application/json", "text/plain"]:
            with self.subTest(content_type=content_type):
                self.assert_json_error(self.client.post(
                    "/predict", data="x" * (16 * 1024 + 1), content_type=content_type), 413)

    def test_feature_order_matches_model(self):
        self.assertEqual(symptom_list, list(model.feature_names_in_))


if __name__ == "__main__":
    unittest.main()
