import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "svm.pkl"), "rb") as f:
    model = pickle.load(f)

YES_NO = [(0, "No"), (1, "Yes")]

# Dropdowns: name -> (label, options). Codes assume alphabetical label encoding.
CHOICES = {
    "Gender": ("Gender", [(0, "Female"), (1, "Male")]),
    "Married": ("Married", YES_NO),
    "Dependents": ("Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3 or more")]),
    "Education": ("Education", [(0, "Graduate"), (1, "Not graduate")]),
    "Self_Employed": ("Self-employed", YES_NO),
    "Credit_History": ("Credit history", [(1, "Meets guidelines"), (0, "Does not meet guidelines")]),
    "Property_Area": ("Property area", [(0, "Rural"), (1, "Semiurban"), (2, "Urban")]),
}

# Number inputs: name -> (label, min, max)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 0, 100000),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 50000),
    "LoanAmount": ("Loan amount (in thousands)", 1, 700),
    "Loan_Amount_Term": ("Loan term (months)", 12, 480),
}

SECTIONS = [
    ("About you", ["Gender", "Married", "Dependents", "Education", "Self_Employed"]),
    ("Income and loan", ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]),
    ("Credit and property", ["Credit_History", "Property_Area"]),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700&family=Figtree:wght@400;600&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #e9efec; color: #14302a; font: 16px/1.5 Figtree, sans-serif; }
  header { background: #0f4c41; color: #fff; padding: 48px 20px 96px; }
  .wrap { max-width: 760px; margin: 0 auto; }
  h1, h2 { font-family: "Bricolage Grotesque", sans-serif; line-height: 1.15; margin: 0; }
  h1 { font-size: clamp(2rem, 6vw, 3rem); }
  header p { margin: 10px 0 0; color: #cfe3dc; }
  main { padding: 0 16px 48px; margin-top: -56px; }
  form, .result { background: #fff; border-radius: 14px; box-shadow: 0 10px 30px #0f4c411f; }
  form { padding: 8px 28px 28px; }
  fieldset { border: 0; border-bottom: 1px solid #dbe5e1; margin: 0; padding: 20px 0 24px; }
  h2 { font-size: 1.25rem; margin-bottom: 14px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; }
  label { display: block; font-weight: 600; font-size: .92rem; }
  input, select { width: 100%; margin-top: 6px; padding: 11px 12px; font: inherit; color: inherit;
    background: #f7faf9; border: 1px solid #b9cbc4; border-radius: 8px; }
  input:focus, select:focus, button:focus-visible { outline: 3px solid #e8a317; outline-offset: 1px; }
  button { width: 100%; margin-top: 24px; padding: 14px; font: 600 1.05rem Figtree, sans-serif;
    color: #fff; background: #0f4c41; border: 0; border-radius: 8px; cursor: pointer; }
  button:hover { background: #0a382f; }
  .result { padding: 22px 28px; margin-bottom: 18px; border-left: 10px solid; }
  .yes { border-color: #1f9d63; } .no { border-color: #c4453c; } .error { border-color: #e8a317; }
  .result p { margin: 6px 0 0; }
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Check your loan eligibility</h1>
  <p>Fill in the details below to get the model's prediction.</p>
</div></header>
<main class="wrap">
  {% if result %}
  <div class="result {{ result[0] }}" role="status">
    <h2>{{ result[1] }}</h2><p>{{ result[2] }}</p>
  </div>
  {% endif %}
  <form method="post">
    {% for title, fields in sections %}
    <fieldset>
      <h2>{{ title }}</h2>
      <div class="grid">
        {% for name in fields %}
          {% if name in choices %}
          <label>{{ choices[name][0] }}
            <select name="{{ name }}" required>
              {% for value, text in choices[name][1] %}
              <option value="{{ value }}" {% if values.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
              {% endfor %}
            </select>
          </label>
          {% else %}
          <label>{{ numbers[name][0] }}
            <input type="number" step="any" name="{{ name }}" min="{{ numbers[name][1] }}"
                   max="{{ numbers[name][2] }}" value="{{ values.get(name, '') }}" required>
          </label>
          {% endif %}
        {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <button type="submit">Check eligibility</button>
  </form>
</main>
</body>
</html>"""


def read_form(form):
    row = {}
    for name in model.feature_names_in_:
        value = float(form[name])
        if name in CHOICES:
            if value not in [code for code, _ in CHOICES[name][1]]:
                raise ValueError(name)
        else:
            _, low, high = NUMBERS[name]
            if not low <= value <= high:
                raise ValueError(name)
        row[name] = value
    return pd.DataFrame([row], columns=model.feature_names_in_)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            prediction = model.predict(read_form(request.form))[0]
            if prediction == "Y":
                result = ("yes", "Likely eligible", "The model predicts approval. This is not a lender's decision.")
            else:
                result = ("no", "Likely not eligible", "The model predicts rejection. This is not a lender's decision.")
        except (KeyError, ValueError):
            result = ("error", "Check your entries", "Fill every field with a value in the allowed range.")
    return render_template_string(
        PAGE, result=result, values=request.form,
        sections=SECTIONS, choices=CHOICES, numbers=NUMBERS,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
