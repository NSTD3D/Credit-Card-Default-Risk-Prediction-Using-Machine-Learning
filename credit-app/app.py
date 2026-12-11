"""Credit card default risk app (Flask). Needs final_model.joblib next to this file."""
from pathlib import Path
import joblib, numpy as np, pandas as pd, xgboost as xgb
from flask import Flask, request, render_template_string

app = Flask(__name__)
bundle = joblib.load(Path(__file__).parent / "final_model.joblib")
model, THRESHOLD = bundle["model"], bundle["threshold"]
MONTHS = range(1, 7)

def add_features(d):                      # must stay identical to notebook 02
    d = d.copy()
    limit = d["LIMIT_BAL"].replace(0, np.nan)
    bills = d[[f"BILL_AMT{i}" for i in MONTHS]]
    delays = d[[f"PAY_{i}" for i in MONTHS]]
    d["UTIL_LAST"] = d["BILL_AMT1"] / limit
    d["UTIL_AVG"] = bills.mean(axis=1) / limit
    ratios = []
    for i in range(1, 6):
        bill = d[f"BILL_AMT{i+1}"]
        r = (d[f"PAY_AMT{i}"] / bill.where(bill > 0)).clip(0, 1)
        ratios.append(r.where(bill > 0, 1.0))
    d["PAY_RATIO_AVG"] = pd.concat(ratios, axis=1).mean(axis=1)
    d["DELAY_COUNT"] = (delays > 0).sum(axis=1)
    d["DELAY_MAX"] = delays.max(axis=1).clip(lower=0)
    d["DELAY_TREND"] = d["PAY_1"] - d["PAY_6"]
    return d

def drivers(X):
    """Top 5 SHAP contributions from XGBoost itself (no shap package needed)."""
    prep, clf = model.named_steps["prep"], model.named_steps["model"]
    if not hasattr(clf, "get_booster"):
        return []
    Z = prep.transform(X)
    values = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)[0][:-1]
    totals = {}
    for name, v in zip(prep.get_feature_names_out(), values):
        kind, col = name.split("__", 1)
        if kind == "cat":
            col = col.rsplit("_", 1)[0]
        totals[col] = totals.get(col, 0) + float(v)
    return sorted(totals.items(), key=lambda t: abs(t[1]), reverse=True)[:5]

def profile(delay, bill, paid, limit):
    p = {"LIMIT_BAL": limit, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 30}
    for i in MONTHS:
        p.update({f"PAY_{i}": delay, f"BILL_AMT{i}": bill, f"PAY_AMT{i}": paid})
    return p

SAMPLES = {"safe": profile(-1, 10000, 10000, 200000),
           "risky": profile(2, 48000, 1000, 50000)}

PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Default Risk</title>
<style>body{font-family:system-ui;max-width:760px;margin:24px auto;padding:0 12px}
input,select{width:100%;box-sizing:border-box;padding:6px}table{width:100%;border-collapse:collapse}
td,th{padding:4px;text-align:left}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.box{border:2px solid;border-radius:8px;padding:12px;margin:16px 0}button{padding:10px 20px}</style>
<h1>Credit Card Default Risk</h1>
<p>Prototype for study use. Sample: <a href="/?sample=safe">safe customer</a> | <a href="/?sample=risky">risky customer</a></p>
{% if result %}<div class="box"><h2>{{result.tier}} risk</h2>
<p>Model risk score: <b>{{"%.1f"|format(result.score*100)}} / 100</b> (flag threshold {{"%.0f"|format(result.th*100)}})</p>
{% if result.drivers %}<p>Key drivers:</p><ul>{% for n,v in result.drivers %}
<li>{{n}}: {{"raises" if v>0 else "lowers"}} risk ({{"%+.2f"|format(v)}})</li>{% endfor %}</ul>{% endif %}</div>{% endif %}
<form method="post"><div class="g">
<label>Credit limit<input type="number" name="LIMIT_BAL" min="1" required value="{{v.LIMIT_BAL}}"></label>
<label>Age<input type="number" name="AGE" min="18" max="100" required value="{{v.AGE}}"></label>
{% for name,opts in selects %}<label>{{name}}<select name="{{name}}">{% for k,t in opts %}
<option value="{{k}}" {{"selected" if v[name]==k}}>{{t}}</option>{% endfor %}</select></label>{% endfor %}
</div><p>Month 1 = latest. Repayment status: -2 no use, -1 paid in full, 0 revolving, 1+ months late.</p>
<table><tr><th>Month</th><th>Status</th><th>Bill</th><th>Paid</th></tr>
{% for i in months %}<tr><td>{{i}}</td>
<td><input type="number" name="PAY_{{i}}" min="-2" max="9" required value="{{v['PAY_%d'%i]}}"></td>
<td><input type="number" name="BILL_AMT{{i}}" required value="{{v['BILL_AMT%d'%i]}}"></td>
<td><input type="number" name="PAY_AMT{{i}}" min="0" required value="{{v['PAY_AMT%d'%i]}}"></td></tr>{% endfor %}
</table><p><button>Predict</button></p></form>"""

SELECTS = [("SEX", [(1, "Male"), (2, "Female")]),
           ("EDUCATION", [(1, "Graduate school"), (2, "University"), (3, "High school"), (4, "Other")]),
           ("MARRIAGE", [(1, "Married"), (2, "Single"), (3, "Other")])]

@app.route("/", methods=["GET", "POST"])
def home():
    values = dict(SAMPLES.get(request.args.get("sample"), SAMPLES["safe"]))
    result = None
    if request.method == "POST":
        values = {k: int(float(request.form[k])) for k in values}
        X = add_features(pd.DataFrame([values]))
        score = float(model.predict_proba(X)[0, 1])
        tier = "High" if score >= THRESHOLD else "Medium" if score >= THRESHOLD / 2 else "Low"
        result = {"score": score, "tier": tier, "th": THRESHOLD, "drivers": drivers(X)}
    return render_template_string(PAGE, v=values, result=result, selects=SELECTS, months=MONTHS)

if __name__ == "__main__":
    app.run(debug=True)
