# %%
import json, pathlib, tempfile
import joblib, sklearn
from pumpdata import make_pumps
from pumplib import NUM, CAT, prep
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df, _ = make_pumps()
F, target = NUM + CAT, "fails_next_30d"
model = make_pipeline(prep(), LogisticRegression(alpha=10, max_iter=1000))
model.fit(df[F], df[target])
folder = pathlib.Path(tempfile.mkdtemp())
joblib.dump(model, folder / "pumps.joblib")
sample = df[F].head(3)
meta = {"trained_through": str(df.month.max()), "rows": len(df), "features": F, "threshold": 0.102,
        "sklearn": sklearn.__version__,
        "check": model.predict_proba(sample)[:, 1].round(6).tolist()}
(folder / "pumps.json").write_text(json.dumps(meta, indent=1))

again = joblib.load(folder / "pumps.joblib")               # only ever load files you made or trust
saved = json.loads((folder / "pumps.json").read_text())
assert again.predict_proba(sample)[:, 1].round(6).tolist() == saved["check"]
print("reloaded model gives the same answers;", saved["rows"],
      "rows through", saved["trained_through"])
# %%
def score(records):
    missing = [f for f in F if f not in records.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    bad = ~records.vibration_mm_s.dropna().between(0.3, 25)
    if bad.any():
        raise ValueError(f"{bad.sum()} vibration readings out of range: check units")
    return again.predict_proba(records[F])[:, 1]
print(score(df.tail(2)).round(3))
try:
    score(df.tail(2).assign(vibration_mm_s=0.12))
except ValueError as e:
    print("refused:", e)
