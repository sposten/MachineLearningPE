# %%
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = make_classification(20000, n_features=12, n_informative=3, n_redundant=7,
                           weights=[0.8], random_state=2)
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
nb = GaussianNB().fit(Xtr, ytr)
fixed = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(Xtr, ytr)
probs = {"naive Bayes": nb.predict_proba(Xte)[:, 1],
         "naive Bayes, calibrated": fixed.predict_proba(Xte)[:, 1],
         "always say base rate": np.full(len(yte), ytr.mean())}
for name, p in probs.items():
    print(f"{name:24s} AUC {roc_auc_score(yte, p):.3f}  "
          f"Brier {brier_score_loss(yte, p):.3f}  log loss {log_loss(yte, p):.3f}")
# %%
said = probs["naive Bayes"]
band = said > 0.95
print(f"when it said >95%: average claim {said[band].mean():.3f}, "
      f"actually happened {yte[band].mean():.3f}")
# %%
base = LogisticRegression().fit(Xtr, ytr)
heavy = LogisticRegression(class_weight="balanced").fit(Xtr, ytr)
for name, m in [("plain", base), ("class_weight=balanced", heavy)]:
    p = m.predict_proba(Xte)[:, 1]
    print(f"{name:22s} AUC {roc_auc_score(yte, p):.3f}  "
          f"average claim {p.mean():.3f}  true rate {yte.mean():.3f}")
