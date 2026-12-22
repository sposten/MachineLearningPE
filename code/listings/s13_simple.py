# %%
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

def knn_predict(Xtr, ytr, Xnew, k=5):
    d2 = ((Xnew[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)     # every distance
    nearest = np.argsort(d2, axis=1)[:, :k]                          # k closest rows
    return np.array([np.bincount(votes).argmax() for votes in ytr[nearest]])

for k in (1, 5, 50, 500):
    print(f"k={k:3d}: accuracy {(knn_predict(Xtr, ytr, Xte, k) == yte).mean():.3f}")
# %%
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

for name, m in [("naive Bayes", GaussianNB()),
                ("SVM, linear", make_pipeline(StandardScaler(), SVC(kernel="linear"))),
                ("SVM, RBF   ", make_pipeline(StandardScaler(), SVC()))]:
    print(name, round(m.fit(Xtr, ytr).score(Xte, yte), 3))
