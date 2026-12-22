"""The digits, scaled to 0-1 and split once, so every network sees the same rows."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = X / 16.0
A, Xte, a, yte = train_test_split(X, y, test_size=360, random_state=0, stratify=y)
Xtr, Xva, ytr, yva = train_test_split(A, a, test_size=300, random_state=0, stratify=a)
