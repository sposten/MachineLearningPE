# %%
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)          # 1,797 tiny images, 64 numbers each
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

model = RandomForestClassifier(random_state=0)
model.fit(X_train, y_train)                  # learn from the examples
print(X_train.shape, X_test.shape)
print("test accuracy:", round(model.score(X_test, y_test), 3))
print("first five guesses:", model.predict(X_test[:5]), "truth:", y_test[:5])
