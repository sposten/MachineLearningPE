# %%
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.DataFrame({
    "vibration": [2.1, np.nan, 4.8, 3.0, 5.2, 2.4],
    "age":       [3, 11, 18, 7, 22, 2],
    "maker":     ["Arden", "Corvane", "Corvane", "Arden", "Brightwell", "Arden"],
    "failed":    [0, 0, 1, 0, 1, 0]})

prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                          StandardScaler()), ["vibration", "age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["maker"])])
pipe = Pipeline([("prep", prep), ("model", LogisticRegression())])
pipe.fit(df.drop(columns="failed"), df["failed"])

print(list(pipe[:-1].get_feature_names_out()))
new = pd.DataFrame({"vibration": [np.nan], "age": [15], "maker": ["NeverSeen"]})
print("new pump:", pipe.predict_proba(new)[0, 1].round(3))
# %%
import numpy as np
month = np.array([1, 6, 12])
print(np.column_stack([np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)]).round(2))
