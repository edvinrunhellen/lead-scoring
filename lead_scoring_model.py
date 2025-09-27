import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.impute import SimpleImputer

df = pd.read_csv("Lead Scoring.csv")
df = df.drop(columns=["Prospect ID", "Lead Number"], errors="ignore")
y = df["Converted"]
X = df.drop("Converted", axis=1)
X = pd.get_dummies(X, drop_first=True)
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(max_iter=500))
])
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
print(classification_report(y_val, y_pred))
print("ROC-AUC:", roc_auc_score(y_val, model.predict_proba(X_val)[:,1]))

example_new = X_val.iloc[:3].copy()
proba = model.predict_proba(example_new)[:, 1]
print(proba)
print(model.predict(example_new))

import pandas as pd
import numpy as np

coefs = pd.Series(model.named_steps["logreg"].coef_[0], index=X.columns)
top_features = coefs.abs().sort_values(ascending=False).head(20)
print(top_features)
