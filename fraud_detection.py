import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=10000, n_features=15, n_informative=5, 
                           n_redundant=2, weights=[0.99, 0.01], 
                           flip_y=0, random_state=42)

df = pd.DataFrame(X, columns=[f'feat_{i}' for i in range(15)])
df['is_fraud'] = y

X_train, X_test, y_train, y_test = train_test_split(df.drop('is_fraud', axis=1), df['is_fraud'], test_size=0.2, random_state=42)

print("model 1: isolation forest")
iso = IsolationForest(contamination=0.01, random_state=42)
iso.fit(X_train)
iso_pred = iso.predict(X_test)

iso_pred = [1 if x == -1 else 0 for x in iso_pred]

print("f1:", f1_score(y_test, iso_pred))
print("roc:", roc_auc_score(y_test, iso_pred))

print("\nmodel 2: random forest with smote")
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_sm, y_train_sm)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print("f1 score:", f1_score(y_test, rf_pred))
print("auc roc:", roc_auc_score(y_test, rf_prob))
print(classification_report(y_test, rf_pred))
