# -*- coding: utf-8 -*-
"""
Practice #2 — 학습된 모델을 bank_churn_model.pkl 로 저장

핵심 : "그외 모든 전처리 과정이 포함된 Pipeline" 이어야 하므로
       날짜 파생(accountOpeningDate -> Tenure)까지 파이프라인 안에 넣는다.
       그래야 Practice #3 에서 원본 CSV 를 그대로 넣어도 동작한다.
"""
from pathlib import Path
import numpy as np, pandas as pd, cloudpickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

D = str(Path(__file__).resolve().parent) + "/"   # 데이터는 이 파일과 같은 폴더에 있다
RS = 42

# ── 파이프라인 1단계 : 원본 컬럼 -> 모델 입력 ────────────────────
def prep_raw(d):
    """원본 CSV 를 그대로 받아 파생·제외까지 처리한다."""
    d = d.copy()
    base  = pd.to_datetime(d["baseDate"], format="%m/%d/%Y")
    open_ = pd.to_datetime(d["accountOpeningDate"], format="%m/%d/%Y")
    d["Tenure"] = (base - open_).dt.days / 365.25
    drop = [c for c in ["CustomerId", "Surname", "baseDate",
                        "accountOpeningDate", "Exited"] if c in d.columns]
    return d.drop(columns=drop)

NUM = ["CreditScore", "Age", "Balance", "NumOfProducts",
       "HasCrCard", "IsActiveMember", "EstimatedSalary", "Tenure"]
CAT = ["Geography", "Gender"]

pipe = Pipeline([
    ("raw",  FunctionTransformer(prep_raw)),                    # ← 날짜 파생·컬럼 제외
    ("pre",  ColumnTransformer([
                ("num", SimpleImputer(strategy="median"), NUM),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                  ("oh",  OneHotEncoder(handle_unknown="ignore"))]), CAT)])),
    ("rf",   RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1)),
])

# ── 학습 : Practice #1 과 동일한 분할 ──
df = pd.read_csv(D + "bank_churn_train.csv")
y  = df["Exited"]
X_tmp, X_te, y_tmp, y_te = train_test_split(df, y, test_size=.20, random_state=RS, stratify=y)
X_tr, X_va, y_tr, y_va   = train_test_split(X_tmp, y_tmp, test_size=.25, random_state=RS, stratify=y_tmp)

pipe.fit(X_tr, y_tr)          # ← 원본 DataFrame 을 그대로 넣는다
def sc(n, Xs, ys):
    p, pr = pipe.predict(Xs), pipe.predict_proba(Xs)[:, 1]
    return {"Set": n, "Accuracy": accuracy_score(ys, p),
            "F1": f1_score(ys, p), "AUC": roc_auc_score(ys, pr)}
R = pd.DataFrame([sc("Train", X_tr, y_tr), sc("Validation", X_va, y_va), sc("Test", X_te, y_te)])
print("=== 저장 전 성능 (Practice #1 과 동일해야 정상) ===")
print(R.round(4).to_string(index=False))

# ── 저장 : cloudpickle 로 함수까지 통째로 직렬화 (파일 하나로 완결) ──
path = D + "bank_churn_model.pkl"
with open(path, "wb") as f:
    cloudpickle.dump(pipe, f)
import os; print(f"\n저장 완료 : bank_churn_model.pkl  ({os.path.getsize(path)/1024/1024:.2f} MB)")
