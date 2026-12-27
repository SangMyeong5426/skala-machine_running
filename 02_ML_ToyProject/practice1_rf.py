# -*- coding: utf-8 -*-
"""
Practice #1 — 고객 이탈 예측 모델 (Random Forest)

조건 (교재 지정)
  - 목표변수 : Exited (1=이탈, 0=유지)
  - 알고리즘  : Random Forest
  - 제외 컬럼 : CustomerId, Surname
  - 분할     : Train 60% / Validation 20% / Test 20%
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance

D = str(Path(__file__).resolve().parent) + "/"   # 데이터는 이 파일과 같은 폴더에 있다
RS = 42
df = pd.read_csv(D + "bank_churn_train.csv")

# ── 전처리 판단 3가지 (검토 대상) ──────────────────────────────
# ① CustomerId, Surname 제외        : 교재 지정
# ② baseDate 제외                   : 2,100건 전부 '2/1/2026' 인 상수 → 정보 없음
# ③ accountOpeningDate → Tenure 파생: 날짜 원본은 모델이 못 쓴다.
#                                     baseDate - accountOpeningDate = 가입기간(년)
def build_features(d):
    d = d.copy()
    base = pd.to_datetime(d["baseDate"], format="%m/%d/%Y")
    open_ = pd.to_datetime(d["accountOpeningDate"], format="%m/%d/%Y")
    d["Tenure"] = (base - open_).dt.days / 365.25
    return d.drop(columns=["CustomerId", "Surname", "baseDate", "accountOpeningDate"])

X = build_features(df).drop(columns=["Exited"])
y = df["Exited"]

NUM = ["CreditScore", "Age", "Balance", "NumOfProducts",
       "HasCrCard", "IsActiveMember", "EstimatedSalary", "Tenure"]
CAT = ["Geography", "Gender"]

# ── 분할 : 60 / 20 / 20, 이탈률이 21%로 치우쳐 있으므로 stratify 필수 ──
X_tmp, X_te, y_tmp, y_te = train_test_split(
    X, y, test_size=0.20, random_state=RS, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(
    X_tmp, y_tmp, test_size=0.25, random_state=RS, stratify=y_tmp)   # 0.25 x 0.8 = 0.2

print(f"Train {len(X_tr)} ({len(X_tr)/len(X):.0%}) / "
      f"Validation {len(X_va)} ({len(X_va)/len(X):.0%}) / "
      f"Test {len(X_te)} ({len(X_te)/len(X):.0%})")
print(f"이탈률  Train {y_tr.mean():.3f} / Val {y_va.mean():.3f} / Test {y_te.mean():.3f}"
      "   ← stratify 덕분에 세 곳이 같다\n")

# ── Pipeline : 결측 대치·인코딩을 파이프라인 안에 넣어야 누수가 없다 ──
#    (전체 데이터에 fit 한 뒤 분할하면 Validation/Test 정보가 새어든다)
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), NUM),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
])
model = Pipeline([
    ("pre", pre),
    ("rf", RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1)),
])
model.fit(X_tr, y_tr)

# ── 성능 : Train / Validation / Test ──
def scores(name, Xs, ys):
    p = model.predict(Xs); pr = model.predict_proba(Xs)[:, 1]
    return {"Set": name, "Accuracy": accuracy_score(ys, p),
            "F1": f1_score(ys, p), "AUC": roc_auc_score(ys, pr)}

R = pd.DataFrame([scores("Train", X_tr, y_tr),
                  scores("Validation", X_va, y_va),
                  scores("Test", X_te, y_te)])
print("=== 1) 예측 성능 ===")
print(R.round(4).to_string(index=False))
print(f"\n  참고: 전부 '유지'로 찍었을 때 정확도 = {1 - y_te.mean():.4f}  (Test 기준)")
print(f"  Train-Val Accuracy 차이 {R.Accuracy[0]-R.Accuracy[1]:+.4f}, "
      f"AUC 차이 {R.AUC[0]-R.AUC[1]:+.4f}")

# ── 변수 중요도 ──
names = (NUM + list(model.named_steps["pre"]
         .named_transformers_["cat"].named_steps["oh"].get_feature_names_out(CAT)))
imp = pd.DataFrame({"변수": names,
                    "중요도(Gini)": model.named_steps["rf"].feature_importances_}
                   ).sort_values("중요도(Gini)", ascending=False)

# Gini 중요도는 값 종류가 많은 변수를 과대평가한다 → permutation 도 함께
perm = permutation_importance(model, X_va, y_va, n_repeats=20,
                              random_state=RS, scoring="roc_auc", n_jobs=-1)
imp2 = pd.DataFrame({"변수": X.columns,
                     "중요도(Permutation)": perm.importances_mean}
                    ).sort_values("중요도(Permutation)", ascending=False)

print("\n=== 2) 변수 중요도 ===")
print("\n[Gini 기준]");        print(imp.round(4).to_string(index=False))
print("\n[Permutation 기준 — Validation AUC 하락폭]")
print(imp2.round(4).to_string(index=False))

# ── 변수와 Target 의 관계 ──
print("\n=== 변수와 이탈의 관계 (Train 기준) ===")
d = X_tr.copy(); d["Exited"] = y_tr
base = y_tr.mean()
for c in ["NumOfProducts", "IsActiveMember", "Geography", "Gender"]:
    g = d.groupby(c, dropna=False)["Exited"].agg(["size", "mean"])
    print(f"\n[{c}]")
    for k, r in g.iterrows():
        mark = "  ★" if abs(r["mean"] - base) > 0.15 else ""
        print(f"   {str(k):10s} n={int(r['size']):4d}  이탈률 {r['mean']*100:5.1f}%{mark}")

print("\n[Age / Tenure 구간별 이탈률]")
for c, bins in [("Age", [17, 30, 40, 50, 60, 100]), ("Tenure", [-.01, 2, 4, 6, 8, 11])]:
    g = d.groupby(pd.cut(d[c], bins), observed=True)["Exited"].agg(["size", "mean"])
    print(f"  {c}: " + " | ".join(f"{str(k)} {r['mean']*100:.0f}%" for k, r in g.iterrows()))
