# -*- coding: utf-8 -*-
"""
Practice #3 — 저장된 모델로 신규 고객 이탈 Score 생성

  입력 : bank_churn_model.pkl + bank_churn_new.csv
  출력 : bank_churn_new_scored.csv
"""
from pathlib import Path
import pandas as pd, numpy as np, cloudpickle
D = str(Path(__file__).resolve().parent) + "/"   # 데이터는 이 파일과 같은 폴더에 있다

# ── 모델 로드 ──
with open(D + "bank_churn_model.pkl", "rb") as f:
    model = cloudpickle.load(f)
print(f"모델 로드 : {type(model).__name__}  단계 {[s for s, _ in model.steps]}")

# ── 신규 데이터 : 전처리 없이 원본 그대로 투입 ──
new = pd.read_csv(D + "bank_churn_new.csv")
print(f"신규 데이터 : {new.shape[0]:,}명 x {new.shape[1]}개 컬럼 (Exited 없음)")

score = model.predict_proba(new)[:, 1]     # 이탈 확률
pred  = (score >= 0.5).astype(int)

out = pd.DataFrame({
    "CustomerId":   new["CustomerId"],
    "Surname":      new["Surname"],
    "ChurnScore":   np.round(score, 4),
    "ChurnPredict": pred,
    "RiskGrade":    pd.cut(score, [-0.01, .2, .4, .6, .8, 1.0],
                           labels=["매우낮음", "낮음", "보통", "높음", "매우높음"]),
}).sort_values("ChurnScore", ascending=False).reset_index(drop=True)

path = D + "bank_churn_new_scored.csv"
out.to_csv(path, index=False, encoding="utf-8-sig")

# ── 결과 요약 ──
print(f"\n=== Score 분포 ===")
print(f"  평균 {score.mean():.4f} / 중앙값 {np.median(score):.4f} / 최소 {score.min():.4f} / 최대 {score.max():.4f}")
print(f"  이탈 예측(0.5 이상) : {pred.sum():,}명 ({pred.mean()*100:.1f}%)")
print(f"  참고 - 학습 데이터 실제 이탈률 : 21.3%")

print(f"\n=== 위험 등급별 인원 ===")
g = out.groupby("RiskGrade", observed=True).agg(인원=("CustomerId", "size"),
                                                평균Score=("ChurnScore", "mean"))
for k, r in g.iterrows():
    print(f"  {str(k):8s} {int(r['인원']):4d}명 ({r['인원']/len(out)*100:5.1f}%)  평균 {r['평균Score']:.3f}")

print(f"\n=== 이탈 위험 상위 10명 ===")
print(out.head(10).to_string(index=False))

# ── 상위 고객은 어떤 사람들인가 (실무 활용) ──
top = new.set_index("CustomerId").loc[out.head(90).CustomerId]   # 상위 10%
print(f"\n=== 상위 10%(90명) vs 전체 900명 비교 ===")
print(f"{'항목':>20} | {'상위10%':>10} | {'전체':>10}")
for c in ["Age", "Balance", "NumOfProducts", "IsActiveMember"]:
    print(f"{c:>20} | {top[c].mean():10.2f} | {new[c].mean():10.2f}")
for c in ["Geography", "Gender"]:
    a = top[c].value_counts(normalize=True); b = new[c].value_counts(normalize=True)
    k = a.index[0]
    print(f"{c+' 최다':>20} | {k} {a.iloc[0]*100:.0f}% | {k} {b.get(k,0)*100:.0f}%")

print(f"\n저장 완료 : bank_churn_new_scored.csv ({len(out):,}행)")
