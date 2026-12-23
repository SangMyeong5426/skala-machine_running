<div align="center">

# SKALA 머신러닝 실습

**머신러닝·딥러닝 이해 3일 과정과 ML Toy Project 2일 과정의 실습 모음**

<img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="scikit-learn 1.9" src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
<img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-111113?style=flat-square">
<img alt="TensorFlow Keras" src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white">
<img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebook-F37626?style=flat-square&logo=jupyter&logoColor=white">

[소개](#소개) · [실습 구성](#실습-구성) · [결과](#결과) · [그림](#그림) · [저장소 구조](#저장소-구조) · [시작하기](#시작하기) · [상세 문서](#상세-문서) · [개발 타임라인](#개발-타임라인)

</div>

## 소개

SKALA 교육 과정에서 한 머신러닝 실습을 과정별·실습별 폴더로 모았다. 실습마다 강사 배포 노트북을 바탕으로 직접 실험을 더했고, 고른 모델과 그 근거를 노트북 출력과 결과 파일로 남겼다.

> [!NOTE]
> - 교육 실습 자료이며 실제 서비스가 아니다.
> - 데이터는 공개 데이터(UCI)와 교육용 은행 고객 데이터(`bank_churn_*.csv`)다.
> - `_원본` 노트북과 `종합실습_가이드_모델개발및최적화.ipynb`, `02_ML_ToyProject/모델개발및최적화_원본.ipynb`는 강사가 나눠 준 자료다. 교재 PDF와 모델 파일(`.pkl`)은 커밋하지 않는다.

## 실습 구성

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/practice-dark.png">
  <img src="docs/images/practice.png" alt="실습 구성도. 머신러닝 및 딥러닝 이해 3일 과정의 실습 4개(Day 1 트리 앙상블, Day 2 KNN과 군집화, Day 3 신경망)와 ML Toy Project의 은행 고객 이탈 예측 종합실습, 실습마다 데이터와 대표 결과" width="100%">
</picture>

| 실습 | 데이터 | 무엇을 했나 |
| --- | --- | --- |
| 실습1 트리 앙상블 | Wine Quality (UCI id=186) | XGBoost로 Train에 완전히 맞춘 모델(Perfect Fitting)과 Bias·Variance를 함께 본 모델(Best Fitting)을 만든다. 설정 250개를 무작위로 돌려 비교하는 통제실험 스크립트 10개를 더했다 |
| 실습2 KNN | Breast Cancer Wisconsin (UCI id=17) | 스케일링, k, 거리 척도, 피처에 따라 성능을 비교한다. 선정 규칙을 먼저 정하고 교차검증으로 k를 고른다 |
| 실습3 군집화 | Wholesale Customers (UCI id=292) | K-Means, 계층적 군집, DBSCAN을 비교하고 고객 세그먼트를 해석한다. 보고서를 제출했다 |
| 실습4 신경망 | Heart Disease (UCI id=45), Bank Marketing (UCI id=222) | 노드 수와 층 수, EarlyStopping·Dropout이 일반화 성능에 주는 영향을 잰다 |
| 종합실습 | 은행 고객 데이터 2,100명(`bank_churn_train.csv`) | 고객 이탈(`Exited`) 예측. Validation·Test 평균 AUC를 최대로 만든다 |

## 결과

| 실습 | 고른 모델 | 결과 | 출처 |
| --- | --- | --- | --- |
| 실습1 | XGBoost depth 8, 트리 800개, 학습률 0.05, `reg_lambda` 20 | Test R² 0.4599, Test MAE 0.4491 (Baseline 0.3721, 0.5310) | `실습1_TreeEnsemble/final_models.json`의 `Task2_Best` |
| 실습2 | KNN k=7 (euclidean, uniform) | Test Accuracy 0.9561, ROC-AUC 0.9825 (114건) | `실습_KNN.ipynb` 「최종 모델 확정」 칸 출력 |
| 실습3 | 로그 변환 + K-Means k=4 | 세그먼트 크기 132, 129, 118, 61명 | `실습_Clustering.ipynb` 출력 |
| 실습4 | 입력 41 → 64 → 32 → 1, EarlyStopping + Dropout | Test AUC 0.7913 (9,043명) | `실습_ANN.ipynb` 「Test 최종 평가」 칸 출력 |
| 종합실습 | Soft Voting(로지스틱 회귀 + 랜덤 포레스트 + XGBoost) | Validation AUC 0.8713, Test AUC 0.8529, 평균 0.8621 (가이드 Baseline 평균 0.7722) | `종합실습_결과물_모델개발및최적화_박상명.ipynb` 마지막 칸 출력 |

- 종합실습의 다른 판은 `02_ML_ToyProject/종합실습_백업_AUC0.884/`에 있다. 변수 12개를 골라 쓰고 CatBoost를 최종 모델로 해 평균 AUC 0.8838(Validation 0.8791, Test 0.8885)이다. 발표 대본(`발표대본_종합실습_박상명.md`)의 0.884는 이 판의 값이다.

### 실습에서 확인한 것

| 실습 | 확인한 것 | 근거 |
| --- | --- | --- |
| 1 | Train에 완전히 맞춘 모델(Train R² 1.0000)은 Test R² 0.1686으로 Baseline보다 나빴다 | `final_models.json`의 `Task1_Perfect` |
| 2 | 교차검증으로 k=3과 k=7은 서로 구별되지 않았다. 둘 중 하나를 Test 점수로 고르면 그 점수는 일반화 성능이 아니다 | `실습_KNN.ipynb` Step 6 출력 |
| 3 | Silhouette이 가장 높은 k=2는 그룹이 둘뿐이라 쓸모가 적었다. 그룹이 고르게 나뉘고 특징이 뚜렷한 k=4를 골랐다 | `실습_Clustering.ipynb` 출력 |
| 4 | 전부 '미가입'으로 찍어도 정확도 88.30%라 정확도 대신 AUC와 검출률을 봤다 | `실습_ANN.ipynb` 출력 |

## 그림

실습 폴더에 있는 그림 가운데 둘이다. 실습마다 그림이 더 있다.

<table>
  <tr>
    <td width="50%"><img src="01_SKALA_MLDL/실습1_TreeEnsemble/pareto.png" alt="실습1 설정 250개의 Gap과 Validation MAE 산점도와 Pareto frontier"></td>
    <td width="50%"><img src="01_SKALA_MLDL/실습3_Clustering/clu_fig5_profile.png" alt="실습3 군집 4개의 품목별 지출을 전체 중앙값 대비 배수로 보인 히트맵"></td>
  </tr>
  <tr>
    <td><b>실습1 · Bias-Variance 트레이드오프</b> · 무작위 설정 250개의 Gap과 Validation MAE, Pareto frontier와 고른 모델</td>
    <td><b>실습3 · 군집 프로필</b> · 군집 4개의 품목별 지출을 전체 중앙값 대비 배수로</td>
  </tr>
</table>

## 저장소 구조

| 경로 | 무엇 |
| --- | --- |
| `01_SKALA_MLDL/실습1_TreeEnsemble/` | 노트북, 통제실험 스크립트(`culprit.py`, `search_best.py`, `stability.py` 등), 결과 JSON·CSV, 그림, Wine Quality 원본 |
| `01_SKALA_MLDL/실습2_KNN/` | 노트북(직접 실험한 판과 `_원본`), 실습 계획, 그림 |
| `01_SKALA_MLDL/실습3_Clustering/` | 노트북 3종(간결, 상세, 원본), `보고서/`(제출한 PDF와 MD·HTML 원고), 그림 |
| `01_SKALA_MLDL/실습4_ANN/` | 노트북, `딥러닝_개념정리.md`, 그림 |
| `01_SKALA_MLDL/조별토의_정리.md` | Day 1~3 실습의 개별 실험, 조별 토의, 개인 시사점 정리 |
| `02_ML_ToyProject/` | 개념 정리, 퀴즈 대비 예상문제, 분류 지표 문제풀이, 실습 코드 `practice1~3`, 종합실습 결과물(노트북, 엑셀, 발표 자료와 대본), `종합실습_백업_AUC0.884/` |
| `실습_Clustering.ipynb`, `종합실습_가이드_모델개발및최적화.ipynb` | 루트에 둔 Clustering 실습 노트북과 종합실습 가이드 노트북 |

## 시작하기

의존성 파일은 없다. 노트북 출력의 경로로 보아 Python 3.11 가상환경(`.venv`)에서 실행했다. 노트북과 스크립트가 쓰는 라이브러리는 pandas, numpy, matplotlib, scikit-learn, xgboost, tensorflow, ucimlrepo다. 종합실습은 lightgbm, scikit-optimize를, 백업판은 catboost, flaml을 더 쓴다(버전은 종합실습 노트북 첫 칸 출력에 있다).

```bash
python3.11 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow ucimlrepo jupyter
.venv/bin/jupyter nbconvert --to notebook --execute --inplace <노트북>
```

- UCI 데이터를 쓰는 노트북은 실행할 때 `ucimlrepo`로 데이터를 받는다.
- 노트북은 자기 폴더 기준으로 그림을 저장한다.

> [!WARNING]
> `02_ML_ToyProject/practice1_rf.py`~`practice3_predict.py`는 스크립트와 같은 폴더의 데이터를 읽는다. `practice3_predict.py`는 `practice2_save.py`가 만드는 `bank_churn_model.pkl`이 있어야 하므로 2번을 먼저 실행한다.

## 상세 문서

| 문서 | 내용 |
| --- | --- |
| [`01_SKALA_MLDL/조별토의_정리.md`](01_SKALA_MLDL/조별토의_정리.md) | Day 1~3 실습 정리 |
| [`01_SKALA_MLDL/실습3_Clustering/보고서/`](01_SKALA_MLDL/실습3_Clustering/보고서/) | 실습3 제출 보고서(PDF)와 원고 |
| [`01_SKALA_MLDL/실습4_ANN/딥러닝_개념정리.md`](01_SKALA_MLDL/실습4_ANN/딥러닝_개념정리.md) | 딥러닝 개념 정리 |
| [`02_ML_ToyProject/ML_개념정리.md`](02_ML_ToyProject/ML_개념정리.md) | 기계학습 개요, 지도·비지도 학습, 성능평가 정리 |
| [`02_ML_ToyProject/ML_퀴즈대비_예상문제.md`](02_ML_ToyProject/ML_퀴즈대비_예상문제.md) | 퀴즈 대비 예상문제 39문항과 해설 |
| [`02_ML_ToyProject/발표대본_종합실습_박상명.md`](02_ML_ToyProject/발표대본_종합실습_박상명.md) | 종합실습 발표 대본. 발표 자료는 같은 폴더의 `.pptx` |

## 개발 타임라인

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/timeline-dark.png">
  <img src="docs/images/timeline.png" alt="개발 타임라인 gantt. 2026-09-10 첫 커밋부터 11-17까지 커밋 5건을 01_SKALA_MLDL, 02_ML_ToyProject, 루트 레인에 놓았다" width="100%">
</picture>

- main 브랜치의 git 기록으로 그렸다(2026-11-17 15:55, 커밋 `d1aee81b` 기준). 커밋은 5건이고 모두 박상명이 했다.
- 레인은 커밋이 바꾼 파일의 최상위 폴더로 나눴다. 루트 파일(README, `.gitignore`, 루트 노트북)은 루트 레인이다. 한 커밋이 여러 레인에 걸치면 레인마다 센다.
- 막대는 그 레인의 첫 커밋부터 마지막 커밋까지다. 09-10에 실습 4개와 개념 정리·예상문제를, 11-17에 종합실습 결과물과 가이드 노트북을 올렸다.
