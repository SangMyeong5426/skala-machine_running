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

SKALA 교육 과정에서 진행한 머신러닝·딥러닝 실습을 모은 저장소다. 트리 앙상블, KNN, 군집화, 신경망을 차례로 실습하고 마지막에 은행 고객 이탈 예측 모델을 만들었다. 이 종합실습의 최종 모델은 Validation·Test 평균 AUC가 0.8621로, 실습 가이드의 Baseline(0.7722)보다 높다.

강사가 나눠 준 노트북에 직접 비교 실험을 더했고, 어떤 모델을 왜 골랐는지 노트북 출력과 결과 파일에 남겼다.

> [!NOTE]
> - 교육 실습 자료이며 실제 서비스가 아니다.
> - 데이터는 공개 데이터(UCI)와 교육용 은행 고객 데이터(`bank_churn_*.csv`)다.
> - 이름에 `_원본`이 붙은 노트북과 `종합실습_가이드_모델개발및최적화.ipynb`는 강사가 나눠 준 자료다. 교재 PDF와 모델 파일(`.pkl`)은 커밋하지 않는다.

## 실습 구성

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/practice-dark.png">
  <img src="docs/images/practice.png" alt="실습 구성도. 머신러닝 및 딥러닝 이해 3일 과정의 실습 4개(Day 1 트리 앙상블, Day 2 KNN과 군집화, Day 3 신경망)와 ML Toy Project의 은행 고객 이탈 예측 종합실습, 실습마다 데이터와 대표 결과" width="100%">
</picture>

| 실습 | 데이터 | 실습 내용 |
| --- | --- | --- |
| 실습1 트리 앙상블 | Wine Quality (UCI id=186) | XGBoost로 학습 데이터에 완전히 맞춘 모델(Perfect Fitting)과 편향·분산을 함께 따져 고른 모델(Best Fitting)을 만들었다. 설정 250개를 무작위로 탐색하는 `search_best.py` 등 비교 실험 스크립트 10개를 더했다 |
| 실습2 KNN | Breast Cancer Wisconsin (UCI id=17) | 스케일링, k, 거리 척도, 피처를 바꿔 가며 성능을 비교했다. k는 Test 점수가 아니라 교차검증 점수와 선정 규칙(점수 차이가 오차 안이면 기본 설정과 큰 k를 쓴다)으로 골랐다 |
| 실습3 군집화 | Wholesale Customers (UCI id=292) | K-Means, 계층적 군집, DBSCAN의 결과를 비교하고, 나눈 고객 그룹의 특징을 해석해 보고서로 냈다 |
| 실습4 신경망 | Heart Disease (UCI id=45), Bank Marketing (UCI id=222) | Heart Disease 예제를 실행한 뒤, Bank Marketing 데이터에서 노드 수와 층 수, EarlyStopping·Dropout(과적합을 줄이는 기법)에 따라 일반화 성능이 어떻게 달라지는지 쟀다 |
| 종합실습 | 은행 고객 데이터 2,100명(`bank_churn_train.csv`) | 고객 이탈(`Exited`)을 예측했다. 가이드가 정한 목표는 Validation·Test 평균 AUC를 가장 높이는 것이다 |

## 결과

| 실습 | 고른 모델 | 결과 | 출처 |
| --- | --- | --- | --- |
| 실습1 | XGBoost depth 8, 트리 800개, 학습률 0.05, `reg_lambda` 20 | Test R² 0.4599 (Baseline 0.3721), Test MAE 0.4491 (Baseline 0.5310) | `실습1_TreeEnsemble/final_models.json`의 `Task2_Best` |
| 실습2 | KNN k=7 (euclidean, uniform) | Test Accuracy 0.9561, ROC-AUC 0.9825 (114건) | `실습_KNN.ipynb` 「최종 모델 확정」 칸 출력 |
| 실습3 | 로그 변환 + K-Means k=4 | 고객을 132, 129, 118, 61명의 네 그룹으로 나눔 | `실습_Clustering.ipynb` 출력 |
| 실습4 | 입력 41 → 64 → 32 → 1, EarlyStopping + Dropout | Test AUC 0.7913 (9,043명) | `실습_ANN.ipynb` 「Test 최종 평가」 칸 출력 |
| 종합실습 | Soft Voting(로지스틱 회귀 + 랜덤 포레스트 + XGBoost) | Validation AUC 0.8713, Test AUC 0.8529, 평균 0.8621 (가이드 Baseline 평균 0.7722) | `종합실습_결과물_모델개발및최적화_박상명.ipynb` 마지막 칸 출력(Baseline은 실험 No.1 출력) |

- 종합실습은 가이드 목표에 따라 Validation·Test 평균 AUC가 가장 높은 모델을 골랐다. Test 점수도 모델을 고르는 데 쓰였으므로 새 데이터에 대한 성능으로 보기는 어렵다.
- 변수 12개를 골라 쓰고 최종 모델로 CatBoost를 선택한 다른 버전은 `02_ML_ToyProject/종합실습_백업_AUC0.884/`에 있다. 평균 AUC는 0.8838(Validation 0.8791, Test 0.8885)이고, 발표 대본(`발표대본_종합실습_박상명.md`)의 0.884는 이 버전의 값이다.

### 실습에서 확인한 것

| 실습 | 확인한 것 | 근거 |
| --- | --- | --- |
| 1 | 학습 데이터에 완전히 맞춘 모델(Train R² 1.0000)은 Test R²가 0.1686으로 Baseline(0.3721)보다 낮았다. 다만 Test MAE는 0.5061로 Baseline(0.5310)보다 오히려 좋았다 | `final_models.json`의 `Task1_Perfect` |
| 2 | 교차검증 결과만으로는 k=3과 k=7의 우열을 가릴 수 없었다. 이때 Test 점수를 보고 하나를 고르면 그 점수를 일반화 성능으로 볼 수 없다 | `실습_KNN.ipynb` Step 2·Step 6 출력 |
| 3 | Silhouette 점수(그룹이 얼마나 뚜렷하게 나뉘었는지)는 k=2가 가장 높았지만 그룹이 둘뿐이라 쓸모가 적었다. 그래서 고객이 고르게 나뉘고 그룹별 특징이 뚜렷한 k=4를 골랐다 | `실습_Clustering.ipynb` 출력 |
| 4 | 모든 고객을 '미가입'으로 예측해도 정확도가 88.30%였다. 그래서 정확도 대신 AUC와 가입자 검출률로 평가했다 | `실습_ANN.ipynb` 출력 |

## 그림

실습 폴더에 저장한 그림 가운데 두 장이다.

<table>
  <tr>
    <td width="50%"><img src="01_SKALA_MLDL/실습1_TreeEnsemble/pareto.png" alt="실습1 설정 250개의 Gap과 Validation MAE 산점도와 Pareto frontier"></td>
    <td width="50%"><img src="01_SKALA_MLDL/실습3_Clustering/clu_fig5_profile.png" alt="실습3 군집 4개의 품목별 지출을 전체 중앙값 대비 배수로 보인 히트맵"></td>
  </tr>
  <tr>
    <td><b>실습1 · Bias-Variance 트레이드오프</b> · 점 하나가 무작위 설정 하나다(250개). 가로축은 Train과 Validation의 MAE 차이(Gap), 세로축은 Validation MAE다. 빨간 선은 두 값이 모두 더 낮은 설정이 없는 점을 이은 Pareto frontier이고, 큰 원이 고른 모델이다</td>
    <td><b>실습3 · 군집 프로필</b> · 군집 4개의 품목별 지출이 전체 중앙값의 몇 배인지 나타낸다</td>
  </tr>
</table>

## 저장소 구조

| 경로 | 내용 |
| --- | --- |
| `01_SKALA_MLDL/실습1_TreeEnsemble/` | 노트북, 비교 실험 스크립트(`culprit.py`, `search_best.py`, `stability.py` 등), 결과 JSON·CSV, 그림, Wine Quality 원본 |
| `01_SKALA_MLDL/실습2_KNN/` | 노트북(직접 실험한 버전과 원본), 실습 계획, 그림 |
| `01_SKALA_MLDL/실습3_Clustering/` | 노트북 3개(간결한 버전, 상세 버전, 원본), `보고서/`(제출한 PDF와 MD·HTML 원고), 그림 |
| `01_SKALA_MLDL/실습4_ANN/` | 노트북, `딥러닝_개념정리.md`, 그림 |
| `01_SKALA_MLDL/조별토의_정리.md` | Day 1~3 실습의 개별 실험, 조별 토의, 개인 시사점 정리 |
| `02_ML_ToyProject/` | 개념 정리, 퀴즈 대비 예상문제, 분류 지표 문제풀이, 실습 코드 `practice1~3`, 종합실습 결과물(노트북, 엑셀, 발표 자료와 대본), `종합실습_백업_AUC0.884/` |
| `실습_Clustering.ipynb`, `종합실습_가이드_모델개발및최적화.ipynb` | 루트에 둔 Clustering 실습 노트북과 종합실습 가이드 노트북 |

## 시작하기

의존성 파일이 없어 패키지를 직접 설치해야 한다. 노트북 출력의 경로로 보아 Python 3.11 가상환경(`.venv`)에서 실행했다. 종합실습에는 lightgbm과 scikit-optimize가, 백업 버전에는 catboost와 flaml도 필요하다. 종합실습에 쓴 버전은 노트북 첫 칸 출력에 있다.

```bash
python3.11 -m venv .venv
.venv/bin/pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow ucimlrepo jupyter
.venv/bin/jupyter nbconvert --to notebook --execute --inplace <노트북>
```

- UCI 데이터를 쓰는 노트북은 실행할 때 `ucimlrepo`로 데이터를 내려받는다.
- 노트북이 저장하는 그림은 노트북과 같은 폴더에 생긴다.
- 실습1 스크립트는 `실습1_TreeEnsemble/` 안에서 실행한다. 10개 가운데 7개가 `wine_quality.csv`를 상대 경로로 읽는다.
- 백업 버전 노트북과 루트의 가이드 노트북은 `bank_churn_train.csv`를 자기 폴더에서 찾는다. 실행하려면 `02_ML_ToyProject/`의 파일을 복사해 둔다.

> [!WARNING]
> `02_ML_ToyProject/practice3_predict.py`는 `practice2_save.py`가 만드는 `bank_churn_model.pkl`을 읽으므로, `practice2_save.py`를 먼저 실행해야 한다. 두 스크립트에는 `cloudpickle`도 필요하다.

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
- 레인(그림의 가로줄)은 커밋이 바꾼 파일의 최상위 폴더로 나눴다. 루트 파일(README, `.gitignore`, 루트 노트북)은 루트 레인에 넣었다. 한 커밋이 여러 레인에 걸치면 레인마다 센다.
- 막대는 그 레인의 첫 커밋부터 마지막 커밋까지다. 09-10에 실습 4개와 개념 정리·예상문제를, 11-17에 종합실습 결과물과 가이드 노트북을 올렸다.
