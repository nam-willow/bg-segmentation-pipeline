# 제품 박스 이미지 배경 분리 파이프라인 (ver2)

제품 박스 이미지에서 배경을 자동으로 분리하는 Python 모듈 모음입니다.
기존 단일 임계값 방식의 한계를 극복하기 위해 **다단계 폴백 전략 체인**과 **딥러닝(rembg) 하이브리드** 접근법을 적용했습니다.

---

## 목차

1. [배경 및 문제 정의](#1-배경-및-문제-정의)
2. [파일 구성](#2-파일-구성)
3. [strategy_a_fallback_ver2.py](#3-strategy_a_fallback_ver2py)
4. [strategy_b_rembg_ver2.py](#4-strategy_b_rembg_ver2py)
5. [hybrid_pipeline_ver2.py](#5-hybrid_pipeline_ver2py)
6. [의존성 설치](#6-의존성-설치)
7. [케이스별 권장 사용법](#7-케이스별-권장-사용법)

---

## 1. 배경 및 문제 정의

기존 `img_preprocess_service.py`의 `black_background_trim` 방식은 아래 상황에서 배경 분리 실패가 빈번하게 발생했습니다.

| 실패 케이스 | 원인 |
|---|---|
| 밝은 배경 (흰색 테이블, 스캔 글레어) | Otsu 임계값이 제품도 배경으로 분류 |
| 노이즈 있는 테이블 배경 | 단순 이진화로 배경 연결 성분이 분산됨 |
| 스캔 광반사 (bloom) | 중심부까지 밝아져 제품 내부가 배경으로 판정 |
| 제품-배경 색상 유사 (크라프트 봉투 + 나무 책상) | 색상 거리 기반 분리 불가 |

---

## 2. 파일 구성

```
.
├── strategy_a_fallback_ver2.py   # 6단계 폴백 전략 체인 (OpenCV 기반)
├── strategy_b_rembg_ver2.py      # 딥러닝 배경 제거 (rembg / U2Net)
├── hybrid_pipeline_ver2.py       # A+B 자동 라우팅 하이브리드 파이프라인
├── strategy_a_fallback.py        # 기존 버전 (하위 호환용)
├── strategy_b_rembg.py           # 기존 버전 (하위 호환용)
└── hybrid_pipeline.py            # 기존 버전 (하위 호환용)
```

---

## 3. strategy_a_fallback_ver2.py

### 개요

OpenCV만으로 배경을 분리하는 **6단계 폴백 전략 체인**입니다.
각 전략을 순서대로 시도하며, 신뢰도가 0.42 이상인 첫 번째 결과를 반환합니다.
모든 전략이 0.42 미만이면 가장 높은 신뢰도 결과를 반환합니다.

### 6가지 전략

| 순서 | 전략명 | 동작 | 적합 케이스 |
|---|---|---|---|
| 1 | CLAHE_OTSU | 히스토그램 평탄화 + Otsu 이진화 | 일반적인 어두운 배경 |
| 2 | CORNER_SAMPLE | 4개 모서리 색상 샘플링 → 배경색 flood-fill 제거 | 단색 배경 (흰/회색/검정) |
| 3 | BORDER_MODEL | 테두리 픽셀 전체를 LAB 색공간 마할라노비스 거리로 배경 모델링 | 밝은 단색 배경 |
| 4 | TEXTURE_CONTRAST | 로컬 분산 맵 (E[X²]-E[X]²)으로 질감 대비 기반 분리 | 배경-제품 색상 유사 케이스 |
| 5 | GRABCUT | GrabCut (GMM + Graph Cut) 반복 최적화 | 복잡한 배경, 곡선 윤곽 |
| 6 | LARGEST_CONTOUR | 가장 큰 외곽선을 convex hull로 채움 | 마지막 폴백 (항상 결과 생성) |

### 신뢰도 계산 공식

```
신뢰도 = 면적비율(35%) + 연결성(45%) + 엣지일치도(20%)
```

- **면적비율**: 제품이 이미지 면적의 10~80%를 차지하는지 (가우시안 점수)
- **연결성**: 전경 마스크가 하나의 연결된 덩어리인지 (연결 컴포넌트 분석)
- **엣지일치도**: Canny 엣지와 마스크 경계가 일치하는지

> Canny 엣지는 파이프라인 진입 시 1회만 계산하여 모든 전략에서 재사용합니다.

### 주요 보조 함수

- **fill_holes(mask)**: RETR_CCOMP 기반 내부 홀 채우기 (모서리 좌표 가정 없음)
- **adaptive_morphology(mask, image)**: 이미지 해상도에 비례한 커널 크기 자동 조정
- **strategy_grabcut()**: 내부에서 최대 800px로 리사이즈 후 GrabCut 실행 (대형 이미지 행 방지)

### 사용 예시

```python
from strategy_a_fallback_ver2 import SegmentationPipeline
import cv2

image = cv2.imread("product.jpg")
pipeline = SegmentationPipeline()
result = pipeline.run(image)

print(f"전략: {result.strategy_used}")
print(f"신뢰도: {result.confidence_score:.3f}")
cv2.imwrite("mask.png", result.mask * 255)
cv2.imwrite("cropped.png", result.cropped_image)
```

### SegmentationResult 필드

| 필드 | 타입 | 설명 |
|---|---|---|
| mask | np.ndarray (uint8) | 이진 마스크 (제품=1, 배경=0) |
| cropped_image | np.ndarray | 배경 제거된 원본 이미지 |
| confidence_score | float | 신뢰도 (0.0 ~ 1.0) |
| strategy_used | StrategyType | 최종 선택된 전략 |
| warnings | List[str] | 낮은 신뢰도 경고 메시지 |

---

## 4. strategy_b_rembg_ver2.py

### 개요

U2Net 딥러닝 모델을 로컬에서 추론하는 **오프라인 배경 제거기**입니다.
인터넷 연결 없이 ONNX Runtime을 통해 CPU/GPU 추론을 수행합니다.

### 기존 버전 대비 개선점

| 항목 | 기존 (strategy_b_rembg.py) | ver2 |
|---|---|---|
| 세션 생성 | 호출마다 재생성 | __init__ 시 1회 생성 후 캐시 |
| 모델 경로 | 고정 | 사용자 지정 → u2net → u2netp 자동 탐색 |
| 임계값 | 고정 128 | Otsu 기반 자동 결정 |
| 반환값 | (cropped, mask) | (cropped, mask, confidence) |
| 투명 제품 대응 | 없음 | transparent_mode 파라미터 |

### 모델 파일 준비

```bash
# rembg 설치 시 자동 다운로드 (최초 1회)
pip install rembg

# 또는 수동 배치
# ~/.u2net/u2net.onnx
# ~/.u2net/u2netp.onnx
```

### 사용 예시

```python
from strategy_b_rembg_ver2 import OfflineRembgSeparator
import cv2

sep = OfflineRembgSeparator(model_path=None)  # 자동 탐색
image = cv2.imread("product.jpg")

cropped, mask, confidence = sep.remove_background(image)
print(f"신뢰도: {confidence:.3f}")
cv2.imwrite("result.png", cropped)
```

---

## 5. hybrid_pipeline_ver2.py

### 개요

이미지 특성을 자동으로 분류하여 Strategy A 또는 B를 선택하고,
B 실패 시 A 결과로 폴백하는 완전 자동화 파이프라인입니다.

### 처리 흐름

```
입력 이미지
    |
    v
ImageClassifier.classify()
    ├── "dark"    → Stage A (CLAHE_OTSU 우선)
    ├── "bright"  → Stage B (rembg 우선)
    └── "complex" → Stage A → 실패 시 Stage B
    |
    v
결과 신뢰도 평가
    ├── confidence >= 0.6  → 반환
    └── confidence <  0.6  → 반대 전략 시도 후 더 높은 결과 반환
```

### 이미지 분류 기준

| 분류 | 조건 | 설명 |
|---|---|---|
| dark | 모서리 평균 밝기 < 80 | 어두운 배경 (검정, 짙은 회색) |
| bright | 모서리 평균 밝기 > 180 | 밝은 배경 (흰색, 밝은 회색) |
| complex | 그 외 (std > 30 포함) | 복잡하거나 텍스처 있는 배경 |

### 사용 예시

```python
from hybrid_pipeline_ver2 import HybridPipeline
import cv2

pipeline = HybridPipeline()
image = cv2.imread("product.jpg")
result = pipeline.process(image)

print(f"분류: {result['image_class']}")
print(f"사용 전략: {result['stage_used']}")
print(f"신뢰도: {result['confidence']:.3f}")
cv2.imwrite("output.png", result['cropped'])
```

### process_like_service() 호환 인터페이스

기존 img_preprocess_service.py 코드와 drop-in 교체 가능한 래퍼입니다.

```python
pipeline = HybridPipeline()
cropped_image = pipeline.process_like_service(image)
```

---

## 6. 의존성 설치

```bash
pip install opencv-python-headless numpy scipy rembg onnxruntime
```

| 패키지 | 용도 | 필수 여부 |
|---|---|---|
| opencv-python-headless | 이미지 처리 전반 | 필수 |
| numpy | 배열 연산 | 필수 |
| scipy | 마할라노비스 거리 계산 | 필수 (Strategy 3) |
| rembg | U2Net 모델 래퍼 | Strategy B 사용 시 |
| onnxruntime | ONNX 모델 추론 (CPU) | Strategy B 사용 시 |
| onnxruntime-gpu | GPU 추론 (선택) | GPU 환경 시 대체 |

> Strategy A만 사용 시 rembg, onnxruntime 불필요

---

## 7. 케이스별 권장 사용법

| 이미지 유형 | 권장 모듈 | 이유 |
|---|---|---|
| 어두운 단색 배경 | strategy_a_fallback_ver2 | CLAHE_OTSU 전략 1~2 단계에서 처리 가능 |
| 밝은 흰색 배경 | strategy_b_rembg_ver2 | rembg가 밝은 배경에 강건 |
| 테이블 위 촬영 (노이즈 배경) | hybrid_pipeline_ver2 | A 실패 시 B 자동 폴백 |
| 배경-제품 색상 유사 | strategy_a_fallback_ver2 | Strategy 4 (TEXTURE_CONTRAST) |
| 스캔 이미지 (광반사) | strategy_a_fallback_ver2 | BORDER_MODEL이 테두리 픽셀 기반으로 처리 |
| 투명/반투명 제품 | strategy_b_rembg_ver2 | transparent_mode=True 옵션 |
| 대량 배치 처리 | hybrid_pipeline_ver2 | 자동 라우팅으로 최적 전략 선택 |
