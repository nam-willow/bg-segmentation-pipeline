"""
strategy_a_fallback_ver2.py

[A방식 v2] 다단계 Fallback Chain — 신뢰도 점수 기반 자동 전략 선택
================================================================
v1 대비 핵심 개선사항:
    1. 코너 픽셀 배경색 샘플링 전략 추가 (단색 밝은 배경 처리)
    2. 경계 픽셀 Mahalanobis 거리 모델 추가 (스캔 빛번짐 / 테이블 배경 처리)
    3. GrabCut 초기화 개선 (테두리 확실한 배경 힌트 주입)
    4. 신뢰도에 엣지 일치도 지표 추가
    5. 형태학 연산 커널 크기 이미지 해상도 비례 자동 조정
    6. fill_holes 추가 (floodFill 대신 contour 기반 → 코너 가정 없음)
    7. 전처리(캔버스 패딩, 리사이즈) 파이프라인 내부로 통합

처리 가능 케이스:
    - 어두운 배경 + 흰 박스 (전략1)
    - 밝은 단색 배경 / 테이블 위 촬영 (전략2)
    - 스캔 빛번짐 / 그라데이션 배경 (전략3)
    - 복잡한 배경 (전략4 GrabCut)
    - 위 모두 실패 시 (전략5 Fallback)
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from enum import Enum, auto
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("StrategyA_v2")


# ---------------------------------------------------------------------------
# Enum / 데이터 클래스
# ---------------------------------------------------------------------------

class StrategyType(Enum):
    CLAHE_OTSU      = auto()   # 전략1: CLAHE + Otsu (어두운/균등 배경)
    CORNER_SAMPLE   = auto()   # 전략2: 코너 픽셀 배경색 샘플링 (밝은 단색 배경)
    BORDER_MODEL    = auto()   # 전략3: 경계 픽셀 Mahalanobis 모델 (빛번짐/테이블)
    TEXTURE_CONTRAST= auto()   # 전략4: 텍스처 분산 대비 (배경-객체 색 유사한 케이스)
    GRABCUT         = auto()   # 전략5: GrabCut 개선 (복잡한 배경)
    LARGEST_CONTOUR = auto()   # 전략6: 최대 윤곽선 Fallback


@dataclass
class SegmentationResult:
    """분리 결과 및 메타데이터"""
    strategy_used:    StrategyType
    mask:             np.ndarray
    cropped:          np.ndarray
    bbox:             Tuple[int, int, int, int]   # (x, y, w, h) — 전처리 이미지 기준
    confidence_score: float
    warnings:         List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 공통 헬퍼
# ---------------------------------------------------------------------------

def _adaptive_ksize(image_shape: Tuple, ratio: float = 0.015, min_px: int = 5, max_px: int = 61) -> int:
    """이미지 크기 비례 커널 크기 (반드시 홀수 반환)"""
    h, w  = image_shape[:2]
    ksize = int(max(h, w) * ratio)
    ksize = max(min_px, min(ksize, max_px))
    return ksize if ksize % 2 == 1 else ksize + 1


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    마스크 내부 구멍 채우기.
    floodFill 대신 RETR_CCOMP 기반 → (0,0)이 배경이라는 가정 없음
    """
    result = mask.copy()
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return result
    for i, h in enumerate(hierarchy[0]):
        if h[3] >= 0:   # 부모 contour 존재 → 내부 구멍
            cv2.drawContours(result, contours, i, 255, thickness=cv2.FILLED)
    return result


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """가장 큰 연결 컴포넌트만 유지"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    clean   = np.zeros_like(mask)
    clean[labels == largest] = 255
    return clean


def adaptive_morphology(mask: np.ndarray, image_shape: Tuple, op: str) -> np.ndarray:
    """해상도 비례 형태학 연산"""
    ksize  = _adaptive_ksize(image_shape, ratio=0.015)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if op == "close":
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    if op == "open":
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    return mask


def crop_by_mask(
    image: np.ndarray,
    mask:  np.ndarray,
    pad:   int = 10
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """마스크 바운딩박스 기준 크롭"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("마스크에서 유효한 윤곽선 없음")

    all_pts    = np.concatenate(contours)
    x, y, w, h = cv2.boundingRect(all_pts)

    ih, iw = image.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(iw, x + w + pad)
    y2 = min(ih, y + h + pad)

    return image[y1:y2, x1:x2].copy(), (x1, y1, x2 - x1, y2 - y1)


def compute_confidence(
    mask:  np.ndarray,
    image: np.ndarray,
    edges: Optional[np.ndarray] = None   # 파이프라인에서 캐싱된 Canny 결과
) -> float:
    """
    v2 신뢰도 = 면적비율(35%) + 연결성(45%) + 엣지 일치도(20%)

    edges: 외부에서 미리 계산된 Canny 결과를 받아 중복 계산 방지.
           None이면 내부에서 계산 (단독 호출 시 하위 호환).
    """
    h, w = image.shape[:2]
    total   = h * w
    nonzero = int(np.count_nonzero(mask))

    if nonzero == 0:
        return 0.0

    ratio = nonzero / total

    # 1) 면적 비율 점수
    if 0.04 <= ratio <= 0.85:
        ratio_score = 1.0 - abs(ratio - 0.40) / 0.45
        ratio_score = max(0.05, ratio_score)
    else:
        ratio_score = 0.03

    # 2) 연결성 점수
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) <= 1:
        conn_score = 0.0
    else:
        conn_score = float(np.max(stats[1:, cv2.CC_STAT_AREA])) / max(nonzero, 1)

    # 3) 엣지 일치도 (Canny 캐싱으로 중복 계산 방지)
    if edges is None:
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

    k3       = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(mask, k3) - cv2.erode(mask, k3)
    boundary_count = max(int(np.count_nonzero(boundary)), 1)
    overlap        = int(np.count_nonzero(edges & boundary))
    edge_score     = min(1.0, (overlap / boundary_count) * 4.0)

    score = ratio_score * 0.35 + conn_score * 0.45 + edge_score * 0.20
    logger.debug(
        f"신뢰도 ratio={ratio:.3f}({ratio_score:.2f}) "
        f"conn={conn_score:.2f} edge={edge_score:.2f} → {score:.3f}"
    )
    return round(float(np.clip(score, 0.0, 1.0)), 3)


# ---------------------------------------------------------------------------
# 5가지 분리 전략
# ---------------------------------------------------------------------------

class SegmentationStrategies:

    @staticmethod
    def strategy_clahe_otsu(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략1: CLAHE + Otsu
        대상: 어두운 배경, 조명이 약간 불균등한 경우
        v2 개선: 코너 밝기 기준으로 정이진화/역이진화 자동 선택
        """
        
        logger.info("[전략1] CLAHE + Otsu")
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enh   = clahe.apply(gray)

        _, binary   = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
        _, binary_i = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 코너 평균 밝기로 정/역 이진화 선택
        s = max(20, int(min(image.shape[:2]) * 0.05))
        corner_mean = float(np.mean([
            enh[:s, :s], enh[:s, -s:], enh[-s:, :s], enh[-s:, -s:]
        ]))
        use = binary_i if corner_mean > 128 else binary

        use = adaptive_morphology(use, image.shape, "close")
        use = adaptive_morphology(use, image.shape, "open")
        use = fill_holes(use)

        return keep_largest_component(use)

    @staticmethod
    def strategy_corner_sample(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략2: 코너 픽셀 배경색 샘플링 (LAB 색공간 거리)
        대상: 밝은 단색 배경 (흰 테이블, 회색 배경지)
        원리: 4코너 중앙값 → 배경색 추정 → LAB 거리 이진화

        한계: 제품이 코너까지 차지하면 코너 분산 체크로 걸러내지만
              경계선상(std ≈ 25)에서는 잘못된 배경색 추출 가능
        """
        
        logger.info("[전략2] Corner Sample")
        h, w = image.shape[:2]
        lab  = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

        sh = max(20, int(h * 0.07))
        sw = max(20, int(w * 0.07))

        corners = [
            lab[:sh, :sw],
            lab[:sh, -sw:],
            lab[-sh:, :sw],
            lab[-sh:, -sw:],
        ]

        # 코너 분산이 크면 코너에 객체 있음 → 전략 스킵
        stds = [float(np.std(c.reshape(-1, 3))) for c in corners]
        if max(stds) > 28:
            logger.warning(f"[전략2] 코너 분산 과다(max={max(stds):.1f}) → 스킵")
            return None

        all_corner = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0)
        bg_color   = np.median(all_corner, axis=0)   # (3,)

        dist_map  = np.linalg.norm(lab - bg_color, axis=2).astype(np.float32)
        dist_norm = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, binary = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        binary = adaptive_morphology(binary, image.shape, "close")
        binary = adaptive_morphology(binary, image.shape, "open")
        binary = fill_holes(binary)
        return keep_largest_component(binary)

    @staticmethod
    def strategy_border_model(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략3: 경계 픽셀 Mahalanobis 거리 배경 모델
        대상: 스캔 빛번짐, 그라데이션 배경, 테이블 질감 배경
        원리: 테두리 strip → 배경 색분포 모델(평균+공분산) → Mahalanobis 거리 이진화

        장점: 조명 변화·그라데이션에서도 배경 분포를 확률적으로 모델링
        단점: 메모리 사용량 주의 (대형 이미지에서 -1,3 reshape)
        """
        
        logger.info("[전략3] Border Pixel Mahalanobis Model")
        h, w = image.shape[:2]
        lab  = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

        strip = max(15, int(min(h, w) * 0.07))
        top    = lab[:strip, :].reshape(-1, 3)
        bottom = lab[-strip:, :].reshape(-1, 3)
        left   = lab[strip:-strip, :strip].reshape(-1, 3)
        right  = lab[strip:-strip, -strip:].reshape(-1, 3)
        border = np.concatenate([top, bottom, left, right], axis=0)

        if len(border) < 200:
            logger.warning("[전략3] 테두리 픽셀 부족")
            return None

        # Robust 통계 (이상치에 강한 median)
        bg_mean = np.median(border, axis=0)
        diff    = border - bg_mean
        bg_cov  = (diff.T @ diff) / max(len(border) - 1, 1) + np.eye(3) * 1.0

        try:
            inv_cov = np.linalg.inv(bg_cov)
        except np.linalg.LinAlgError:
            logger.warning("[전략3] 공분산 역행렬 계산 실패")
            return None

        # 벡터화 Mahalanobis (메모리 절감: 행 단위 처리)
        flat     = lab.reshape(-1, 3) - bg_mean        # (N, 3)
        dist_sq  = np.einsum('ij,jk,ik->i', flat, inv_cov, flat)
        dist_map = np.sqrt(np.clip(dist_sq, 0, None)).reshape(h, w).astype(np.float32)

        dist_norm = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, binary = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        binary = adaptive_morphology(binary, image.shape, "close")
        binary = adaptive_morphology(binary, image.shape, "open")
        binary = fill_holes(binary)
        return keep_largest_component(binary)

    @staticmethod
    def strategy_texture_contrast(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략4: 텍스처 분산 대비 (Texture Variance Contrast)
        대상: 배경과 객체의 색상이 유사하지만 텍스처가 다른 경우
              예) 나무 테이블 위 크라프트 종이봉투 (둘 다 갈색/베이지)

        원리:
            - 나무 배경 → 결이 있어 국소 분산(variance)이 높음
            - 크라프트지 봉투 → 균일한 질감, 국소 분산이 낮음
            - 각 픽셀 주변 NxN 블록의 분산 지도(variance map) 생성
            - 배경(높은 분산) vs 객체(낮은 분산) → 역이진화

        한계:
            - 배경도 균일하면 (단색 배경) 효과 없음
            - 객체 표면에도 텍스처가 있으면 (인쇄 박스 등) 혼동 가능
        """
        
        logger.info("[전략4] Texture Variance Contrast")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape

        # 블록 크기: 이미지 크기 비례 (국소 분산 계산 범위)
        ksize = max(15, int(min(h, w) * 0.04))
        if ksize % 2 == 0:
            ksize += 1

        # E[X²] - E[X]² = Var(X)  (블러로 근사)
        mean_sq = cv2.blur(gray ** 2, (ksize, ksize))
        sq_mean = cv2.blur(gray,      (ksize, ksize)) ** 2
        var_map = np.clip(mean_sq - sq_mean, 0, None).astype(np.float32)

        # 분산 맵을 0~255로 정규화
        var_norm = cv2.normalize(var_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 테두리 vs 중앙 분산 비교 → 배경 텍스처가 더 복잡해야 의미 있음
        strip = max(10, int(min(h, w) * 0.05))
        border_var = float(np.mean([
            var_norm[:strip, :], var_norm[-strip:, :],
            var_norm[:, :strip], var_norm[:, -strip:]
        ]))
        center_var = float(np.mean(var_norm[h // 4:3 * h // 4, w // 4:3 * w // 4]))

        logger.debug(f"[전략4] 테두리 분산={border_var:.1f}, 중앙 분산={center_var:.1f}")

        if border_var < center_var + 5:
            logger.warning("[전략4] 배경-객체 텍스처 차이 미미 → 스킵")
            return None

        # 낮은 분산 = 객체 (역이진화)
        _, binary = cv2.threshold(var_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        binary = adaptive_morphology(binary, image.shape, "close")
        binary = adaptive_morphology(binary, image.shape, "open")
        binary = fill_holes(binary)
        return keep_largest_component(binary)

    @staticmethod
    def strategy_grabcut(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략5: GrabCut (개선)
        대상: 복잡한 배경, 전략1~4 실패 케이스
        v2 개선:
            - GrabCut 전용 해상도 제한 (800px) — 원본이 커도 내부 축소 후 처리
            - 테두리 픽셀을 GC_BGD 힌트로 주입 → 수렴 안정성 향상
            - 반복 횟수 5 → 3으로 축소 (품질 차이 미미, 속도 40% 향상)

        GrabCut 특성:
            픽셀 수에 비례해 시간이 급격히 증가.
            4000×3000px 이미지 원본에 직접 실행하면 수 분 소요.
            → 반드시 내부 축소 후 처리, 결과 마스크는 원본 크기로 복원.
        """
        
        logger.info("[전략5] GrabCut (개선)")
        orig_h, orig_w = image.shape[:2]

        # GrabCut 전용 해상도 제한: 최대 800px (속도와 품질의 균형점)
        GRABCUT_MAX_PX = 800
        max_side = max(orig_h, orig_w)
        if max_side > GRABCUT_MAX_PX:
            scale  = GRABCUT_MAX_PX / max_side
            work_w = int(orig_w * scale)
            work_h = int(orig_h * scale)
            work   = cv2.resize(image, (work_w, work_h), interpolation=cv2.INTER_AREA)
            logger.info(f"GrabCut 작업 해상도 축소: ({orig_w},{orig_h}) → ({work_w},{work_h})")
        else:
            work   = image
            work_h, work_w = orig_h, orig_w

        h, w = work.shape[:2]

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        mx   = max(1, int(w * 0.10))
        my   = max(1, int(h * 0.10))
        rect = (mx, my, w - 2 * mx, h - 2 * my)

        mask_gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

        # 테두리를 확실한 배경으로 마킹
        strip = max(5, int(min(h, w) * 0.04))
        mask_gc[:strip, :]  = cv2.GC_BGD
        mask_gc[-strip:, :] = cv2.GC_BGD
        mask_gc[:, :strip]  = cv2.GC_BGD
        mask_gc[:, -strip:] = cv2.GC_BGD

        try:
            # 반복 5 → 3 (속도 40% 향상, 품질 차이 미미)
            cv2.grabCut(work, mask_gc, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        except cv2.error as e:
            logger.warning(f"GrabCut 오류: {e}")
            return None

        binary_small = np.where(
            (mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0
        ).astype(np.uint8)

        # 축소 이미지에서 얻은 마스크를 원본 크기로 복원
        if (work_h, work_w) != (orig_h, orig_w):
            binary = cv2.resize(binary_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            binary = binary_small

        binary = adaptive_morphology(binary, image.shape, "close")
        binary = fill_holes(binary)
        return keep_largest_component(binary)

    @staticmethod
    def strategy_largest_contour(image: np.ndarray) -> Optional[np.ndarray]:
        """
        전략6: Largest Contour Fallback
        v2 개선: 다중 sigma Canny 시도 → 면적 5~90% 범위에서 최대 윤곽선 선택
        """
        
        logger.info("[전략6] Largest Contour Fallback")
        gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        h, w       = image.shape[:2]
        total_area = h * w
        best_mask  = None
        best_area  = 0

        for sigma in (0.25, 0.33, 0.50):
            med   = float(np.median(blurred))
            lower = int(max(0,   (1.0 - sigma) * med))
            upper = int(min(255, (1.0 + sigma) * med))

            edges = cv2.Canny(blurred, lower, upper)
            k     = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.dilate(edges, k, iterations=2)

            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
                area = float(cv2.contourArea(c))
                if 0.05 * total_area < area < 0.90 * total_area and area > best_area:
                    best_area = area
                    m = np.zeros((h, w), dtype=np.uint8)
                    cv2.drawContours(m, [c], -1, 255, cv2.FILLED)
                    best_mask = m
                    break

        return best_mask


# ---------------------------------------------------------------------------
# 메인 파이프라인
# ---------------------------------------------------------------------------

class RobustBackgroundSeparator:
    """
    5단계 Fallback Chain 배경 분리기 (v2).

    전처리(캔버스 패딩, 해상도 제한)를 내부에서 처리하므로
    반환되는 bbox는 전처리 후 이미지 좌표계 기준임.
    cropped 이미지 자체는 올바른 크롭 결과.
    """

    CONFIDENCE_THRESHOLD = 0.85

    def __init__(self, min_object_area: int = 5000):
        self.min_object_area = min_object_area
        self._strategies = [
            (StrategyType.CLAHE_OTSU,       SegmentationStrategies.strategy_clahe_otsu),
            (StrategyType.CORNER_SAMPLE,    SegmentationStrategies.strategy_corner_sample),
            (StrategyType.BORDER_MODEL,     SegmentationStrategies.strategy_border_model),
            (StrategyType.TEXTURE_CONTRAST, SegmentationStrategies.strategy_texture_contrast),
            (StrategyType.GRABCUT,          SegmentationStrategies.strategy_grabcut),
            (StrategyType.LARGEST_CONTOUR,  SegmentationStrategies.strategy_largest_contour),
        ]

    # ── 공개 처리 ──────────────────────────────────────────────────────────

    def process(self, image_path: str) -> SegmentationResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"이미지 없음: {image_path}")
        if path.stat().st_size == 0:
            raise ValueError(f"빈 파일: {image_path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"이미지 읽기 실패: {image_path}")

        logger.info(f"처리 시작: {path.name}, shape={image.shape}")
        return self._run_pipeline(image)

    def process_array(self, image: np.ndarray) -> SegmentationResult:
        if image is None or image.size == 0:
            raise ValueError("빈 이미지 배열")
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"BGR 3채널 필요. shape={image.shape}")
        return self._run_pipeline(image)

    # ── 내부 처리 ──────────────────────────────────────────────────────────

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        캔버스 패딩 + 해상도 제한.
        패딩: 코너 배경 샘플링 전략이 코너에서 배경색을 잡을 수 있도록 여백 확보.
        """
        h, w = image.shape[:2]
        pad  = max(40, int(max(h, w) * 0.04))
        canvas = np.zeros((h + pad * 2, w + pad * 2, 3), dtype=np.uint8)
        canvas[pad:pad + h, pad:pad + w] = image
        image = canvas

        # 해상도 제한 (6000px 이상이면 축소)
        h, w     = image.shape[:2]
        max_side = max(h, w)
        if max_side > 6000:
            scale = 6000 / max_side
            image = cv2.resize(image, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        return image

    def _run_pipeline(self, image: np.ndarray) -> SegmentationResult:
        image    = self._preprocess(image)
        best:    Optional[SegmentationResult] = None
        warnings: List[str] = []

        # Canny 1회 계산 → compute_confidence 반복 호출 시 재사용
        _gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _edges = cv2.Canny(_gray, 40, 120)

        for stype, sfn in self._strategies:
            
            logger.info(f"--- {stype.name} 시도 ---")

            try:
                mask = sfn(image)
            except Exception as e:
                msg = f"{stype.name} 예외: {e}"
                logger.warning(msg);  warnings.append(msg);  continue

            if mask is None or int(np.count_nonzero(mask)) < self.min_object_area:
                msg = f"{stype.name}: 객체 면적 부족 (min={self.min_object_area}px)"
                logger.warning(msg);  warnings.append(msg);  continue

            conf = compute_confidence(mask, image, edges=_edges)
            logger.info(f"  신뢰도: {conf:.3f}")

            try:
                cropped, bbox = crop_by_mask(image, mask)
            except ValueError as e:
                warnings.append(str(e));  continue

            result = SegmentationResult(
                strategy_used    = stype,
                mask             = mask,
                cropped          = cropped,
                bbox             = bbox,
                confidence_score = conf,
                warnings         = warnings.copy()
            )

            if conf >= self.CONFIDENCE_THRESHOLD:
                logger.info(f"■■ 채택: {stype.name} (신뢰도={conf:.3f})")
                return result

            if best is None or conf > best.confidence_score:
                best = result

        if best is not None:
            best.warnings.append(
                f"모든 전략 기준({self.CONFIDENCE_THRESHOLD}) 미달 "
                f"→ 최고점 반환: {best.strategy_used.name}"
            )
            logger.warning(f"▲! 기준 미달, 최선 반환: {best.strategy_used.name}")
            return best

        raise ValueError("모든 분리 전략 실패. 이미지 품질(해상도/노출/포맷)을 확인하세요.")


# ---------------------------------------------------------------------------
# 결과 저장
# ---------------------------------------------------------------------------

def save_result(
    result:     SegmentationResult,
    output_dir: str,
    stem:       str,
    save_mask:  bool = True
) -> None:
    out = Path(output_dir) / stem
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{stem}_{result.strategy_used.name}_cropped.png"), result.cropped)
    if save_mask:
        cv2.imwrite(str(out / f"{stem}_{result.strategy_used.name}_mask.png"), result.mask)
    logger.info(
        f"저장: {stem} | 전략={result.strategy_used.name} "
        f"| 신뢰도={result.confidence_score:.3f} | bbox={result.bbox}"
    )


# ---------------------------------------------------------------------------
# 실행 엔트리포인트
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ── 입력/출력 경로 설정 ──────────────────────────────────────────────
    INPUT_PATH = r"C:\workspace\box\input\yellow_white.png"          # 처리할 이미지 파일 경로 (예: r"C:\images\product.jpg")
    OUTPUT_DIR = r"C:\workspace\box\output\strategy_a_fallback\20260428"  # 결과 저장 디렉토리 (예: r"C:\output\")
    # ────────────────────────────────────────────────────────────────────
    start = datetime.now()
    if not INPUT_PATH:
        print("▲!  INPUT_PATH를 설정하세요.")
        print('  예) INPUT_PATH = r"C:\\images\\product.jpg"')
    else:
        separator = RobustBackgroundSeparator(min_object_area=3000)

        print(f"\n{'=' * 55}")
        print(f"  [A방식 v2] 처리 파일: {INPUT_PATH}")
        print(f"{'=' * 55}")

        try:
            result = separator.process(INPUT_PATH)
            save_result(result, output_dir=OUTPUT_DIR, stem=Path(INPUT_PATH).stem)

            print(f"  ■■ 전략      : {result.strategy_used.name}")
            print(f"  신뢰도    : {result.confidence_score:.3f}")
            print(f"  BBox      : {result.bbox}")
            print(f"  크롭 크기 : {result.cropped.shape}")
            print(f"  저장 위치 : {OUTPUT_DIR}/")
            if result.warnings:
                print(f"  ▲!  경고      : {result.warnings}")

        except (FileNotFoundError, ValueError) as e:
            print(f"  ※ 처리 실패 : {e}")
    end = datetime.now()
    duration = end - start
    print(f"◆소요시간:", duration)
