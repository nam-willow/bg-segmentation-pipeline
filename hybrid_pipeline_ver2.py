"""
hybrid_pipeline_ver2.py

[A + B 하이브리드 v2] 배경 분리 파이프라인
==========================================
v1 대비 핵심 개선사항:
    1. 이미지 사전 분류(pre-classify) → A/B 처리 순서 자동 결정
       - 밝은 배경: 코너 밝기 + 분산으로 판별
       - 어두운 배경: 바로 A방식 (빠름)
    2. A방식 best_result 보존 → B도 실패 시 A 결과 재활용
    3. A/B 좌표계 불일치 문제 해결:
       - A방식 내부 전처리(패딩) 후 cropped 반환 — 호출자는 cropped만 사용
       - B방식도 cropped만 반환 — 원본 좌표 혼용 없음
    4. B방식 신뢰도 추정값 활용 (v1은 B=1.0 고정)
    5. process_like_service() 추가 → img_preprocess_service.py와 동일 인터페이스

사용법:
    pipeline = HybridBackgroundSeparator()
    result   = pipeline.process("product.jpg")
    result   = pipeline.process_array(img_array)
    pipeline.process_directory("./input", "./output")

    # img_preprocess_service.py 호환 인터페이스
    cropped, origin_cropped = pipeline.process_like_service(input_path, origin_img)



배경이 단색(검은색)이 아닌케이스 (흰색, 노이즈배경, 빛번짐)

수정한 코드 2가지 버전
A. OPENCV 6가지 방식으로  높은 신뢰도 방식 채택
    -> 실패시 6개의 대안 있음

B. 딥러닝 모델 사용(다운사용가능) 
    -> rembg 라이브러리와 u2net 딥러닝 모델 활용 
    -> 배경 제거에 실패하면 대안 없음

a-b  이미지 모서리의 평균 색상값을 기준으로 (dark, bright, complex 를 나눠서 실행)
    -> dark: 	a -> b
    -> bright: 	b-> a
    -> complex:  	b-> a
    -> a 실패 시 b, b실패시 a 채택

사용하는 모델은 중국대학연구팀 학술논문 모델
이고 확인햇던 깃허브는 그 모델을 활용했던 코드

    

"""

import cv2
import numpy as np
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum, auto

from strategy_a_fallback_ver2 import (
    RobustBackgroundSeparator,
    SegmentationResult,
    StrategyType,
    save_result as save_result_a
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("HybridPipeline_v2")


# ---------------------------------------------------------------------------
# 결과 데이터
# ---------------------------------------------------------------------------

class PipelineStage(Enum):
    STAGE_A = auto()   # A방식으로 처리 완료
    STAGE_B = auto()   # B방식으로 처리 완료
    STAGE_A_FALLBACK = auto()  # B 실패 후 A 결과 재활용


@dataclass
class HybridResult:
    """하이브리드 파이프라인 처리 결과"""
    stage_used:       PipelineStage
    strategy_detail:  str
    cropped:          np.ndarray
    mask:             np.ndarray
    bbox:             Tuple[int, int, int, int]
    confidence_score: float
    elapsed_sec:      float
    warnings:         List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 이미지 사전 분류
# ---------------------------------------------------------------------------

class ImageClassifier:
    """
    이미지 배경 유형 사전 분류.
    A방식이 유리한지(어두운 배경) vs B방식이 유리한지(밝고 복잡한 배경) 판단.

    주의: 임계값은 경험적 수치이며 다양한 실제 이미지에서 추가 검증 필요.
    잘못된 분류는 불필요한 B방식 호출(느림) 또는 A방식 낭비로 이어질 수 있음.
    """

    # 코너 밝기가 이 이상이면 "밝은 배경"으로 분류
    BRIGHT_CORNER_THRESH = 140

    # 코너 밝기 분산이 이 이상이면 "복잡한 배경"으로 분류
    COMPLEX_STD_THRESH   = 35

    @classmethod
    def classify(cls, image: np.ndarray) -> str:
        """
        Returns:
            "dark"    : 어두운 배경 → A방식이 빠르고 정확
            "bright"  : 밝은 균등 배경 → A방식 corner_sample 전략으로 처리
            "complex" : 복잡/그라데이션 배경 → B방식 우선 시도
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        s    = max(20, int(min(h, w) * 0.07))

        corners = np.concatenate([
            gray[:s, :s].ravel(),
            gray[:s, -s:].ravel(),
            gray[-s:, :s].ravel(),
            gray[-s:, -s:].ravel()
        ])

        mean_val = float(np.mean(corners)) # 평균값
        std_val  = float(np.std(corners))  # 표준편차 모서리의 색이 얼마나 균일한가?

        logger.info(f"이미지 분류: 코너 밝기={mean_val:.1f}, std={std_val:.1f}")

        if mean_val < cls.BRIGHT_CORNER_THRESH and std_val < cls.COMPLEX_STD_THRESH:
            return "dark"
        
        if std_val >= cls.COMPLEX_STD_THRESH:
            return "complex"
        
        return "bright"


# ---------------------------------------------------------------------------
# 하이브리드 파이프라인 (v2)
# ---------------------------------------------------------------------------

class HybridBackgroundSeparator:
    """
    A (Fallback Chain v2) + B (rembg v2) 하이브리드 배경 분리기.

    v2 핵심 변경:
        - 이미지 타입 사전 분류로 처리 순서 최적화
        - A 실패 시 best_result 보존 → B도 실패하면 A 재활용
        - B 신뢰도 추정값 활용
    """

    # A방식 신뢰도 이 이상이면 즉시 채택
    A_CONFIDENCE_THRESHOLD = 0.85

    def __init__(
        self,
        use_rembg:       bool = True,
        model_path:      Optional[str] = None,
        min_object_area: int = 5000,
        a_threshold:     float = 0.85,
        transparent_mode: bool = False
    ):
        self.a_threshold = a_threshold
        self._separator_a = RobustBackgroundSeparator(min_object_area=min_object_area)
        self._separator_b = None

        if use_rembg:
            self._separator_b = self._init_rembg(model_path, transparent_mode)

    def _init_rembg(self, model_path: Optional[str], transparent_mode: bool):
        try:
            from strategy_b_rembg_ver2 import OfflineRembgSeparator
            sep = OfflineRembgSeparator(
                model_path=model_path,
                fallback_small=True,
                transparent_mode=transparent_mode
            )
            logger.info("✅ B방식(rembg v2) 초기화 성공")
            return sep
        except FileNotFoundError as e:
            logger.warning(f"⚠️ B방식 비활성: 모델 없음\n{e}")
        except ImportError as e:
            logger.warning(f"⚠️ B방식 비활성: 패키지 미설치 — {e}")
        except Exception as e:
            logger.warning(f"⚠️ B방식 비활성: 초기화 실패 — {e}")
        return None

    # ------------------------------------------------------------------
    # 공개 처리 메서드
    # ------------------------------------------------------------------

    def process(self, image_path: str) -> HybridResult:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"이미지 없음: {image_path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"이미지 읽기 실패: {image_path}")

        logger.info(f"처리 시작: {path.name}")
        return self._run(image)

    def process_array(self, image: np.ndarray) -> HybridResult:
        if image is None or image.size == 0:
            raise ValueError("빈 이미지 배열")
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"BGR 3채널 필요. shape={image.shape}")
        return self._run(image)

    def process_like_service(
        self,
        image_path: str,
        origin_img: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        img_preprocess_service.py의 black_background_trim 호환 인터페이스.

        Returns:
            (cropped, origin_cropped) — v1 서비스와 동일한 반환 형태.
            origin_img이 None이면 cropped을 두 번 반환.
        """
        result = self.process(image_path)

        if origin_img is not None:
            # bbox는 전처리(패딩) 이미지 기준이므로
            # origin_img는 패딩 전 이미지임 → bbox 직접 적용 불가.
            # 대신 cropped 이미지를 그대로 반환 (패딩 포함된 크롭 결과).
            # 원본 좌표계가 필요하면 process_array에 origin_img를 직접 전달 권장.
            logger.warning(
                "process_like_service: origin_img 좌표계와 result.bbox 좌표계가 다를 수 있음. "
                "전처리(패딩) 이미지 기준 bbox 반환."
            )

        return result.cropped, result.cropped

    def process_directory(
        self,
        input_dir:  str,
        output_dir: str,
        extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")
    ) -> List[dict]:
        in_path  = Path(input_dir)
        out_path = Path(output_dir)

        if not in_path.exists():
            raise FileNotFoundError(f"입력 폴더 없음: {input_dir}")

        image_files = [f for f in in_path.iterdir() if f.suffix.lower() in extensions]
        if not image_files:
            logger.warning(f"처리할 이미지 없음: {input_dir}")
            return []

        logger.info(f"배치 처리 시작: {len(image_files)}개")
        out_path.mkdir(parents=True, exist_ok=True)

        summary = []
        for i, f in enumerate(image_files, 1):
            logger.info(f"[{i}/{len(image_files)}] {f.name}")
            try:
                result = self.process(str(f))
                self._save(result, str(out_path), f.stem)
                summary.append({
                    "file":       f.name,
                    "status":     "success",
                    "stage":      result.stage_used.name,
                    "strategy":   result.strategy_detail,
                    "confidence": result.confidence_score,
                    "elapsed":    f"{result.elapsed_sec:.2f}s",
                    "warnings":   result.warnings
                })
            except Exception as e:
                logger.error(f"처리 실패: {f.name} — {e}")
                summary.append({"file": f.name, "status": "failed", "error": str(e)})

        success = sum(1 for s in summary if s["status"] == "success")
        logger.info(f"배치 완료: {success}/{len(image_files)} 성공")
        return summary

    # ------------------------------------------------------------------
    # 내부 처리 로직
    # ------------------------------------------------------------------

    def _run(self, image: np.ndarray) -> HybridResult:
        start     = time.perf_counter()
        img_type  = ImageClassifier.classify(image)
        logger.info(f"이미지 분류 결과: {img_type}")

        # complex 타입은 B방식 우선 (A 건너뜀 — 단, B 없으면 A로 진행) bool값
        skip_a_first = (img_type == "complex" and self._separator_b is not None)

        result_a_best: Optional[SegmentationResult] = None

        # ── 1단계: A방식 ────────────────────────────────────────────────
        if not skip_a_first:
            logger.info("1단계: A방식 (Fallback Chain v2)")
            try:
                result_a = self._separator_a.process_array(image)
                result_a_best = result_a   # B 실패 시 재활용

                if result_a.confidence_score >= self.a_threshold:
                    elapsed = time.perf_counter() - start
                    logger.info(
                        f"✅ A방식 채택 — 전략={result_a.strategy_used.name}, "
                        f"신뢰도={result_a.confidence_score:.3f}, 시간={elapsed:.2f}s"
                    )
                    return HybridResult(
                        stage_used       = PipelineStage.STAGE_A,
                        strategy_detail  = result_a.strategy_used.name,
                        cropped          = result_a.cropped,
                        mask             = result_a.mask,
                        bbox             = result_a.bbox,
                        confidence_score = result_a.confidence_score,
                        elapsed_sec      = elapsed,
                        warnings         = result_a.warnings
                    )
                else:
                    logger.info(
                        f"A방식 신뢰도 미달 ({result_a.confidence_score:.3f} < {self.a_threshold}) "
                        f"→ B방식 시도"
                    )
            except Exception as e:
                logger.warning(f"A방식 전체 실패: {e} → B방식 시도")

        # ── 2단계: B방식 ────────────────────────────────────────────────
        if self._separator_b is not None:
            logger.info("2단계: B방식 (rembg v2) — CPU 추론 중...")
            try:
                cropped_b, mask_b, conf_b = self._separator_b.remove_background(image)
                elapsed = time.perf_counter() - start

                contours, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    all_pts = np.concatenate(contours)
                    bbox_b  = cv2.boundingRect(all_pts)
                else:
                    ih, iw = image.shape[:2]
                    bbox_b = (0, 0, iw, ih)

                logger.info(f"✅ B방식 채택 — 신뢰도={conf_b:.3f}, 시간={elapsed:.2f}s")
                return HybridResult(
                    stage_used       = PipelineStage.STAGE_B,
                    strategy_detail  = "rembg_u2net_cpu_v2",
                    cropped          = cropped_b,
                    mask             = mask_b,
                    bbox             = bbox_b,
                    confidence_score = conf_b,
                    elapsed_sec      = elapsed,
                    warnings         = ["complex 배경 감지 → B방식 사용"] if skip_a_first else
                                       ["A방식 신뢰도 미달 → B방식 사용"]
                )

            except Exception as e:
                logger.error(f"B방식 실패: {e}")

        # ── A 실패 + B 실패 → A best_result 재활용 ─────────────────────
        if result_a_best is not None:
            elapsed = time.perf_counter() - start
            logger.warning(
                f"⚠️ B방식도 실패 — A best_result 재활용: "
                f"{result_a_best.strategy_used.name} (신뢰도={result_a_best.confidence_score:.3f})"
            )
            return HybridResult(
                stage_used       = PipelineStage.STAGE_A_FALLBACK,
                strategy_detail  = result_a_best.strategy_used.name,
                cropped          = result_a_best.cropped,
                mask             = result_a_best.mask,
                bbox             = result_a_best.bbox,
                confidence_score = result_a_best.confidence_score,
                elapsed_sec      = elapsed,
                warnings         = result_a_best.warnings + ["A+B 모두 기준 미달, A best_result 재활용"]
            )

        # complex 분류로 A 스킵 후 B 실패 → 지금부터 A 시도
        if skip_a_first:
            logger.info("B방식 실패 → A방식으로 재시도")
            try:
                result_a = self._separator_a.process_array(image)
                elapsed  = time.perf_counter() - start
                return HybridResult(
                    stage_used       = PipelineStage.STAGE_A_FALLBACK,
                    strategy_detail  = result_a.strategy_used.name,
                    cropped          = result_a.cropped,
                    mask             = result_a.mask,
                    bbox             = result_a.bbox,
                    confidence_score = result_a.confidence_score,
                    elapsed_sec      = elapsed,
                    warnings         = result_a.warnings + ["B방식 실패 후 A 재시도"]
                )
            except Exception as e:
                logger.error(f"A방식 재시도도 실패: {e}")

        raise ValueError(
            "A방식 + B방식 모두 실패.\n"
            "이미지 품질(해상도/노출/포맷) 또는 rembg 설치 여부를 확인하세요."
        )

    def _save(self, result: HybridResult, output_dir: str, stem: str) -> None:
        out = Path(output_dir) / stem
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f"{stem}_cropped.png"), result.cropped)
        cv2.imwrite(str(out / f"{stem}_mask.png"),    result.mask)
        logger.info(
            f"저장: {stem} | 단계={result.stage_used.name} | "
            f"전략={result.strategy_detail} | "
            f"신뢰도={result.confidence_score:.3f} | 시간={result.elapsed_sec:.2f}s"
        )


# ---------------------------------------------------------------------------
# 실행 엔트리포인트
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ── 입력/출력 경로 설정 ──────────────────────────────────────────────
    INPUT_PATH       = r"C:\workspace\box\input\yellow_white.png"               # 단일 이미지 (예: r"C:\images\product.jpg")
    INPUT_DIR        = r"C:\workspace\box\input"               # 폴더 배치 처리 (예: r"C:\images\input")
    OUTPUT_DIR       = r"C:\workspace\box\output\hybrid_v2\20260428"  # 결과 저장 폴더 (예: r"C:\images\output")
    USE_REMBG        = True              # False면 A방식만 사용
    MODEL_PATH       = None             # u2net.onnx 경로 (None이면 기본)
    TRANSPARENT_MODE = False            # 반투명 제품이면 True
    # ────────────────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("  하이브리드 배경 분리 파이프라인 v2")
    print(f"  B방식(rembg): {'활성' if USE_REMBG else '비활성'}")
    print("=" * 60)

    pipeline = HybridBackgroundSeparator(
        use_rembg        = USE_REMBG,
        model_path       = MODEL_PATH,
        transparent_mode = TRANSPARENT_MODE,
    )

    # ── 단일 파일 처리 ──────────────────────────────────────────────────
    if INPUT_PATH:
        try:
            result = pipeline.process(INPUT_PATH)
            pipeline._save(result, OUTPUT_DIR, Path(INPUT_PATH).stem)

            print(f"\n✅ 완료")
            print(f"  단계      : {result.stage_used.name}")
            print(f"  전략      : {result.strategy_detail}")
            print(f"  신뢰도    : {result.confidence_score:.3f}")
            print(f"  처리 시간 : {result.elapsed_sec:.2f}초")
            print(f"  bbox      : {result.bbox}")
            print(f"  저장 위치 : {OUTPUT_DIR}/")
            if result.warnings:
                print(f"  ⚠️  경고   : {result.warnings}")
        except Exception as e:
            print(f"\n❌ 실패: {e}")

    # ── 폴더 배치 처리 ──────────────────────────────────────────────────
    elif INPUT_DIR:
        summary = pipeline.process_directory(INPUT_DIR, OUTPUT_DIR)

        print(f"\n{'=' * 60}")
        print("  배치 처리 결과 요약")
        print(f"{'=' * 60}")
        for s in summary:
            if s["status"] == "success":
                print(
                    f"  ✅ {s['file']:<30} | "
                    f"단계={s['stage']:<14} | "
                    f"신뢰도={s['confidence']:.3f} | "
                    f"시간={s['elapsed']}"
                )
            else:
                print(f"  ❌ {s['file']:<30} | 오류={s.get('error', '알 수 없음')}")

    else:
        print("\n⚠️  INPUT_PATH 또는 INPUT_DIR을 설정하세요.")
        print('  예) INPUT_PATH = r"C:\\images\\product.jpg"')
        print('  예) INPUT_DIR  = r"C:\\images\\input"')
