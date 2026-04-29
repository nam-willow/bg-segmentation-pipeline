"""
strategy_b_rembg_ver2.py

[B방식 v2] rembg 딥러닝 기반 배경 분리 — GPU 없음 / 인터넷 없음 환경
https://github.com/danielgatis/rembg

====================================================================
v1 대비 핵심 개선사항:
    1. 세션 인스턴스 캐싱 → 배치 처리 시 매 호출마다 재로드 방지
    2. 알파 채널 분석 기반 신뢰도 추정 (반투명 제품 판별)
    3. alpha_threshold 자동 탐색 (고정값 128 → 분포 기반 선택)
    4. u2netp(경량 모델) 자동 폴백 지원
    5. 모델 로드 실패 시 상세 원인 분류
    6. 후처리: 반투명 영역 보존 옵션 추가 (transparent_mode)
"""
from datetime import datetime
import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("StrategyB_v2")


# ---------------------------------------------------------------------------
# 오프라인 rembg 분리기 (v2)
# ---------------------------------------------------------------------------

class OfflineRembgSeparator:
    """
    GPU 없음 + 인터넷 없음 환경에서 rembg 배경 분리 (v2).

    Usage:
        sep = OfflineRembgSeparator()
        sep = OfflineRembgSeparator(model_path="./u2net.onnx", fallback_small=True)

        cropped, mask, conf = sep.remove_background_from_file("product.jpg")
        cropped, mask, conf = sep.remove_background(img_array)

    Returns: (cropped BGR, binary mask, confidence 0~1)
    """

    DEFAULT_MODEL_PATH  = Path.home() / ".u2net" / "u2net.onnx"
    FALLBACK_MODEL_PATH = Path.home() / ".u2net" / "u2netp.onnx"   # 경량 모델
    MIN_MODEL_SIZE_MB   = 10   # u2netp는 약 40MB, u2net은 176MB

    def __init__(
        self,
        model_path:     Optional[str] = None,
        fallback_small: bool = True,
        transparent_mode: bool = False
    ):
        """
        Args:
            model_path:       u2net.onnx 경로. None이면 기본 경로 사용.
            fallback_small:   True면 u2net 없을 때 u2netp(소형) 시도.
            transparent_mode: True면 반투명 영역도 마스크에 포함 (낮은 알파도 보존).
        """
        self.transparent_mode = transparent_mode
        self._rembg_session   = None

        self._validate_environment()
        self.model_path = self._resolve_model(model_path, fallback_small)
        self._rembg_session = self._load_session()

    # ------------------------------------------------------------------
    # 초기화
    # ------------------------------------------------------------------

    def _validate_environment(self) -> None:
        logger.info("_validate_environment | 필수 패키지 점검")
        missing = []
        for pkg, import_name in [("rembg", "rembg"), ("onnxruntime", "onnxruntime"), ("pillow", "PIL")]:
            try:
                __import__(import_name)
            except ImportError:
                missing.append(pkg)

        if missing:
            raise ImportError(
                f"필수 패키지 미설치: {', '.join(missing)}\n"
                "오프라인 설치: pip install --no-index --find-links=./offline_packages "
                + " ".join(missing)
            )

    def _resolve_model(self, model_path: Optional[str], fallback_small: bool) -> Path:
        """
        모델 파일 경로 결정 로직:
        1. 명시된 경로 → 2. u2net 기본 경로 → 3. u2netp 폴백
        """
        logger.info("_resolve_model | 모델 파일 탐색")
        candidates = []

        if model_path:
            candidates.append(Path(model_path))

        candidates.append(self.DEFAULT_MODEL_PATH)

        if fallback_small:
            candidates.append(self.FALLBACK_MODEL_PATH)

        for p in candidates:
            if not p.exists():
                continue
            size_mb = p.stat().st_size / (1024 * 1024)
            if size_mb < self.MIN_MODEL_SIZE_MB:
                # logger.warning(f"모델 파일 크기 이상({size_mb:.1f}MB): {p} — 스킵")
                continue
            # logger.info(f"모델 사용: {p} ({size_mb:.1f}MB)")
            return p

        searched = "\n  ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"\n[모델 파일 없음] 아래 경로를 모두 확인했으나 유효한 파일 없음:\n  {searched}\n\n"
            "인터넷 되는 PC에서 실행 후 .onnx 파일 복사:\n"
            "  python -c \"from rembg import remove; import numpy as np; "
            "remove(np.zeros((10,10,3), dtype=np.uint8))\"\n"
            "  모델 위치: ~/.u2net/u2net.onnx"
        )

    def _load_session(self):
        """rembg 세션 로드 (인스턴스 캐싱 — 배치 처리 시 1회만 로드)"""
        from rembg import new_session
        logger.info("_load_session | rembg 세션 로드")

        model_name = "u2net" if "u2net.onnx" in self.model_path.name else "u2netp"
        # logger.info(f"rembg 세션 로딩 중: model={model_name} (최초 1회, 수 초 소요)")

        session = new_session(
            model_name=model_name,
            providers=["CPUExecutionProvider"]
        )
        # logger.info("rembg 세션 로드 완료")
        return session

    # ------------------------------------------------------------------
    # 배경 분리 퍼블릭 메서드
    # ------------------------------------------------------------------

    def remove_background_from_file(
        self,
        image_path:       str,
        post_process:     bool = True
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        파일 경로로 배경 분리.

        Returns:
            (크롭된 BGR 이미지, 이진 마스크, 신뢰도 0~1)
        """
        logger.info("remove_background_from_file | 파일 경로로 배경 분리")

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"이미지 없음: {image_path}")
        if path.stat().st_size == 0:
            raise ValueError(f"빈 파일: {image_path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"이미지 읽기 실패: {image_path}")

        # logger.info(f"파일 처리: {path.name}, shape={image.shape}")
        return self.remove_background(image, post_process=post_process)

    def remove_background(
        self,
        image:        np.ndarray,
        post_process: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        numpy array로 배경 분리.

        v2 개선:
            - alpha 분포 기반 임계값 자동 탐색
            - 신뢰도 추정 반환
            - transparent_mode: 반투명 영역도 포함

        Returns:
            (크롭된 BGR 이미지, 이진 마스크, 신뢰도 0~1)
        """
        logger.info("remove_background | 이미지 배열로 배경 분리")

        if image is None or image.size == 0:
            raise ValueError("빈 이미지 배열")
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"BGR 3채널 필요. shape={image.shape}")

        from PIL import Image as PILImage
        from rembg import remove

        pil_image  = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # 실제 라이브러리 사용하는 로직
        try:
            output_pil = remove(pil_image, session=self._rembg_session)
        except Exception as e:
            logger.error(f"rembg 추론 실패: {e}")
            raise RuntimeError(f"배경 제거 실패: {e}") from e

        output_arr    = np.array(output_pil)          # (H, W, 4) RGBA
        alpha_channel = output_arr[:, :, 3]

        # 신뢰도 추정: 알파 분포 분석
        confidence = self._estimate_confidence(alpha_channel)
        # logger.info(f"추론 완료 — 신뢰도 추정: {confidence:.3f}")

        # 이진화 임계값 자동 탐색
        threshold = self._auto_threshold(alpha_channel)
        _, mask   = cv2.threshold(alpha_channel, threshold, 255, cv2.THRESH_BINARY)
        # logger.info(f"마스크 임계값: {threshold} | 객체 픽셀: {int(np.count_nonzero(mask))}px")

        if post_process:
            mask = self._post_process_mask(mask)

        cropped, bbox = self._crop_by_mask(image, mask)
        # logger.info(f"완료 — bbox={bbox}, 크롭shape={cropped.shape}")

        return cropped, mask, confidence

    # ------------------------------------------------------------------
    # 내부 처리
    # ------------------------------------------------------------------

    def _auto_threshold(self, alpha: np.ndarray) -> int:
        """
        알파 채널 분포 기반 이진화 임계값 자동 탐색.

        - transparent_mode=False: Otsu로 최적 이진화점 탐색
        - transparent_mode=True: 낮은 알파도 보존 (임계값 ↓)
        반투명 제품(유리병, 투명 포장재)은 transparent_mode=True 권장
        """

        logger.info("_auto_threshold | 알파 분포 기반 임계값 자동 탐색")

        if self.transparent_mode:
            # 배경(알파=0)과 객체(알파>0) 경계: 낮은 값도 포함
            nz = alpha[alpha > 0]
            return int(max(10, np.percentile(nz, 10))) if len(nz) > 0 else 30

        # Otsu (일반 불투명 제품)
        _, mask_otsu = cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh       = int(cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
        # logger.info(f"Otsu 임계값: {thresh} | transparent_mode={self.transparent_mode}")
        return max(thresh, 10)   # 최소 10 보장

    def _estimate_confidence(self, alpha: np.ndarray) -> float:
        logger.info("_estimate_confidence | 알파 분포 기반 신뢰도 추정")
        """
        알파 채널 분포에서 분리 신뢰도 추정.

        이상적 분포: 배경은 완전 0, 전경은 완전 255 → 이분포 (bimodal)
        신뢰도 = 이분포 정도 측정:
            (0에 가까운 픽셀 비율 + 255에 가까운 픽셀 비율) / 전체
        중간값(64~192)이 많으면 경계가 불명확 → 신뢰도 낮음
        """
        total       = alpha.size
        near_zero   = int(np.sum(alpha < 30))
        near_full   = int(np.sum(alpha > 225))
        ambiguous   = total - near_zero - near_full

        bimodal_ratio = (near_zero + near_full) / max(total, 1)
        confidence    = float(np.clip(bimodal_ratio, 0.0, 1.0))

        # logger.info(
        #     f"알파 분포: 배경={near_zero}, 전경={near_full}, "
        #     f"모호={ambiguous} → 신뢰도={confidence:.3f}"
        # )
        return round(confidence, 3)

    def _post_process_mask(self, mask: np.ndarray) -> np.ndarray:
        """마스크 후처리: 경계 계단 현상, 내부 구멍 제거"""

        logger.info("_post_process_mask | 마스크 후처리 (경계 개선, 구멍 제거)")

        h, w   = mask.shape[:2]
        ksize  = max(5, min(int(max(h, w) * 0.012), 31))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

        # 내부 구멍 채우기 (contour 기반)
        result     = mask.copy()
        cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            for i, h in enumerate(hier[0]):
                if h[3] >= 0:
                    cv2.drawContours(result, cnts, i, 255, cv2.FILLED)
        return result

    def _crop_by_mask(
        self,
        image: np.ndarray,
        mask:  np.ndarray,
        pad:   int = 10
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        logger.info("_crop_by_mask | 마스크 기반 이미지 크롭")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("마스크에서 유효한 객체 없음")

        all_pts    = np.concatenate(contours)
        x, y, w, h = cv2.boundingRect(all_pts)

        ih, iw = image.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(iw, x + w + pad)
        y2 = min(ih, y + h + pad)

        return image[y1:y2, x1:x2].copy(), (x1, y1, x2 - x1, y2 - y1)


# ---------------------------------------------------------------------------
# 결과 저장
# ---------------------------------------------------------------------------

def save_result(
    cropped:    np.ndarray,
    mask:       np.ndarray,
    output_dir: str,
    stem:       str,
    save_mask:  bool = True
) -> None:
    logger.info("save_result | 결과 저장")
    out = Path(output_dir) / stem
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{stem}_cropped.png"), cropped)
    if save_mask:
        cv2.imwrite(str(out / f"{stem}_mask.png"), mask)
    # logger.info(f"저장: {stem} | 크롭={cropped.shape}")


# ---------------------------------------------------------------------------
# 환경 점검 유틸리티
# ---------------------------------------------------------------------------

def check_installation() -> dict:
    logger.info("check_installation | 패키지 및 모델 파일 점검")
    results = {}
    for pkg in ["rembg", "onnxruntime", "cv2", "PIL"]:
        try:
            __import__(pkg)
            results[pkg] = "✅ 설치됨"
        except ImportError:
            results[pkg] = "❌ 미설치"

    for label, path in [
        ("u2net.onnx",  OfflineRembgSeparator.DEFAULT_MODEL_PATH),
        ("u2netp.onnx", OfflineRembgSeparator.FALLBACK_MODEL_PATH),
    ]:
        if path.exists():
            mb = path.stat().st_size / (1024 * 1024)
            results[label] = f"✅ 존재 ({mb:.1f}MB)"
        else:
            results[label] = f"❌ 없음 ({path})"

    return results


# ---------------------------------------------------------------------------
# 실행 엔트리포인트
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    start = datetime.now()
    import sys

    # ── 입력/출력 경로 설정 ──────────────────────────────────────────────
    INPUT_PATH = r"C:\workspace\box\input\yellow_white.png"          # 처리할 이미지 파일 경로 (예: r"C:\images\product.jpg")
    OUTPUT_DIR = r"C:\workspace\box\output\strategy_b_rembg\20260428"  # 결과 저장 디렉토리 (예: r"C:\output\")
    MODEL_PATH       = None         # None이면 기본 경로 사용
    FALLBACK_SMALL   = True         # u2netp 폴백 허용 여부
    TRANSPARENT_MODE = False        # 반투명 제품이면 True
    # ────────────────────────────────────────────────────────────────────

    print("\n" + "=" * 55)
    print("  [B방식 v2] rembg 오프라인 배경 분리 — 환경 점검")
    print("=" * 55)

    status = check_installation()
    for item, state in status.items():
        print(f"  {item:<20}: {state}")

    if not INPUT_PATH:
        print("\n⚠️  INPUT_PATH를 설정하세요.")
        print('  예) INPUT_PATH = r"C:\\images\\product.jpg"')
        sys.exit(0)

    print(f"\n파일 처리 시작: {INPUT_PATH}")

    try:
        sep = OfflineRembgSeparator(
            model_path     = MODEL_PATH,
            fallback_small = FALLBACK_SMALL,
            transparent_mode = TRANSPARENT_MODE
        )
        cropped, mask, confidence = sep.remove_background_from_file(INPUT_PATH)
        save_result(cropped, mask, output_dir=OUTPUT_DIR, stem=Path(INPUT_PATH).stem)

        print(f"\n✅ 완료")
        print(f"  신뢰도  : {confidence:.3f}")
        print(f"  크롭 크기: {cropped.shape}")
        print(f"  저장 위치: {OUTPUT_DIR}/{Path(INPUT_PATH).stem}")

    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as e:
        print(f"\n❌ 오류: {e}")
        sys.exit(1)
    
    end = datetime.now()
    duration = end - start
    print("시작:", start)
    print("종료:", end)
    print("소요시간:", duration)
