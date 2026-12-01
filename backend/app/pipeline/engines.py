"""
[이 파일이 하는 일]
PaddleOCR 모델들을 불러오고, 파이프라인이 쓰기 쉬운 함수 4개로 감싼다.
  detect_layout(page)     → 페이지 안의 블록 위치와 종류 (1단계)
  detect_text(crop)       → 블록 안의 글자 줄 위치 (2단계)
  recognize(lines, lang)  → 줄 이미지 → 글자 + confidence (2단계)
  table_structure(crop)   → 표의 행/열/병합 구조와 셀 위치 (2단계)

[왜 이렇게 나눴는지]
- 파이프라인 코드가 PaddleOCR 사용법을 직접 알면, 나중에 다른 OCR(Surya 등)로 바꿀 때 모든 파일을 고쳐야 한다.
  이 클래스만 같은 함수 이름으로 다시 만들면 나머지 코드는 그대로 쓸 수 있다.
- 테스트에서는 이 클래스 대신 "가짜 엔진"(tests/fakes.py)을 넣어, 모델 없이도 규칙을 빠르게 검사한다.

[모델 선택 이유] (이 PC: CPU i5-6500, GPU 사용 불가 기준으로 직접 측정)
- 레이아웃: PP-DocLayout_plus-L — S 모델은 제목·문단을 놓쳤고, plus-L 은 모두 찾았다 (페이지당 약 2초)
- 글자 검출: PP-OCRv5_mobile_det — 블록당 0.1초 수준으로 빠르다
- 글자 인식: korean_PP-OCRv5_mobile_rec(한국어+영어) / en_PP-OCRv5_mobile_rec(영어 전용). 둘 다 미리 불러 둔다
- 표 구조: SLANet_plus — 병합 셀(colspan/rowspan)까지 HTML 구조로 알려 준다
- PP-StructureV3 전체 파이프라인은 방향 보정·수식·도장 모델까지 한꺼번에 돌려서 이 CPU 로는 30초 안에 끝내기 어렵고,
  블록 순서를 자체적으로 정해 버려서 [규칙 1](우리가 1단계에서 번호를 정함)과 맞지 않아 모듈별로 나눠 쓴다.

용어
- bbox(bounding box): 블록을 감싸는 사각형 좌표 [x1, y1, x2, y2]. (x1,y1)=왼쪽 위, (x2,y2)=오른쪽 아래, 단위는 픽셀
"""
import os
import re
import logging

import numpy as np

# 언어 선택값 → 사용할 인식 모델. auto 는 두 모델을 모두 돌려 줄마다 점수가 높은 쪽을 고른다
LANGUAGES = ("auto", "ko", "en")

_HANGUL_RE = re.compile(r"[가-힣]")
# 한국어 모델만 한글을 읽은 줄에서 영어 결과를 고르려면 영어 점수가 이만큼 더 높아야 한다 (pick_language 참고)
HANGUL_ONLY_KO_MARGIN = 0.05
_LOGGER = logging.getLogger(__name__)


def pick_language(cands: dict[str, dict], ko_threshold: float) -> str:
    """
    auto 일 때 줄마다 어느 모델 결과를 쓸지 고른다.
    받는 값: {"ko": {"text", "confidence"}, "en": {...}} (언어 하나만 있어도 됨), 한국어 우선 기준 점수
    - 한국어 모델이 한글을 포함해 기준 점수 이상으로 읽었으면 한국어 결과를 쓴다.
      영어 모델은 한글을 아예 모르므로 "324원" 을 "324" 로 읽고도 점수를 더 높게(0.9999) 매긴다.
      점수만 비교하면 이렇게 한글이 조용히 사라진다.
    - 기준 점수 미만이어도 한국어 모델만 한글을 읽었으면, 영어 모델이 HANGUL_ONLY_KO_MARGIN 넘게 더 자신 있을 때만 영어를 쓴다.
      (실제 사례: 팩스 발주서 표 칸 "앵커볼트 SUS304" — 한국어 0.769, 영어 "GASE SUS304" 0.773 으로 0.005 차이에 한글이 사라졌다.
       영어 모델은 한글을 표현할 수 없으니, 점수가 비슷하면 한글을 읽은 쪽이 맞을 가능성이 높다)
    - 그 밖에는 더 자신 있는 쪽을 고른다. (한국어 줄을 영어 모델로 읽으면 엉터리 글자와 낮은 점수가 나와 걸러진다)
    """
    ko = cands.get("ko")
    ko_hangul = bool(ko and _HANGUL_RE.search(ko["text"] or ""))
    if ko_hangul and ko["confidence"] >= ko_threshold:
        return "ko"
    en = cands.get("en")
    if ko_hangul and en and not _HANGUL_RE.search(en["text"] or ""):
        return "en" if en["confidence"] >= ko["confidence"] + HANGUL_ONLY_KO_MARGIN else "ko"
    return max(cands, key=lambda lang: cands[lang]["confidence"])


def _reading_score(engines, image: np.ndarray, max_lines: int = 8) -> float:
    """이미지에서 긴 글줄 몇 개를 그대로(돌리지 않고) 읽어 본 글자 수 가중 평균 신뢰도. 글자가 없으면 0."""
    h, w = image.shape[:2]
    boxes = sorted(engines.detect_text(image), key=lambda b: -(b[2] - b[0]))[:max_lines]
    crops = [image[max(0, int(b[1])):min(h, int(round(b[3]))), max(0, int(b[0])):min(w, int(round(b[2])))] for b in boxes]
    crops = [c for c in crops if c.shape[0] >= 2 and c.shape[1] >= 2]
    if not crops:
        return 0.0
    recs = engines.recognize(crops, "auto")
    total = sum(len((r.get("text") or "").strip()) for r in recs)
    if total == 0:
        return 0.0
    return sum((r.get("confidence") or 0.0) * len((r.get("text") or "").strip()) for r in recs) / total


def rotation_reads_better(engines, original: np.ndarray, rotated: np.ndarray, margin: float = 0.05) -> bool:
    """
    방향 판별 모델이 페이지를 돌리라고 할 때, 돌린 쪽에서 글자가 실제로 더 잘 읽히는지 확인한다.
    (실제 사례: 똑바로 선 막대그래프 "연령대별 여가 활동 비율" 을 모델이 180° 뒤집힌 문서로 판단해 페이지가 거꾸로 돌아갔다.
     이 모델은 글자가 빽빽한 문서용이라, 글자가 적고 막대·축이 대부분인 그림은 위아래를 헷갈린다)
    원래 방향과 돌린 방향에서 긴 글줄 몇 개를 읽어, 돌린 쪽 신뢰도가 margin 넘게 높을 때만 돌린다.
    읽어 볼 글자가 양쪽 다 없으면 모델 판단을 따른다.
    """
    try:
        before, after = _reading_score(engines, original), _reading_score(engines, rotated)
    except Exception as exc:
        _LOGGER.warning("방향 확인용 글자 읽기에 실패해 모델 판단을 따릅니다: %s: %s", type(exc).__name__, exc)
        return True
    if before == 0.0 and after == 0.0:
        return True
    return after > before + margin


class PaddleEngines:
    """
    모든 OCR 모델을 한 번에 불러 들고 있는 객체.
    워커 프로세스가 시작할 때 딱 한 번 만들어서, 그 워커가 처리하는 모든 파일에 재사용한다.
    요청마다 새로 만들면 매번 모델 파일을 읽고 초기화하느라 십수 초씩 걸리기 때문.
    """

    def __init__(self, settings):
        if settings.PADDLE_DISABLE_MODEL_SOURCE_CHECK:
            # PaddleX 는 시작할 때마다 모델 다운로드 서버에 접속 확인을 한다. 이미 받은 모델만 쓰므로 건너뛴다
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        # import 를 함수 안에서 하는 이유: paddle 을 불러오는 것 자체가 몇 초 걸리고 메모리를 많이 써서,
        # 모델이 필요 없는 API 서버 프로세스나 가벼운 테스트에서는 불러오지 않기 위해서다
        from paddleocr import LayoutDetection, TableStructureRecognition, TextDetection, TextRecognition

        self.layout_model = LayoutDetection(model_name=settings.LAYOUT_MODEL, threshold=settings.LAYOUT_THRESHOLD)
        self.det_model = TextDetection(
            model_name=settings.TEXT_DET_MODEL,
            box_thresh=settings.TEXT_DET_BOX_THRESH,
            unclip_ratio=settings.TEXT_DET_UNCLIP_RATIO,
        )
        self.ko_threshold = settings.OCR_CONFIDENCE_THRESHOLD
        # 한국어/영어 모델을 둘 다 미리 불러 둔다. 요청이 왔을 때 불러오면 그 요청만 몇 초 더 느려지기 때문
        self.rec_models = {
            "ko": TextRecognition(model_name=settings.TEXT_REC_MODEL_KO),
            "en": TextRecognition(model_name=settings.TEXT_REC_MODEL_EN),
        }
        self.table_model = TableStructureRecognition(model_name=settings.TABLE_MODEL)
        # 페이지가 실제로 옆으로 저장된 경우를 위한 별도 방향 판별기다.
        # 선택 기능이므로 모델 파일/초기화에 문제가 있어도 기존 OCR 처리는 계속 가능하게 한다.
        try:
            from paddleocr import DocImgOrientationClassification

            self.orientation_model = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori")
        except Exception as exc:
            self.orientation_model = None
            _LOGGER.warning("문서 방향 판별 모델을 사용할 수 없어 자동 회전을 건너뜁니다: %s: %s", type(exc).__name__, exc)
        self._warm_up()

    def _warm_up(self):
        """
        작은 빈 이미지로 모든 모델을 한 번씩 돌려 본다.
        모델은 첫 번째 실행 때 내부 준비 작업을 해서 유난히 느리다. 그 시간을 첫 사용자 요청(30초 제한)이 아니라
        서버 시작 시간에 쓰기 위해서다.
        """
        blank = np.full((64, 256, 3), 255, dtype=np.uint8)
        self.detect_layout(blank)
        self.detect_text(blank)
        self.recognize([blank], "auto")
        self.table_structure(blank)
        if self.orientation_model is not None:
            self.correct_page_orientation(blank)

    def correct_page_orientation(self, page_rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        """90도 방향, 촬영 원근, 글줄 기울기를 보정한 RGB 페이지와 보정 내역을 반환."""
        from PIL import Image

        corrected = page_rgb
        info = {"right_angle_degrees": 0, "skew_degrees": 0.0, "perspective": False}

        if self.orientation_model is not None:
            try:
                results = self.orientation_model.predict(self._bgr(corrected), batch_size=1)
                if results:
                    result = results[0].json["res"]
                    angle = int(result["label_names"][0]) % 360
                    scores = result.get("scores", [])
                    confidence = float(scores[0]) if len(scores) else 0.0
                    if angle in (90, 180, 270) and confidence >= 0.85:
                        rotated = np.asarray(Image.fromarray(corrected).rotate(angle, expand=True, fillcolor=(255, 255, 255)).convert("RGB"))
                        if rotation_reads_better(self, corrected, rotated):
                            corrected = rotated
                            info["right_angle_degrees"] = angle
                        else:
                            info["rejected_right_angle_degrees"] = angle
            except Exception as exc:
                _LOGGER.warning("문서 방향 판별에 실패해 기울기 보정만 시도합니다: %s: %s", type(exc).__name__, exc)

        corrected, perspective = self._correct_perspective(corrected)
        info["perspective"] = perspective

        # 텍스트 검출 상자의 긴 변으로 글줄의 기울기를 추정한다. 여러 줄이 같은 각도를 가리킬 때만 회전한다.
        skew = self._estimate_text_skew(corrected)
        if skew is not None and abs(skew) >= 1.5:
            corrected = np.asarray(Image.fromarray(corrected).rotate(skew, expand=True, fillcolor=(255, 255, 255)).convert("RGB"))
            info["skew_degrees"] = round(skew, 2)
        return corrected, info

    def _estimate_text_skew(self, page_rgb: np.ndarray) -> float | None:
        """텍스트 검출 사각형들의 주된 기울기(보정 방향)를 추정한다."""
        try:
            results = self.det_model.predict(self._bgr(page_rgb), batch_size=1)
            polys = results[0].json["res"].get("dt_polys", []) if results else []
            angles = []
            for poly in polys:
                points = np.asarray(poly, dtype=float).reshape(-1, 2)
                if len(points) < 4:
                    continue
                edges = np.roll(points, -1, axis=0) - points
                lengths = np.linalg.norm(edges, axis=1)
                long_edge = int(np.argmax(lengths))
                if lengths[long_edge] < 24 or lengths[long_edge] / max(float(np.min(lengths)), 1.0) < 1.35:
                    continue
                dx, dy = edges[long_edge]
                # 이미지 좌표에서 아래쪽으로 기우는 줄은 양수이며 PIL 의 양수 회전으로 수평에 맞춘다.
                angle = float(np.degrees(np.arctan2(dy, dx)))
                angle = (angle + 90) % 180 - 90
                if abs(angle) <= 60:
                    angles.append(angle)
            if len(angles) < 3:
                return None
            median = float(np.median(angles))
            deviations = np.abs(np.asarray(angles) - median)
            inliers = [a for a, deviation in zip(angles, deviations) if deviation <= 6.0]
            if len(inliers) < max(3, int(len(angles) * 0.45)):
                return None
            estimate = float(np.median(inliers))
            # 너무 큰 값은 휘어진 글줄이나 다른 구조를 잡았을 가능성이 높아 자동 회전하지 않는다.
            return estimate if abs(estimate) <= 60 else None
        except Exception as exc:
            _LOGGER.warning("글줄 기울기 추정에 실패했습니다: %s: %s", type(exc).__name__, exc)
            return None

    @staticmethod
    def _correct_perspective(page_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
        """뚜렷하게 보이는 문서/화면의 사각 테두리가 있을 때만 사각형으로 펴 준다."""
        try:
            import cv2

            height, width = page_rgb.shape[:2]
            scale = min(1.0, 1000.0 / max(height, width))
            small = cv2.resize(page_rgb, None, fx=scale, fy=scale) if scale < 1 else page_rgb
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(gray, 35, 110)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            image_area = small.shape[0] * small.shape[1]
            quad = None
            for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
                area = cv2.contourArea(contour)
                if not image_area * 0.25 <= area <= image_area * 0.94:
                    continue
                approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(np.float32) / scale
                    break
            if quad is None:
                return page_rgb, False

            # 네 모서리를 좌상·우상·우하·좌하 순으로 정렬한다.
            sums, diffs = quad.sum(axis=1), np.diff(quad, axis=1).reshape(-1)
            src = np.array([
                quad[np.argmin(sums)], quad[np.argmin(diffs)],
                quad[np.argmax(sums)], quad[np.argmax(diffs)],
            ], dtype=np.float32)
            if len(np.unique(src, axis=0)) != 4:
                return page_rgb, False
            tl, tr, br, bl = src
            # 네 변이 모두 가로·세로 축과 거의 나란하면 이미 반듯한 사각형이다 (화면 캡처 속 창·카드 테두리 등).
            # 펼 원근이 없으니 보정하면 그 사각형 안쪽만 잘려 바깥 글자가 사라진다
            # (실제 사례: 브라우저 캡처에서 앱 화면 테두리만 남기고 탭·주소창 글자가 잘렸다)
            def _off_axis(a, b):
                deg = abs(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))) % 90
                return min(deg, 90 - deg)

            if max(_off_axis(tl, tr), _off_axis(tr, br), _off_axis(br, bl), _off_axis(bl, tl)) < 2.0:
                return page_rgb, False
            out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
            out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
            aspect = out_w / max(out_h, 1)
            if (out_w < 64 or out_h < 64 or out_w * out_h < width * height * 0.15
                    or out_w * out_h > width * height * 1.5 or not 0.35 <= aspect <= 2.8):
                return page_rgb, False
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
            matrix = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(page_rgb, matrix, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)
            return warped, True
        except Exception as exc:
            _LOGGER.warning("문서 원근 보정에 실패했습니다: %s: %s", type(exc).__name__, exc)
            return page_rgb, False

    @staticmethod
    def _bgr(image_rgb: np.ndarray) -> np.ndarray:
        """PaddleOCR 은 OpenCV 방식(BGR 색 순서)을 기대한다. 우리는 RGB 로 다루므로 순서를 뒤집어 넘긴다."""
        return np.ascontiguousarray(image_rgb[:, :, ::-1])

    def detect_layout(self, page_rgb: np.ndarray) -> list[dict]:
        """
        받는 값: 페이지 이미지 (RGB numpy 배열)
        돌려주는 값: [{"label": "text", "score": 0.93, "bbox": [x1, y1, x2, y2]}, ...]  (순서는 아직 의미 없음)
        """
        # layout_nms=True: 서로 크게 겹치는 중복 박스를 하나로 정리한다. 안 하면 같은 문단이 두 블록으로 잡혀 글자가 두 번 나온다
        res = self.layout_model.predict(self._bgr(page_rgb), batch_size=1, layout_nms=True)
        boxes = res[0].json["res"]["boxes"] if res else []
        return [{"label": b["label"], "score": float(b["score"]), "bbox": [float(v) for v in b["coordinate"]]} for b in boxes]

    def detect_text(self, crop_rgb: np.ndarray) -> list[list[float]]:
        """
        받는 값: 블록 crop 이미지
        돌려주는 값: 글자 줄 위치 목록 [[x1, y1, x2, y2], ...] (crop 기준 좌표)
        """
        boxes = []
        for poly in self.detect_text_polys(crop_rgb):
            p = np.asarray(poly, dtype=float)
            # 검출 결과는 기울어진 사각형(점 4개)이다. 문서는 대부분 수평이므로 감싸는 직사각형으로 바꿔 쓴다
            boxes.append([float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())])
        return boxes

    def detect_text_polys(self, crop_rgb: np.ndarray) -> list[list[list[float]]]:
        """
        받는 값: 블록 crop 이미지
        돌려주는 값: 글자 줄 사각형(점 4개, 시계 방향) 목록 [[[x, y] × 4], ...] (crop 기준 좌표)
        사진처럼 글줄이 기울어져 있을 때 줄을 바로 세워 읽고, 기울어진 방향으로 줄을 나누는 데 쓴다 (processors/common.ocr_lines)
        """
        res = self.det_model.predict(self._bgr(crop_rgb), batch_size=1)
        polys = res[0].json["res"]["dt_polys"] if res else []
        return [[[float(x), float(y)] for x, y in np.asarray(poly, dtype=float).reshape(-1, 2)[:4]] for poly in polys
                if np.asarray(poly).size >= 8]

    def recognize(self, line_images: list[np.ndarray], language: str) -> list[dict]:
        """
        받는 값: 줄 이미지 목록, 언어("auto"|"ko"|"en")
        돌려주는 값: 줄마다 {"text": "...", "confidence": 0.97, "lang": "ko", "candidates": {...}}
          candidates: auto 일 때 두 모델의 결과를 모두 남긴다. 나중에 왜 그 결과가 골라졌는지 확인할 수 있게.
        """
        if not line_images:
            return []
        images = [self._bgr(im) for im in line_images]
        langs = ["ko", "en"] if language == "auto" else [language]
        per_lang = {}
        for lang in langs:
            # 줄 여러 개를 한 번에(batch) 넘긴다. 한 줄씩 부르는 것보다 훨씬 빠르다
            res = self.rec_models[lang].predict(images, batch_size=len(images))
            per_lang[lang] = [(r.json["res"]["rec_text"], float(r.json["res"]["rec_score"])) for r in res]

        results = []
        for i in range(len(images)):
            cands = {lang: {"text": per_lang[lang][i][0], "confidence": per_lang[lang][i][1]} for lang in langs}
            best = pick_language(cands, self.ko_threshold)
            results.append({**cands[best], "lang": best, "candidates": cands if language == "auto" else None})
        return results

    def table_structure(self, crop_rgb: np.ndarray) -> dict:
        """
        받는 값: 표 crop 이미지
        돌려주는 값: {"tokens": ["<tr>", "<td></td>", ...], "cells": [[x1,y1,x2,y2], ...], "score": 0.99}
          tokens: 표 구조를 HTML 조각으로 표현한 것. colspan/rowspan 이 들어 있다
          cells : tokens 의 <td> 순서와 같은 순서의 셀 위치 (crop 기준)
        """
        res = self.table_model.predict(self._bgr(crop_rgb), batch_size=1)
        if not res:
            return {"tokens": [], "cells": [], "score": 0.0}
        j = res[0].json["res"]
        cells = []
        for poly in j.get("bbox", []):
            xs, ys = poly[0::2], poly[1::2]
            cells.append([float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))])
        return {"tokens": list(j.get("structure", [])), "cells": cells, "score": float(j.get("structure_score", 0.0))}


def load_engines(settings) -> PaddleEngines:
    """워커가 시작할 때 부르는 함수. (테스트는 이 자리에 가짜 엔진을 만드는 함수를 넣는다)"""
    return PaddleEngines(settings)
