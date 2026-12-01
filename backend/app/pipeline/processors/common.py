"""
[이 파일이 하는 일]
2단계 블록 처리기(text/table/image)가 함께 쓰는 도구 모음.
  - ProcessContext : 처리에 필요한 것(설정, 엔진, 저장소, 페이지 이미지)을 한 상자에 담아 넘긴다
  - crop_block     : 페이지에서 블록 영역을 잘라 blocks/{block_id}.png 로 저장
  - read_lines     : 블록의 글자 줄을 얻는다 (OCR 또는 PDF 텍스트 레이어)
  - join_lines / aggregate_confidence / judge_text : 줄 합치기, 신뢰도 계산, "추출 실패" 판정 [규칙 2]

[왜 이렇게 나눴는지]
text 블록도, 표의 셀도, 이미지 속 글자도 "잘라서 → 줄 찾고 → 인식하고 → 판정"하는 과정은 같다.
같은 코드를 세 곳에 복사하면 한 곳만 고치고 나머지를 빠뜨리기 쉬워서 여기 한 번만 쓴다.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings
from app.pipeline.layout import load_page_rgb
from app.pipeline.preprocess import pdf_words_in_bbox
from app.pipeline.storage import DocStorage, read_json
from app.pipeline.structure import IDENTITY_FIELDS


@dataclass
class ProcessContext:
    """2단계 처리 함수들이 공통으로 받는 값 묶음. 인자를 7~8개씩 넘기는 대신 이것 하나만 넘긴다."""

    settings: Settings
    engines: object
    storage: DocStorage
    structure: dict
    pdf_path: Path | None = None  # 텍스트 레이어를 꺼낼 원본 PDF (PDF 일 때만)
    _page_cache: dict = field(default_factory=dict)

    @property
    def language(self) -> str:
        return self.structure.get("language", "auto")

    def page_info(self, page_no: int) -> dict:
        return next(p for p in self.structure["pages"] if p["page"] == page_no)

    def page_rgb(self, page_no: int) -> np.ndarray:
        """페이지 이미지를 한 번만 읽어서 재사용한다. 블록마다 같은 페이지 파일을 다시 읽으면 느리기 때문."""
        if page_no not in self._page_cache:
            self._page_cache[page_no] = load_page_rgb(self.storage.page_image(page_no))
        return self._page_cache[page_no]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def base_result(block: dict) -> dict:
    """
    블록 결과 JSON 의 뼈대.
    [규칙 1] block_id/order/page/type/bbox 는 structure 의 값을 "복사"만 한다. 새로 계산하지 않는다.
    """
    result = {f: block.get(f) for f in IDENTITY_FIELDS}
    result.update(
        {
            "source": block.get("source"),
            "status": "pending",
            "failure_reason": None,  # "empty" | "low_confidence" | "error" | "table_structure_failed" | "timeout"
            "failure_detail": None,
            "text": None,  # 판정을 통과한 최종 텍스트. 실패면 None
            "raw_text": None,  # [규칙 2] OCR 원본 결과. 실패해도 지우지 않고 남긴다
            "confidence": None,
            "lines": [],
            "edited_text": None,  # [규칙 2] 사용자가 화면에서 고친 내용 (원본과 따로 저장)
        }
    )
    return result


def failed_result(block: dict, reason: str, detail: str) -> dict:
    """처리 중 오류가 난 블록의 결과. [규칙 1] 블록을 지우지 않고 그 자리에 실패 상태로 남긴다."""
    result = base_result(block)
    result.update(status="failed", failure_reason=reason, failure_detail=detail, processed_at=now())
    return result


def crop_block(ctx: ProcessContext, block: dict) -> tuple[np.ndarray, tuple[float, float]]:
    """
    받는 값: 블록 (bbox 필수)
    돌려주는 값: (crop 이미지, crop 의 왼쪽 위 좌표(페이지 기준))
    여백(CROP_PADDING_PX)을 두고 자른다. 딱 맞게 자르면 글자 검출 모델이 가장자리 글자를 놓치기 때문(실제로 측정해서 확인).
    """
    page = ctx.page_rgb(block["page"])
    h, w = page.shape[:2]
    pad = ctx.settings.CROP_PADDING_PX
    x1, y1, x2, y2 = block["bbox"]
    x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    x2, y2 = min(w, int(round(x2)) + pad), min(h, int(round(y2)) + pad)
    crop = page[y1:y2, x1:x2]
    Image.fromarray(crop).save(ctx.storage.block_image(block["block_id"]))
    return crop, (float(x1), float(y1))


def ocr_lines(ctx: ProcessContext, crop: np.ndarray) -> list[dict]:
    """
    crop 이미지에서 글자 줄을 찾고 인식한다.
    돌려주는 값: [{"text", "confidence", "lang", "box"(crop 기준), "candidates"}] — 읽기 순서로 정렬됨
    글줄이 비스듬히 기운 사진(1° 넘게)이면 줄마다 바로 세워 읽고, 기운 방향을 기준으로 행을 나눈다.
    블록 전체는 바르더라도 기울거나 세로로 선 줄은 그 줄만 바로 세워 읽고, 잘 안 읽힌 줄은 180° 뒤집어 한 번 더 읽는다.
    (실제 사례: 37° 기운 휴대폰 화면 사진 — 수평 상자로는 여러 줄이 한 행으로 겹쳐 "그림 속 글자" 가 한 덩어리로 나왔다)
    """
    polys = None
    if hasattr(ctx.engines, "detect_text_polys"):
        polys = ctx.engines.detect_text_polys(crop)
        boxes = [[min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p)] for p in polys]
    else:
        boxes = ctx.engines.detect_text(crop)
    if not boxes:
        return []
    angle = text_angle(polys) if polys else 0.0
    # 1° 넘게 기울면 바로 세워 읽는다. 긴 줄은 조금만 기울어도 수평 상자가 아래 줄까지 덮는다
    # (실제 사례: 2.5° 기운 1800px 곡 제목 — 수평 상자 높이가 줄 높이의 두 배가 되어 아래 "etolies · 조회수" 줄까지 함께 읽혀
    #  "HA OVAKAid" 로 나왔다(신뢰도 0.55). 예전 기준은 5° 였다)
    tilted = abs(angle) > 1
    h, w = crop.shape[:2]
    images, kept, kept_polys = [], [], []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(round(x2))), min(h, int(round(y2)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        # 블록 전체가 기울지 않았어도, 이 줄 하나가 기울었거나 세로로 서 있으면 이 줄만 바로 세워 읽는다
        # (실제 사례: 라면 포장지 사진 — 세로로 인쇄된 제목 "더 맛있게 매워진! 진라면 매운맛" 은 블록에 줄이 하나뿐이라
        #  기울기를 못 정해 세로로 긴 그림 그대로 읽혔다 → "2"(0.31))
        own = line_angle(polys[i]) if polys else None
        upright = tilted or (own is not None and abs(own) > 1)
        images.append(rotate_crop(crop, polys[i]) if upright else crop[y1:y2, x1:x2])
        kept.append([x1, y1, x2, y2])
        kept_polys.append(polys[i] if polys else None)
    recs = read_either_way(ctx, images)
    lines = [clean_line({**rec, "box": box}) for rec, box in zip(recs, kept)]
    if not tilted:
        return sort_lines(drop_duplicate_lines(lines))
    for line, poly in zip(lines, kept_polys):
        line["poly"] = [[round(x, 1), round(y, 1)] for x, y in poly]
        line["_rot_box"] = _rotated_box(poly, angle)
    return sort_tilted_lines(drop_duplicate_lines(lines))


def line_angle(poly) -> float | None:
    """글줄 사각형 하나의 기울기(도, -90~90). 정사각형에 가까워(글자 한두 개) 방향을 알 수 없으면 None. 세로 줄은 ±90."""
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(pts) < 4:
        return None
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    k = int(np.argmax(lengths))
    if lengths[k] < 2 * max(float(np.min(lengths)), 1.0):
        return None
    dx, dy = edges[k]
    return (float(np.degrees(np.arctan2(dy, dx))) + 90) % 180 - 90


def read_either_way(ctx, images: list[np.ndarray]) -> list[dict]:
    """
    줄 이미지를 읽고, 기준 점수(OCR_CONFIDENCE_THRESHOLD)에 못 미친 줄만 180°(정사각형에 가까운 조각은 90°·270° 도) 돌려
    한 번 더 읽어 가장 자신 있는 쪽을 쓴다. 90°·270° 로 돌려 읽은 줄에는 "rotated": 90|270 을 남긴다.
    (실제 사례: 라면 포장지 아래쪽에 거꾸로 인쇄된 "더 2.5 길어진" 이 "C", "Cl" 조각으로 읽혔다)
    잘 읽힌 줄은 다시 읽지 않으므로 보통 문서는 시간이 늘지 않는다. 뒤집어 읽은 줄에는 "flipped": True 를 남긴다.
    """
    recs = ctx.engines.recognize(images, ctx.language)
    settings = getattr(ctx, "settings", None)
    threshold = getattr(settings, "OCR_CONFIDENCE_THRESHOLD", 0.8)
    retry = [i for i, r in enumerate(recs) if (r.get("confidence") or 0) < threshold and images[i].size > 0]
    if not retry:
        return recs
    # 180° 는 모든 약한 줄, 90°·270° 는 정사각형에 가깝거나 세로로 긴 조각만 (가로로 긴 줄을 세우면 엉뚱한 글자만 나온다)
    # (실제 사례: 오뚜기 로고 속 "오뚜기" 는 90° 돌아간 글자인데 정사각형 상자 하나로 잡혀 "E"(0.44)로 읽혔다)
    jobs = [(i, k) for i in retry for k in (2, 1, 3)
            if k == 2 or images[i].shape[0] >= 0.6 * images[i].shape[1]]
    again = ctx.engines.recognize([np.ascontiguousarray(np.rot90(images[i], k)) for i, k in jobs], ctx.language)
    recs = list(recs)
    for (i, k), r in zip(jobs, again):
        if k != 2 and len(_MEANINGFUL_RE.findall(r.get("text") or "")) < 2:
            continue  # 세워 읽은 결과가 한 글자면 믿지 않는다 (큰 글자 "더" 를 세워 읽어 "E"(0.89)가 나왔다)
        if (r.get("text") or "").strip() and (r.get("confidence") or 0) > (recs[i].get("confidence") or 0):
            recs[i] = {**r, "flipped": True} if k == 2 else {**r, "rotated": k * 90}
    return recs


def text_angle(polys: list) -> float:
    """글자 줄 사각형들의 주된 기울기(도). 긴 줄이 2개 이상 비슷한 각도를 가리킬 때만, 아니면 0."""
    angles = []
    for poly in polys:
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        if len(pts) < 4:
            continue
        edges = np.roll(pts, -1, axis=0) - pts
        lengths = np.linalg.norm(edges, axis=1)
        k = int(np.argmax(lengths))
        if lengths[k] < 2 * max(float(np.min(lengths)), 1.0):
            continue  # 글자 한두 개짜리 상자는 방향을 알 수 없다
        dx, dy = edges[k]
        angles.append((float(np.degrees(np.arctan2(dy, dx))) + 90) % 180 - 90)
    if len(angles) < 2:
        return 0.0
    med = float(np.median(angles))
    inliers = [a for a in angles if abs(a - med) <= 8]
    return float(np.median(inliers)) if len(inliers) * 2 >= len(angles) else 0.0


def rotate_crop(img: np.ndarray, poly) -> np.ndarray:
    """기운 글자 줄(점 4개)을 바로 세운 줄 이미지로 펴서 자른다 (PaddleOCR 이 쓰는 방법과 같다)."""
    import cv2

    pts = np.asarray(poly, dtype=np.float32).reshape(4, 2)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    if w < 2 or h < 2:
        x1, y1 = np.maximum(pts.min(axis=0).astype(int), 0)
        x2, y2 = pts.max(axis=0).astype(int)
        return img[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)]
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h / w >= 1.5:
        out = np.rot90(out)
    return np.ascontiguousarray(out)


def _rotated_box(poly, angle: float) -> list[float]:
    """사각형을 -angle 만큼 돌려(글줄을 수평으로 눕혀) 감싸는 상자."""
    t = np.radians(-angle)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    pts = np.asarray(poly, dtype=float).reshape(-1, 2) @ rot.T
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def sort_tilted_lines(lines: list[dict]) -> list[dict]:
    """기운 글줄: 수평으로 눕힌 상자(_rot_box)로 행·순서를 정한다. 저장하는 box 는 원래(수평 감싸는) 상자 그대로."""
    tmp = [{**l, "box": l["_rot_box"], "_box": l["box"]} for l in lines]
    out = []
    for l in sort_lines(tmp):
        l["box"] = l.pop("_box")
        l.pop("_rot_box", None)
        out.append(l)
    return out


# 한글 글자 바로 뒤에 붙은 세로 막대 모양 영문 한 글자(I, l, |) — 뒤에 공백·문장부호·끝이 올 때만
_STRAY_STROKE_RE = re.compile(r"(?<=[\uac00-\ud7a3])[Il|](?=[\s.,·:;!?)\]]|$)")


def clean_stray_strokes(text: str) -> str:
    """
    한글 바로 뒤에 붙은 세로 막대(I, l, |) 한 글자를 지운다.
    (실제 사례: 표 머리칸 "피. 잉크. 우유" 의 꾸밈 글꼴 "피" 오른쪽 획이 한 번 더 읽혀 "피I. 잉크.우유" 가 됐다)
    한국어 낱말 바로 뒤에 영문 대문자 I 하나가 붙고 곧바로 문장부호가 오는 경우는 실제 글에서 거의 없어서
    잘못 읽은 획으로 본다. "IT", "Wi-Fi" 처럼 영문 낱말 안의 I 는 앞이 한글이 아니므로 건드리지 않는다.
    """
    return _STRAY_STROKE_RE.sub("", text or "")


def clean_line(line: dict) -> dict:
    """OCR 줄의 글자를 다듬는다. 바뀌었으면 [규칙 2] 원래 읽은 글자를 ocr_raw_text 로 남긴다."""
    cleaned = clean_stray_strokes(line.get("text") or "")
    if cleaned != line.get("text"):
        line = {**line, "text": cleaned, "ocr_raw_text": line.get("text")}
    return line


def drop_duplicate_lines(lines: list[dict]) -> list[dict]:
    """
    같은 글자를 겹친 자리에서 두 번 검출한 줄을 하나만 남긴다 (실제 사례: 표 머리글 "구분" 이 넓은 상자·좁은 상자로 두 번 잡혀
    두 칸에 "구분" 이 나왔다). 작은 상자의 60% 이상이 겹치고 글자가 같을 때만 지운다. 점수가 높은 쪽, 같으면 작은 상자를 남긴다.
    """
    def area(b):
        return max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))

    drop = set()
    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            b = lines[j]
            if i in drop or j in drop or a["text"].strip() != b["text"].strip() or not a["text"].strip():
                continue
            iw = min(a["box"][2], b["box"][2]) - max(a["box"][0], b["box"][0])
            ih = min(a["box"][3], b["box"][3]) - max(a["box"][1], b["box"][1])
            if iw <= 0 or ih <= 0 or iw * ih < 0.6 * min(area(a["box"]), area(b["box"])):
                continue
            ka = (a.get("confidence") or 0, -area(a["box"]))
            kb = (b.get("confidence") or 0, -area(b["box"]))
            drop.add(j if ka >= kb else i)
    return [l for k, l in enumerate(lines) if k not in drop]


_MEANINGFUL_CHAR_RE = re.compile(r"[0-9A-Za-z\uac00-\ud7a3\u3131-\u318e]")


def read_lines(ctx: ProcessContext, block: dict, crop: np.ndarray, offset: tuple[float, float]) -> tuple[list[dict], str]:
    """
    블록의 글자 줄을 얻는다.
    - 디지털 PDF 페이지(텍스트 레이어 있음): 파일에 저장된 글자를 그대로 꺼낸다 (OCR 오인식이 없다)
      단, 그 영역에 저장된 글자(한글·영문·숫자)가 하나도 없으면(예: PDF 안에 붙여 넣은 스캔 이미지) OCR 로 읽는다
    - 그 밖: OCR
    돌려주는 값: (줄 목록, 실제로 쓴 방법 "text-layer"|"ocr")  — 줄의 box 는 crop 기준 좌표
    """
    if block.get("source") == "text-layer" and ctx.pdf_path is not None:
        info = ctx.page_info(block["page"])
        lines = pdf_words_in_bbox(ctx.pdf_path, block["page"], block["bbox"], info["scale"])
        # 문장부호만 있으면(그림 뒤에 남은 "," 한 글자 등) 글자가 없는 것으로 보고 OCR 로 읽는다
        # (실제 사례: SQLD 요약노트 3쪽 그림으로 된 표가 "," 하나 때문에 OCR 을 건너뛰어 칸이 모두 비었다)
        if any(_MEANINGFUL_CHAR_RE.search(l["text"]) for l in lines):
            ox, oy = offset
            for l in lines:
                x1, y1, x2, y2 = l["box"]
                l["box"] = [x1 - ox, y1 - oy, x2 - ox, y2 - oy]
            # PDF 는 같은 높이의 글자도 따로 저장할 때가 있어서(목차 "1." 과 "데이터모델링의이해") OCR 줄과 똑같이
            # 행 번호를 붙인다. 그래야 같은 행 조각이 한 줄로 이어진다 (SQLD 요약노트 2쪽 목차에서 "1." 만 한 줄로 떨어졌다)
            return sort_lines(lines), "text-layer"
    return ocr_lines(ctx, crop), "ocr"


def sort_lines(lines: list[dict]) -> list[dict]:
    """
    줄을 읽기 순서(위→아래, 같은 높이면 왼→오른쪽)로 정렬한다.
    검출 모델은 줄을 아래→위 같은 뒤죽박죽 순서로 줄 때가 있어서(실제로 측정함) 직접 정렬해야 한다.
    각 줄에 "row"(몇 번째 행인지)를 붙여, 같은 행의 조각은 나중에 공백으로 이어 붙일 수 있게 한다.
    """
    items = sorted(lines, key=lambda l: (l["box"][1] + l["box"][3]) / 2)
    rows: list[list[dict]] = []
    for line in items:
        y1, y2 = line["box"][1], line["box"][3]
        if rows:
            ry1 = min(l["box"][1] for l in rows[-1])
            ry2 = max(l["box"][3] for l in rows[-1])
            overlap = min(y2, ry2) - max(y1, ry1)
            # 세로로 절반 이상 겹치면 같은 행으로 본다
            if overlap > 0.5 * min(y2 - y1, ry2 - ry1):
                rows[-1].append(line)
                continue
        rows.append([line])
    out = []
    for r, row in enumerate(rows):
        for line in sorted(row, key=lambda l: l["box"][0]):
            out.append({**line, "row": r})
    return out


def join_lines(lines: list[dict]) -> str:
    """정렬된 줄 → 문자열. 같은 행은 공백, 행이 바뀌면 줄바꿈. 원래 줄바꿈 위치를 그대로 지킨다(임의로 문단을 합치지 않음)."""
    rows: dict[int, list[str]] = {}
    for i, line in enumerate(lines):
        rows.setdefault(line.get("row", i), []).append(line["text"])
    return "\n".join(" ".join(t for t in parts if t) for _, parts in sorted(rows.items())).strip()


_MEANINGFUL_RE = re.compile(r"[0-9A-Za-z\uac00-\ud7a3\u3131-\u318e]")


def _is_noise_piece(text: str) -> bool:
    """한글·숫자 없이 기호나 영문 1~2글자뿐인 조각인지."""
    t = re.sub(r"\s", "", text or "")
    if re.search(r"[0-9\uac00-\ud7a3\u3131-\u318e]", t):
        return False
    return len(_MEANINGFUL_RE.findall(t)) <= 2 and len(t) <= 3


def aggregate_confidence(lines: list[dict], mode: str) -> float | None:
    """
    여러 줄의 confidence 를 블록 하나의 점수로 합친다.
    - 텍스트 레이어·HWP 처럼 confidence 가 없는 줄(None)만 있으면 None
    - mean: 글자 수로 가중 평균. 글자 1~2개짜리 잡음 줄이 긴 문장과 똑같은 무게를 갖지 않게 하기 위해서다
    - min : 가장 낮은 줄의 점수. 한 줄이라도 의심스러우면 블록 전체를 실패로 보고 싶을 때 (.env 에서 선택)
    """
    scored = [l for l in lines if l.get("confidence") is not None]
    if not scored:
        return None
    if mode == "min":
        nonempty = [l for l in scored if l["text"].strip()] or scored
        # 한글·숫자 없이 기호나 영문 1~2글자뿐인 조각("°", "C")은, 제대로 된 다른 줄이 있으면 점수에서 뺀다.
        # 그림·무늬를 글자로 잡은 잡음이라 블록 전체를 실패로 만들 근거가 못 된다
        # (실제 사례: 라면 포장지 표시사항 5줄을 0.85~1.0 으로 읽었는데 사이에 낀 "°"(0.27) 때문에 블록 전체가 실패했다).
        # 숫자가 든 조각은 값일 수 있어 그대로 센다. 글자는 지우지 않고 결과에 남는다 ([규칙 2])
        real = [l for l in nonempty if not _is_noise_piece(l["text"])]
        return round(min(l["confidence"] for l in (real or nonempty)), 4)
    total = sum(len(l["text"]) for l in scored)
    if total == 0:
        return 0.0
    return round(sum(l["confidence"] * len(l["text"]) for l in scored) / total, 4)


def judge_text(text: str | None, confidence: float | None, threshold: float) -> tuple[bool, str | None]:
    """
    [규칙 2] "추출 실패" 판정. 내용을 고치지 않고 통과/실패만 정한다.
    - 결과가 비어 있으면 → 실패("empty")
    - confidence 가 기준값보다 낮으면 → 실패("low_confidence")
    - confidence 가 없는 경우(텍스트 레이어·HWP)는 비어 있는지만 본다
    돌려주는 값: (통과 여부, 실패 이유)
    """
    if not text or not text.strip():
        return False, "empty"
    if confidence is not None and confidence < threshold:
        return False, "low_confidence"
    return True, None


def read_source(ctx: ProcessContext, block: dict) -> dict:
    """HWP 파싱 원문(source/{block_id}.json)을 읽는다."""
    return read_json(ctx.storage.block_source(block["block_id"])) or {}
