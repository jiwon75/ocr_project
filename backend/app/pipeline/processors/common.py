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


# 글자 줄이 이 각도(도)보다 기울어 있으면 기울기대로 잘라 수평으로 펴서 읽는다. 그보다 덜 기운 줄은 예전처럼 직사각형으로 자른다
TILTED_LINE_MIN_DEG = 5.0


def _line_angle(p: np.ndarray) -> float:
    """글자 줄(꼭짓점 4개)의 긴 변 기울기(도, -90~90). 화면 좌표라 오른쪽 아래로 내려가면 +"""
    a, b = (p[1] - p[0], p[2] - p[1])
    edge = a if np.linalg.norm(a) >= np.linalg.norm(b) else b
    deg = float(np.degrees(np.arctan2(edge[1], edge[0])))
    return (deg + 90) % 180 - 90


def _page_angle(polys: list[np.ndarray]) -> float | None:
    """
    사진 전체의 기울기 = 줄 기울기 중앙값. TILTED_LINE_MIN_DEG 보다 작으면(수평 문서) None.
    짧은 낱말(칩 버튼의 "전체")은 검출 상자가 정사각형에 가까워 긴 변이 글자 방향과 어긋나기도 해서,
    줄 하나의 방향 대신 이 값을 기준으로 글자 방향을 정한다. 긴 줄에 무게를 두려고 길이 상위 절반만 쓴다
    """
    if not polys:
        return None
    lengths = [max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])) for p in polys]
    cut = float(np.median(lengths))
    angles = [_line_angle(p) for p, n in zip(polys, lengths) if n >= cut]
    angle = float(np.median(angles))
    return angle if abs(angle) >= TILTED_LINE_MIN_DEG else None


def _orient(p: np.ndarray, ref_deg: float | None) -> np.ndarray:
    """
    꼭짓점 순서를 돌려 p[0]→p[1] 이 글자 방향(왼→오른쪽)이 되게 한다.
    ref_deg(사진 기울기)가 있으면 그 방향과 가장 잘 맞는 변을, 없으면 긴 변을 글자 방향으로 본다
    """
    edges = [p[(k + 1) % 4] - p[k] for k in range(4)]
    if ref_deg is not None:
        d = np.array([np.cos(np.radians(ref_deg)), np.sin(np.radians(ref_deg))])
        k = int(np.argmax([e @ d / (np.linalg.norm(e) or 1) for e in edges]))
    else:
        k = 0 if np.linalg.norm(edges[0]) >= np.linalg.norm(edges[1]) else 1
        if edges[k][0] < 0:  # 오른쪽을 향하는 변을 위쪽 변으로
            k += 2
    return np.roll(p, -k, axis=0)


# 줄 끝이 위아래로 줄 두께의 이 비율 넘게 벗어나면, 각도가 작아도 기울기대로 펴서 읽는다
TILTED_LINE_MAX_DRIFT = 0.25


def _drifts(p: np.ndarray) -> bool:
    """
    수평 문서에서 이 줄을 감싸는 직사각형으로 자르면 안 되는지 (= 기울기대로 펴야 하는지).
    TILTED_LINE_MIN_DEG 이상 기울었거나, 1° 이상 기울었는데 길어서 줄 끝이 위아래로 많이 벗어나면 True.
    (실제 사례: 비스듬한 사진을 페이지째 돌려 편 뒤에도 원근 때문에 줄마다 -6°~+7° 기울기가 남았다. 3° 기운 긴 줄
     "playlist 노을에 …" 는 끝이 줄 두께만큼 벗어나 윗줄이 섞여 읽혔고, 신뢰도가 낮아 통째로 버려졌다)
    꼭짓점 순서(검출 모델이 준 그대로 p[0]→p[1] 이 위쪽 변)를 쓴다. 긴 변 기준으로 보면 세로로 더 긴 짧은 칸
    (표의 "10")이 90° 기운 줄로 잘못 보여 돌려 읽혔다
    """
    top, side = p[1] - p[0], p[3] - p[0]
    tilt = abs(np.degrees(np.arctan2(top[1], top[0]))) % 90
    tilt = min(tilt, 90 - tilt)
    if tilt >= TILTED_LINE_MIN_DEG:
        return True
    drift = np.linalg.norm(top) * np.sin(np.radians(tilt))
    return tilt >= 1.0 and drift > TILTED_LINE_MAX_DRIFT * np.linalg.norm(side)


def _tilted_line_image(crop: np.ndarray, poly: np.ndarray, ref_deg: float | None = None) -> np.ndarray | None:
    """
    기울어진 글자 줄(꼭짓점 4개)을 수평으로 펴서 잘라 낸다. 덜 기울었으면 None (직사각형으로 자르면 된다)
    ref_deg: 사진 전체 기울기(_page_angle). 있으면 모든 줄을 그 방향 기준으로 편다
    (실제 사례: 태블릿 화면을 비스듬히 찍은 사진 — 글자 줄이 약 60° 기울어 있어서 감싸는 직사각형에 옆 줄까지 섞여 들어가
     39줄 중 "3:45", "VER" 두 줄만 읽혔다. 줄마다 펴서 읽으니 "재생 중인 트랙 출처", "자동재생" 등 대부분이 읽혔다.
     다만 칩 버튼 "전체" 는 상자가 정사각형에 가까워 긴 변 기준으로 펴면 글자가 90° 누운 채 "IT" 로 읽혔다 → ref_deg 기준)
    """
    import cv2

    p = poly.astype(np.float32)
    if p.shape != (4, 2):
        return None
    if ref_deg is None and not _drifts(p):
        return None
    else:
        p = _orient(p, ref_deg).astype(np.float32)
    lw = int(round(max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[3] - p[2]))))
    lh = int(round(max(np.linalg.norm(p[0] - p[3]), np.linalg.norm(p[1] - p[2]))))
    if lw < 2 or lh < 2:
        return None
    m = cv2.getPerspectiveTransform(p, np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]]))
    out = cv2.warpPerspective(crop, m, (lw, lh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if ref_deg is None and lh >= 1.5 * lw:  # 세로로 긴 줄(세로쓰기)은 눕혀서 읽는다 (PaddleOCR 기본 동작과 같음)
        out = np.rot90(out)
    return np.ascontiguousarray(out)


def _level_sort_box(p: np.ndarray, ref_deg: float, center: np.ndarray) -> list[float]:
    """
    사진을 ref_deg 만큼 반대로 돌렸을 때 이 줄이 놓일 수평 직사각형. 읽기 순서(위→아래, 왼→오른쪽)는 이 좌표로 정한다.
    줄 가운데와 줄 길이·두께로 만든다 — 꼭짓점을 그대로 돌려 감싸면, 원근 때문에 기울기가 조금 다른 줄은 상자가 위아래로 커져
    아랫줄과 같은 행으로 묶였다 (실제 사례: "Jesse Gold - Airport Song (Visualizer)" 와 "Gold · 조회수 60만회" 가 섞임)
    """
    q = _orient(p, ref_deg)
    lw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    lh = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    t = np.radians(-ref_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    cx, cy = (p.mean(axis=0) - center) @ rot.T + center
    return [round(float(v), 1) for v in (cx - lw / 2, cy - lh / 2, cx + lw / 2, cy + lh / 2)]


_LETTERS_RE = re.compile(r"[0-9A-Za-z\uac00-\ud7a3]")
LEADING_GRAPHIC_MIN_HEIGHT = 1.35  # 줄 맨 앞 덩어리가 뒤 큰 글자 높이(상위 10%)의 이 배수 이상이면 로고·아이콘으로 의심
LEADING_GRAPHIC_INK_DIFF = 60  # 배경색과 이만큼 다르면 잉크


def _ink_groups(img: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """줄 이미지에서 빈 세로줄로 나뉜 잉크 덩어리들의 (왼쪽 x, 오른쪽 x) 목록. 배경색 = 테두리 픽셀 중앙값"""
    g = img.astype(np.int16)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    ink = np.abs(g - np.median(border, axis=0)).max(axis=-1) > LEADING_GRAPHIC_INK_DIFF if g.ndim == 3 else \
        np.abs(g - np.median(border)) > LEADING_GRAPHIC_INK_DIFF
    groups, start = [], None
    for x, c in enumerate(list(ink.any(axis=0)) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            groups.append((start, x))
            start = None
    return ink, groups


def _drop_leading_graphic(ctx, img: np.ndarray, rec: dict) -> dict:
    """
    줄 맨 앞의 로고·아이콘이 글자로 읽혔으면 그 부분을 빼고 다시 읽는다.
    (실제 사례: SPRi 보고서 꼬리말 — 육각형 안에 S 모양이 있는 로고가 글자 "S" 로 읽혀 "SSPRi소프트웨어정책연구소" 가 됐다)
    맨 앞 잉크 덩어리가 뒤의 큰 글자들보다 LEADING_GRAPHIC_MIN_HEIGHT 배 이상 크고 정사각형에 가까울 때만 의심한다.
    그 덩어리를 빼고 다시 읽은 결과가 "원래 결과에서 앞 1~2글자만 빠진 것"과 같고 신뢰도도 기준 이상일 때만 받아들인다.
    그림을 무슨 글자라고 짐작하지 않는다 — 뺀 글자는 결과 JSON 의 "graphic_prefix" 에 남긴다 [규칙 2]
    """
    text = (rec.get("text") or "").strip()
    if len(text) < 3 or img.shape[0] < 8:
        return rec
    ink, groups = _ink_groups(img)
    if len(groups) < 3:
        return rec

    def height(a, b):
        rows = np.where(ink[:, a:b].any(axis=1))[0]
        return rows.max() - rows.min() + 1

    (a0, b0), rest = groups[0], groups[1:]
    # 뒤 글자들 중 "큰 글자"(대문자·받침 있는 한글) 높이와 비교한다. 중앙값과 비교하면 영어는 소문자 높이가 기준이 돼서
    # 줄 맨 앞 대문자 "C" 가 로고로 잘못 보였다 (실제 사례: 지도 범례 "CS mandatory …" → "S mandatory …")
    h0, hm = height(a0, b0), float(np.percentile([height(a, b) for a, b in rest], 90))
    if not (h0 >= LEADING_GRAPHIC_MIN_HEIGHT * hm and 0.6 <= (b0 - a0) / h0 <= 1.6):
        return rec
    cut = b0 + max(1, (rest[0][0] - b0) // 2)  # 그림과 첫 글자 사이 빈칸의 가운데에서 자른다
    pad = max(4, int(hm))

    def with_margin(part):
        """자른 조각 둘레에 배경색 여백을 붙인다. 가장자리에 붙은 글자는 인식 모델이 빠뜨리기 쉽다"""
        bg = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]), axis=0).astype(img.dtype)
        canvas = np.empty((part.shape[0], part.shape[1] + 2 * pad) + part.shape[2:], img.dtype)
        canvas[:] = bg
        canvas[:, pad:pad + part.shape[1]] = part
        return np.ascontiguousarray(canvas)

    again, alone = ctx.engines.recognize([with_margin(img[:, cut:]), with_margin(img[:, :cut])], ctx.language)
    new = (again.get("text") or "").strip()
    dropped = len(text) - len(new)
    if not (new and text.endswith(new) and 1 <= dropped <= 2
            and (again.get("confidence") or 0) >= ctx.settings.OCR_CONFIDENCE_THRESHOLD):
        return rec
    # 뺀 글자가 정말 그 그림에서 나왔는지: 그림만 따로 읽어도 같은 글자여야 한다.
    # (실제 사례: 지도 범례의 색 네모를 그림으로 보고 빼고 읽었더니 바로 뒤 진짜 글자 "C" 까지 빠져
    #  "CS mandatory …" 가 "S mandatory …" 가 됐다. 색 네모만 따로 읽으면 "C" 가 아니다)
    # 문장부호는 빼고 글자만 비교한다 (SPRi 로고만 따로 읽으면 "'S" 로 읽힌다)
    # 자동 언어 선택이면 한국어·영어 후보 중 하나라도 같으면 된다 (로고를 영어 모델은 "$", 한국어 모델은 "'S" 로 읽었다)
    want = _LETTERS_RE.findall(text[:dropped])
    alone_texts = [c["text"] for c in (alone.get("candidates") or {}).values()] or [alone.get("text") or ""]
    if not want or not any(_LETTERS_RE.findall(t or "") == want for t in alone_texts):
        return rec
    return {**again, "graphic_prefix": text[:dropped]}


_SAME_SHAPE_LOWER = set("cosvwxz")  # 대문자와 모양이 같고 크기만 다른 소문자
CASE_SAME_HEIGHT = 0.88  # 이 소문자의 잉크 높이가 바로 앞 대문자의 이 비율 이상이면 사실은 대문자


def _fix_same_shape_case(img: np.ndarray, rec: dict) -> dict:
    """
    대문자 바로 뒤의 소문자 c·o·s·v·w·x·z 가 사진에서는 앞 대문자와 키가 같으면 대문자로 바꾼다.
    (실제 사례: 지도 범례 "No CS" 가 "No Cs" 로 읽혔다. S 와 s 는 모양이 같고 크기만 달라 작은 글씨에서 헷갈린다.
     두 인식 모델 모두 "Cs" 였지만 사진에서 재 보면 s 가 C 와 키가 같다)
    글자와 잉크 덩어리를 하나씩 짝지을 수 있을 때(공백 뺀 글자 수 = 덩어리 수)만 재 본다. 못 재면 그대로 둔다
    """
    text = rec.get("text") or ""
    targets = [i for i in range(1, len(text)) if text[i] in _SAME_SHAPE_LOWER and text[i - 1].isupper()]
    if not targets or img.shape[0] < 8:
        return rec
    chars = [i for i, ch in enumerate(text) if not ch.isspace()]
    ink, groups = _ink_groups(img)
    if len(groups) != len(chars):
        return rec
    where = dict(zip(chars, groups))

    def height(i):
        a, b = where[i]
        rows = np.where(ink[:, a:b].any(axis=1))[0]
        return rows.max() - rows.min() + 1

    out = list(text)
    for i in targets:
        if i in where and i - 1 in where and height(i) >= CASE_SAME_HEIGHT * height(i - 1):
            out[i] = text[i].upper()
    fixed = "".join(out)
    return rec if fixed == text else {**rec, "text": fixed, "case_fixed_from": text}


def ocr_lines(ctx: ProcessContext, crop: np.ndarray) -> list[dict]:
    """
    crop 이미지에서 글자 줄을 찾고 인식한다.
    돌려주는 값: [{"text", "confidence", "lang", "box"(crop 기준), "candidates"}] — 읽기 순서로 정렬됨
      사진 전체가 기울어 있으면 줄마다 "sort_box"(수평으로 돌린 좌표, 읽기 순서용)도 붙는다
    기울거나 세로로 선 줄은 그 줄만 바로 세워 읽고, 잘 안 읽힌 줄은 180°(정사각형에 가까우면 90°·270° 도) 돌려 한 번 더 읽는다.
    """
    if hasattr(ctx.engines, "detect_text_polys"):
        polys = ctx.engines.detect_text_polys(crop)
    else:  # 꼭짓점을 주지 않는 엔진(테스트용 가짜 등)은 직사각형을 꼭짓점 4개로 본다
        polys = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in ctx.engines.detect_text(crop)]
    if not polys:
        return []
    h, w = crop.shape[:2]
    polys = [np.asarray(p, dtype=float) for p in polys]
    polys = [p for p in polys if p.shape == (4, 2)]
    ref = _page_angle(polys)
    center = np.array([w / 2, h / 2])
    images, kept, sort_boxes = [], [], []
    any_tilted = False
    for p in polys:
        x1, y1 = max(0, int(p[:, 0].min())), max(0, int(p[:, 1].min()))
        x2, y2 = min(w, int(round(p[:, 0].max()))), min(h, int(round(p[:, 1].max())))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        tilted = _tilted_line_image(crop, p, ref)
        if tilted is None and (own := line_angle(p)) is not None and abs(own) > 45:
            # 세로로 긴 글줄(꼭짓점 순서상 위쪽 변이 짧은 변)도 눕혀 읽는다
            # (실제 사례: 라면 포장지 사진 — 세로로 인쇄된 제목 "더 맛있게 매워진! 진라면 매운맛" 이 세로로 긴 그림 그대로
            #  읽혀 "2"(0.31)가 됐다. 잘못 눕힌 짧은 칸 글자("10")는 아래 read_either_way 가 90°·270° 로 다시 읽어 바로잡는다)
            tilted = rotate_crop(crop, p)
        images.append(tilted if tilted is not None else crop[y1:y2, x1:x2])
        kept.append([x1, y1, x2, y2])
        sort_boxes.append(_level_sort_box(p, ref or 0.0, center))
        any_tilted = any_tilted or tilted is not None
    recs = read_either_way(ctx, images)
    # 줄 맨 앞 로고 빼기·대소문자 높이 보정은 줄 그림 그대로 읽은 결과에만 (돌려 읽은 줄은 그림과 글자 방향이 달라 재면 안 된다)
    recs = [
        rec if rec.get("rotated") or rec.get("flipped")
        else _fix_same_shape_case(img, _drop_leading_graphic(ctx, img, rec))
        for img, rec in zip(images, recs)
    ]
    # 기운 줄이 있으면(사진 전체가 기울었거나, 페이지를 편 뒤에도 줄마다 기울기가 남았으면) 감싸는 직사각형이 위아래로 커져
    # 윗줄·아랫줄이 한 행으로 묶인다 → 줄 가운데와 길이·두께로 만든 sort_box 로 읽기 순서를 정한다. 반듯한 문서는 예전 그대로
    use_level = ref is not None or any_tilted
    lines = []
    for rec, box, sb in zip(recs, kept, sort_boxes):
        line = {**rec, "box": box}
        if use_level:
            line["sort_box"] = sb
        lines.append(clean_line(line))
    return sort_lines(drop_duplicate_lines(lines))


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
    first = recs
    recs = list(recs)
    for (i, k), r in zip(jobs, again):
        n_new = len(_MEANINGFUL_RE.findall(r.get("text") or ""))
        n_old = len(_MEANINGFUL_RE.findall(first[i].get("text") or ""))
        # 세워 읽은 결과가 한 글자면 믿지 않는다 (큰 글자 "더" 를 세워 읽어 "E"(0.89)가 나왔다)
        # 뒤집어 읽은 결과도 글자가 한 개 이하이면서 원래보다 적으면 믿지 않는다
        # (실제 사례: 팩스 발주서 표 칸 "유각볼트(아연도금)"(0.67)를 뒤집어 읽어 "("(0.81) 하나만 남았다)
        if n_new < 2 and (k != 2 or n_new < n_old):
            continue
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
    def key(l):  # 기울어진 사진은 수평으로 돌린 좌표(sort_box, ocr_lines 가 붙임)로 순서를 정한다
        return l.get("sort_box") or l["box"]

    items = sorted(lines, key=lambda l: (key(l)[1] + key(l)[3]) / 2)
    tilted_hs = sorted(l["sort_box"][3] - l["sort_box"][1] for l in lines if l.get("sort_box"))
    tilted_h = tilted_hs[len(tilted_hs) // 2] if tilted_hs else 0
    rows: list[list[dict]] = []
    for line in items:
        x1, y1, x2, y2 = key(line)
        if rows:
            ry1 = min(key(l)[1] for l in rows[-1])
            ry2 = max(key(l)[3] for l in rows[-1])
            if line.get("sort_box"):
                # 기울어진 사진은 원근 때문에 한 줄도 오른쪽으로 갈수록 조금씩 올라가거나 내려간다. 행 전체 범위와 비교하면
                # 아랫줄까지 같은 행으로 묶여서, 가로로 가장 가까운 조각 하나와만 비교한다
                near = max(rows[-1], key=lambda l: (min(x2, key(l)[2]) - max(x1, key(l)[0]),
                                                    -abs((key(l)[0] + key(l)[2]) / 2 - (x1 + x2) / 2)))
                ry1, ry2 = key(near)[1], key(near)[3]
                # 검출 상자는 글자보다 두껍게(unclip) 잡혀서 촘촘한 두 줄은 상자끼리 절반 넘게 겹친다
                # (실제 사례: "재생 중인 트랙 출처" 와 바로 아랫줄 "playlist 노을에 …" 가 한 행으로 묶여 순서가 뒤바뀜).
                # 겹침 대신 가운데 높이 차이가 줄 두께(중앙값 — "-" 같은 작은 조각의 두께에 끌려가지 않게)의 절반보다 작을 때만 같은 행으로 본다
                if abs((y1 + y2) / 2 - (ry1 + ry2) / 2) < 0.5 * tilted_h:
                    rows[-1].append(line)
                    continue
                rows.append([line])
                continue
            overlap = min(y2, ry2) - max(y1, ry1)
            # 세로로 절반 이상 겹치면 같은 행으로 본다
            if overlap > 0.5 * min(y2 - y1, ry2 - ry1):
                rows[-1].append(line)
                continue
        rows.append([line])
    out = []
    for r, row in enumerate(rows):
        for line in sorted(row, key=lambda l: key(l)[0]):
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
