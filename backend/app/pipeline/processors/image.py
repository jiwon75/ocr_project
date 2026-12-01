"""
[2단계 — image 블록 처리]
그림 영역을 이미지 파일로 저장하고, 그림 안에 글자가 있으면 OCR 결과도 함께 저장한다.
최종 결과(3단계)에는 그림 대신 [이미지: p1-b005] 자리표시자가 들어간다.

[왜 그림 속 글자를 최종 텍스트에 넣지 않는지]
그림 속 글자(그래프 눈금, 사진 속 간판 등)는 본문 흐름과 상관없는 경우가 많아, 본문 중간에 끼면 읽기 어렵다.
대신 블록 결과 JSON(ocr_text)에 남겨 두어 화면에서 확인할 수 있게 한다.
"""
from PIL import Image

from app.pipeline.processors.common import (
    ProcessContext,
    aggregate_confidence,
    base_result,
    crop_block,
    join_lines,
    now,
    ocr_lines,
    read_source,
    sort_lines,
)
from app.pipeline.charts import parse_pie
from app.pipeline.preprocess import pdf_words_in_bbox
import re

import numpy as np

_NUMBER_RE = re.compile(r"^[+-]?\d[\d,]*(\.\d+)?%?$")


def _is_number(text: str) -> bool:
    return bool(_NUMBER_RE.match(text.replace(" ", "")))


def _cx(line: dict) -> float:
    return (line["box"][0] + line["box"][2]) / 2


def _cy(line: dict) -> float:
    return (line["box"][1] + line["box"][3]) / 2


def chart_to_table(lines: list[dict], threshold: float) -> dict | None:
    """
    막대 차트의 글자(막대 위 값, 아래 항목 이름, 범례)를 표로 정리한다. 모양이 안 맞으면 None (그림 속 글자만 남는다).
      예) 항목 25만원/50만원…, 범례 1번/2번/3번, 막대 위 값 23/17/12… →
          | 구분 | 1번 | 2번 | 3번 |  /  | 25만원 | 23 | 17 | 12 | ...
    방법
      1) 숫자가 아닌 글자 중 모든 숫자보다 아래에 있는 첫 줄(글자 2개 이상) = 항목 이름, 그다음 줄 = 범례
      2) 왼쪽 세로축 눈금(첫 항목보다 왼쪽에 있는 숫자)은 뺀다
      3) 남은 숫자(막대 위 값)를 가로로 가장 가까운 항목에 넣고, 항목 안에서는 왼쪽부터 범례 순서로 본다
    [규칙 3] 값의 위치를 짐작해 채우지 않는다: 항목마다 값 개수가 다르면 표를 만들지 않는다.
    """
    # 신뢰도 기준 미달 숫자는 뺀다 (실제 사례: 막대 위 마우스 포인터의 빨간 점이 "0"(0.52)으로 읽혀 값 개수가 어긋났다)
    nums = [l for l in lines if _is_number(l["text"]) and (l.get("confidence") is None or l["confidence"] >= threshold)]
    words = [l for l in lines if l["text"].strip() and not _is_number(l["text"])]
    if len(nums) < 2 or not words:
        return None
    lowest_num = max(_cy(l) for l in nums)
    below: dict[int, list[dict]] = {}
    for l in words:
        if _cy(l) > lowest_num:
            below.setdefault(l["row"], []).append(l)
    rows = [sorted(below[r], key=_cx) for r in sorted(below)]
    cat_idx = next((i for i, r in enumerate(rows) if len(r) >= 2), None)
    if cat_idx is None:
        return None
    cats = rows[cat_idx]
    legend = rows[cat_idx + 1] if cat_idx + 1 < len(rows) else []

    centers = [_cx(c) for c in cats]
    spacing = min(b - a for a, b in zip(centers, centers[1:])) if len(centers) > 1 else 0
    left_edge = centers[0] - spacing / 2
    values = [l for l in nums if _cx(l) >= left_edge and _cy(l) < min(_cy(c) for c in cats)]
    per_cat: dict[int, list[dict]] = {}
    for v in values:
        per_cat.setdefault(min(range(len(cats)), key=lambda i: abs(centers[i] - _cx(v))), []).append(v)
    counts = {len(per_cat.get(i, [])) for i in range(len(cats))}
    if len(counts) != 1 or 0 in counts:
        return None
    n_series = counts.pop()

    names = [t for l in legend for t in l["text"].split()]
    if len(names) != n_series and len(legend) == 1:
        # 범례가 한 줄로 붙어 읽힌 경우("1번2번3번"): 숫자로 시작하는 곳에서 나눠 본다
        names = [t for t in re.split(r"(?<=[^\d\s.])(?=\d)", legend[0]["text"].replace(" ", "")) if t]
    if len(names) != n_series:
        names = ["값"] if n_series == 1 else [f"계열{i + 1}" for i in range(n_series)]

    def cell(row, col, text, conf=None):
        ok = conf is None or conf >= threshold
        c = {"row": row, "col": col, "rowspan": 1, "colspan": 1, "text": text if ok else None,
             "raw_text": text, "confidence": conf, "status": "done" if ok else "failed"}
        if not ok:
            c["uncertain_text"] = text
        return c

    cells = [cell(0, 0, "구분")] + [cell(0, i + 1, n) for i, n in enumerate(names)]
    for r, cat in enumerate(cats, start=1):
        cells.append(cell(r, 0, cat["text"], cat.get("confidence")))
        for s, v in enumerate(sorted(per_cat[r - 1], key=_cx), start=1):
            cells.append(cell(r, s, v["text"], v.get("confidence")))
    return {"n_rows": len(cats) + 1, "n_cols": n_series + 1, "cells": cells}


_CHAR_RE = re.compile(r"[0-9A-Za-z\uac00-\ud7a3\u3131-\u318e]")


def filter_noise_lines(lines: list[dict], min_chars: int, min_confidence: float, keep_short: bool = False) -> tuple[list[dict], list[dict]]:
    """
    그림 속 글자에서 잡음 조각을 걸러낸다. 돌려주는 값: (남길 줄, 버린 줄)
    (실제 사례: 'TR 심화 STORM-FIT 완전 정복.pdf' 4쪽 p4-b002 사진에서 땋은 머리·후드 끈이 글자로 검출되어
     "- 1 S V 8 NIKE STORM-FIT SWIFT" 로 나왔다. 실제 글자는 "NIKE STORM-FIT SWIFT" 뿐)
      - 글자(한글·영문·숫자)가 min_chars 개보다 적은 조각: "-", "S", "8" 같은 한 글자 조각 (keep_short 면 이 기준은 안 씀)
      - 신뢰도가 min_confidence 보다 낮은 조각
    [규칙 2] 버린 줄도 지우지 않고 결과 JSON(ocr_dropped_lines)에 남긴다.
    """
    kept, dropped = [], []
    for l in lines:
        n = len(_CHAR_RE.findall(l.get("text") or ""))
        conf = l.get("confidence")
        too_short = not keep_short and min_chars > 0 and n < min_chars
        too_unsure = min_confidence > 0 and conf is not None and conf < min_confidence
        (dropped if too_short or too_unsure or n == 0 else kept).append(l)
    return kept, dropped


def merge_text_layer(ocr: list[dict], stored: list[dict], offset: tuple[float, float]) -> list[dict]:
    """
    디지털 PDF 의 그림 블록: 그림 위에 PDF 글자로 적힌 설명(파일에 저장된 글자)은 그대로 쓰고,
    그 자리와 겹치지 않는 OCR 줄(그림 안에 그려진 글자)만 더한다.
    실제 사례: SQLD 요약노트 9쪽 "트랜젝션의 특징" 그림 — 설명 글이 PDF 글자인데 OCR 로 읽어
    "트랜젝션실행전DB데이터에" 처럼 띄어쓰기가 빠졌다.
    stored 는 페이지 좌표, ocr 와 돌려주는 값은 crop 좌표.
    """
    ox, oy = offset
    tl = [{**l, "box": [l["box"][0] - ox, l["box"][1] - oy, l["box"][2] - ox, l["box"][3] - oy]}
          for l in stored if (l.get("text") or "").strip() and _CHAR_RE.search(l["text"])]
    if not tl:
        return ocr

    def covered(o):
        b = o["box"]
        area = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        inter = sum(max(0, min(b[2], t["box"][2]) - max(b[0], t["box"][0])) * max(0, min(b[3], t["box"][3]) - max(b[1], t["box"][1]))
                    for t in tl)
        return inter / area >= 0.3

    return sort_lines(tl + [o for o in ocr if not covered(o)])


def _hwp_chart(table: dict | None, lines: list[dict]) -> dict | None:
    """
    HWP 그림에서 표 변환이 성공했을 때, 정말 그래프였는지 한 번 더 본다. 아니면 None.
    그래프라면 그림 속 글자 대부분(항목 이름 + 값)이 표에 들어간다. 항목은 3개 이상이어야 한다.
    실제 사례: 보도자료 인포그래픽(줄 81개)에서 카드 번호 "3" 두 개와 그 아래 제목을 막대그래프로 보고
    2줄짜리 표를 만들었다 (표에 쓰인 글자 4줄 / 81줄 = 5%). 진짜 막대·꺾은선 그래프는 60~70% 였다.
    """
    if not table:
        return None
    rows = table.get("n_rows", 0) - 1  # 머리 행 제외
    used = rows * table.get("n_cols", 0)
    if rows < 3 or not lines or used < 0.4 * len(lines):
        return None
    return table


def process_image_block(ctx: ProcessContext, block: dict) -> dict:
    """
    받는 값: 처리 상자, 이미지 블록
    돌려주는 값: 블록 결과 dict (image_path, ocr_text, ocr_confidence 포함)
    """
    result = base_result(block)
    crop = None

    if block.get("source") == "hwp":
        # HWP 안에 들어 있던 그림 파일을 PNG 로 바꿔 저장한다 (화면에서 형식 구분 없이 보여 주기 위해)
        src = read_source(ctx, block)
        name = src.get("image_file")
        if name:
            with Image.open(ctx.storage.source_dir / name) as im:
                im = im.convert("RGB")
                im.save(ctx.storage.block_image(block["block_id"]))
                crop = np.asarray(im)
    else:
        crop, offset = crop_block(ctx, block)

    image_path = ctx.storage.block_image(block["block_id"])
    lines, ocr_error = [], None
    if crop is not None:
        try:
            lines = ocr_lines(ctx, crop)
        except Exception as e:  # 그림 속 글자는 덤이므로, OCR 이 실패해도 이미지 저장 자체는 성공으로 둔다
            ocr_error = f"{type(e).__name__}: {e}"

    # 1단계가 인포그래픽을 그래프마다 나누면서 이미 값 표를 만들어 둔 블록 (charts.py)
    chart = block.get("chart_table")
    threshold = ctx.settings.OCR_CONFIDENCE_THRESHOLD
    if chart is None and block.get("label") == "chart" and lines:
        chart = chart_to_table(lines, threshold)
    elif chart is None and block.get("source") == "hwp" and lines:
        # HWP 그림은 레이아웃 모델을 거치지 않아 그래프인지 모른다 (label 이 hwp:picture).
        # 그래서 표 변환을 일단 시도해 보고, 모양이 맞을 때만 그래프로 본다 (막대 → 안 되면 원그래프).
        # 두 규칙 모두 짐작해 채우지 않아서(항목마다 값 개수가 같아야, 합이 100 이어야) 인포그래픽·로고는 None 이 된다
        chart = _hwp_chart(chart_to_table(lines, threshold) or parse_pie(lines, threshold), lines)

    # 그래프는 막대 위 값·축 눈금이 한 줄에 나란히 읽히는 게 자연스러워 예전 줄 순서로 둔다
    # (저장된 그림 40개 비교: 칸 단위로 읽으면 도식·인포그래픽은 좋아지고 막대·꺾은선 그래프는 값과 눈금이 섞였다).
    # 표 변환이 줄의 행 번호를 쓰므로 칸 단위 정렬은 변환 뒤에 한다
    is_chart = block.get("label") == "chart" or chart is not None
    if not is_chart:
        lines = _sort_image_reading_order(lines)

    # 차트 → 표 변환은 위에서 원래 줄을 그대로 쓰고, 화면에 보여 줄 "그림 속 글자"에서만 잡음을 뺀다
    lines, dropped = filter_noise_lines(lines, ctx.settings.IMAGE_OCR_MIN_CHARS, ctx.settings.IMAGE_OCR_MIN_CONFIDENCE, keep_short=is_chart)
    if block.get("source") == "text-layer" and crop is not None and ctx.pdf_path is not None:
        info = ctx.page_info(block["page"])
        stored = pdf_words_in_bbox(ctx.pdf_path, block["page"], block["bbox"], info["scale"])
        lines = merge_text_layer(lines, stored, offset)

    result.update(
        status="done",
        chart_table=chart,
        image_path=str(image_path.name) if image_path.exists() else None,
        ocr_text=join_lines(lines),
        ocr_confidence=aggregate_confidence(lines, ctx.settings.OCR_CONFIDENCE_AGG),
        lines=lines,
        ocr_dropped_lines=dropped,
        ocr_error=ocr_error,
        failure_detail=None if crop is not None else "문서에서 그림 데이터를 찾지 못했습니다 (자리표시자만 남김)",
        processed_at=now(),
    )
    return result

def _widest_gap(spans: list[tuple[float, float]]) -> tuple[float, float] | None:
    """구간들(줄 상자의 가로 또는 세로 범위) 사이에서 아무 줄도 걸치지 않은 가장 넓은 빈 틈."""
    spans = sorted(spans)
    best, end = None, spans[0][1]
    for a, b in spans[1:]:
        if a - end > 0 and (best is None or a - end > best[1] - best[0]):
            best = (end, a)
        end = max(end, b)
    return best


def _sort_image_reading_order(lines: list[dict]) -> list[dict]:
    """
    인포그래픽처럼 여러 열이 있는 그림은 행 단위가 아니라 열 단위로 읽는다 (XY-cut).
    가장 넓은 빈 틈 "하나"로 위/아래 또는 왼쪽/오른쪽으로 나누고, 나눈 쪽마다 다시 같은 방법으로 나눈다.
    더 나눌 틈이 없거나 한 줄뿐이면 sort_lines (위→아래, 왼→오른쪽).

    실제 사례(보도자료 인포그래픽 "2020 적극행정 주요사례", 세로 3칸 × 카드 4개):
    레이아웃용 sort_reading_order 는 한 방향의 틈을 한꺼번에 다 잘라서, 제목 아래를 자를 때 카드 사이 가로 틈까지
    잘려 세 칸의 같은 높이 줄이 섞였다. 가장 넓은 틈 하나씩만 자르면 칸 사이 틈(55~60px)이 카드 사이 틈보다 넓어서
    K-방역 1→4, 국민 안전·편의 1→4, 민생경제 1→4 순서가 된다.
    좌우 틈은 줄 두께의 1.5배 이상만 칸 사이로 본다 (띄어 쓴 낱말 사이 틈에서 자르지 않게).
    돌려주는 줄에는 행 번호("row")를 다시 매긴다 (같은 행 조각만 join_lines 에서 공백으로 이어지게).
    """
    if len(lines) < 6:
        return lines

    def box(line):
        return line.get("sort_box") or line["box"]

    heights = sorted(max(1.0, box(l)[3] - box(l)[1]) for l in lines)
    lh = heights[len(heights) // 2]

    def cut(group: list[dict]) -> list[list[dict]]:
        ordered = sort_lines(group)
        if len({l["row"] for l in ordered}) <= 1:
            return [ordered]  # 한 줄뿐이면 좌우로 나누지 않는다
        yg = _widest_gap([(box(l)[1], box(l)[3]) for l in group])
        xg = _widest_gap([(box(l)[0], box(l)[2]) for l in group])
        yw = yg[1] - yg[0] if yg and yg[1] - yg[0] >= 0.5 * lh else 0  # 위아래 문단 사이
        xw = xg[1] - xg[0] if xg and xg[1] - xg[0] >= 1.5 * lh else 0  # 좌우 칸 사이
        if not yw and not xw:
            return [ordered]
        mid, axis = ((yg[0] + yg[1]) / 2, 1) if yw >= xw else ((xg[0] + xg[1]) / 2, 0)
        first = [l for l in group if (box(l)[axis] + box(l)[axis + 2]) / 2 < mid]
        rest = [l for l in group if (box(l)[axis] + box(l)[axis + 2]) / 2 >= mid]
        return cut(first) + cut(rest)

    out: list[dict] = []
    for leaf in cut(lines):
        base = 1 + max((l["row"] for l in out), default=-1)
        out += [{**l, "row": base + l["row"]} for l in leaf]
    return out


def split_image_regions(lines: list[dict], width: int, height: int, max_lines: int) -> list[list[float]]:
    """
    AI OCR 전처리: 글자가 많은 그림을 칸·카드 조각으로 나눈다. 돌려주는 값: 읽기 순서대로 조각 영역 [x0, y0, x1, y1].
    _sort_image_reading_order 와 같은 방법(가장 넓은 빈 틈 하나씩)으로 자르되, 조각의 줄 수가 max_lines 이하가 되면 멈춘다.
    조각 경계는 틈의 가운데라서, PaddleOCR 이 못 읽은 글자도 그 조각 안에 들어가 AI 가 읽을 기회가 생긴다.
    나눌 필요가 없거나(줄 수가 적거나 틈이 없으면) 그림 전체 하나를 돌려준다.

    [왜] 비전 모델은 그림 전체를 정해진 크기로 줄여 보므로, 글자가 빽빽한 인포그래픽(줄 81개)을 통째로 보내면
    작은 글씨가 뭉개지고 긴 답을 쓰다 중간을 빼먹었다 (실제 사례: 보도자료 "2020 적극행정 주요사례").
    조각마다 보내면 글씨가 크게 보이고 답이 짧아진다.
    """
    whole = [[0.0, 0.0, float(width), float(height)]]
    if len(lines) <= max_lines:
        return whole
    heights = sorted(max(1.0, l["box"][3] - l["box"][1]) for l in lines)
    lh = heights[len(heights) // 2]

    def cut(rect: list[float], group: list[dict]) -> list[list[float]]:
        if len(group) <= max_lines:
            return [rect]
        yg = _widest_gap([(l["box"][1], l["box"][3]) for l in group])
        xg = _widest_gap([(l["box"][0], l["box"][2]) for l in group])
        yw = yg[1] - yg[0] if yg and yg[1] - yg[0] >= 0.5 * lh else 0
        xw = xg[1] - xg[0] if xg and xg[1] - xg[0] >= 1.5 * lh else 0
        if not yw and not xw:
            return [rect]
        mid, axis = ((yg[0] + yg[1]) / 2, 1) if yw >= xw else ((xg[0] + xg[1]) / 2, 0)
        first = [l for l in group if (l["box"][axis] + l["box"][axis + 2]) / 2 < mid]
        rest = [l for l in group if (l["box"][axis] + l["box"][axis + 2]) / 2 >= mid]
        a, b = list(rect), list(rect)
        a[axis + 2], b[axis] = mid, mid
        return cut(a, first) + cut(b, rest)

    regions = cut(whole[0], lines)
    # 경계에 걸친 글자가 잘리지 않게 조각을 줄 두께의 절반만큼 넓혀 조금씩 겹치게 한다
    pad = 0.5 * lh
    return [[max(0.0, r[0] - pad), max(0.0, r[1] - pad), min(float(width), r[2] + pad), min(float(height), r[3] + pad)]
            for r in regions]
