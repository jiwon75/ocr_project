"""
[2단계 — table 블록 처리]
표를 잘라서
  1) 표 구조 모델(SLANet_plus)로 행·열·병합 셀과 셀 위치를 알아내고
  2) 표 안의 글자 줄을 OCR(또는 PDF 텍스트 레이어)로 읽은 뒤
  3) 줄마다 "가장 많이 겹치는 셀"에 넣는다.
결과는 셀 목록(row, col, rowspan, colspan, text)으로 저장하고, Markdown/HTML 변환은 3단계에서 한다.

[왜 이렇게 나눴는지]
표를 통째로 OCR 하면 칸 구분이 사라져서 "항목 수량 Price 사과 10 ..." 처럼 한 줄로 뭉개진다.
구조(어디가 칸인지)와 내용(칸 안의 글자)을 따로 구한 뒤 합쳐야 표 모양이 유지된다.

[규칙 2] 셀 하나의 confidence 가 기준보다 낮으면 그 셀만 [추출 실패: p1-b003 r2c3] 로 표시한다.
표 전체를 실패로 만들면 잘 읽힌 다른 셀까지 잃고, 반대로 그냥 두면 틀린 글자가 결과에 섞이기 때문이다.
"""
import re

import numpy as np
from PIL import Image, ImageOps

from app.pipeline.processors.common import (
    ProcessContext,
    aggregate_confidence,
    base_result,
    clean_line,
    crop_block,
    join_lines,
    judge_text,
    meaningful_chars,
    now,
    read_lines,
    read_source,
    sort_lines,
)

_SPAN_RE = re.compile(r'(colspan|rowspan)\s*=\s*"?(\d+)"?')


def parse_table_tokens(tokens: list[str]) -> tuple[list[dict], int, int]:
    """
    SLANet 의 HTML 조각 목록 → 셀 목록.
      ["<tr>", "<td></td>", "<td", ' colspan="2"', ">", "</td>", "</tr>", ...]
    돌려주는 값: (셀 목록(<td> 순서), 행 수, 열 수). 각 셀 = {"row", "col", "rowspan", "colspan"}

    병합 셀 처리: 위 행의 rowspan 셀이 아래 행의 칸을 차지하고 있으므로, "이미 차지된 칸"을 기록해 두고
    다음 빈칸부터 배치한다. 이렇게 해야 병합이 있어도 각 셀의 실제 열 번호가 맞는다.
    """
    rows: list[list[dict]] = []
    current = None
    for tok in tokens:
        t = tok.strip()
        if t == "<tr>":
            rows.append([])
        elif t.startswith("<td"):
            if not rows:
                rows.append([])
            current = {"rowspan": 1, "colspan": 1}
            rows[-1].append(current)
            for name, value in _SPAN_RE.findall(t):
                current[name] = max(1, int(value))
        elif current is not None and ("colspan" in t or "rowspan" in t):
            for name, value in _SPAN_RE.findall(t):
                current[name] = max(1, int(value))

    occupied: set[tuple[int, int]] = set()
    cells = []
    for r, row in enumerate(rows):
        c = 0
        for cell in row:
            while (r, c) in occupied:
                c += 1
            cell["row"], cell["col"] = r, c
            for dr in range(cell["rowspan"]):
                for dc in range(cell["colspan"]):
                    occupied.add((r + dr, c + dc))
            cells.append(cell)
            c += cell["colspan"]
    n_rows = max((c["row"] + c["rowspan"] for c in cells), default=0)
    n_cols = max((c["col"] + c["colspan"] for c in cells), default=0)
    return cells, n_rows, n_cols


def _overlap_ratio(line_box, cell_box) -> float:
    """줄 상자 면적 중 셀과 겹치는 비율 (0~1)."""
    x1, y1 = max(line_box[0], cell_box[0]), max(line_box[1], cell_box[1])
    x2, y2 = min(line_box[2], cell_box[2]), min(line_box[3], cell_box[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(1e-6, (line_box[2] - line_box[0]) * (line_box[3] - line_box[1]))
    return inter / area


def assign_lines_to_cells(lines: list[dict], cell_boxes: list[list[float]], min_ratio: float = 0.5):
    """
    줄마다 가장 많이 겹치는 셀을 찾는다. 줄 면적의 min_ratio(절반)를 "넘게" 겹치는 셀이 없으면 어느 셀에도 넣지 않는다.
    (딱 절반씩 걸친 줄은 어느 칸인지 정할 근거가 없다)
    (애매한 줄을 가까운 셀에 억지로 넣는 것은 위치를 추측하는 것이라 하지 않는다. 결과 JSON 의 unassigned_lines 에 남긴다)
    돌려주는 값: (셀 번호 → 줄 목록, 배정 못 한 줄 목록)
    """
    per_cell: dict[int, list[dict]] = {}
    unassigned = []
    for line in lines:
        best, best_ratio = None, 0.0
        for i, cb in enumerate(cell_boxes):
            ratio = _overlap_ratio(line["box"], cb)
            if ratio > best_ratio:
                best, best_ratio = i, ratio
        if best is not None and best_ratio > min_ratio:
            per_cell.setdefault(best, []).append(line)
        else:
            unassigned.append(line)
    return per_cell, unassigned


def _ink_ratio(crop: np.ndarray, box: list[float]) -> float:
    """
    글자 상자 안쪽(가장자리 10~20% 뺀 곳)에서 "배경과 확실히 다른 점"의 비율.
    반투명 워터마크(흰 바탕 위 연한 회색)는 거의 0 이고 진짜 글자는 0.1~0.3 정도다. 흰 바탕이 아니면 1.0 (따지지 않음).
    """
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    region = crop[max(0, int(y1 + h * 0.2)):max(0, int(y2 - h * 0.2)), max(0, int(x1 + w * 0.1)):max(0, int(x2 - w * 0.1))]
    if region.size == 0:
        return 0.0
    rgb = region.reshape(-1, region.shape[-1])[:, :3].astype(int)
    gray = rgb.mean(axis=1)
    sat = rgb.max(axis=1) - rgb.min(axis=1)
    red = (rgb[:, 0] > 150) & (rgb[:, 1] < 120) & (rgb[:, 2] < 120)
    if np.median(gray) < 235 or ((sat > 60) & ~red).mean() > 0.05:
        # 흰 바탕이 아니거나 색 글자다(배너 등). 워터마크는 흰 표 바탕 위의 연한 회색 글자라서 여기서는 따지지 않는다
        # (실제 사례: 배너 글자 "누구나 평생 마르지 않는" 이 워터마크로 지워졌다)
        return 1.0
    # 흰 바탕: 진한 무채색 점만 글자. 연한 회색 칸 선·워터마크(밝기 150 이상)와 빨간 테두리(채도 큼)는 빼고 센다
    return float(((gray < 150) & (sat < 60)).mean())


# 진짜 글자는 0.07 이상(얇은 "1"·"7" 도 0.2 넘음), 워터마크는 0~0.055 였다 (오일 제원 표에서 잰 값).
# 표마다 비교(중앙값의 30%)하는 방식은 어두운 표에서 "1" 같은 얇은 글자까지 지워서 고정값으로 바꿨다
WATERMARK_INK_RATIO = 0.065


def drop_stray_lines(lines: list[dict], crop: np.ndarray, bbox: list[float], offset: tuple[float, float]):
    """
    표 칸에 들어가면 안 되는 OCR 줄을 뺀다. (실제 사례: "그랑 콜레오스 오일 제원" 캡처)
      1) 블록 밖 줄: 자를 때 둔 여백(CROP_PADDING_PX)에 걸린 위 블록 글자 ("…확인하십시오" 가 표 제목처럼 붙었다)
      2) 워터마크: 표 위에 반투명하게 반복해 찍힌 "Oiltop" 이 "Oiton", "Ttop", "op" 로 읽혀 칸마다 끼었다.
         글자 모양으로는 구분이 안 돼서, 획이 진한지(_ink_ratio)를 같은 표의 다른 줄과 비교한다
      3) 다른 줄 2개 이상을 품은 큰 상자: 검출이 두 행을 한 상자로 잡아 "4.3"/"6.65" 위에 "43" 이 또 생겼다
    돌려주는 값: (남길 줄, 버린 줄 — 버린 이유 "drop_reason" 포함)
    """
    if not lines:
        return lines, []
    ox, oy = offset
    bx1, by1, bx2, by2 = bbox[0] - ox, bbox[1] - oy, bbox[2] - ox, bbox[3] - oy
    ratios = [_ink_ratio(crop, l["box"]) for l in lines]
    keep, dropped = [], []
    for i, (line, ratio) in enumerate(zip(lines, ratios)):
        x1, y1, x2, y2 = line["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inner = sum(1 for j, o in enumerate(lines) if j != i and _overlap_ratio(o["box"], line["box"]) > 0.8)
        if not (bx1 <= cx <= bx2 and by1 <= cy <= by2):
            reason = "outside_block"
        elif ratio < WATERMARK_INK_RATIO:
            reason = "faint_watermark"
        elif inner >= 2:
            reason = "covers_other_lines"
        else:
            keep.append(line)
            continue
        dropped.append({**line, "drop_reason": reason})
    return keep, dropped


# ---------------------------------------------------------------------
# 칸 선(괘선)으로 표 만들기
# ---------------------------------------------------------------------


_BULLET_PREFIX_RE = re.compile(r"^[\s·•∙●▪◦‧・]+")


_MISREAD_BULLETS = set("+*×xo°")


def _misread_bullet(line: dict, lines: list[dict]) -> bool:
    """
    "•" 를 다른 기호로 잘못 읽은 조각인지: 기호 한 글자이고, 신뢰도가 낮고(0.8 미만), 같은 높이 바로 오른쪽에 글자 줄이 붙어 있다.
    (실제 사례: 오류 리스트 7행 SQLD 요약노트 3쪽 p3-b010 — "• GROUP BY, HAVING 절" 의 "•" 가 "+"(0.59) 로 따로 읽혀
     칸 선 표가 "선 없는 열이 더 있다" 고 보고 포기했다. 그 결과 구조 모델 표가 쓰여 "SQL 활용" 과 "관리 구문" 칸이 합쳐졌다)
    표 안 값 "+" 처럼 신뢰도가 높거나 옆에 붙은 글자가 없는 기호는 그대로 둔다.
    """
    t = (line.get("text") or "").strip()
    conf = line.get("confidence")
    if len(t) != 1 or t not in _MISREAD_BULLETS or conf is None or conf >= 0.8:
        return False
    x1, y1, x2, y2 = line["box"]
    hgt = max(y2 - y1, 1)
    for o in lines:
        if o is line or meaningful_chars(o.get("text")) < 2:
            continue
        ox1, oy1, ox2, oy2 = o["box"]
        same_row = min(y2, oy2) - max(y1, oy1) > 0.5 * min(hgt, oy2 - oy1)
        if same_row and ox1 > x1 and ox1 - x2 <= 2 * hgt:  # 오른쪽 줄 상자가 기호와 살짝 겹쳐 잡히기도 한다
            return True
    return False


def drop_bullet_marks(lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    표 칸 글자 앞의 글머리 기호(·, • 등)를 뗀다. 기호만 따로 잡힌 조각은 줄에서 뺀다. 돌려주는 값: (남길 줄, 뺀 줄)
    (실제 사례: SQLD 요약노트 3쪽 "변경 후" 표 — 칸마다 • 가 있는데 OCR 이 어떤 칸은 "·함수" 로 붙여 읽고,
     어떤 칸은 "·" 를 따로 한 조각으로 읽었다. 따로 잡힌 "·" 가 "GROUP BY, HAVING 절" 옆에 나란히 있어서
     칸 선으로 표를 나누는 방법(ruled_grid)이 "선 없는 열이 더 있다" 고 보고 포기했고, 표가 크게 어긋났다)
    [규칙 2] 원래 읽은 글자는 ocr_raw_text 로 남긴다.
    """
    kept, dropped = [], []
    for l in lines:
        text = l.get("text") or ""
        if text.strip() and not _BULLET_PREFIX_RE.sub("", text):  # 글머리 기호만 있는 조각 ("-" 같은 값은 그대로 둔다)
            dropped.append({**l, "drop_reason": "bullet_mark"})
            continue
        if _misread_bullet(l, lines):
            dropped.append({**l, "drop_reason": "bullet_mark"})
            continue
        stripped = _BULLET_PREFIX_RE.sub("", text)
        kept.append(l if stripped == text else {**l, "text": stripped, "ocr_raw_text": l.get("ocr_raw_text") or text})
    return kept, dropped


def _rule_mask(crop: np.ndarray) -> np.ndarray:
    """
    칸 선일 수 있는 점: 흰 배경보다 어두운 무채색(연한 회색 선 포함) 또는 빨간 강조 테두리.
    강조 테두리가 칸 선 바로 위에 덧그려져 회색 선을 가리는 경우가 많아 빨간색도 선으로 본다.
    """
    rgb = crop[:, :, :3].astype(int)
    gray = rgb.mean(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    red = (rgb[:, :, 0] > 150) & (rgb[:, :, 1] < 120) & (rgb[:, :, 2] < 120)
    return ((gray < 215) & (sat < 40)) | red


def _runs(profile: np.ndarray, threshold: float, merge_px: int = 4) -> list[float]:
    """profile 값이 threshold 이상인 위치들을 붙어 있는 덩어리로 묶어 가운데 위치 목록으로 돌려준다."""
    idx = np.flatnonzero(profile >= threshold)
    out, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i - prev <= merge_px:
            prev = i
        else:
            out.append((start + prev) / 2)
            start = prev = i
    if start is not None:
        out.append((start + prev) / 2)
    return out


def _nest_sub_tables(cell: dict, mask: np.ndarray) -> None:
    """
    칸 안에 작은 표(표 안의 표)가 있으면 찾아서 cell["sub_tables"] 로 만들고, 칸 글자에는 행마다 "학번 | 이름 | ..." 한 줄로 넣는다.
    실제 사례: SQLD 요약노트 8쪽 "갱신 이상" 칸 안의 "학번 | 이름 | 학과 | 과목" 표. 나란한 줄 때문에 표 전체가 무너졌다.
    방법: 칸의 줄을 행으로 묶어 "줄이 2개 이상 나란한 행" 이 2행 이상 이어지고, 그 범위에 안쪽 표의 가로 선이
    2개 이상 있으면 안쪽 표로 본다. (선이 없으면 바깥 표의 세로 선이 빠진 것일 수 있어 건드리지 않는다)
    열은 그 행들의 줄 가로 범위를 겹치는 것끼리 합쳐 만든다. 줄 하나가 두 열에 걸치면 표가 아니라고 보고 그대로 둔다.
    """
    lines = sort_lines(cell["_lines"])
    rows: dict[int, list[dict]] = {}
    for l in lines:
        rows.setdefault(l["row"], []).append(l)
    order = sorted(rows)
    runs, cur = [], []
    for r in order:
        if len(rows[r]) >= 2:
            cur.append(r)
            continue
        if len(cur) >= 2:
            runs.append(cur)
        cur = []
    if len(cur) >= 2:
        runs.append(cur)
    if not runs:
        return
    keep = [l for l in lines]
    subs = []
    for run in runs:
        members = [l for r in run for l in rows[r]]
        spans: list[list[float]] = []
        for x0, x1 in sorted([l["box"][0], l["box"][2]] for l in members):
            if spans and x0 <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], x1)
            else:
                spans.append([x0, x1])
        if len(spans) < 2:
            continue
        x0, x1 = int(spans[0][0]), int(spans[-1][1])
        y0 = max(0, int(min(l["box"][1] for l in members)) - 15)
        y1 = int(max(l["box"][3] for l in members)) + 15
        if len(_runs(mask[y0:y1, x0:x1].mean(axis=1), 0.8)) < 2:
            continue
        table_rows = []
        for r in run:
            texts = [""] * len(spans)
            for l in rows[r]:
                i = next(i for i, (a, b) in enumerate(spans) if a <= l["box"][0] and l["box"][2] <= b)
                texts[i] = (texts[i] + " " + l["text"]).strip()
            table_rows.append(texts)
            row_lines = rows[r]
            confs = [l["confidence"] for l in row_lines if l.get("confidence") is not None]
            keep = [l for l in keep if l not in row_lines]
            keep.append({"text": " | ".join(texts), "confidence": min(confs) if confs else None,
                         "box": [min(l["box"][0] for l in row_lines), min(l["box"][1] for l in row_lines),
                                 max(l["box"][2] for l in row_lines), max(l["box"][3] for l in row_lines)],
                         "sub_table_row": True})
        subs.append({"n_rows": len(table_rows), "n_cols": len(spans), "rows": table_rows,
                     "text": "\n".join(" | ".join(r) for r in table_rows)})
    if subs:
        cell["_lines"] = keep
        cell["sub_tables"] = subs


def _vertical_edges(ink: np.ndarray, min_len: int) -> list[tuple[float, int, int]]:
    """세로로 min_len 이상 이어진 진한 선 (x, 위, 아래). 붙어 있는 몇 픽셀 폭의 선은 하나로 합친다."""
    edges = []
    for x in range(ink.shape[1]):
        col = ink[:, x]
        y = 0
        while y < len(col):
            if not col[y]:
                y += 1
                continue
            start = y
            while y < len(col) and col[y]:
                y += 1
            if y - start >= min_len:
                edges.append([x, x, start, y - 1])
    merged: list[list] = []
    for e in edges:
        m = next((m for m in merged if e[0] - m[1] <= 2 and abs(e[2] - m[2]) <= 4 and abs(e[3] - m[3]) <= 4), None)
        if m:
            m[1] = e[0]
        else:
            merged.append(e)
    return [((a + b) / 2, y0, y1) for a, b, y0, y1 in merged]


def find_boxes(crop: np.ndarray, line_h: float) -> list[list[float]]:
    """
    그림 속 테두리 상자(네모·둥근 네모)를 찾는다. 높이가 비슷한 세로 선 두 개를 짝지어 왼쪽·오른쪽 테두리로 보고,
    그 사이 위·아래에 가로 테두리가 있어야 상자로 인정한다. 다른 상자 안에 들어간 상자는 뺀다(가장 바깥만).
    """
    if crop is None or crop.ndim != 3 or line_h <= 0:
        return []
    gray = crop[:, :, :3].astype(int).mean(axis=2)
    ink = gray < 170
    edges = _vertical_edges(ink, int(1.5 * line_h))
    boxes = []
    for i, (xa, ya0, ya1) in enumerate(edges):
        for xb, yb0, yb1 in edges[i + 1:]:
            if xb - xa < 3 * line_h or abs(ya0 - yb0) > 6 or abs(ya1 - yb1) > 6:
                continue
            x0, x1 = int(xa + 0.2 * (xb - xa)), int(xb - 0.2 * (xb - xa))

            def border(rows):
                return next((y for y in rows if 0 <= y < ink.shape[0] and ink[y, x0:x1].mean() >= 0.8), None)

            top = border(range(min(ya0, yb0), min(ya0, yb0) - 25, -1))
            bottom = border(range(max(ya1, yb1), max(ya1, yb1) + 25))
            if top is not None and bottom is not None:
                boxes.append([xa, float(top), xb, float(bottom)])
    return [b for b in boxes if not any(o is not b and o[0] <= b[0] and o[1] <= b[1] and o[2] >= b[2] and o[3] >= b[3]
                                        for o in boxes)]


def _box_sections(crop: np.ndarray, box: list[float], lines: list[dict]) -> list[float]:
    """상자 안을 가로 칸막이 선이나 배경색이 바뀌는 곳으로 나눈 경계 y 목록. 배경색은 글자가 없는 픽셀로만 잰다."""
    x0, y0, x1, y1 = (int(v) for v in box)
    a, b = x0 + 4, x1 - 3
    region = crop[y0 + 2:y1 - 1, a:b, :3].astype(int).mean(axis=2)
    if region.size == 0:
        return []
    text = np.zeros(region.shape, bool)
    for l in lines:
        lx0, ly0, lx1, ly1 = (int(v) for v in l["box"])
        text[max(0, ly0 - y0 - 2):max(0, ly1 - y0 - 2), max(0, lx0 - a):max(0, lx1 - a)] = True
    line_rows = (region < 170).mean(axis=1) >= 0.8
    med = np.array([np.median(r[~t]) if (~t).any() else np.median(r) for r, t in zip(region, text)])
    change = np.abs(np.diff(med, prepend=med[0])) > 12
    return [y0 + 2 + y for y in _runs((line_rows | change).astype(float), 1.0, merge_px=3)]


def nest_boxes(cells: list[dict], crop: np.ndarray) -> None:
    """
    칸 안의 테두리 상자를 칸 안의 작은 표(cell["sub_tables"])로 만든다. 칸 글자는 그대로 둔다.
    실제 사례: SQLD 요약노트 10쪽 "IE 표기법 / 바커 표기법" 표 — 칸 안의 개체 상자("주문" / 주문번호 / 주문금액·주문최소금액)가
    글 줄로만 나와 상자 모양(머리칸·칸막이)이 사라졌다.
      - 상자 밖 글자(상자 위의 개체 이름 "주문" 등)는 상자에 넣지 않는다. 상자 테두리 안의 글자만 안쪽 표가 된다
      - 상자 안은 칸막이 선이나 배경색이 바뀌는 곳으로 행을 나눈다 (칸막이가 없으면 한 행)
      - 칸의 글자 전부를 품은 상자는 칸 테두리 자체일 수 있어 건드리지 않는다. 이미 안쪽 표를 찾은 칸도 건드리지 않는다
    """
    all_lines = [l for c in cells for l in c.get("_lines", [])]
    if crop is None or not all_lines:
        return
    line_h = float(np.median([l["box"][3] - l["box"][1] for l in all_lines]))
    for box in find_boxes(crop, line_h):
        inside = [l for l in all_lines if _inside_box(l["box"], box)]
        cell = next((c for c in cells if inside and all(l in c["_lines"] for l in inside)), None)
        if cell is None or len(inside) < 2 or cell.get("sub_tables") or len(inside) == len(cell["_lines"]):
            continue
        inside = sort_lines(inside)
        if len({l["row"] for l in inside}) != len(inside):
            continue  # 나란한 줄이 있으면(여러 열) 여기서 다루지 않는다
        bounds = [box[1]] + _box_sections(crop, box, inside) + [box[3]]
        rows = []
        for a, b in zip(bounds, bounds[1:]):
            part = [l["text"] for l in inside if a <= (l["box"][1] + l["box"][3]) / 2 < b]
            if part:
                rows.append(["\n".join(part)])
        texts = [l["text"] for l in inside]
        cell["sub_tables"] = [{"n_rows": len(rows), "n_cols": 1, "rows": rows, "text": "\n".join(texts)}]


def _inside_box(b: list[float], box: list[float]) -> bool:
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def ruled_grid(crop: np.ndarray, lines: list[dict]) -> dict | None:
    """
    칸 선이 그려진 표에서 선 위치로 행·열·병합 칸을 찾는다. 선이 부족하면 None (다른 방법을 쓴다).
    (실제 사례: "그랑 콜레오스 오일 제원" 표. 구조 모델은 5열로 잘못 나누고, 글자 줄 방법은 "연료" 처럼
     두 행에 걸친 병합 칸 때문에 행을 못 나눴다. 연한 회색 칸 선은 사람 눈에는 분명하다)
    방법
      1) 표 높이의 60% 이상 이어진 세로 선 → 열 경계
      2) 열마다 그 열 폭의 70% 이상 이어진 가로 선 → 그 열의 칸 경계. 모든 열의 경계를 모으면 전체 행 경계
         어떤 열에 가로 선이 없는 행 경계는 그 열의 칸이 위아래로 병합된 것 (rowspan)
      3) 칸 안 세로 선이 칸 높이의 절반도 안 되면 옆 칸과 가로로 병합된 것 (colspan, 예: 머리글 "항목")
      4) OCR 줄은 가운데 점이 들어간 칸에 넣는다. 표 위/아래 줄은 표 제목/표 밖 글자
    돌려주는 값: grid_from_lines 와 같은 모양 {"cells", "n_rows", "n_cols", "head", "tail"}
    """
    if crop is None or crop.ndim != 3 or not lines:
        return None
    mask = _rule_mask(crop)
    h, w = mask.shape
    vx = _runs(mask.mean(axis=0), 0.6)
    # 왼쪽·오른쪽 테두리가 없는 표(가로 선만 끝까지 긋고 가운데 세로 선 하나로 나눈 표)는 표 양 끝을 테두리로 본다
    full_rows = _runs(mask.mean(axis=1), 0.9)
    if 1 <= len(vx) < 3 and len(full_rows) >= 2:
        vx = sorted(vx + [x for x in (0.0, w - 1.0) if all(abs(x - v) > 15 for v in vx)])
    if len(vx) < 3:
        return None
    cols = [(a, b) for a, b in zip(vx, vx[1:]) if b - a > 15]
    if len(cols) < 2:
        return None
    col_rules = []
    for a, b in cols:
        x1, x2 = int(a) + 3, int(b) - 2
        col_rules.append(_runs(mask[:, x1:x2].mean(axis=1), 0.7))
    # 전체 행 경계 = 모든 열의 가로 선을 모아 가까운 것끼리 합친 것
    ys = sorted(y for rules in col_rules for y in rules)
    bounds: list[float] = []
    for y in ys:
        if bounds and y - bounds[-1] <= 5:
            continue
        bounds.append(y)
    if len(bounds) < 3:
        return None
    n_rows, n_cols = len(bounds) - 1, len(cols)

    def near(y, rules):
        return any(abs(y - r) <= 5 for r in rules)

    # 열마다 칸 나누기 (행 병합). 맨 위·맨 아래 테두리가 없는 열도 표 전체 테두리를 쓴다
    cells, owner = [], {}
    for c, rules in enumerate(col_rules):
        r = 0
        while r < n_rows:
            span = 1
            while r + span < n_rows and not near(bounds[r + span], rules):
                span += 1
            cells.append({"row": r, "col": c, "rowspan": span, "colspan": 1,
                          "box": [cols[c][0], bounds[r], cols[c][1], bounds[r + span]], "_lines": []})
            r += span
    # 가로 병합: 두 칸이 같은 행 범위이고 사이 세로 선이 거의 없으면 합친다
    merged = True
    while merged:
        merged = False
        for cell in cells:
            right = next((o for o in cells if o["col"] == cell["col"] + cell["colspan"] and o["row"] == cell["row"]
                          and o["rowspan"] == cell["rowspan"]), None)
            if right is None:
                continue
            x = int(cols[cell["col"] + cell["colspan"] - 1][1])
            y1, y2 = int(cell["box"][1]) + 3, int(cell["box"][3]) - 2
            if y2 > y1 and mask[y1:y2, max(0, x - 2):x + 3].any(axis=1).mean() < 0.5:
                cell["colspan"] += right["colspan"]
                cell["box"][2] = right["box"][2]
                cells.remove(right)
                merged = True
                break
    head, tail, outside = [], [], 0
    for line in lines:
        x1, y1, x2, y2 = line["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if cy < bounds[0]:
            head.append(line)
            continue
        if cy > bounds[-1]:
            tail.append(line)
            continue
        cell = next((c for c in cells if c["box"][0] <= cx <= c["box"][2] and c["box"][1] <= cy <= c["box"][3]), None)
        if cell is None:
            outside += 1
            tail.append(line)
            continue
        cell["_lines"].append(line)
    inside = len(lines) - len(head) - len(tail)
    # 선으로 만든 칸에 글자 대부분이 들어가야 믿는다. 아니면(선이 표가 아닌 다른 것) 다른 방법에 맡긴다
    if inside < 4 or outside > 0.1 * inside:
        return None
    # 글자가 하나도 없는 열이 있으면 표가 아닌 선(배너 테두리·화면 경계)까지 열로 잡은 것이다
    filled_cols = {col for c in cells if c["_lines"] for col in range(c["col"], c["col"] + c["colspan"])}
    if filled_cols != set(range(n_cols)):
        return None
    # 칸 안에 작은 표가 들어 있으면(표 안의 표) 그 부분은 안쪽 표로 따로 만든다
    for c in cells:
        _nest_sub_tables(c, mask)
    # 한 칸에 같은 높이의 줄이 나란히 2개 이상이면 선 없는 열이 더 있는 것이다 (머리글 줄에 세로 선이 없는 표)
    for c in cells:
        ls = c["_lines"]
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                a, b = ls[i]["box"], ls[j]["box"]
                if min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1]):
                    return None
    for cell in cells:
        cell["box"] = [round(v, 1) for v in cell["box"]]
    cells.sort(key=lambda c: (c["row"], c["col"]))
    return {"cells": cells, "n_rows": n_rows, "n_cols": n_cols, "head": head, "tail": tail}


def process_table_block(ctx: ProcessContext, block: dict) -> dict:
    """
    받는 값: 처리 상자, 표 블록
    돌려주는 값: 블록 결과 dict. result["table"] = {"n_rows", "n_cols", "cells": [...]}
    """
    result = base_result(block)
    threshold = ctx.settings.OCR_CONFIDENCE_THRESHOLD

    if block.get("source") == "hwp":
        # HWP 는 셀 구조와 글자가 파일에 정확히 들어 있다. 모델이 필요 없다
        table = read_source(ctx, block).get("table") or {"n_rows": 0, "n_cols": 0, "cells": []}
        for cell in table["cells"]:
            cell.update(confidence=None, status="done" if cell.get("text") else "empty", raw_text=cell.get("text", ""))
        result.update(source="hwp", status="done", table=table, raw_text=_plain(table), processed_at=now())
        return result

    crop, offset = crop_block(ctx, block)
    structure = ctx.engines.table_structure(crop)
    lines, source = read_lines(ctx, block, crop, offset)
    if source == "ocr":
        lines, dropped = drop_stray_lines(lines, crop, block["bbox"], offset)
        lines, bullets = drop_bullet_marks(lines)
        dropped = (dropped or []) + bullets
        if dropped:
            result["dropped_lines"] = dropped  # [규칙 2] 버린 줄도 결과 JSON 에는 남긴다 (화면·결과 파일에만 안 씀)
    lines = sort_lines(lines)
    result.update(source=source, lines=lines, raw_text=join_lines(lines), structure_score=structure["score"])

    cells, n_rows, n_cols = parse_table_tokens(structure["tokens"])
    cell_boxes = structure["cells"][: len(cells)]
    structure_ok = bool(cells) and len(cell_boxes) >= len(cells) and structure["score"] >= ctx.settings.TABLE_STRUCTURE_THRESHOLD
    # 이미지 OCR 은 글자 줄 위치로도 표 칸을 만들어 본다. 구조 모델이 틀렸을 때 대신 쓰기 위해서다
    # 디지털 PDF 에서 우리가 글자 위치로 찾은 표(uncovered_table, 선 없는 "이름 / 값" 사양표)도 글자 줄로 칸을 만든다.
    # 선이 없는 표는 구조 모델이 칸을 거의 못 나눈다
    from_lines = source == "ocr" or block.get("label") == "uncovered_table"
    # 디지털 PDF 의 표도 글자 줄 표를 만들어 두고, 구조 모델이 열을 놓쳤을 때만 쓴다 (아래 missed_columns)
    line_grid = grid_from_lines(lines) if from_lines or source == "text-layer" else None
    force_lines = source == "text-layer" and line_grid is not None
    # 칸 선이 그려진 이미지 표는 선 위치로 칸을 만든다 (가장 정확하다. 병합 칸도 선이 없는 곳으로 알 수 있다)
    ruled = ruled_grid(crop, lines) if source == "ocr" else None
    # 디지털 PDF 표도 칸 선 표를 만들어 두고, 구조 모델 결과가 글자를 표 밖으로 흘렸을 때만 쓴다 (아래)
    ruled_backup = ruled_grid(crop, lines) if source == "text-layer" else None

    if structure_ok:
        per_cell, unassigned = assign_lines_to_cells(lines, cell_boxes)
        for i, cell in enumerate(cells):
            cell["box"] = cell_boxes[i]
            cell["_lines"] = per_cell.get(i, [])
    agrees = structure_ok and line_grid is not None and structure_agrees(cells, line_grid)
    if structure_ok:
        # 구조 모델 결과 다듬기: 엇갈린 열 합치기 → 맨 위·아래의 "글자가 한 칸뿐인 행"(제목·배너·단위 표시)을 표 밖으로
        cells, n_rows, n_cols, caption_cell = tidy_table(cells, n_rows, n_cols)
        cells, n_rows, head_extra, tail_extra = _strip_sparse_edge_rows(cells, n_rows)
    # 디지털 PDF 표에서 구조 모델이 열 하나를 통째로 놓친 경우: 글자 줄로는 열이 더 많고 행 수는 같다.
    # (실제 사례: SQLD 요약노트 3쪽 "과목 | 문항 수 | 배점 | 과락기준 | 검정시간" 을 4열로 읽어
    #  "8점 미만" 이 배점 칸에 붙고 "과락기준", "32점 미만" 은 표 밖으로 나왔다)
    missed_columns = (
        source == "text-layer" and not from_lines and line_grid is not None and structure_ok
        and line_grid["n_cols"] > n_cols and line_grid["n_rows"] == n_rows
    )
    if source == "text-layer" and not from_lines and not missed_columns:
        line_grid = None  # 그 밖의 디지털 PDF 표는 지금처럼 구조 모델 결과를 쓴다
    use_lines = line_grid is not None and (
        missed_columns
        or force_lines
        or not structure_ok
        or not agrees
        # 다듬은 뒤에도 열 수가 글자 줄 표와 다르면(제목·배너까지 표로 잡아 열이 늘어난 경우) 글자 줄 표를 쓴다
        or n_cols != line_grid["n_cols"]
    )
    if ruled is not None:
        cells, n_rows, n_cols = ruled["cells"], ruled["n_rows"], ruled["n_cols"]
        caption_lines, unassigned = ruled["head"], ruled["tail"]
        result["grid_source"] = "rules"
    elif use_lines:
        # 구조 모델이 서로 다른 행의 글자를 한 칸에 넣었다 = 행·열을 잘못 나눴다. 글자 줄 위치로 만든 칸을 쓴다
        cells, n_rows, n_cols = line_grid["cells"], line_grid["n_rows"], line_grid["n_cols"]
        caption_lines, unassigned = line_grid["head"], line_grid["tail"]
        cells = mark_row_spans(cells, n_rows)
        result["grid_source"] = "lines"
    elif structure_ok:
        caption_lines = (caption_cell.pop("_lines") if caption_cell is not None else []) + head_extra
        # 칸 상자가 첫 줄에만 딱 맞게 잡혀 둘째 줄부터("ex) ..." 같은 예시 줄) 칸 밖으로 빠진 경우 같은 칸에 이어 붙인다
        unassigned = attach_continuation_lines(cells, n_cols, unassigned)
        # 칸에 못 들어간 줄 중 표 첫 행보다 위에 있는 것(화면 제목 옆 배너 등)은 표 위에, 나머지는 표 아래에 쓴다
        top = min((l["box"][1] for c in cells for l in c["_lines"]), default=0)
        caption_lines += [l for l in unassigned if l["box"][3] <= top]
        unassigned = [l for l in unassigned if l["box"][3] > top] + tail_extra
        # 구조 모델이 맨 위·아래 행을 통째로 놓쳐 그 행 글자가 표 밖으로 나온 경우, 열 자리에 맞으면 행으로 되살린다
        cells, n_rows, caption_lines, unassigned = recover_edge_rows(cells, n_rows, n_cols, caption_lines, unassigned)
        result["grid_source"] = "structure"
        # 디지털 PDF 표인데 구조 모델 결과로는 글자가 표 밖(위·아래)으로 남으면, 칸 선으로 만든 표가 모든 글자를 칸에
        # 넣을 때 그것을 쓴다. (실제 사례: SQLD 요약노트 8쪽 "삽입/갱신/삭제 이상" 표 — "갱신 이상" 칸 안의 작은 표 때문에
        # 구조 모델이 9행 5열로 잘못 나눠 "삭제 이상" 행이 통째로 표 밖으로 나왔다)
        if ruled_backup is not None and (caption_lines or unassigned) and not (ruled_backup["head"] or ruled_backup["tail"]):
            cells, n_rows, n_cols = ruled_backup["cells"], ruled_backup["n_rows"], ruled_backup["n_cols"]
            caption_lines, unassigned = [], []
            result["grid_source"] = "rules"
    elif ruled_backup is not None:
        cells, n_rows, n_cols = ruled_backup["cells"], ruled_backup["n_rows"], ruled_backup["n_cols"]
        caption_lines, unassigned = ruled_backup["head"], ruled_backup["tail"]
        result["grid_source"] = "rules"
    else:
        # 구조도 못 알아내고 글자 줄로도 표 모양이 안 나오면 표 전체를 실패로 둔다.
        # 글자만 한 줄로 이어 붙이면 표의 의미가 망가지기 때문
        result.update(
            status="failed",
            failure_reason="table_structure_failed",
            failure_detail=f"표 구조 인식 실패 (cells={len(cells)}, boxes={len(structure['cells'])}, score={structure['score']:.3f})",
            processed_at=now(),
        )
        return result


    # 칸 선으로 만든 표(rules)는 다시 읽지 않는다. 다시 읽기는 "그 행 글자들의 세로 범위" 로 자르는데,
    # 병합 칸("변속기 오일")이 있으면 범위가 여러 행으로 넓어져 "4.3" 이 아래 행 "6.65" 와 섞여 "43" 으로 바뀌었다
    if source == "ocr" and result.get("grid_source") != "rules":
        reread = reread_empty_cells(ctx, crop, cells, threshold)
        if reread:
            lines = sort_lines(lines + reread)
            result.update(lines=lines, raw_text=join_lines(lines))

    agg = ctx.settings.OCR_CONFIDENCE_AGG
    # 표 칸은 글자가 짧고 머리칸에 꾸밈 글꼴이 많아 점수가 낮게 나온다. 그래서 칸 판정 기준만 따로 둔다
    cell_threshold = ctx.settings.TABLE_CELL_CONFIDENCE_THRESHOLD
    failed_cells = 0
    # 칸 안에 테두리 상자(개체 상자 그림 등)가 있으면 칸 안의 작은 표로 남긴다
    nest_boxes(cells, crop)
    heads = header_rows(cells, n_rows)  # 칸 줄(_lines)을 꺼내기 전에 정한다
    for cell in cells:
        cell_lines = sort_lines(cell.pop("_lines"))
        text = join_lines(cell_lines)
        confidence = aggregate_confidence(cell_lines, agg)
        cell["raw_text"] = text  # [규칙 2] 원본 OCR 결과는 항상 남긴다
        cell["confidence"] = confidence
        if not cell_lines:
            cell.update(text="", status="empty")  # 원래 비어 있는 칸. 실패가 아니다
            continue
        ok, reason = judge_text(text, confidence, cell_threshold)
        cell.update(text=text if ok else None, status="done" if ok else "failed", failure_reason=reason)
        if not ok and reason == "low_confidence" and ctx.settings.TABLE_SHOW_UNCERTAIN_TEXT:
            # 표 칸은 [추출 실패] 대신 읽은 글자에 (?) 를 붙여 보여 준다. 칸이 비면 표를 읽기 어렵기 때문.
            # status 는 그대로 failed 라서 화면의 실패 셀 수·재시도 버튼은 그대로 동작한다
            cell["uncertain_text"] = text
        failed_cells += 0 if ok else 1

    table = {"n_rows": n_rows, "n_cols": n_cols, "cells": cells, "header_rows": heads}

    # 표 위쪽 글자(제목·배너)와 표 영역 안이지만 칸 밖인 글자(자막·단위 표시)는 버리지 않고 3단계에서 표 위·아래에 쓴다.
    # 줄(같은 높이)마다 한 조각으로 만든다. 신뢰도 기준 미달인 조각(로고 일부·아이콘 등 잡음)은 결과에 넣지 않고
    # JSON 의 noise_lines 에 남긴다 — 칸 밖의 짧은 잡음까지 [추출 실패] 로 찍으면 결과가 읽기 어려워지기 때문
    head, noise_head = _row_pieces(caption_lines, threshold, agg)
    outside, noise_tail = _row_pieces(unassigned, threshold, agg)
    if head:
        table["head_text"] = head
    result["noise_lines"] = noise_head + noise_tail

    result.update(
        status="done",
        table=table,
        failed_cells=failed_cells,
        unassigned_lines=unassigned,
        outside_text=outside,
        confidence=aggregate_confidence(lines, agg),
        processed_at=now(),
    )
    return result


# ---------------------------------------------------------------------
# 글자 줄 위치로 표 칸 만들기
# 구조 모델(SLANet_plus)은 영상 캡처처럼 배경이 복잡한 표에서 칸 높이를 여러 행에 걸치게 잡아
# 순위 1~5 가 한 칸에 뭉치거나 행이 밀리는 일이 있다. 반면 글자 검출·인식은 거의 정확했다.
# 그래서 글자 줄을 세로 위치로 묶어 행을, 가로 위치로 묶어 열을 만든다. (병합 칸은 표현하지 못한다)
# ---------------------------------------------------------------------


def _x_overlap(a: list[float], b: list[float]) -> float:
    """두 가로 구간이 겹치는 길이를 짧은 쪽 길이로 나눈 값 (0~1)."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    return max(0.0, inter) / max(1e-6, min(a[1] - a[0], b[1] - b[0]))


def grid_from_lines(lines: list[dict]) -> dict | None:
    """
    받는 값: sort_lines 를 거친 줄 목록 (줄마다 "row" 가 있다)
    돌려주는 값: {"cells", "n_rows", "n_cols", "head", "tail"} 또는 None(표 모양이 안 나올 때)
      head: 표 위쪽 줄(제목 후보), tail: 표 아래쪽 줄(자막·주석 등)
    방법
      1) 줄 수가 가장 흔한 행들(= 칸이 다 찬 행)에서 i 번째 줄들의 가로 범위를 모아 i 번째 열로 삼는다
      2) 모든 행의 줄을 가로로 가장 많이 겹치는 열에 넣는다
      3) 줄이 하나뿐이거나 여러 열에 걸친 줄이 있는 행이 맨 위/아래에 있으면 표 밖으로 본다
    """
    rows: dict[int, list[dict]] = {}
    for line in lines:
        rows.setdefault(line.get("row", 0), []).append(line)
    order = sorted(rows)
    counts = [len(rows[r]) for r in order if len(rows[r]) >= 2]
    if len(counts) < 2:
        return None
    k = max(counts, key=lambda c: (counts.count(c), c))  # 가장 흔한 줄 수 (같으면 큰 쪽)
    full = [sorted(rows[r], key=lambda l: l["box"][0]) for r in order if len(rows[r]) == k]
    if len(full) < 2:
        return None
    cols = [[min(row[i]["box"][0] for row in full), max(row[i]["box"][2] for row in full)] for i in range(k)]
    if any(_x_overlap(cols[i], cols[i + 1]) > 0.5 for i in range(k - 1)):
        return None  # 열끼리 크게 겹친다 = 줄이 세로로 가지런하지 않다 (표가 아니다)

    def hits(line):
        span = [line["box"][0], line["box"][2]]
        return [i for i, col in enumerate(cols) if _x_overlap(span, col) > 0.3]

    def is_table_row(row):
        # 줄이 2개 이상이고, 여러 열에 걸친 줄이 없고, 열의 절반 이상을 채운 행만 표의 행으로 본다
        # (어느 열에도 안 겹치는 줄은 허용한다 — 아래에서 새 열이 되거나 가장 가까운 열에 들어간다)
        col_hits = [hits(l) for l in row]
        filled = {h[0] for h in col_hits if len(h) == 1}
        return len(row) >= 2 and not any(len(h) >= 2 for h in col_hits) and len(filled) * 2 >= k

    table_rows = [r for r in order if is_table_row(rows[r])]
    if len(table_rows) < 2:
        return None
    first, last = order.index(table_rows[0]), order.index(table_rows[-1])
    head = [l for r in order[:first] for l in rows[r]]
    tail = [l for r in order[last + 1:] for l in rows[r]]
    middle = order[first:last + 1]

    # 병합 칸으로 된 열(예: "월 25만원" 이 두 행에 걸친 "구분" 열)은 칸이 다 찬 행에 없어서 위에서 열로 잡히지 않는다.
    # 표 안에서 어느 열에도 안 겹치는 줄이 2개 이상 세로로 모여 있으면 그 범위를 새 열로 더한다
    loose = sorted([l["box"][0], l["box"][2]] for r in middle for l in rows[r] if not hits(l))
    extra: list[list] = []  # [x1, x2, 줄 수]
    for x1, x2 in loose:
        if extra and x1 <= extra[-1][1]:
            extra[-1][1] = max(extra[-1][1], x2)
            extra[-1][2] += 1
        else:
            extra.append([x1, x2, 1])
    cols = sorted(cols + [[x1, x2] for x1, x2, n in extra if n >= 2])
    n_cols = len(cols)

    def best_col(line):
        span = [line["box"][0], line["box"][2]]
        return max(range(n_cols), key=lambda i: (_x_overlap(span, cols[i]), -abs((span[0] + span[1]) - sum(cols[i]))))

    # 표 중간의 "칸이 덜 찬 행"
    #  - 그 줄들이 들어갈 칸이 바로 위 행에서 비어 있으면 위 행에 붙인다. 병합 칸 글자("월 25만원")는 병합된 두 행
    #    사이 높이에 따로 한 줄로 잡히는데, 병합 칸은 첫 행에 쓰는 것이 맞기 때문이다
    #    (가장 가까운 행에 붙이면 그룹마다 위·아래가 들쭉날쭉했다)
    #  - 아니면 그대로 한 행으로 둔다. 검출이 숫자 몇 개를 놓쳐 덜 찬 진짜 행이다 (빈 칸은 뒤에서 다시 읽는다)
    grid_rows: dict[int, list[dict]] = {}
    above = None
    for r in middle:
        if r not in table_rows and above is not None:
            used = {best_col(l) for l in grid_rows[above]}
            if not ({best_col(l) for l in rows[r]} & used):
                grid_rows[above] += rows[r]
                continue
        grid_rows[r] = list(rows[r])
        above = r

    cells = []
    for gr, r in enumerate(sorted(grid_rows)):
        row = grid_rows[r]
        y1, y2 = min(l["box"][1] for l in row), max(l["box"][3] for l in row)
        per_col: dict[int, list[dict]] = {}
        for line in row:
            per_col.setdefault(best_col(line), []).append(line)
        for c in range(n_cols):
            cells.append({"row": gr, "col": c, "rowspan": 1, "colspan": 1,
                          "box": [cols[c][0], y1, cols[c][1], y2], "_lines": per_col.get(c, [])})
    return {"cells": cells, "n_rows": len(grid_rows), "n_cols": n_cols, "head": head, "tail": tail}


def mark_row_spans(cells: list[dict], n_rows: int) -> list[dict]:
    """
    글자 줄로 만든 표에서 두 행 사이 높이에 걸친 글자를 병합 칸(rowspan=2)으로 표시한다.
    조건: 칸의 글자 가운데 높이가 그 행 다른 글자들 아래쪽보다 낮고(두 행 사이), 바로 아래 칸이 비어 있다.
    (실제 사례: SQLD 요약노트 3쪽 "검정시간" 열의 "90분" 은 두 행에 걸친 병합 칸이다)
    """
    by_pos = {(c["row"], c["col"]): c for c in cells}

    def band(r, skip_col):
        ls = [l for c in cells if c["row"] == r and c["col"] != skip_col for l in c["_lines"]]
        return (min(l["box"][1] for l in ls), max(l["box"][3] for l in ls)) if ls else None

    removed = set()
    for cell in cells:
        r, c = cell["row"], cell["col"]
        below = by_pos.get((r + 1, c))
        if not cell["_lines"] or below is None or below["_lines"] or id(cell) in removed:
            continue
        here, nxt = band(r, c), band(r + 1, c)
        if here is None or nxt is None:
            continue
        cy = sum((l["box"][1] + l["box"][3]) / 2 for l in cell["_lines"]) / len(cell["_lines"])
        if here[1] < cy < nxt[1]:
            cell["rowspan"] = 2
            cell["box"] = [cell["box"][0], cell["box"][1], cell["box"][2], below["box"][3]]
            removed.add(id(below))
    return [c for c in cells if id(c) not in removed]


def structure_agrees(cells: list[dict], line_grid: dict) -> bool:
    """
    구조 모델의 칸(cells, "_lines" 포함)이 글자 줄로 만든 행과 맞는지.
    한 칸 안에 글자 줄 표의 서로 다른 두 행의 글자가 들어 있으면 구조 모델이 행을 잘못 나눈 것이다.
    """
    row_of = {id(l): c["row"] for c in line_grid["cells"] for l in c["_lines"]}
    for cell in cells:
        if len({row_of[id(l)] for l in cell.get("_lines", []) if id(l) in row_of}) > 1:
            return False
    return True


def _row_pieces(lines: list[dict], threshold: float, agg: str) -> tuple[list[dict], list[dict]]:
    """
    줄 목록 → (통과한 조각 목록, 버린 줄 목록). 같은 높이의 줄은 한 조각으로 묶는다.
    신뢰도 기준 미달인 줄은 조각에서 빼서 버린 줄 목록으로 돌려준다.
    """
    # 글자·숫자가 2개 미만인 조각("o", "D", 아이콘)도 잡음으로 본다
    keep = [l for l in lines if (l.get("confidence") is None or l["confidence"] >= threshold)
            and meaningful_chars(l["text"]) >= 2]
    dropped = [l for l in lines if l not in keep]
    rows: dict[int, list[dict]] = {}
    for line in sort_lines(keep):
        rows.setdefault(line["row"], []).append(line)
    return [_judged_piece(rows[r], threshold, agg) for r in sorted(rows)], dropped


def _column_ranges(cells: list[dict], n_cols: int) -> list[list[float]] | None:
    """한 칸짜리 셀 상자로 열마다 가로 범위를 구한다. 상자가 없는 열이 있으면 None."""
    ranges = []
    for col in range(n_cols):
        boxes = [c["box"] for c in cells if c["col"] == col and c.get("colspan", 1) == 1 and c.get("box")]
        if not boxes:
            return None
        ranges.append([min(b[0] for b in boxes), max(b[2] for b in boxes)])
    return ranges


def attach_continuation_lines(cells: list[dict], n_cols: int, lines: list[dict]) -> list[dict]:
    """
    칸에 못 들어간 줄이 어떤 칸 글자 바로 아래에 붙어 있고 그 칸의 열 안에 들어가면 그 칸의 다음 줄로 넣는다.
    실제 사례: SQLD 요약노트 5쪽 "단일/복합/다중값 속성" 표에서 구조 모델의 칸 상자가 첫 줄에만 맞아
    "ex) 직원 테이블의 이름 ..." 같은 둘째·셋째 줄이 모두 표 아래 글자로 나왔다.
    줄 사이가 줄 높이의 절반 넘게 떨어져 있으면(표 아래 자막 등) 붙이지 않는다.
    돌려주는 값: 그래도 남은 줄
    """
    ranges = _column_ranges(cells, n_cols)
    if not ranges or not lines:
        return lines
    left = []
    for line in sorted(lines, key=lambda l: l["box"][1]):
        x0, y0, x1, y1 = line["box"]
        fits = [i for i, (a, b) in enumerate(ranges) if _x_overlap([x0, x1], [a, b]) >= 0.9]
        owner = None
        if len(fits) == 1:
            above = [c for c in cells if c["col"] <= fits[0] < c["col"] + c.get("colspan", 1) and c["_lines"]
                     and min(l["box"][1] for l in c["_lines"]) < y0]
            if above:
                cell = max(above, key=lambda c: min(l["box"][1] for l in c["_lines"]))
                last = max(l["box"][3] for l in cell["_lines"])
                if y0 - last <= 0.5 * (y1 - y0):
                    owner = cell
        if owner is not None:
            owner["_lines"].append(line)
        else:
            left.append(line)
    return left


def header_rows(cells: list[dict], n_rows: int) -> int:
    """
    첫 행을 머리 행(th)으로 그릴지 정한다. 1 이면 머리 행, 0 이면 첫 행도 보통 행.
    첫 열이 "단일 속성 / 복합 속성 / 다중값 속성" 처럼 같은 말로 끝나는 항목 이름 열이거나,
    첫 행에 여러 줄짜리 설명 칸이 있으면 첫 행도 자료 행이다 (머리 행은 짧은 한 줄 이름이다).
    """
    if n_rows < 2:
        return 1
    first_row = [c for c in cells if c["row"] == 0]
    if any(len(c["_lines"]) >= 2 for c in first_row if "_lines" in c):
        return 0
    first_col = [c for c in sorted(cells, key=lambda c: c["row"]) if c["col"] == 0]
    names = ["".join(join_lines(sort_lines(c.get("_lines", []))).split()) for c in first_col]
    if len(first_col) == n_rows and all(names) and all(c.get("rowspan", 1) == 1 for c in first_col):
        suffix = names[0]
        for n in names[1:]:
            k = 0
            while k < min(len(suffix), len(n)) and suffix[-1 - k] == n[-1 - k]:
                k += 1
            suffix = suffix[len(suffix) - k:] if k else ""
        if len(suffix) >= 2:
            return 0
    return 1


def recover_edge_rows(cells: list[dict], n_rows: int, n_cols: int, above: list[dict], below: list[dict]):
    """
    구조 모델이 표의 맨 위·맨 아래 행을 놓쳐 그 행 글자가 표 밖(제목·자막 자리)으로 나온 경우 행으로 되살린다.
    실제 사례: SQLD 요약노트 4쪽 "모델링의 3단계" 표(개념적/논리적/물리적 3행)를 2행으로 읽어,
    "개념적 모델링 / 업무적 & 전사적 관점에서 모델링 ..." 이 표 위 글자로 나왔다.
    조건: 표 밖 줄들이 모두 한 열 안에 들어가고, 두 열 이상에 글자가 있으며, 표와 바로 붙어 있을 때만.
    (가운데 정렬 제목처럼 여러 열에 걸치거나 한 열에만 있는 글자는 그대로 표 밖에 둔다)
    돌려주는 값: (셀 목록, 행 수, 표 위 줄, 표 아래 줄)
    """
    ranges = _column_ranges(cells, n_cols) if n_cols >= 2 else None
    if not ranges or not cells:
        return cells, n_rows, above, below

    def as_row(group):
        if not group:
            return None
        per_col: dict[int, list[dict]] = {}
        for l in group:
            x0, x1 = l["box"][0], l["box"][2]
            fits = [i for i, (a, b) in enumerate(ranges) if _x_overlap([x0, x1], [a, b]) >= 0.9]
            if len(fits) != 1:
                return None
            per_col.setdefault(fits[0], []).append(l)
        return per_col if len(per_col) >= 2 else None

    def make_row(per_col, group, row):
        y0, y1 = min(l["box"][1] for l in group), max(l["box"][3] for l in group)
        return [{"row": row, "col": i, "rowspan": 1, "colspan": 1, "box": [a, y0, b, y1],
                 "_lines": per_col.get(i, [])} for i, (a, b) in enumerate(ranges)]

    heights = [l["box"][3] - l["box"][1] for l in above + below] or [0]
    gap_max = 2 * sorted(heights)[len(heights) // 2]
    top = min(c["box"][1] for c in cells)
    bottom = max(c["box"][3] for c in cells)

    per_col = as_row(above)
    if per_col and top - max(l["box"][3] for l in above) <= gap_max:
        for c in cells:
            c["row"] += 1
        cells = make_row(per_col, above, 0) + cells
        n_rows += 1
        above = []
    per_col = as_row(below)
    if per_col and min(l["box"][1] for l in below) - bottom <= gap_max:
        cells = cells + make_row(per_col, below, n_rows)
        n_rows += 1
        below = []
    return cells, n_rows, above, below


def _strip_sparse_edge_rows(cells: list[dict], n_rows: int):
    """
    맨 위·맨 아래에서 "글자가 든 칸이 하나 이하인 행"을 표 밖으로 뺀다 (병합 칸이 걸친 행은 건드리지 않는다).
    실제 사례: 레이아웃 모델이 화면 제목·배너·"*단위: 만원" 까지 표 영역으로 잡아, 표 맨 위에 제목만 든 행이 생겼다.
    돌려주는 값: (셀 목록, 행 수, 위쪽으로 뺀 줄, 아래쪽으로 뺀 줄)
    """
    head, tail = [], []

    def sparse(r):
        row = [c for c in cells if c["row"] == r]
        if any(c["rowspan"] != 1 for c in cells if c["row"] <= r < c["row"] + c["rowspan"] and c["row"] != r):
            return False
        return len(row) > 0 and sum(1 for c in row if c["_lines"]) <= 1 and all(c["rowspan"] == 1 for c in row)

    while n_rows > 2 and sparse(0):
        head += [l for c in cells if c["row"] == 0 for l in c["_lines"]]
        cells = [c for c in cells if c["row"] != 0]
        _shift(cells, "row", -1)
        n_rows -= 1
    while n_rows > 2 and sparse(n_rows - 1):
        tail = [l for c in cells if c["row"] == n_rows - 1 for l in c["_lines"]] + tail
        cells = [c for c in cells if c["row"] != n_rows - 1]
        n_rows -= 1
    return cells, n_rows, head, tail


def _judged_piece(lines: list[dict], threshold: float, agg: str) -> dict:
    """줄 묶음 → {"text", "raw_text", "confidence", "status"} ([규칙 2] 기준 미달이면 text=None, status=failed)."""
    lines = sort_lines(lines)
    text = join_lines(lines)
    confidence = aggregate_confidence(lines, agg)
    ok, reason = judge_text(text, confidence, threshold)
    return {"text": text if ok else None, "raw_text": text, "confidence": confidence,
            "status": "done" if ok else "failed", "failure_reason": reason}


# ---------------------------------------------------------------------
# 표 구조 다듬기
# 표 구조 모델(SLANet_plus)은 선이 없거나 점선뿐인 표에서 열을 하나 더 만들어
# 같은 열의 글자가 두 열에 지그재그로 흩어지게 하거나, 표 제목을 "전체 병합 행"으로, 표 아래 여백을 빈 행으로 잡는다.
# 셀에 실제로 들어간 글자 줄을 보고 이런 경우만 골라 고친다.
# ---------------------------------------------------------------------


def _shift(cells: list[dict], key: str, after: int):
    for c in cells:
        if c[key] > after:
            c[key] -= 1


def tidy_table(cells: list[dict], n_rows: int, n_cols: int):
    """
    받는 값: 셀 목록(각 셀에 "box", "_lines"), 행 수, 열 수
    돌려주는 값: (셀 목록, 행 수, 열 수, 표 제목 셀 또는 None)
      1) 맨 윗행이 "전체 열을 덮는 칸 하나"뿐이고 글자가 있으면 표 제목으로 뺀다 (Markdown 표에는 병합 칸이 없기 때문)
      2) 글자가 하나도 없는 행을 지운다 (병합에 걸친 행은 건드리지 않는다)
      3) 이웃한 두 열이 "어느 행에서도 동시에 글자가 있지 않고" 칸 위치가 겹치면 같은 열로 보고 합친다
    """
    caption = None
    top = [c for c in cells if c["row"] == 0]
    if n_rows > 1 and len(top) == 1 and top[0]["colspan"] >= n_cols and top[0]["rowspan"] == 1 and top[0]["_lines"]:
        caption = top[0]
        cells = [c for c in cells if c is not caption]
        _shift(cells, "row", -1)
        n_rows -= 1

    for r in reversed(range(n_rows)):
        touching = [c for c in cells if c["row"] <= r < c["row"] + c["rowspan"]]
        if all(c["row"] == r and c["rowspan"] == 1 and not c["_lines"] for c in touching):
            cells = [c for c in cells if c not in touching]
            _shift(cells, "row", r)
            n_rows -= 1

    merged = True
    while merged and n_cols > 1:
        merged = False
        for col in range(n_cols - 1):
            if _can_merge_columns(cells, col):
                cells = _merge_columns(cells, col)
                n_cols -= 1
                merged = True
                break
    return cells, n_rows, n_cols, caption


def _col_cells(cells: list[dict], col: int) -> list[dict]:
    return [c for c in cells if c["col"] <= col < c["col"] + c["colspan"]]


def _can_merge_columns(cells: list[dict], col: int, min_overlap: float = 0.2) -> bool:
    left, right = _col_cells(cells, col), _col_cells(cells, col + 1)
    if any(c["colspan"] != 1 or c["rowspan"] != 1 for c in left + right):
        return False  # 병합 칸이 걸친 열은 의도된 구조일 수 있어 건드리지 않는다
    left_by_row = {c["row"]: c for c in left}
    if any(c["_lines"] and left_by_row.get(c["row"], {}).get("_lines") for c in right):
        return False  # 같은 행에 둘 다 글자가 있으면 진짜 다른 열이다
    if not any(c["_lines"] for c in left) or not any(c["_lines"] for c in right):
        return True  # 한쪽 열이 통째로 비어 있으면 구조 모델이 만든 빈 열이다
    # 둘 다 글자가 있는데 서로 다른 행에만 있다면, 칸 위치가 실제로 겹치는지(같은 세로 줄인지) 확인한다.
    # 진짜 다른 열은 칸이 나란히 붙어 있을 뿐 거의 겹치지 않는다
    ratios = []
    for c in right:
        lc = left_by_row.get(c["row"])
        if lc is None:
            continue
        inter = min(lc["box"][2], c["box"][2]) - max(lc["box"][0], c["box"][0])
        narrow = max(1e-6, min(lc["box"][2] - lc["box"][0], c["box"][2] - c["box"][0]))
        ratios.append(max(0.0, inter) / narrow)
    if not ratios:
        return False
    ratios.sort()
    return ratios[len(ratios) // 2] >= min_overlap


def _merge_columns(cells: list[dict], col: int) -> list[dict]:
    """col+1 열의 칸을 col 열의 같은 행 칸에 합친다 (글자 줄을 옮기고 칸 상자는 두 상자를 감싸게 넓힌다)."""
    left_by_row = {c["row"]: c for c in _col_cells(cells, col)}
    keep = []
    for c in cells:
        if c["col"] == col + 1 and c["row"] in left_by_row:
            lc = left_by_row[c["row"]]
            lc["_lines"] = lc["_lines"] + c["_lines"]
            lc["box"] = [min(lc["box"][0], c["box"][0]), min(lc["box"][1], c["box"][1]),
                         max(lc["box"][2], c["box"][2]), max(lc["box"][3], c["box"][3])]
            continue
        if c["col"] == col + 1:
            c["col"] = col
        keep.append(c)
    _shift(keep, "col", col)
    return keep


def _equalized_x2(piece: np.ndarray) -> np.ndarray:
    """
    흑백으로 바꿔 밝기 분포를 고르게 펴고(histogram equalization) 2배로 키운다.
    흐린 배경 위 숫자에서 점수가 크게 올랐다 (실제 측정: "9" 0.64 → 0.90). 원본과 둘 다 읽어 점수가 높은 쪽을 쓴다.
    """
    im = ImageOps.equalize(ImageOps.grayscale(Image.fromarray(piece)))
    im = im.resize((im.width * 2, im.height * 2), Image.BICUBIC).convert("RGB")
    return np.asarray(im)


def _needs_reread(cell: dict, row_lines: list[dict], threshold: float) -> bool:
    """
    다시 읽어 볼 칸인지.
    - 비어 있는 칸: 검출 모델이 반투명 배경 위 한 자리 숫자("1", "4")를 놓친 경우
    - 짧은 글자(3자 이하)인데 점수가 기준 미달이거나, 글자·숫자가 아니거나("•", "]"),
      검출 상자가 행 높이의 절반도 안 되는 칸: 흐린 숫자의 일부만 검출돼 "9" 가 "•" 로, "7" 이 "]" 로 읽힌 경우 (실제 사례)
    긴 글자(머리글·브랜드명)는 좁게 잘라 다시 읽으면 오히려 글자가 잘리므로 건드리지 않는다.
    """
    lines = cell["_lines"]
    if not lines:
        return True
    text = " ".join(l["text"] for l in lines).strip()
    if len(text) > 3:
        return False
    row_h = max(l["box"][3] for l in row_lines) - min(l["box"][1] for l in row_lines)
    own_h = max(l["box"][3] for l in lines) - min(l["box"][1] for l in lines)
    low = any(l.get("confidence") is not None and l["confidence"] < threshold for l in lines)
    return low or not meaningful_chars(text) or own_h < 0.5 * row_h


def reread_empty_cells(ctx: ProcessContext, crop, cells: list[dict], threshold: float) -> list[dict]:
    """
    검출 모델이 놓쳤거나 일부만 잡은 칸을 다시 읽는다 (_needs_reread 참고).
    그 열 글자들의 가운데를 중심으로 글자 폭만큼, 그 행의 글자 세로 범위만큼 잘라 인식 모델에 직접 넣는다.
    - 열 전체 폭으로 자르면 빈 공간이 많아져 한 자리 숫자 점수가 0.5~0.7 로 떨어졌다 (실제 측정). 그래서 좁게 자른다
    - 자르는 폭에 따라 "11" 이 "1" 로 읽히기도 해서, 폭을 두 가지로 잘라 둘 중 점수가 높은 결과를 쓴다
    - 점수가 기준 이상이고 글자·숫자가 들어 있을 때만 채운다 (진짜 빈칸에 엉터리 글자가 들어가지 않게).
      원래 글자가 "•" 처럼 의미 없는 기호였으면, 다시 읽은 결과가 기준 미달이어도 그것으로 바꿔 [추출 실패]로 드러나게 한다
    돌려주는 값: 새로 읽은 줄 목록 (셀의 "_lines" 도 바꾼다)
    """
    h, w = crop.shape[:2]
    targets, images = [], []
    for cell in cells:
        if cell["rowspan"] != 1 or cell["colspan"] != 1:
            continue
        others = [l for c in cells if c["row"] == cell["row"] and c is not cell for l in c["_lines"]]
        col_cells = [c for c in cells if c["col"] == cell["col"] and c["colspan"] == 1 and c["_lines"]]
        if not others or len(col_cells) < 2 or not _needs_reread(cell, others + cell["_lines"], threshold):
            continue
        col_lines = [l for c in col_cells for l in c["_lines"]]
        y1 = max(0, int(min(l["box"][1] for l in others)) - 4)
        y2 = min(h, int(max(l["box"][3] for l in others)) + 4)
        centers = sorted((l["box"][0] + l["box"][2]) / 2 for l in col_lines)
        widths = sorted(l["box"][2] - l["box"][0] for l in col_lines)
        cx, med_w = centers[len(centers) // 2], widths[len(widths) // 2]
        row_h = y2 - y1
        for half in (max(med_w * 0.75, row_h * 0.55), max(med_w * 0.9, row_h * 0.8)):
            x1, x2 = max(0, int(cx - half)), min(w, int(cx + half))
            if x2 - x1 < 4 or row_h < 4:
                break
            piece = crop[y1:y2, x1:x2]
            targets += [(cell, [x1, y1, x2, y2])] * 2
            images += [piece, _equalized_x2(piece)]
    if not images:
        return []

    best: dict[int, tuple[dict, dict, list]] = {}  # id(cell) → (cell, 가장 점수 높은 결과, 상자)
    for (cell, box), rec in zip(targets, ctx.engines.recognize(images, ctx.language)):
        rec = clean_line(rec)
        if not meaningful_chars(rec["text"] or ""):
            continue
        prev = best.get(id(cell))
        if prev is None or rec["confidence"] > prev[1]["confidence"]:
            best[id(cell)] = (cell, rec, box)

    found = []
    for cell, rec, box in best.values():
        neighbours = [c for c in cells if c["row"] == cell["row"] and abs(c["col"] - cell["col"]) == 1]
        if any(" ".join(l["text"] for l in c["_lines"]).strip() == rec["text"].strip() for c in neighbours):
            # 옆 칸과 같은 글자 = 두 칸에 걸친(병합된) 글자가 비어 있는 칸 자리까지 넘어온 것. 칸을 채우지 않는다
            # (실제 사례: 두 칸 병합 머리글 "구분" 이 빈 옆 칸에서 다시 읽혀 "구분 | 구분" 이 됐다)
            continue
        old = cell["_lines"]
        old_text = " ".join(l["text"] for l in old).strip()
        old_meaningless = bool(old) and not meaningful_chars(old_text)
        if rec["confidence"] >= threshold or old_meaningless:
            line = {**rec, "box": box, "reread": True, "replaced": [l["text"] for l in old] or None}
            cell["_lines"] = [line]
            found.append(line)
    return found


def _plain(table: dict) -> str:
    return "\n".join(c.get("text", "") for c in table["cells"] if c.get("text"))
