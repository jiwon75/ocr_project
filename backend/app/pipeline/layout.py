"""
[1단계 — 이 파일이 하는 일]
문서 전체의 구조를 먼저 파악한다.
  1) 모든 페이지에 레이아웃 분석을 돌려 블록(text/title/table/image/header/footer/caption)을 찾는다
     나란히 놓인 그림 여러 개가 그림 블록 하나로 잡히면 그림마다 블록으로 나눈다 (split_side_by_side_images)
  2) 페이지 안에서 읽기 순서(reading order)를 정한다 — 2단 편집 문서도 왼쪽 단 → 오른쪽 단 순서로
  3) 읽기 순서대로 block_id(p1-b001)와 문서 전체 순번 order 를 붙인다
  4) structure.json 으로 저장한다

[왜 "구조 먼저, 내용은 나중"으로 나눴는지]
번호를 먼저 다 정해 두면, 2단계에서 블록을 어떤 순서로 처리하든(실패·재시도·병렬 처리) 최종 순서가 흔들리지 않는다.
[규칙 1] 그래서 block_id 와 order 는 이 파일에서만 만들어지고, 다른 단계는 읽기만 한다.
"""
from pathlib import Path

import re

import numpy as np
from PIL import Image

from app.pipeline.storage import DocStorage, write_json
from app.pipeline.structure import save_new_structure

# 레이아웃 모델의 세부 라벨 → 우리가 쓰는 블록 종류.
# 모델은 20가지 넘는 라벨을 주지만, 처리 방법이 같은 것끼리 묶어야 2단계 코드가 단순해진다.
LABEL_TO_TYPE = {
    "doc_title": "title",
    "paragraph_title": "title",
    "table": "table",
    "image": "image",
    "chart": "image",
    "seal": "image",
    "header_image": "image",
    "footer_image": "image",
    "header": "header",
    "footer": "footer",
    "number": "footer",  # 페이지 번호
    "figure_title": "caption",
    "table_title": "caption",
    "chart_title": "caption",
    # 그 밖의 text, abstract, content, reference, footnote, formula, algorithm, aside_text 등은 모두 text
}


def label_to_type(label: str) -> str:
    return LABEL_TO_TYPE.get(label, "text")


# ---------------------------------------------------------------------
# 읽기 순서: XY-cut 알고리즘
# ---------------------------------------------------------------------


def _split_by_gap(blocks: list[dict], axis: int) -> list[list[dict]]:
    """
    블록들을 axis 방향(0=가로 x, 1=세로 y)으로 투영했을 때 "빈 틈"이 있는 곳에서 자른다.
    예) 2단 문서를 x 방향으로 투영하면 왼쪽 단과 오른쪽 단 사이에 빈 틈이 생긴다 → 두 그룹으로 나뉜다.
    """
    lo, hi = axis, axis + 2  # bbox 의 [x1,y1,x2,y2] 중 x면 (0,2), y면 (1,3)
    items = sorted(blocks, key=lambda b: b["bbox"][lo])
    groups, current, current_end = [], [], None
    for b in items:
        start, end = b["bbox"][lo], b["bbox"][hi]
        if current and start >= current_end:  # 지금까지 그룹의 끝보다 뒤에서 시작 → 빈 틈이 있다
            groups.append(current)
            current, current_end = [], None
        current.append(b)
        current_end = end if current_end is None else max(current_end, end)
    if current:
        groups.append(current)
    return groups


def sort_reading_order(blocks: list[dict]) -> list[dict]:
    """
    받는 값: 한 페이지의 블록 목록 (bbox 필수)
    돌려주는 값: 읽기 순서로 정렬된 블록 목록

    방법(XY-cut): 세로 틈(단 구분)으로 먼저 나눠 보고 → 안 되면 가로 틈(위/아래)으로 나누고 → 각 조각에서 반복.
    - "세로 틈 먼저"인 이유: 2단 문서에서 가로로 먼저 자르면 왼쪽 단 1줄 → 오른쪽 단 1줄 식으로 섞여 읽힌다.
    - 페이지 전체 폭 제목이나 그림이 있으면 세로 틈이 없어서 가로로 먼저 잘리고,
      그 아래 2단 부분에서 다시 세로로 잘린다 → 제목 → 왼쪽 단 → 오른쪽 단 순서가 된다.
    - 더 나눌 수 없으면 위→아래, 왼→오른쪽 순으로 정렬한다.
    """
    if len(blocks) <= 1:
        return list(blocks)
    for axis in (0, 1):
        groups = _split_by_gap(blocks, axis)
        if len(groups) > 1:
            ordered = []
            for g in groups:
                ordered.extend(sort_reading_order(g))
            return ordered
    return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


# ---------------------------------------------------------------------
# 번호 붙이기 — [규칙 1] block_id/order 가 만들어지는 유일한 곳
# ---------------------------------------------------------------------


def assign_block_ids(pages_blocks: list[tuple[int, list[dict]]]) -> list[dict]:
    """
    받는 값: [(페이지번호, 읽기 순서로 정렬된 블록 목록), ...] (페이지 순서대로)
    돌려주는 값: block_id 와 order 가 붙은 블록 목록

    block_id = p{페이지}-b{페이지 안 순번 3자리}, order = 문서 전체 통합 순번(1부터)
    """
    out, order = [], 0
    for page_no, blocks in pages_blocks:
        for seq, b in enumerate(blocks, start=1):
            order += 1
            out.append({"block_id": f"p{page_no}-b{seq:03d}", "order": order, "page": page_no, **b, "status": "pending"})
    return out


# ---------------------------------------------------------------------
# 1단계 실행
# ---------------------------------------------------------------------


def _inside(box: list[float], bbox: list[float]) -> bool:
    """글자 상자의 가운데 점이 블록 안에 있는지."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]


def _mostly_inside(box: list[float], bbox: list[float], ratio: float = 0.7) -> bool:
    """글자 상자 넓이의 ratio 이상이 블록 안에 있는지."""
    iw = min(box[2], bbox[2]) - max(box[0], bbox[0])
    ih = min(box[3], bbox[3]) - max(box[1], bbox[1])
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return iw > 0 and ih > 0 and iw * ih / area >= ratio


def _table_from_boxes(boxes: list[list[float]], min_rows: int = 3, min_cols: int = 2) -> list[float] | None:
    """
    글자 상자들이 행·열로 가지런하면(3행 2열 이상) 표 영역을 돌려준다. 아니면 None.
    2단계 표 처리와 같은 방법(processors.table.grid_from_lines)으로 판단한다.
    """
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.table import grid_from_lines

    grid = grid_from_lines(sort_lines([{"text": "", "box": list(b)} for b in boxes]))
    if grid is None or grid["n_rows"] < min_rows or grid["n_cols"] < min_cols:
        return None
    inner = [l["box"] for c in grid["cells"] for l in c["_lines"]]
    # 표는 촘촘하다: 칸이 절반 이상 차 있고, 행 사이가 글자 높이의 3배를 넘게 벌어지지 않는다.
    # (실제 사례: 쇼핑앱 캡처에서 위쪽 아이콘·탭 줄과 화면 아래 버튼 글자가 "행·열로 놓인 글자" 로 보여
    #  페이지 거의 전체가 표 하나가 됐고, 아래 "1만원쿠폰" 이 위 탭 칸에 들어갔다)
    filled = sum(1 for c in grid["cells"] if c["_lines"])
    if filled * 2 < grid["n_rows"] * grid["n_cols"]:
        return None
    bands: dict[int, list[float]] = {}
    for c in grid["cells"]:
        for l in c["_lines"]:
            y = bands.setdefault(c["row"], [l["box"][1], l["box"][3]])
            y[0], y[1] = min(y[0], l["box"][1]), max(y[1], l["box"][3])
    ys = [bands[r] for r in sorted(bands)]
    line_h = sorted(b[3] - b[1] for b in inner)[len(inner) // 2]
    if any(b[0] - a[1] > 3 * line_h for a, b in zip(ys, ys[1:])):
        return None
    return [min(b[0] for b in inner), min(b[1] for b in inner), max(b[2] for b in inner), max(b[3] for b in inner)]


def _group_boxes(boxes: list[list[float]], vgap_ratio: float, line_height: float | None = None,
                 hgap_ratio: float = 2.0) -> list[list[float]]:
    """
    글자 줄 상자들을 문단 상자로 묶는다.
      1) 같은 높이에서 가로로 가까운(글자 높이 2배 이내) 상자끼리 한 줄로
      2) 가로로 겹치고 세로 틈이 기준 높이 × vgap_ratio 보다 작은 줄끼리 한 문단으로
         기준 높이: line_height 를 주면 그 값(한 줄 높이), 안 주면 두 묶음 중 낮은 쪽 높이(이미지 OCR 의 예전 방식)
         (묶음 높이를 쓰면 긴 목록 두 개가 소제목을 사이에 두고도 하나로 합쳐졌다 — 볼보 PDF 4쪽)
    """
    loose = sorted(boxes, key=lambda b: ((b[1] + b[3]) / 2, b[0]))
    groups: list[list[float]] = []  # 묶음마다 감싸는 상자
    for b in loose:
        h = b[3] - b[1]
        for g in groups:
            same_line = min(b[3], g[3]) - max(b[1], g[1]) > 0.5 * min(h, g[3] - g[1])
            near = b[0] - g[2] < hgap_ratio * h and g[0] - b[2] < hgap_ratio * h
            if same_line and near:
                g[:] = [min(g[0], b[0]), min(g[1], b[1]), max(g[2], b[2]), max(g[3], b[3])]
                break
        else:
            groups.append(list(b))
    # 겹치거나 바로 위아래로 붙은 묶음은 한 블록(문단)으로 합친다. 따로 두면 블록을 잘라 읽을 때 옆 줄 글자까지
    # 함께 읽혀 같은 글이 두 번 나온다 (실제 사례: 세 줄짜리 배너 "누구나 평생 마르지 않는…" 이 중복 출력됐다)
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                gap = vgap_ratio * (line_height or min(a[3] - a[1], b[3] - b[1]))
                x_touch = min(a[2], b[2]) - max(a[0], b[0]) > 0
                y_touch = min(a[3], b[3]) - max(a[1], b[1]) > -gap
                if x_touch and y_touch:
                    groups[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return groups


_HANGUL_RE = re.compile(r"[가-힣]")


def _drop_icons(engines, page_rgb: np.ndarray, boxes: list[list[float]]) -> list[list[float]]:
    """
    글자 검출기가 아이콘(뒤로가기 화살표·집·돋보기 모양 등)을 글자로 잡은 상자를 뺀다.
    (실제 사례: 쇼핑앱 캡처의 "<"·홈·검색 아이콘이 "<", "A", "Q" 로 읽혀 블록이 됐다)
    짧은 상자만 읽어 본다. 아이콘으로 보는 경우:
      - 기호만 읽힘("<", "#", ">")
      - 숫자 1~2 글자인데 한국어 모델이 거의 못 읽음(하트 아이콘 "0")
      - 한글·숫자 없이 1~2 글자로 읽혔고, 한국어 모델이 거의 못 읽었거나(신뢰도 0.6 미만)
        상자가 글자 수에 비해 넓다(글자 하나 폭이 높이의 0.8배 이상 — 돋보기 "Q", 집 "A" 처럼 아이콘은 꽉 찬 정사각형)
        "OK" 처럼 진짜 짧은 영문은 한국어 모델도 읽고 상자가 좁아 남는다
    두 모델 결과(candidates)가 없으면(언어를 하나만 쓰는 경우) 아무것도 빼지 않는다.
    """
    h, w = page_rgb.shape[:2]
    # 세로로 긴 상자(높이 > 폭 × 1.5)는 세로 글줄이라 보지 않는다. 눕히지 않고 읽으면 엉뚱한 한두 글자가 나와 아이콘으로 오인됐다
    # (실제 사례: 라면 포장지 세로 표시사항 "·신고번호…", "·제품명…" 두 줄이 아이콘으로 빠져 블록에서 사라졌다)
    # 글줄 굵기(가로 글은 높이, 세로 글은 폭) 가운데값의 2.5배 넘게 큰 상자도 아이콘으로 보지 않는다. 크게 꾸민 글자다
    # (실제 사례: 포장지 맨 위의 큰 글자 "더"(높이 270)가 "C" 로 읽혀 아이콘으로 빠졌다.
    #  휴대폰 화면의 홈·검색 아이콘은 글자 높이의 1.7배쯤이라 여전히 아이콘으로 빠진다)
    thick = sorted(min(b[2] - b[0], b[3] - b[1]) for b in boxes)
    big = 2.5 * thick[len(thick) // 2] if len(thick) >= 3 else float("inf")
    short = [b for b in boxes if b[3] - b[1] > 0 and (b[2] - b[0]) <= 3 * (b[3] - b[1]) and b[3] - b[1] <= 1.5 * (b[2] - b[0])
             and b[3] - b[1] < big]
    if not short or not hasattr(engines, "recognize"):
        return boxes
    crops = [page_rgb[max(0, int(b[1])):min(h, int(round(b[3]))), max(0, int(b[0])):min(w, int(round(b[2])))] for b in short]
    keep = [(c.size > 0) for c in crops]
    recs = engines.recognize([c for c, k in zip(crops, keep) if k], "auto")
    icons = set()
    it = iter(recs)
    for b, k in zip(short, keep):
        if not k:
            continue
        r = next(it)
        cands = r.get("candidates") or {}
        text = re.sub(r"\s", "", r.get("text") or "")
        if "ko" not in cands or not text or len(text) > 2 or _HANGUL_RE.search(text):
            continue
        unsure = cands["ko"].get("confidence", 0) < 0.6
        if re.search(r"[0-9]", text):
            # 숫자는 한국어 모델도 잘 읽는다. 한국어 모델이 거의 못 읽은 숫자만 아이콘이다 (하트 아이콘이 "0" 으로 읽혔다)
            if unsure:
                icons.add(id(b))
            continue
        symbols_only = not re.search(r"[A-Za-z]", text)
        square = (b[2] - b[0]) >= 0.8 * len(text) * (b[3] - b[1])
        if symbols_only or unsure or square:
            icons.add(id(b))
    return [b for b in boxes if id(b) not in icons]


def _trim_icons(engines, page_rgb: np.ndarray, g: list[float]) -> list[float] | None:
    """
    글 묶음 상자를 다시 잘라 글자를 찾아, 글자 옆에 붙은 아이콘을 상자에서 뺀다. 아이콘뿐이면 None.
    페이지 전체에서 찾을 때는 글자와 바로 옆 아이콘이 한 상자로 잡히기도 한다
    (실제 사례: 쇼핑앱 캡처 "무료배송 🚚" 배지 — 트럭 아이콘까지 한 블록이 됐다. 잘라서 다시 찾으면 "무료배송" 과 트럭("tb")이 나뉜다)
    다시 찾은 글자가 없으면 묶음을 그대로 둔다.
    """
    if not hasattr(engines, "recognize"):
        return g
    h, w = page_rgb.shape[:2]
    pad = 4
    x0, y0 = max(0, int(g[0]) - pad), max(0, int(g[1]) - pad)
    x1, y1 = min(w, int(round(g[2])) + pad), min(h, int(round(g[3])) + pad)
    crop = page_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return g
    boxes = [[b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0] for b in engines.detect_text(crop)]
    if not boxes:
        return g
    kept = _drop_icons(engines, page_rgb, boxes)
    if len(kept) == len(boxes):
        return g
    if not kept:
        return None
    return [max(g[0], min(b[0] for b in kept)), max(g[1], min(b[1] for b in kept)),
            min(g[2], max(b[2] for b in kept)), min(g[3], max(b[3] for b in kept))]


def uncovered_text_blocks(engines, page_rgb: np.ndarray, blocks: list[dict], source: str, min_height_ratio: float = 0.0) -> list[dict]:
    """
    레이아웃 모델이 놓친 글자를 찾는다. (실제 사례: 영상 캡처 아래쪽 자막을 아무 블록으로도 잡지 않아 결과에서 통째로 빠졌다)
    페이지 전체에서 글자 줄을 검출하고, 어느 블록에도 속하지 않는 줄을
      1) 행·열로 가지런히 놓여 있으면 표 블록 하나로 묶는다
         (실제 사례: 빨간 강조 테두리가 있는 표를 레이아웃 모델이 못 잡아, 칸 글자 95개가 낱개 블록으로 쪼개졌다)
      2) 나머지는 페이지 높이의 min_height_ratio 보다 작은 글자(영상 플레이어의 재생 시간 등)를 버리고,
         가로로 가까운 것끼리 묶어 text 블록으로 만든다.
    여기서는 위치만 정한다. 글자는 2단계에서 다른 블록과 똑같이 읽고 [규칙 2]로 판정한다.
    이 bbox 는 실제로 검출된 글자 상자를 감싼 것이라 추측이 아니다 ([규칙 3]).
    """
    # 블록에 70% 이상 들어간 글자만 "블록 안"으로 본다. 블록 가장자리에 반쯤 걸친 글자는 블록을 잘라 읽을 때
    # 일부만 남아 엉뚱하게 읽힌다 (실제 사례: 표 블록에 반쯤 걸친 "귀곰" 로고가 표 안에서 "곰" 으로만 읽혔다)
    # 표 블록이 아닌 블록은 예전처럼 가운데 점만 본다 (꼬리말 아이콘·제목처럼 상자가 블록보다 조금 큰 글자가 중복되지 않게)
    def covered(b, blk):
        return _mostly_inside(b, blk["bbox"]) if blk["type"] == "table" else _inside(b, blk["bbox"])

    # 글 덩어리로 이미 나눈 사진 영역(split_from)은 다시 찾지 않는다. 거기서 일부러 뺀 썸네일·아이콘이 되살아나지 않게
    split = [blk["split_from"] for blk in blocks if blk.get("split_from")]
    detected = _drop_blobs(engines.detect_text(page_rgb))
    loose = [b for b in detected
             if not any(covered(b, blk) for blk in blocks) and not any(_inside(b, r) for r in split)]
    if page_rgb is not None:
        loose = _drop_icons(engines, page_rgb, loose)
    found = []
    table_box = _table_from_boxes(loose)
    if table_box is not None:
        found.append({"type": "table", "label": "uncovered_table", "score": None,
                      "bbox": [round(v, 1) for v in table_box], "source": source})
        loose = [b for b in loose if not _inside(b, table_box)]
    # 먼저 문단으로 묶고 나서, 묶음 안에 기준 높이 이상인 줄이 하나도 없는 묶음만 버린다.
    # 줄마다 먼저 버리면 큰 글자 바로 위·아래의 조금 작은 줄까지 사라진다
    # (실제 사례: SQLD 요약노트 1쪽 "꿈꾸는 / 라이언" 에서 높이 55px 인 "꿈꾸는" 줄이 기준 65px 에 걸려 "라이언" 만 남았다)
    if min_height_ratio and page_rgb is not None:
        # 기준은 페이지의 짧은 변. 세로로 긴 휴대폰 화면 캡처에서 높이를 기준으로 하면 탭 이름("리뷰 145", "사이즈")까지
        # 작은 글자로 버려졌다 (실제 사례: 1206×2622 쇼핑앱 캡처). 가로로 긴 영상 화면은 예전과 같다(짧은 변 = 높이)
        min_h = min(page_rgb.shape[:2]) * min_height_ratio
        tall = [b for b in loose if b[3] - b[1] >= min_h]
        # 단 사이 틈에서 잘린 상자도 있어서, 가운데 점 대신 겹치는지로 본다
        groups = [(g, v) for g, v in _group_loose(loose, blocks)
                  if any(min(b[2], g[2]) > max(b[0], g[0]) and min(b[3], g[3]) - max(b[1], g[1]) >= min_h for b in tall)]
    else:
        groups = _group_loose(loose, blocks)
    if page_rgb is not None:
        groups = [(t, v) for g, v in groups if (t := _trim_icons(engines, page_rgb, g)) is not None]
    groups = [(g, v) for g, v in groups if not _extend_neighbor_block(g, v, loose, blocks, detected)]
    return found + [
        {"type": "text", "label": "uncovered_text", "score": None,
         "bbox": [round(v, 1) for v in g], "source": source}
        for g, _ in groups
    ]


def _column_cuts(blocks: list[dict]) -> list[float]:
    """레이아웃 모델이 찾은 블록들이 세로 틈으로 여러 단(열)으로 나뉘면, 단 사이 틈의 가운데 x 좌표들."""
    cols = _split_by_gap([b for b in blocks if b["type"] not in ("header", "footer")], 0)
    return [(max(x["bbox"][2] for x in a) + min(x["bbox"][0] for x in b)) / 2 for a, b in zip(cols, cols[1:])]


def _group_loose(boxes: list[list[float]], blocks: list[dict]) -> list[tuple[list[float], bool]]:
    """
    블록 밖 글줄을 글 묶음으로 묶는다. 돌려주는 값: [(묶음 상자, 세로 글인지)]. 묶기 전에 나눠 둔다:
      - 단(열)마다: 레이아웃 모델의 블록들이 세로 틈으로 여러 단으로 나뉘면 그 틈을 넘어 묶지 않는다.
        틈에 걸친 상자는 틈에서 잘라 양쪽 단에 나눠 넣는다
        (실제 사례: 라면 스틱 포장지 두 개를 나란히 찍은 사진 — 로고·제목·표시사항은 스틱마다 따로 잡혔는데,
         맨 위·맨 아래 "롱~스틱" 이 두 스틱에 걸쳐 한 블록으로 묶였다)
      - 글 방향마다: 세로 글줄(높이 > 폭 × 2.5)과 가로 글줄은 따로 묶는다 (큰 글자 한두 개는 세로로 길어도 가로 쪽에 둔다)
        (같은 사진에서 세로로 인쇄된 표시사항 두 줄이 그 아래 가로 글씨 "롱~스틱" 과 한 덩어리가 됐다)
    """
    cuts = _column_cuts(blocks)
    edges = [-float("inf")] + cuts + [float("inf")]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        col = []
        for b in boxes:
            piece = [max(b[0], lo), b[1], min(b[2], hi), b[3]]
            # 틈에 걸친 상자는 단마다 잘라 넣는다 (걸친 부분이 글자 굵기 절반보다 좁으면 버린다)
            if piece[2] - piece[0] >= 0.5 * min(b[2] - b[0], b[3] - b[1]):
                col.append(piece if piece != b else b)
        for vertical in (False, True):
            part = [b for b in col if _is_vertical_box(b) == vertical]
            for g in _group_boxes(part, 0.6, hgap_ratio=1.0):
                out.append(([max(g[0], lo), g[1], min(g[2], hi), g[3]], vertical))
    return out


def _is_vertical_box(b: list[float]) -> bool:
    """세로 글줄 상자인지(높이 > 폭 × 2.5). 큰 글자 한두 개는 세로로 조금 길어도 가로 쪽으로 본다."""
    return b[3] - b[1] > 2.5 * (b[2] - b[0])


def _is_vertical(boxes: list[list[float]]) -> bool:
    """글줄 상자 대부분이 세로로 긴지(세로쓰기·90° 돌아간 글)."""
    return sum(1 for b in boxes if _is_vertical_box(b)) * 2 > len(boxes)


def _extend_neighbor_block(g: list[float], vertical: bool, boxes: list[list[float]], blocks: list[dict],
                           all_boxes: list[list[float]] | None = None) -> bool:
    """
    레이아웃 모델의 글 블록 바로 옆(또는 아래)에 붙은 글 묶음은 따로 블록을 만들지 않고 그 블록을 넓혀 합친다. 합쳤으면 True.
    (실제 사례: 세로로 인쇄된 표시사항 상자에서 모델이 다섯 줄 중 세 줄만 블록으로 잡아, 나머지 "·신고번호", "·제품명" 두 줄이
     따로 놀았다)
    붙었다고 보는 기준: 다음 줄이 오는 쪽(가로 글은 아래·위, 세로 글은 옆)으로 틈이 줄 굵기(가로 글은 높이, 세로 글은 폭)
    가운데값보다 작고, 줄 방향으로 서로 절반 넘게 겹치고, 블록 안 글줄과 방향(가로·세로)이 같을 때.
    """
    # 묶음 상자는 아이콘을 빼며 줄어들었을 수 있어, 가운데 점 대신 겹치는 상자를 본다
    # (실제 사례: 표시사항 안 조각 묶음이 줄어든 뒤 가운데 점이 든 상자가 없어 합쳐지지 않고 블록 안 블록이 됐다)
    members = [b for b in boxes if min(b[2], g[2]) > max(b[0], g[0]) and min(b[3], g[3]) > max(b[1], g[1])
               and _is_vertical_box(b) == vertical]
    if not members:
        return False
    thick = sorted(min(b[2] - b[0], b[3] - b[1]) for b in members)[len(members) // 2]
    ax = 0 if vertical else 1  # 세로 글의 다음 줄은 옆, 가로 글의 다음 줄은 아래·위
    lo, hi, olo, ohi = ax, ax + 2, 1 - ax, 3 - ax
    for blk in blocks:
        if blk["type"] != "text" or blk.get("label") in ("uncovered_text", "photo_text"):
            continue
        t = blk["bbox"]
        inner = [b for b in (all_boxes or []) if _inside(b, t)]
        if inner and _is_vertical(inner) != vertical:
            continue  # 글 방향이 다른 블록(세로 표시사항 아래의 가로 글씨)과는 합치지 않는다
        gap = max(g[lo] - t[hi], t[lo] - g[hi])
        overlap = min(g[ohi], t[ohi]) - max(g[olo], t[olo])
        if gap < thick and overlap > 0.5 * min(g[ohi] - g[olo], t[ohi] - t[olo]):
            blk["bbox"] = [round(v, 1) for v in (min(t[0], g[0]), min(t[1], g[1]), max(t[2], g[2]), max(t[3], g[3]))]
            return True
    return False


# ---------------------------------------------------------------------
# 디지털 PDF(텍스트 레이어) 페이지: 레이아웃 모델이 놓치거나 잘못 묶은 글자 바로잡기
# ---------------------------------------------------------------------


def _x_columns(boxes: list[list[float]], min_gap: float) -> list[list[list[float]]]:
    """상자들을 가로 빈 틈(min_gap 이상)으로 나눈 단(column) 목록. 틈이 없으면 [boxes] 하나."""
    cols: list[list] = []  # [x1, x2, 상자들]
    for b in sorted(boxes, key=lambda b: b[0]):
        if cols and b[0] - cols[-1][1] < min_gap:
            cols[-1][1] = max(cols[-1][1], b[2])
            cols[-1][2].append(b)
        else:
            cols.append([b[0], b[2], [b]])
    return [c[2] for c in cols]


def _median_height(boxes: list[list[float]]) -> float:
    hs = sorted(b[3] - b[1] for b in boxes)
    return hs[len(hs) // 2] if hs else 0.0


def _overmerged_text_block(block: dict, line_boxes: list[list[float]], others: list[dict]) -> bool:
    """
    레이아웃 모델이 여러 덩어리를 한 text 블록으로 잘못 묶었는지. 이런 블록은 버리고 글자를 다시 묶는다.
      - 다른 블록(제목·목록)을 안에 품고 있다 → 같은 글이 두 번 나온다
        (실제 사례: 볼보 사양 PDF 4쪽, 페이지 전체를 덮은 블록 안에 "운반 용구 및 적재" 제목과 목록이 또 있었다)
      - 안의 글자가 가로 빈 틈으로 2단 이상 나뉜다 → 줄 단위로 읽으면 왼쪽·오른쪽 단 글자가 섞인다
        (실제 사례: 같은 PDF 5쪽 "이름 / 값" 3열 사양표가 "이름 3개 → 값 2개" 로 섞여 나왔다)
    """
    if block["type"] != "text":
        return False
    if any(o is not block and _mostly_inside(o["bbox"], block["bbox"], 0.8) for o in others):
        return True
    inside = [b for b in line_boxes if _inside(b, block["bbox"])]
    cols = _x_columns(inside, 2 * _median_height(inside))
    return len(cols) >= 2 and sum(1 for c in cols if len(c) >= 2) >= 2


def uncovered_pdf_blocks(line_boxes: list[list[float]], blocks: list[dict]) -> list[dict]:
    """
    디지털 PDF 페이지에서 어느 블록에도 들어가지 않은 글자 줄(파일에 저장된 글자)을 블록으로 만든다.
    (실제 사례: 볼보 사양 PDF 3쪽 "인테리어" 목록 11줄을 레이아웃 모델이 아무 블록으로도 잡지 않아 결과에서 통째로 빠졌다)
    이미지용 uncovered_text_blocks 와 같은 생각이지만, 글자 위치를 OCR 검출 대신 PDF 에서 정확히 얻으므로
    작은 글자를 버리지 않는다. 세로 틈이 큰 곳(소제목 사이 등)에서 먼저 나눈 뒤,
      1) 3열 이상으로 가지런한 부분은 표 블록 ("이름 / 값" 사양표)
      2) 나머지는 문단(text) 블록. 목록 항목 사이 간격(글자 높이 정도)까지는 한 문단으로 묶는다
    """
    loose = [b for b in line_boxes if not any(_inside(b, blk["bbox"]) for blk in blocks)]
    if not loose:
        return []
    h = _median_height(loose)
    loose.sort(key=lambda b: b[1])
    bands, bottom = [], None
    for b in loose:
        if bands and b[1] - bottom <= 4 * h:
            bands[-1].append(b)
            bottom = max(bottom, b[3])
        else:
            bands.append([b])
            bottom = b[3]
    found = []
    for band in bands:
        table_box = _table_from_boxes(band, min_rows=2, min_cols=3)
        if table_box is not None:
            found.append({"type": "table", "label": "uncovered_table", "score": None,
                          "bbox": [round(v, 1) for v in table_box], "source": "text-layer"})
            band = [b for b in band if not _inside(b, table_box)]
        found += [{"type": "text", "label": "uncovered_text", "score": None,
                   "bbox": [round(v, 1) for v in g], "source": "text-layer"} for g in _group_boxes(band, 1.0, h)]
    return found


# ---------------------------------------------------------------------
# 나란히 놓인 그림 여러 개를 그림마다 블록으로 나누기
# ---------------------------------------------------------------------


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _split_by_pdf_images(bbox: list[float], image_rects: list[list[float]]) -> list[list[float]] | None:
    """
    디지털 PDF: 블록 안에 PDF 그림 파일이 2개 이상 있고, 그 그림들이 블록 대부분(80% 이상)을 채우면 그림 파일 위치대로 나눈다.
    (그림이 아닌 부분이 많이 남는 블록을 나누면 그 부분의 글자를 잃으므로 나누지 않는다)
    """
    inside = [r for r in image_rects if _mostly_inside(r, bbox, 0.8)]
    # 같은 그림이 겹쳐 그려진 경우(배경 + 위 그림 등) 거의 다 겹치는 것은 큰 쪽 하나만 남긴다
    inside.sort(key=_area, reverse=True)
    parts: list[list[float]] = []
    for r in inside:
        if not any(_mostly_inside(r, p, 0.5) for p in parts):
            parts.append([max(r[0], bbox[0]), max(r[1], bbox[1]), min(r[2], bbox[2]), min(r[3], bbox[3])])
    if len(parts) < 2 or sum(_area(p) for p in parts) < 0.8 * _area(bbox):
        return None
    return sorted(parts, key=lambda p: (p[0], p[1]))


def _split_by_blank_columns(page_rgb: np.ndarray, bbox: list[float], min_gap_px: int) -> list[list[float]] | None:
    """
    그림 사이의 세로 빈 띠(위에서 아래까지 배경색만 있는 열이 min_gap_px 이상 이어지는 곳)로 나눈다.
    배경색 = 블록 테두리 픽셀의 중앙값. 나눈 조각은 내용이 있는 곳에 맞게 상자를 줄인다.
    너무 좁은 조각(블록 폭의 10% 미만)이 생기면 그림 일부(글자·아이콘)일 수 있어 나누지 않는다.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    crop = page_rgb[y1:y2, x1:x2].astype(np.int16)
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border, axis=0)
    filled = np.abs(crop - bg).max(axis=2) > 20  # 배경과 다른 픽셀
    cols = filled.any(axis=0)
    spans, start, blank = [], None, 0
    for i, f in enumerate(cols):
        if f:
            if start is None:
                start = i
            elif blank >= min_gap_px:
                spans.append((start, i - blank))
                start = i
            blank = 0
        else:
            blank += 1
    if start is not None:
        spans.append((start, len(cols) - blank))
    if len(spans) < 2 or min(b - a for a, b in spans) < 0.1 * crop.shape[1]:
        return None
    parts = []
    for a, b in spans:
        rows = np.where(filled[:, a:b].any(axis=1))[0]
        parts.append([float(x1 + a), float(y1 + rows[0]), float(x1 + b), float(y1 + rows[-1] + 1)])
    return parts


def split_side_by_side_images(blocks: list[dict], page_rgb: np.ndarray, image_rects: list[list[float]] | None,
                              min_gap_px: int) -> list[dict]:
    """
    레이아웃 모델이 나란히 놓인 그림 여러 개를 그림 블록 하나로 묶은 것을 그림마다 블록으로 나눈다.
    (실제 사례: 'TR 심화 STORM-FIT 완전 정복.pdf' 13쪽, 마름모 택 3개가 블록 하나로 잡혀
     그림 속 글자가 "BY GUARANTEED COMFORT AND GORE-TEX ..." 처럼 택끼리 섞여 읽혔다)
    나뉜 블록은 각자 잘라서 그림 속 글자를 따로 읽고, 읽기 순서는 왼쪽부터가 된다.
    차트(chart)는 막대·눈금 사이가 비어 있어도 하나의 그림이므로 나누지 않는다.
    """
    if min_gap_px <= 0:
        return blocks
    out = []
    for b in blocks:
        parts = None
        if b["type"] == "image" and b.get("label") == "image":
            if image_rects:
                parts = _split_by_pdf_images(b["bbox"], image_rects)
            if parts is None:
                parts = _split_by_blank_columns(page_rgb, b["bbox"], min_gap_px)
        if not parts:
            out.append(b)
            continue
        for p in parts:
            out.append({**b, "bbox": [round(v, 1) for v in p], "split_from": b["bbox"]})
    return out


STACKED_TABLE_MIN_GAP_PX = 6  # 표 사이 빈 띠가 이보다 얇으면(겹줄 테두리 사이 등) 나누지 않는다
STACKED_TABLE_INK_DIFF = 40  # 배경색과 이만큼 이상 다르면 선·글자로 본다


def _is_rule_row(row: np.ndarray, width: int) -> bool:
    """가로 테두리 선인지: 블록 폭의 절반 이상에 걸쳐 거의 끊김 없이(90% 이상) 칠해진 줄"""
    cols = np.flatnonzero(row)
    if len(cols) == 0:
        return False
    span = cols[-1] - cols[0] + 1
    return span >= 0.5 * width and len(cols) >= 0.9 * span


STACKED_TABLE_MIN_SIDE_PX = 20  # 이보다 얇은 조각(테두리 선 하나 등)은 표로 보지 않는다


def _boxed(ink: np.ndarray) -> bool:
    """
    조각이 선 있는 표인지: 가로 테두리 선이 2개 이상(STACKED_TABLE_MIN_SIDE_PX 이상 떨어져) 있고 세로 테두리 선도 1개 이상 있다.
    네 변이 모두 닫혔는지는 보지 않는다. 레이아웃 상자가 표 끝을 잘라 먹거나(p8-b043 오른쪽 표: 오른쪽 테두리가 상자 밖),
    이웃 글상자 모서리가 딸려 들어오면(p8-b015 왼쪽 표) 끝 줄이 표 테두리가 아닐 수 있어서다.
    화살표(점선)·설명 글은 끊김 없는 긴 선이 없어 표로 보지 않는다.
    """
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if len(rows) == 0 or len(cols) == 0:
        return False
    sub = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = sub.shape
    if h < STACKED_TABLE_MIN_SIDE_PX or w < STACKED_TABLE_MIN_SIDE_PX:
        return False
    hr = [y for y in range(h) if _is_rule_row(sub[y], w)]
    vr = [x for x in range(w) if _is_rule_row(sub[:, x], h)]
    return len(hr) >= 2 and hr[-1] - hr[0] >= STACKED_TABLE_MIN_SIDE_PX and len(vr) >= 1


def _table_gaps(ink: np.ndarray) -> list[tuple[int, int]]:
    """
    ink(행 × 열)에서 표 사이 빈 띠 목록 (첫 번째 축 기준).
    띠 = 완전히 빈 줄이 STACKED_TABLE_MIN_GAP_PX 이상 이어진 곳. 띠로 나뉜 앞·뒤 조각 중 하나라도 선으로 닫힌 표(_boxed)여야 나눈다.
    (표 → 화살표 → 표 처럼 표 옆에 표가 아닌 것이 있어도 나눌 수 있게. 바깥 테두리만 있는 선 없는 표는 테두리 선 조각이
     얇아 표로 보지 않으므로 칸 사이 빈 띠에서 쪼개지지 않는다)
    """
    n = ink.shape[0]
    blank = ~ink.any(axis=1)
    bands, start = [], None
    for y, b in enumerate(list(blank) + [False]):
        if b and start is None:
            start = y
        elif not b and start is not None:
            if start > 0 and y < n and y - start >= STACKED_TABLE_MIN_GAP_PX:
                bands.append((start, y))
            start = None
    if not bands:
        return []
    edges = [0] + [v for band in bands for v in band] + [n]
    segments = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    boxed = [_boxed(ink[a:e]) for a, e in segments]
    return [band for i, band in enumerate(bands) if boxed[i] or boxed[i + 1]]


def _split_stacked_tables(page_rgb: np.ndarray, bbox: list[float]) -> list[tuple[list[float], bool]] | None:
    """
    붙어 있는 선 있는 표 여러 개를 표마다 나눈다. 위아래로 붙은 것을 먼저 나누고, 나눈 조각마다 좌우로 붙은 것을 나눈다.
    돌려주는 값: [(조각 상자, 선으로 닫힌 표인지)] — 나눌 곳이 없으면 None.
    선 없는 표는 행·열 사이도 비어 있어서 빈 띠만 보고 나누면 표 하나가 쪼개진다. 그래서 띠 옆 조각이 선으로 닫힌 표일 때만 나눈다.
    (실제 사례: 모델 테스트5.pdf 8쪽 p8-b048 위아래 표 3개, p8-b015 좌우 표 2개,
     p8-b027 "표 → 화살표 → 표 2개" 가 각각 표 하나로 합쳐졌다)
    """
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    crop = page_rgb[y1:y2, x1:x2].astype(np.int16)
    h, w = crop.shape[:2]
    if h < 2 * STACKED_TABLE_MIN_GAP_PX or w < 2 * STACKED_TABLE_MIN_GAP_PX:
        return None
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    ink = np.abs(crop - np.median(border, axis=0)).max(axis=2) > STACKED_TABLE_INK_DIFF

    def pieces(region: tuple[int, int, int, int], axis: int) -> list[tuple[int, int, int, int]]:
        """region(열0, 행0, 열1, 행1) 을 axis(0 = 위아래, 1 = 좌우) 방향 빈 띠로 나눈 조각들 (내용에 맞게 줄임)"""
        c0, r0, c1, r1 = region
        sub = ink[r0:r1, c0:c1]
        gaps = _table_gaps(sub if axis == 0 else sub.T)
        out, top = [], 0
        for a, e in gaps + [(sub.shape[axis], sub.shape[axis])]:
            part = sub[top:a] if axis == 0 else sub[:, top:a]
            rows, cols = np.flatnonzero(part.any(axis=1)), np.flatnonzero(part.any(axis=0))
            if len(rows) and len(cols):
                if axis == 0:
                    out.append((c0 + cols[0], r0 + top + rows[0], c0 + cols[-1] + 1, r0 + top + rows[-1] + 1))
                else:
                    out.append((c0 + top + cols[0], r0 + rows[0], c0 + top + cols[-1] + 1, r0 + rows[-1] + 1))
            top = e
        return out

    parts = [q for p in pieces((0, 0, w, h), 0) for q in pieces(p, 1)]
    if len(parts) < 2:
        return None
    return [([float(x1 + c0), float(y1 + r0), float(x1 + c1), float(y1 + r1)], _boxed(ink[r0:r1, c0:c1]))
            for c0, r0, c1, r1 in parts]


def split_stacked_tables(blocks: list[dict], page_rgb: np.ndarray, text_boxes=None) -> list[dict]:
    """
    레이아웃 모델이 위아래·좌우로 붙은 표 여러 개를 표 블록 하나로 잡은 것을 표마다 블록으로 나눈다 (PDF·이미지 공통).
    (실제 사례: 오류 리스트 10행 — 모델 테스트5.pdf 8쪽 p8-b048, 표 3개가 8행짜리 표 하나로 합쳐져
     두·세 번째 표의 머리줄 "학번 | 학생이름", "과목코드 | 과목명" 이 중간 행으로 들어갔다)
    나뉜 조각 중 선 있는 표가 아닌 것은 표로 처리하면 칸이 없어 "추출 실패"가 되므로 다른 블록으로 둔다.
      - 디지털 PDF 글자(text_boxes: 픽셀 상자 목록, 또는 그 목록을 돌려주는 함수 — 필요할 때만 PDF 를 읽게)가 들어 있으면 글 블록 (표 옆 설명 "Null (빈 문자열일 수 있지만…)" 이 최종 결과에서 빠지지 않게)
      - 아니면 그림 블록 (표 사이 화살표 등)
    """
    out = []
    for b in blocks:
        parts = _split_stacked_tables(page_rgb, b["bbox"]) if b["type"] == "table" else None
        if not parts:
            out.append(b)
            continue
        for box, is_table in parts:
            piece = {**b, "bbox": [round(v, 1) for v in box], "split_from": b["bbox"]}
            if not is_table:
                if callable(text_boxes):
                    text_boxes = text_boxes()
                has_text = any(box[0] <= (t[0] + t[2]) / 2 <= box[2] and box[1] <= (t[1] + t[3]) / 2 <= box[3]
                               for t in text_boxes or [])
                piece.update(type="text", label="text") if has_text else piece.update(type="image", label="image")
            out.append(piece)
    return out


def _ocr_region(engines, crop: np.ndarray, language: str) -> list[dict]:
    """crop 의 글자 줄을 찾아 읽는다 (crop 좌표). 2단계 ocr_lines 와 같은 방법."""
    from app.pipeline.processors.common import clean_line, drop_duplicate_lines, sort_lines

    h, w = crop.shape[:2]
    images, kept = [], []
    for x1, y1, x2, y2 in engines.detect_text(crop):
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(round(x2))), min(h, int(round(y2)))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            images.append(crop[y1:y2, x1:x2])
            kept.append([x1, y1, x2, y2])
    if not images:
        return []
    recs = engines.recognize(images, language)
    return sort_lines(drop_duplicate_lines([clean_line({**r, "box": b}) for r, b in zip(recs, kept)]))


def split_chart_infographics(engines, page_rgb: np.ndarray, blocks: list[dict], language: str, threshold: float) -> list[dict]:
    """
    그래프 여러 개를 모아 그린 그림(레이아웃 모델이 chart 하나로 잡은 블록)을 그래프마다 블록으로 나눈다.
    그래프 블록에는 값 표(chart_table)를 미리 만들어 두고, 제목·설명·범례 글자는 글 블록으로 둔다 (charts.py).
    그래프가 2개 미만이면 지금처럼 그림 하나로 둔다.
    """
    from app.pipeline.charts import parse_infographic, parse_pie

    out = []
    for b in blocks:
        if b["type"] != "image" or b.get("label") != "chart":
            out.append(b)
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in b["bbox"])
        crop = page_rgb[y0:y1, x0:x1]
        parts = parse_infographic(_ocr_region(engines, crop, language), crop, threshold) if crop.size else None
        if not parts:
            out.append(b)
            continue
        h, w = page_rgb.shape[:2]

        def page_box(bb):
            return [round(max(0.0, bb[0] + x0), 1), round(max(0.0, bb[1] + y0), 1),
                    round(min(float(w), bb[2] + x0), 1), round(min(float(h), bb[3] + y0), 1)]

        for p in parts:
            if p["kind"] != "text":
                out.append({**b, "bbox": page_box(p["bbox"]), "chart_kind": p["kind"], "chart_table": p["table"],
                            "split_from": b["bbox"]})
        texts = [p["bbox"] for p in parts if p["kind"] == "text"]
        if texts:
            for g in _group_boxes(texts, 0.6, _median_height(texts)):
                # 그림 전체를 읽을 때 놓친 원그래프(숫자를 "11,9" 처럼 다르게 읽어 합이 100 이 안 된 것)가 글 묶음으로 남을 수 있다.
                # 묶음만 잘라 다시 읽어 원그래프면 그래프 블록으로 둔다
                gx0, gy0, gx1, gy1 = (int(round(v)) for v in g)
                sub = crop[max(0, gy0):max(0, gy1), max(0, gx0):max(0, gx1)]
                pie = parse_pie(_ocr_region(engines, sub, language), threshold) if sub.size and gy1 - gy0 > 0 else None
                if pie is not None:
                    out.append({**b, "bbox": page_box(g), "chart_kind": "pie", "chart_table": pie, "split_from": b["bbox"]})
                    continue
                out.append({"type": "text", "label": "chart_text", "score": None, "bbox": page_box(g),
                            "source": b["source"], "split_from": b["bbox"]})
    # Layout inference can label a pie chart as text on some CPU backends. Recover
    # only compact, roughly square OCR blocks and promote them when the pie parser
    # can build a complete table; ordinary prose remains a text block.
    recovered = []
    for b in out:
        if b.get("type") == "text" and b.get("source") == "ocr" and b.get("label") != "chart_text":
            x1, y1, x2, y2 = b["bbox"]
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) >= 100 and 0.65 <= bw / bh <= 1.55:
                x0, y0 = max(0, int(x1)), max(0, int(y1))
                x1i = min(page_rgb.shape[1], int(round(x2)))
                y1i = min(page_rgb.shape[0], int(round(y2)))
                crop = page_rgb[y0:y1i, x0:x1i]
                pie = parse_pie(_ocr_region(engines, crop, language), threshold) if crop.size else None
                if pie is not None:
                    recovered.append({**b, "type": "image", "label": "chart", "chart_kind": "pie",
                                      "chart_table": pie, "chart_recovered": "pie_ocr"})
                    continue
        recovered.append(b)
    return recovered


def drop_duplicate_tables(blocks: list[dict]) -> list[dict]:
    """
    같은 표를 레이아웃 모델이 두 번 잡아 한 표 블록이 다른 표 블록을 거의 다 품은 경우, 점수가 낮은 쪽을 뺀다.
    실제 사례: SQLD 요약노트 10쪽 "이름 | 잔액 | 대출" 표를 표 하나(점수 0.72)와, 옆 SQL 상자까지 넓게 품은 표(0.64)로
    두 번 잡아 같은 표가 두 번 나왔고, 넓은 쪽은 SQL 글자가 열로 섞여 표가 깨졌다.
    넓은 쪽을 빼면 그 표에만 있던 글자(SQL 상자)는 뒤의 "어느 블록에도 안 들어간 글자 찾기" 가 따로 블록으로 만든다.
    점수가 없는(우리가 만든) 블록은 건드리지 않는다.
    """
    tables = [b for b in blocks if b["type"] == "table" and b.get("score") is not None]
    drop = set()
    for big in tables:
        for small in tables:
            if small is big or id(small) in drop or id(big) in drop:
                continue
            if _area(small["bbox"]) < _area(big["bbox"]) and _mostly_inside(small["bbox"], big["bbox"], 0.8):
                drop.add(id(big) if big["score"] <= small["score"] else id(small))
    return [b for b in blocks if id(b) not in drop]


def split_composite_images(engines, page_rgb: np.ndarray, blocks: list[dict]) -> list[dict]:
    """
    그림 블록 안에 표 블록이 들어 있으면 그 그림은 사진이 아니라 "글 상자 + 표" 를 모아 그린 설명 그림이다.
    그림 블록을 빼고, 그 안의 글자를 묶음마다 따로 블록으로 만든다: 행·열로 가지런한 묶음은 표, 나머지는 글.
    실제 사례: SQLD 요약노트 10쪽 "SELECT 이름, 잔액+대출 FROM 금융 → 결과표" 두 쌍(2×2)이 그림 하나로 잡혀
    그림 속 글자가 한 줄로 섞여 나오고, 결과표 두 개 중 하나만 표로 나왔다.
    묶을 때 줄 높이를 기준으로 하므로 위·아래 결과표처럼 틈이 있는 묶음은 따로 나뉜다.
    """
    tables = [b for b in blocks if b["type"] == "table"]
    targets = [b for b in blocks if b["type"] == "image" and any(_mostly_inside(t["bbox"], b["bbox"], 0.8) for t in tables)]
    if not targets:
        return blocks
    detected = engines.detect_text(page_rgb)
    out = [b for b in blocks if b not in targets]
    for img in targets:
        inner = [t for t in tables if _mostly_inside(t["bbox"], img["bbox"], 0.8)]
        boxes = [b for b in detected if _inside(b, img["bbox"]) and not any(_mostly_inside(b, t["bbox"]) for t in inner)]
        if not boxes:
            out.append(img)  # 표 밖 글자가 없으면 그림으로 둔다 (그림 + 표 한 개)
            continue
        for g in _group_boxes(boxes, 0.6, _median_height(boxes)):
            members = [b for b in boxes if _inside(b, g)]
            is_table = len(members) >= 6 and _table_from_boxes(members, min_rows=3, min_cols=2) is not None
            out.append({"type": "table" if is_table else "text", "label": "image_part_table" if is_table else "image_part_text",
                        "score": None, "bbox": [round(v, 1) for v in g], "source": img["source"], "split_from": img["bbox"]})
    return out


def _drop_blobs(boxes: list[list[float]]) -> list[list[float]]:
    """
    글자 줄이라기엔 너무 큰 상자(사진 속 물체를 글자로 잡은 것)를 뺀다: 줄 높이 가운데값의 5배보다 높고,
    폭이 높이의 1.5배도 안 되는 상자. 글줄은 옆으로 길어서, 큰 제목("SALE")처럼 높아도 폭이 넓으면 남는다.
    (실제 사례: 화면을 찍은 사진에서 왼쪽 꽃병 사진 전체가 높이 2152px 짜리 글자 상자 "4" 로 잡혀,
     줄 높이가 90px 안팎인 다른 글줄을 모두 한 행으로 묶어 버렸다)
    """
    if len(boxes) < 5:
        return boxes
    limit = 5 * _median_height(boxes)
    return [b for b in boxes if b[3] - b[1] <= limit or b[2] - b[0] >= 1.5 * (b[3] - b[1])]


def _line_angle(poly) -> float | None:
    """글줄 사각형의 기울기(도). 글자 한두 개짜리처럼 정사각형에 가까우면 방향을 알 수 없어 None."""
    pts = np.asarray(poly, dtype=float).reshape(-1, 2)
    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(edges, axis=1)
    k = int(np.argmax(lengths))
    if lengths[k] < 2 * max(float(np.min(lengths)), 1.0):
        return None
    dx, dy = edges[k]
    return (float(np.degrees(np.arctan2(dy, dx))) + 90) % 180 - 90


def _group_photo_lines(lines: list[tuple[list[float], list]], row_gap: float = 0.3,
                       stack_gap: float = 0.35) -> list[list[list[float]]]:
    """
    사진 속 글줄((감싸는 상자, 사각형) 목록)을 글 덩어리로 묶는다. 돌려주는 값: 덩어리마다 감싸는 상자 목록.
    두 줄씩 짝지어, 둘 중 긴 줄의 기울기만큼 돌린 좌표에서 본다. 사진은 원근 때문에 위·아래 줄의 기울기가 서로 달라서
    (실제 사례: 위쪽 글줄 1°, 아래쪽 탭 줄 7°) 한 각도로 다 돌리면 아래쪽 기운 줄이 위 탭과 겹쳐 보였다.
      - 같은 행: 세로로 절반 넘게 겹치고 가로 틈이 낮은 줄 높이의 row_gap 배보다 작으면
      - 위아래: 가로로 겹치고 세로 틈이 줄 높이 가운데값의 stack_gap 배보다 작으면 (곡 제목 + 가수·조회수 줄)
      - 짧은 조각 3개 이상이 띄어 놓인 행(탭·버튼 줄)은 위아래 줄과 묶지 않는다
    묶음 상자를 키워 가며 묶지 않고 줄끼리만 비교한다. 묶음 상자로 비교하면 기운 줄 하나가 옆 묶음과 겹쳐 페이지 아래쪽이
    통째로 한 덩어리가 됐다.
    """
    from app.pipeline.processors.common import _rotated_box, text_angle

    n = len(lines)
    angles = [_line_angle(q) for _, q in lines]
    base = text_angle([q for _, q in lines])
    med_h = _median_height([_rotated_box(q, a if a is not None else base) for (_, q), a in zip(lines, angles)])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def short(i):
        b = lines[i][0]
        return b[2] - b[0] < 4 * (b[3] - b[1])

    pairs = []
    row_mates = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            (bi, qi), (bj, qj) = lines[i], lines[j]
            cand = [(bi[2] - bi[0], angles[i]), (bj[2] - bj[0], angles[j])]
            known = [c for c in cand if c[1] is not None]
            angle = max(known)[1] if known else base
            a, b = _rotated_box(qi, angle), _rotated_box(qj, angle)
            hmin = min(a[3] - a[1], b[3] - b[1])
            y_overlap = min(a[3], b[3]) - max(a[1], b[1])
            x_gap = max(a[0], b[0]) - min(a[2], b[2])
            if y_overlap > 0.5 * hmin and x_gap >= 0:
                row_mates[i].add(j)
                row_mates[j].add(i)
            pairs.append((i, j, y_overlap > 0.5 * hmin and x_gap < row_gap * hmin, x_gap < 0 and -y_overlap < stack_gap * med_h))
    # 짧은 조각 3개 이상이 한 행에 띄어 놓인 줄은 탭·버튼 줄이다. 위아래 글과 묶지 않는다
    # (실제 사례: 탭 "전체 / 친숙한 곡 / 인기" 가 바로 위 안내 문구 "유사한 콘텐츠를 추가해…" 와 한 블록이 됐다)
    # (행은 이웃끼리 이어서 본다: 원근 때문에 탭 줄이 계단처럼 내려가 첫 탭과 셋째 탭은 서로 겹치지 않는다)
    chips: set[int] = set()
    for i in range(n):
        if not short(i) or i in chips:
            continue
        row, todo = {i}, [i]
        while todo:
            for k in row_mates[todo.pop()]:
                if short(k) and k not in row:
                    row.add(k)
                    todo.append(k)
        if len(row) >= 3:
            chips |= row
    for i, j, same_row, stacked in pairs:
        if same_row or (stacked and i not in chips and j not in chips):
            parent[find(i)] = find(j)
    groups: dict[int, list[list[float]]] = {}
    for i, (b, _) in enumerate(lines):
        groups.setdefault(find(i), []).append(b)
    return list(groups.values())


def _drop_lone_pictures(engines, page_rgb: np.ndarray, groups: list[list[list[float]]]) -> list[list[list[float]]]:
    """홀로 떨어진 짧은 조각 중 한글 없이 4글자 이하로 자신 없게(0.9 미만) 읽힌 것(썸네일·아이콘)을 뺀다."""
    if not hasattr(engines, "recognize"):
        return groups
    h, w = page_rgb.shape[:2]
    lone = [g for g in groups if len(g) == 1 and g[0][2] - g[0][0] < 3 * (g[0][3] - g[0][1])]
    crops = [page_rgb[max(0, int(b[1])):min(h, int(round(b[3]))), max(0, int(b[0])):min(w, int(round(b[2])))] for [b] in lone]
    lone = [g for g, c in zip(lone, crops) if c.size > 0]
    recs = engines.recognize([c for c in crops if c.size > 0], "auto") if lone else []
    pictures = set()
    for g, r in zip(lone, recs):
        text = re.sub(r"\s", "", r.get("text") or "")
        conf = r.get("confidence")
        if not text or (len(text) <= 4 and not _HANGUL_RE.search(text) and conf is not None and conf < 0.9):
            pictures.add(id(g))
    return [g for g in groups if id(g) not in pictures]


def split_screen_photos(engines, page_rgb: np.ndarray, blocks: list[dict], min_area_ratio: float = 0.5,
                        min_lines: int = 6) -> list[dict]:
    """
    페이지 대부분(min_area_ratio 이상)을 덮는 그림 블록 안에 글줄이 min_lines 줄 이상 있으면, 그 그림은 화면·인쇄물을 찍은
    사진이다. 그림 블록을 빼고 글자 덩어리마다 text 블록을 만든다. 아이콘·사진 부분(글자가 없는 곳)은 블록이 되지 않는다.
    (실제 사례: 음악 앱 화면을 비스듬히 찍은 사진이 그림 블록 하나로 잡혀 "재생 중인 트랙 출처 / 곡 제목 / 탭 이름" 이
     그림 속 글자 한 덩어리로 섞여 나왔다)
    묶는 방법은 _group_photo_lines: 탭·버튼("전체", "인기")처럼 띄어 놓인 글은 따로, 곡 제목 + 그 아래 가수·조회수 줄은 함께.
    홀로 떨어진 짧은 조각이 한글 없이 4글자 이하로 자신 없게(0.9 미만) 읽히면 썸네일·아이콘으로 보고 뺀다
    (실제 사례: 곡 썸네일이 "Einl", 셔플 아이콘이 "23" 으로 읽혀 블록이 될 뻔했다. "3:45" 같은 진짜 짧은 글은 또렷이 읽힌다).
    bbox 는 묶인 글줄 상자를 감싼 것이라 추측이 아니다 ([규칙 3]).
    """
    h, w = page_rgb.shape[:2]
    targets = [b for b in blocks if b["type"] == "image" and b.get("label") == "image"
               and _area(b["bbox"]) >= min_area_ratio * w * h]
    if not targets:
        return blocks
    if hasattr(engines, "detect_text_polys"):
        polys = engines.detect_text_polys(page_rgb)
    else:
        polys = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in engines.detect_text(page_rgb)]
    lines = [([float(min(p[0] for p in q)), float(min(p[1] for p in q)), float(max(p[0] for p in q)), float(max(p[1] for p in q))], q)
             for q in polys]
    others = [b for b in blocks if b not in targets]
    out = list(others)
    for img in targets:
        mine = [(b, q) for b, q in lines if _inside(b, img["bbox"]) and not any(_inside(b, o["bbox"]) for o in others)]
        kept = _drop_icons(engines, page_rgb, _drop_blobs([b for b, _ in mine]))
        mine = [(b, q) for b, q in mine if any(b is k for k in kept)]
        if len(mine) < min_lines:
            out.append(img)
            continue
        groups = _drop_lone_pictures(engines, page_rgb, _group_photo_lines(mine))
        for members in groups:
            box = [min(b[0] for b in members), min(b[1] for b in members), max(b[2] for b in members), max(b[3] for b in members)]
            box = _trim_icons(engines, page_rgb, box)
            if box is None:
                continue
            out.append({"type": "text", "label": "photo_text", "score": None, "bbox": [round(v, 1) for v in box],
                        "source": img["source"], "split_from": img["bbox"]})
    return out


def drop_nested_text_blocks(blocks: list[dict]) -> list[dict]:
    """
    글 블록 안에 거의 다(80% 이상) 들어간 다른 글 블록을 뺀다. 바깥 블록을 읽을 때 그 글자도 함께 읽히므로 따로 두면
    같은 글이 두 번 나오고 화면에서도 블록 안에 블록이 겹쳐 보인다.
    (실제 사례: 라면 포장지 표시사항 블록 안에 표시사항 조각 블록이 또 잡혔다)
    """
    texty = ("text", "title", "caption")
    out = []
    for b in blocks:
        inside = b["type"] in texty and any(
            o is not b and o["type"] in texty and _area(o["bbox"]) > _area(b["bbox"]) and _mostly_inside(b["bbox"], o["bbox"], 0.8)
            for o in blocks)
        if not inside:
            out.append(b)
    return out


def absorb_diagram_text(blocks: list[dict]) -> list[dict]:
    """
    그림 블록 안에 글 블록이 들어 있으면(표는 없음) 그 그림은 설명 글이 붙은 도식이다. 글 블록을 그림 블록에 합친다.
    도식의 설명 글이 그림 상자 바로 아래로 조금 삐져나와 따로 잡힌 글 블록(그림 가장자리에 붙어 있고 그림 폭 안)도 함께 합친다.
    실제 사례: SQLD 요약노트 9쪽 "트랜젝션의 특징" 도식 — 가운데 "트랜젝션" 과 원자성·일관성·고립성·지속성 설명이
    그림 하나와 글 블록 세 개(그림 안 1, 그림 아래 가장자리 2)로 나뉘어 나왔다.
    그림 글자는 2단계에서 그림 블록을 읽을 때 함께 나온다 (디지털 PDF 면 PDF 글자를 그대로 쓴다).
    """
    tables = [b for b in blocks if b["type"] == "table"]
    out = list(blocks)
    for img in [b for b in blocks if b["type"] == "image"]:
        if any(_mostly_inside(t["bbox"], img["bbox"], 0.5) for t in tables):
            continue  # 표가 든 그림은 split_composite_images 가 나눈다
        texts = [b for b in out if b["type"] == "text" and b is not img]
        inner = [t for t in texts if _mostly_inside(t["bbox"], img["bbox"], 0.8)]
        if not inner:
            continue
        x0, y0, x1, y1 = img["bbox"]
        tol = 0.05 * (x1 - x0)
        edge = [t for t in texts if t not in inner and t["bbox"][0] >= x0 - tol and t["bbox"][2] <= x1 + tol
                and (abs(t["bbox"][1] - y1) <= 0.03 * (y1 - y0) or abs(t["bbox"][3] - y0) <= 0.03 * (y1 - y0))]
        merged = inner + edge
        box = [min([x0] + [t["bbox"][0] for t in merged]), min([y0] + [t["bbox"][1] for t in merged]),
               max([x1] + [t["bbox"][2] for t in merged]), max([y1] + [t["bbox"][3] for t in merged])]
        out = [b for b in out if not any(b is t for t in merged)]
        img["bbox"] = [round(v, 1) for v in box]
        img["absorbed_text"] = len(merged)
    return out


def detect_page_blocks(engines, page_rgb: np.ndarray, page_info: dict, sweep_uncovered: bool = False,
                       sweep_min_height_ratio: float = 0.0, pdf_path: Path | None = None,
                       image_rects: list[list[float]] | None = None, image_split_min_gap_px: int = 0,
                       chart_split: dict | None = None, split_tables: bool = True) -> list[dict]:
    """
    페이지 하나의 블록을 찾아 읽기 순서로 정렬해 돌려준다.
    블록을 하나도 못 찾으면 페이지 전체를 text 블록 하나로 둔다.
    (그림 위주 사진처럼 레이아웃 모델이 아무것도 못 잡아도, 글자가 있을 수 있으므로 통째로 OCR 해 보기 위해서.
     이 bbox 는 추측이 아니라 실제 처리할 영역(페이지 전체)이라서 [규칙 3]에 어긋나지 않는다)
    """
    h, w = page_rgb.shape[:2]
    blocks = []
    for d in engines.detect_layout(page_rgb):
        # 모델이 페이지 밖으로 살짝 벗어난 좌표를 줄 때가 있어 페이지 안으로 잘라 둔다
        x1, y1, x2, y2 = d["bbox"]
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        blocks.append(
            {
                "type": label_to_type(d["label"]),
                "label": d["label"],
                "score": round(d["score"], 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "source": "text-layer" if page_info.get("text_layer") else "ocr",
            }
        )
    blocks = split_side_by_side_images(blocks, page_rgb, image_rects, image_split_min_gap_px)
    if split_tables:
        text_boxes = None
        if pdf_path is not None and page_info.get("text_layer"):
            def text_boxes():  # 표가 아닌 조각이 생겼을 때만 PDF 글자를 읽는다
                from app.pipeline.preprocess import pdf_words_in_bbox

                return [l["box"] for l in pdf_words_in_bbox(pdf_path, page_info["page"], [0, 0, w, h], page_info["scale"])
                        if l["text"].strip()]
        blocks = split_stacked_tables(blocks, page_rgb, text_boxes)
    if chart_split:
        blocks = split_chart_infographics(engines, page_rgb, blocks, chart_split["language"], chart_split["threshold"])
    # 표 블록 안에 거의 다 들어간 다른 블록은 뺀다. 표 처리가 표 영역의 모든 글자를 표 칸·표 위·표 아래로 이미 쓰므로
    # 그대로 두면 같은 글이 두 번 나온다 (실제 사례: 표 영역에 화면 오른쪽 위 배너까지 들어가 배너가 두 번 출력됐다)
    blocks = drop_duplicate_tables(blocks)
    blocks = split_composite_images(engines, page_rgb, blocks)
    if not page_info.get("text_layer"):
        blocks = split_screen_photos(engines, page_rgb, blocks)
    blocks = absorb_diagram_text(blocks)
    tables = [b for b in blocks if b["type"] == "table"]
    blocks = [b for b in blocks if b["type"] == "table" or not any(_mostly_inside(b["bbox"], t["bbox"], 0.8) for t in tables)]
    if not blocks:
        blocks = [
            {
                "type": "text",
                "label": "full_page",
                "score": None,
                "bbox": [0.0, 0.0, float(w), float(h)],
                "source": "text-layer" if page_info.get("text_layer") else "ocr",
                "layout_fallback": True,
            }
        ]
    elif sweep_uncovered and not page_info.get("text_layer"):
        blocks += uncovered_text_blocks(engines, page_rgb, blocks, "ocr", sweep_min_height_ratio)
        blocks = drop_nested_text_blocks(blocks)
    elif sweep_uncovered and pdf_path is not None:
        from app.pipeline.preprocess import pdf_words_in_bbox

        line_boxes = [l["box"] for l in pdf_words_in_bbox(pdf_path, page_info["page"], [0, 0, w, h], page_info["scale"])
                      if l["text"].strip()]
        blocks = [b for b in blocks if not _overmerged_text_block(b, line_boxes, blocks)]
        blocks += uncovered_pdf_blocks(line_boxes, blocks)
    if page_info.get("text_layer") and pdf_path is not None:
        # 머리말은 맨 앞, 꼬리말은 맨 뒤에 따로 둔다. 페이지 폭 전체에 걸친 머리말·꼬리말이 단 사이 틈을 가려서
        # 2단 페이지가 단별로 나뉘지 않고 "왼쪽 제목, 오른쪽 제목, 왼쪽 목록…" 처럼 섞였다 (볼보 PDF 4쪽).
        # 이미지 쪽 결과가 바뀌지 않도록 지금은 디지털 PDF 페이지에만 쓴다
        top = [b for b in blocks if b["type"] == "header"]
        bottom = [b for b in blocks if b["type"] == "footer"]
        body = [b for b in blocks if b["type"] not in ("header", "footer")]
        return sort_reading_order(top) + sort_reading_order(body) + sort_reading_order(bottom)
    return sort_reading_order(blocks)


def run_layout(prepared: dict, storage: DocStorage, engines, doc_meta: dict, sweep_uncovered: bool = False,
               sweep_min_height_ratio: float = 0.0, image_split_min_gap_px: int = 0,
               chart_threshold: float | None = None, split_tables: bool = True) -> dict:
    """
    받는 값: 전처리 결과, 저장소, 엔진, {"doc_id", "file_name", "language"}, 블록 밖 글자 다시 찾기 여부
    돌려주는 값: structure dict (structure.json 에도 저장됨)
    """
    if prepared["kind"] == "hwp":
        blocks = _hwp_structure(prepared["hwp_blocks"], storage)
    else:
        pages_blocks = []
        pdf_path = storage.original("pdf") if prepared["kind"] == "pdf" else None
        for page in prepared["pages"]:  # 모든 페이지를 먼저 분석한다 (내용 처리는 2단계에서)
            page_rgb = load_page_rgb(storage.page_image(page["page"]))
            image_rects = None
            if pdf_path is not None and image_split_min_gap_px > 0:
                from app.pipeline.preprocess import pdf_image_rects

                image_rects = pdf_image_rects(pdf_path, page["page"], page["scale"])
            pages_blocks.append((page["page"], detect_page_blocks(engines, page_rgb, page, sweep_uncovered, sweep_min_height_ratio,
                                                                  pdf_path if page.get("text_layer") else None,
                                                                  image_rects, image_split_min_gap_px,
                                                                  {"language": doc_meta["language"], "threshold": chart_threshold}
                                                                  if chart_threshold is not None else None,
                                                                  split_tables)))
        blocks = assign_block_ids(pages_blocks)

    structure = {
        "doc_id": doc_meta["doc_id"],
        "file_name": doc_meta["file_name"],
        "language": doc_meta["language"],
        "kind": prepared["kind"],
        "pages": prepared["pages"],
        "blocks": blocks,
    }
    save_new_structure(storage, structure)
    return structure


def _hwp_structure(hwp_blocks: list[dict], storage: DocStorage) -> list[dict]:
    """
    HWP 파싱 결과에 번호를 붙인다. 파싱된 원문(글자·표)은 source/{block_id}.json 에 따로 둬서
    2단계가 PDF·이미지와 같은 방식으로 "블록 하나씩" 처리할 수 있게 한다.
    [규칙 3] HWP 는 좌표를 모르므로 bbox 는 null.
    """
    plain = [{"type": b["type"], "label": b.get("label"), "score": None, "bbox": None, "source": "hwp"} for b in hwp_blocks]
    blocks = assign_block_ids([(1, plain)])
    for block, parsed in zip(blocks, hwp_blocks):
        source = {k: v for k, v in parsed.items() if k not in ("image_bytes",)}
        if parsed.get("image_bytes"):
            name = f"{block['block_id']}.{parsed.get('image_ext') or 'bin'}"
            (storage.source_dir / name).write_bytes(parsed["image_bytes"])
            source["image_file"] = name
        write_json(storage.block_source(block["block_id"]), source)
    return blocks


def load_page_rgb(path: Path) -> np.ndarray:
    """페이지 PNG → RGB numpy 배열."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))
