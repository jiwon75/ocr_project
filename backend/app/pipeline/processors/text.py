"""
[2단계 — text / title / header / footer / caption 블록 처리]
블록을 잘라 저장하고, 글자를 뽑고, confidence 로 "추출 실패" 여부를 판정한다.

[왜 이렇게 나눴는지]
제목·본문·머리말·캡션은 화면에서 보이는 모양만 다를 뿐, 글자를 뽑는 방법은 같다.
종류별 차이(제목은 # 붙이기 등)는 3단계(merge.py)에서 처리하고, 여기서는 "글자 뽑기"에만 집중한다.
"""
import re

import numpy as np

from app.pipeline.processors.common import (
    ProcessContext,
    clean_line,
    aggregate_confidence,
    base_result,
    crop_block,
    join_lines,
    judge_text,
    now,
    ocr_lines,
    read_lines,
    read_source,
    sort_lines,
)

# 글자 높이(픽셀)가 이보다 작으면 위아래를 좁게 다시 잘라 2배로 키워 다시 읽는다. 화면 캡처의 작은 주석 글자(높이 약 12px)는
# 검출 모델이 단어 몇 개만 잡아 "냉각수 입니다. 정비저" 처럼 대부분 빠졌다 (그랑 콜레오스 오일 제원 아래 주석).
# 위아래 여백(CROP_PADDING_PX=12)이 줄 높이만큼 커서 윗줄·아랫줄까지 섞여 들어온 것도 원인이라, 위아래 여백은 4px 만 둔다
SMALL_TEXT_PX = 16
SMALL_TEXT_SCALE = 2
SMALL_TEXT_VPAD = 4


def reread_small_text(ctx: ProcessContext, block: dict, offset: tuple[float, float], lines: list[dict]) -> tuple[list[dict], bool]:
    """작은 글자 블록이면 좁게 잘라 키워서 다시 읽고, 더 많이 읽혔으면 그 결과를 쓴다. 돌려주는 값: (줄 목록, 다시 읽었는지)"""
    x1, y1, x2, y2 = block["bbox"]
    heights = sorted(l["box"][3] - l["box"][1] for l in lines)
    small = (heights and heights[len(heights) // 2] < SMALL_TEXT_PX) or (y2 - y1) < SMALL_TEXT_PX * 1.5
    if not small:
        return lines, False
    import numpy as np
    from PIL import Image

    page = ctx.page_rgb(block["page"])
    h, w = page.shape[:2]
    pad = ctx.settings.CROP_PADDING_PX
    tx1, ty1 = max(0, int(x1) - pad), max(0, int(y1) - SMALL_TEXT_VPAD)
    tx2, ty2 = min(w, int(round(x2)) + pad), min(h, int(round(y2)) + SMALL_TEXT_VPAD)
    tight = page[ty1:ty2, tx1:tx2]
    if tight.size == 0:
        return lines, False
    k = SMALL_TEXT_SCALE
    big = np.asarray(Image.fromarray(tight).resize((tight.shape[1] * k, tight.shape[0] * k), Image.LANCZOS))
    bigger = ocr_lines(ctx, big)
    ox, oy = offset
    for l in bigger:  # 키운 좌표 → 블록 crop 좌표 (다른 줄들과 같은 기준)
        bx1, by1, bx2, by2 = l["box"]
        l["box"] = [round(bx1 / k + tx1 - ox, 1), round(by1 / k + ty1 - oy, 1), round(bx2 / k + tx1 - ox, 1), round(by2 / k + ty1 - oy, 1)]

    def chars(ls):
        return sum(len(l["text"].strip()) for l in ls)

    if chars(bigger) > chars(lines):
        return bigger, True
    return lines, False


_MEANINGFUL_TEXT_RE = re.compile(r"[0-9A-Za-z\uac00-\ud7a3]")
MISSED_BAND_MIN_PX = 10  # 이보다 얇은 잉크 띠(표 선·밑줄)는 글자 줄로 보지 않는다
MISSED_BAND_INK_DIFF = 60  # 배경색과 이만큼 이상 다르면 "잉크"(글자·선)로 본다
MISSED_BAND_CANVAS_PAD = 24
MISSED_BAND_MAX_INK = 0.5


def _ink_bands(crop: np.ndarray, covered: list[tuple[float, float]], min_h: float) -> list[tuple[int, int]]:
    """글자 상자가 하나도 걸치지 않은 가로 잉크 띠(위·아래 y) 목록. 배경색 = 테두리 픽셀 중앙값."""
    c = crop.astype(np.int16)
    border = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    bg = np.median(border, axis=0)
    ink = np.abs(c - bg).max(axis=2) > MISSED_BAND_INK_DIFF
    rows = ink.sum(axis=1) >= 3
    for y1, y2 in covered:
        rows[max(0, int(y1)):int(round(y2)) + 1] = False
    bands, start, gap = [], None, 0
    for y, r in enumerate(list(rows) + [False] * 3):
        if r:
            start = y if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > 2:  # 2픽셀까지 끊긴 것은 같은 띠
                bands.append((start, y - gap + 1))
                start, gap = None, 0
    # 잉크가 띠의 절반 넘게 차 있으면 글자가 아니라 색칠된 상자·그림이다
    return [(a, b) for a, b in bands if b - a >= min_h and ink[a:b].mean() < MISSED_BAND_MAX_INK]


def reread_missed_bands(ctx: ProcessContext, crop: np.ndarray, lines: list[dict], inside_y: tuple[float, float]) -> list[dict]:
    """
    블록 안에 글자 같은 잉크가 있는데 검출 상자가 하나도 없는 가로 띠를 잘라서 다시 읽는다. 돌려주는 값: 새로 읽은 줄
    (실제 사례: SQLD 요약노트 2쪽 머리말 "꿈꾸는 / 라이언" — 칸마다 한 글자씩 들어간 꾸밈 글자라 블록 전체로는
     윗줄 "꿈꾸는" 만 검출되고 아랫줄 "라이언" 은 아예 검출되지 않았다. 같은 글자가 1쪽에서는 페이지 전체 검출로 잡혔다)
    띠 하나만 배경색 여백을 두른 그림으로 만들어 읽고, 안 되면 2배로 키워 한 번 더 읽는다.
    [규칙 2] 신뢰도 기준을 넘고 글자(한글·영문·숫자)가 있는 줄만 받는다 — 표 선·아이콘이 잡음 글자로 들어오지 않게.
    """
    from PIL import Image

    heights = sorted(l["box"][3] - l["box"][1] for l in lines)
    min_h = max(MISSED_BAND_MIN_PX, 0.5 * heights[len(heights) // 2]) if heights else MISSED_BAND_MIN_PX
    covered = [(l["box"][1], l["box"][3]) for l in lines]
    threshold = ctx.settings.OCR_CONFIDENCE_THRESHOLD
    found = []
    for y1, y2 in _ink_bands(crop, covered, min_h):
        if not inside_y[0] <= (y1 + y2) / 2 <= inside_y[1]:
            continue  # 자를 때 둔 여백(옆 블록 글자)에 걸린 띠는 이 블록 글자가 아니다
        band = crop[y1:y2]
        bg = np.median(np.concatenate([band[0], band[-1], band[:, 0], band[:, -1]]), axis=0).astype(np.uint8)
        pad = MISSED_BAND_CANVAS_PAD
        canvas = np.empty((band.shape[0] + 2 * pad, band.shape[1] + 2 * pad, 3), np.uint8)
        canvas[:] = bg
        canvas[pad:pad + band.shape[0], pad:pad + band.shape[1]] = band
        for k in (1, 2):
            img = canvas if k == 1 else np.asarray(Image.fromarray(canvas).resize((canvas.shape[1] * k, canvas.shape[0] * k), Image.LANCZOS))
            known = {l["text"].strip() for l in lines + found}
            got = [l for l in ocr_lines(ctx, img)
                   if _MEANINGFUL_TEXT_RE.search(l["text"] or "") and l["text"].strip() not in known
                   and (l.get("confidence") is None or l["confidence"] >= threshold)]
            if got:
                for l in got:
                    bx1, by1, bx2, by2 = l["box"]
                    l["box"] = [round(bx1 / k - pad, 1), round(by1 / k - pad + y1, 1), round(bx2 / k - pad, 1), round(by2 / k - pad + y1, 1)]
                    l["reread"] = "missed_band"
                found += got
                break
    return found


def drop_lines_of_other_blocks(ctx: ProcessContext, block: dict, lines: list[dict], offset: tuple[float, float]):
    """
    자를 때 둔 여백에 걸린 "다른 블록의 줄"을 뺀다 (가운데 점이 이 블록 밖이면서 다른 블록 안에 있는 줄).
    촘촘한 주석 줄은 위·아래 블록의 줄이 여백에 걸려 같은 문장이 두 블록에 나왔다.
    어느 블록에도 속하지 않는 여백의 글자(그림 속 글자 등)는 그대로 둔다 — 빼면 결과에서 아예 사라진다.
    돌려주는 값: (남길 줄, 뺀 줄)
    """
    ox, oy = offset
    bx1, by1, bx2, by2 = block["bbox"]
    others = [b["bbox"] for b in ctx.structure["blocks"]
              if b["page"] == block["page"] and b["block_id"] != block["block_id"] and b.get("bbox")]
    keep, dropped = [], []
    for l in lines:
        cx, cy = (l["box"][0] + l["box"][2]) / 2 + ox, (l["box"][1] + l["box"][3]) / 2 + oy
        outside = not (bx1 <= cx <= bx2 and by1 <= cy <= by2)
        elsewhere = any(o[0] <= cx <= o[2] and o[1] <= cy <= o[3] for o in others)
        (dropped if outside and elsewhere else keep).append(l)
    return keep, dropped


SPLIT_WORD_MAX_CHARS = 2  # 이 글자 수 이하인 조각이 옆 조각과 바짝 붙어 있으면 한 낱말이 쪼개진 것으로 의심한다
SPLIT_WORD_MAX_GAP = 0.3  # 두 조각 사이 빈칸이 줄 높이의 이 비율보다 좁을 때만


def rejoin_split_words(ctx: ProcessContext, crop: np.ndarray, lines: list[dict]) -> list[dict]:
    """
    같은 행에서 바짝 붙은 두 조각 중 하나가 한두 글자뿐이면, 두 조각을 합친 영역을 다시 읽는다.
    다시 읽은 글자가 더 많고 신뢰도가 기준 이상일 때만 두 조각을 그 결과 하나로 바꾼다.
    (실제 사례: 나이키 PDF 1쪽 표지 "Styling Her" — 로고(스우시)가 "ty" 위를 덮어 검출이 "S" 와 "ling" 으로 쪼갰다.
     합친 영역을 읽으니 "Styling"(0.99))
    """
    threshold = ctx.settings.OCR_CONFIDENCE_THRESHOLD
    h, w = crop.shape[:2]
    pad = ctx.settings.CROP_PADDING_PX // 2

    def chars(l):
        return len(_MEANINGFUL_TEXT_RE.findall(l.get("text") or ""))

    out = list(lines)
    i = 0
    while i < len(out) - 1:
        a, b = out[i], out[i + 1]
        same_row = a.get("row") is not None and a.get("row") == b.get("row")
        ha, hb = a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]
        gap = b["box"][0] - a["box"][2]
        if (same_row and min(chars(a), chars(b)) >= 1 and min(chars(a), chars(b)) <= SPLIT_WORD_MAX_CHARS
                and 0.6 <= ha / max(hb, 1) <= 1 / 0.6 and gap < SPLIT_WORD_MAX_GAP * min(ha, hb)):
            x1, y1 = int(max(0, min(a["box"][0], b["box"][0]) - pad)), int(max(0, min(a["box"][1], b["box"][1]) - pad))
            x2, y2 = int(min(w, max(a["box"][2], b["box"][2]) + pad)), int(min(h, max(a["box"][3], b["box"][3]) + pad))
            rec = ctx.engines.recognize([crop[y1:y2, x1:x2]], ctx.language)[0]
            merged = clean_line({**rec, "box": [x1, y1, x2, y2], "row": a.get("row"), "reread": "split_word"})
            if chars(merged) > max(chars(a), chars(b)) and (merged.get("confidence") or 0) >= threshold:
                out[i:i + 2] = [merged]
                continue  # 합친 조각이 다음 조각과도 이어질 수 있다
        i += 1
    return out


def _is_photo_noise(line: dict, min_chars: int, min_confidence: float) -> bool:
    """사진 위에서 다시 찾은 글자 블록의 잡음 조각인지: 글자가 없거나, 짧으면서(min_chars 미만) 신뢰도도 낮은 조각"""
    n = len(_MEANINGFUL_TEXT_RE.findall(line.get("text") or ""))
    conf = line.get("confidence")
    return n == 0 or (n < min_chars and conf is not None and conf < min_confidence)


def process_text_block(ctx: ProcessContext, block: dict) -> dict:
    """
    받는 값: 처리 상자, structure 의 블록 하나
    돌려주는 값: 블록 결과 dict (results/{block_id}.json 에 저장될 내용)
    """
    result = base_result(block)

    if block.get("source") == "hwp":
        # HWP 는 파일에 저장된 글자를 그대로 쓴다. 자를 이미지가 없다 (bbox null)
        text = read_source(ctx, block).get("text", "")
        lines = [{"text": text, "confidence": None}]
        source = "hwp"
    else:
        crop, offset = crop_block(ctx, block)
        lines, source = read_lines(ctx, block, crop, offset)
        if source == "ocr":
            lines, upscaled = reread_small_text(ctx, block, offset, lines)
            if upscaled:
                result["upscaled"] = SMALL_TEXT_SCALE
            inside_y = (block["bbox"][1] - offset[1], block["bbox"][3] - offset[1])
            missed = reread_missed_bands(ctx, crop, lines, inside_y) if lines else []
            if missed:
                lines = sort_lines(lines + missed)
            lines, dropped = drop_lines_of_other_blocks(ctx, block, lines, offset)
            dropped = [{**l, "drop_reason": "outside_block"} for l in dropped]
            if block.get("label") == "full_page":
                # 레이아웃이 블록을 하나도 못 찾아 페이지 전체를 읽은 경우(주로 화면 캡처)는 아이콘까지 글자로 읽힌다.
                # (실제 사례: 브라우저 캡처에서 창 버튼·뒤로가기·확장 아이콘이 "√ 2 ×", "* React App × +", "← → C i" 로 나왔다)
                # 그림 속 글자와 같은 길이 기준으로 한 글자 조각만 뺀다. 신뢰도 기준은 쓰지 않는다 — 흐린 글자는 "추출 실패"로 보여야 한다
                from app.pipeline.processors.image import filter_noise_lines

                lines, icons = filter_noise_lines(lines, ctx.settings.IMAGE_OCR_MIN_CHARS, 0)
                dropped += [{**l, "drop_reason": "icon_fragment"} for l in icons]
            if block.get("label") == "uncovered_text":
                # 레이아웃 모델이 아니라 우리가 페이지에서 다시 찾은 글자 블록은 반투명 워터마크("oiltop")만 잡힌 경우가 있다.
                # 표와 같은 기준(획 진하기)으로 워터마크 줄을 뺀다. 다 빠지면 빈 블록 → 결과 파일에서 빠진다 (merge.py)
                from app.pipeline.processors.table import WATERMARK_INK_RATIO, _ink_ratio

                faint = [l for l in lines if _ink_ratio(crop, l["box"]) < WATERMARK_INK_RATIO]
                lines = [l for l in lines if l not in faint]
                dropped += [{**l, "drop_reason": "faint_watermark"} for l in faint]
                # 사진·영상 위에 얹힌 글자(표지 제목 등)는 레이아웃이 그림 블록을 따로 잡지 않아 이 블록에 사진까지 들어온다.
                # 사진의 마네킹·조명이 "-", "I", "A", "2", ">" 같은 한 글자 조각으로 읽혀 블록 신뢰도를 끌어내렸다
                # (실제 사례: 나이키 스타일링 PDF 1쪽 "Styling Her / CONSIDERING FIT" — 조각 20여 개 때문에 신뢰도 0.69 로 추출 실패)
                # 글자(한글·영문·숫자)가 없는 조각, 그리고 글자 수가 IMAGE_OCR_MIN_CHARS 보다 적으면서 신뢰도도 낮은 조각만 뺀다.
                # 긴 줄은 신뢰도가 낮아도 남긴다 — 흐린 진짜 글자는 숨기지 않고 "추출 실패"로 보여야 한다 [규칙 2]
                noise = [l for l in lines if _is_photo_noise(l, ctx.settings.IMAGE_OCR_MIN_CHARS, ctx.settings.IMAGE_OCR_MIN_CONFIDENCE)]
                lines = [l for l in lines if l not in noise]
                dropped += [{**l, "drop_reason": "photo_noise"} for l in noise]
            lines = rejoin_split_words(ctx, crop, lines)
            if dropped:
                result["dropped_lines"] = dropped  # [규칙 2] 버린 줄도 결과 JSON 에는 남긴다
        text = join_lines(lines)

    confidence = aggregate_confidence(lines, ctx.settings.OCR_CONFIDENCE_AGG)
    ok, reason = judge_text(text, confidence, ctx.settings.OCR_CONFIDENCE_THRESHOLD)

    result.update(
        source=source,
        raw_text=text,  # [규칙 2] 통과하든 실패하든 원본 그대로 남긴다 (맞춤법 교정·보정 없음)
        confidence=confidence,
        lines=lines,
        # [규칙 2] 실패면 text 를 비워 두고, 3단계에서 [추출 실패: p1-b003] 로 표시한다
        text=text if ok else None,
        status="done" if ok else "failed",
        failure_reason=reason,
        failure_detail=(
            f"confidence {confidence} < 기준값 {ctx.settings.OCR_CONFIDENCE_THRESHOLD}" if reason == "low_confidence" else
            "인식된 글자가 없습니다" if reason == "empty" else None
        ),
        processed_at=now(),
    )
    return result
