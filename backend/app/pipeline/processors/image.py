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
    drop_inner_fragments,
    filter_noise_lines,
    is_mark_chunk,
    join_lines,
    meaningful_chars,
    now,
    ocr_lines,
    ocr_upscaled,
    recheck_short_pieces,
    rejoin_split_words,
    reread_missed_bands,
    read_source,
    sort_lines,
)
from app.pipeline.charts import parse_pie
from app.pipeline.preprocess import flatten_on_white, pdf_words_in_bbox
import re

import numpy as np

_NUMBER_RE = re.compile(r"^[+-]?\d[\d,]*(\.\d+)?%?$")


def _is_number(text: str) -> bool:
    return bool(_NUMBER_RE.match(text.replace(" ", "")))


def _cx(line: dict) -> float:
    return (line["box"][0] + line["box"][2]) / 2


def _cy(line: dict) -> float:
    return (line["box"][1] + line["box"][3]) / 2


def chart_to_table(lines: list[dict], threshold: float, img: np.ndarray | None = None) -> dict | None:
    """
    막대 차트의 글자(막대 위 값, 아래 항목 이름, 범례)를 표로 정리한다. 모양이 안 맞으면 None (그림 속 글자만 남는다).
      예) 항목 25만원/50만원…, 범례 1번/2번/3번, 막대 위 값 23/17/12… →
          | 구분 | 1번 | 2번 | 3번 |  /  | 25만원 | 23 | 17 | 12 | ...
    방법
      1) 숫자가 아닌 글자 중 모든 숫자보다 아래에 있는 첫 줄(글자 2개 이상) = 항목 이름, 그다음 줄 = 범례
      2) 왼쪽 세로축 눈금(첫 항목보다 왼쪽에 있는 숫자)은 뺀다
      3) 남은 숫자(막대 위 값)를 가로로 가장 가까운 항목에 넣고, 항목 안에서는 왼쪽부터 범례 순서로 본다
    [규칙 3] 값의 위치를 짐작해 채우지 않는다: 항목마다 값 개수가 다르면 표를 만들지 않는다.
    img(그림 픽셀)를 주면 계열 이름을 색으로 찾는다: 값마다 막대(누적 막대는 칸) 색을 재서 같은 색 네모가 있는
    범례 줄의 이름을 붙인다 (_legend_by_color_single). 못 맞추면 "계열N" / "아래에서 N번째" 로 둔다.
    """
    lines = _split_number_lines(lines)
    # 신뢰도 기준 미달 숫자는 뺀다 (실제 사례: 막대 위 마우스 포인터의 빨간 점이 "0"(0.52)으로 읽혀 값 개수가 어긋났다)
    nums = [l for l in lines if _is_number(l["text"]) and (l.get("confidence") is None or l["confidence"] >= threshold)]
    words = [l for l in lines if l["text"].strip() and not _is_number(l["text"])]
    # 맨 아래 줄의 연도(2021, 2022 …)는 값이 아니라 항목 이름이다 (묶은 막대 "연도별 학생 수")
    if nums:
        bottom_row = max(nums, key=_cy)["row"]
        years = [n for n in nums if n["row"] == bottom_row and _is_year(n["text"])]
        if len(years) >= 2 and len(years) == sum(n["row"] == bottom_row for n in nums):
            nums = [n for n in nums if n["row"] != bottom_row]
            words += years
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
        # 항목마다 값 개수가 다르면(어떤 계열은 일부 항목에만 있음) 막대 색으로 계열을 정해 본다
        return _uneven_bars_by_color(img, lines, cats, per_cat, threshold) if img is not None else None
    n_series = counts.pop()

    # 한 항목 안의 값들이 옆으로 나란한지(묶은 막대) 위아래로 쌓였는지(누적 막대) 본다.
    # 실제 사례(테스트 누적 막대 "연령대별 여가 활동 비율"): 값이 같은 세로줄에 쌓였는데 왼→오른쪽 순서로 넣어
    # 30대가 실제(아래부터 28·32·40) 와 다른 28·40·32 로 들어갔다 (가로 위치가 거의 같아 순서가 사실상 무작위).
    layouts = {_value_layout(per_cat[i]) for i in range(len(cats))} - {"single"}
    if len(layouts) > 1 or "mixed" in layouts:
        return None  # [규칙 3] 나란한 값과 쌓인 값이 섞이면 순서를 정할 수 없다
    stacked = layouts == {"stacked"}
    if stacked and img is not None and not _stack_layers_match(img, lines, cats, per_cat):
        return None  # 그림 속 층 수와 읽은 값 수가 다르면(못 읽은 층이 있으면) 층 순서를 단정할 수 없다

    names = [t for l in legend for t in l["text"].split()]
    if len(names) != n_series and len(legend) == 1:
        # 범례가 한 줄로 붙어 읽힌 경우("1번2번3번"): 숫자로 시작하는 곳에서 나눠 본다
        names = [t for t in re.split(r"(?<=[^\d\s.])(?=\d)", legend[0]["text"].replace(" ", "")) if t]
    order = (lambda v: -_cy(v)) if stacked else _cx  # 묶은 막대는 왼→오른쪽, 누적 막대는 아래→위(쌓인 순서)
    by_color = None
    if img is not None and n_series > 1 and (stacked or len(names) != n_series):
        by_color = _legend_by_color_single(img, lines, cats, [sorted(per_cat[i], key=order) for i in range(len(cats))],
                                           n_series, stacked)
    if by_color:
        names = by_color
    elif stacked:
        # 색으로 못 맞추면, 쌓인 층과 범례 이름의 짝은 그래프마다 방향이 달라 짐작이 된다 → "아래에서 몇 번째"
        names = [f"아래에서 {i + 1}번째" for i in range(n_series)]
    elif len(names) != n_series:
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
        for s, v in enumerate(sorted(per_cat[r - 1], key=order), start=1):
            cells.append(cell(r, s, v["text"], v.get("confidence")))
    return {"n_rows": len(cats) + 1, "n_cols": n_series + 1, "cells": cells}


def _stack_layers_match(img: np.ndarray, lines: list[dict], cats: list[dict], per_cat: dict) -> bool:
    """
    누적 막대마다 그림 속 색 칸(층) 수가 읽은 값 수와 같고, 층 사이에 빈 층이 없는지.
    실제 사례(빗금 누적 막대): 흰 바탕 빗금 층 위의 흰 숫자를 OCR 이 못 읽어 값이 두 층만 남았고,
    맨 위 층 값이 "아래에서 2번째" 로 들어갔다. 막대를 아래→위로 훑어 보면 두 색 칸 사이에 배경색 층이 끼어 있다.
    숫자 양옆(글자를 피해) 픽셀로 줄마다 색을 재고, 줄 두께 절반보다 얇은 줄(테두리·빗금 선)은 무시한다.
    """
    heights = sorted(l["box"][3] - l["box"][1] for l in lines)
    lh = heights[len(heights) // 2]
    border = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]]).astype(int)
    bg = np.median(border, axis=0)
    for i, cat in enumerate(cats):
        vs = per_cat.get(i, [])
        w = min(v["box"][2] - v["box"][0] for v in vs)
        left = min(v["box"][0] for v in vs)
        right = max(v["box"][2] for v in vs)
        xs = [int(left - 0.4 * w), int(left) - 2, int(right) + 2, int(right + 0.4 * w)]
        top = int(min(v["box"][1] for v in vs) - lh)
        bottom = int(cat["box"][1]) - 2
        if top < 0 or bottom <= top:
            return False
        strip = np.concatenate([img[top:bottom, max(0, xs[0]):max(0, xs[1]), :3],
                                img[top:bottom, xs[2]:xs[3], :3]], axis=1).astype(int)
        if strip.shape[1] == 0:
            return False
        rows = np.median(strip, axis=1)  # 줄마다 색 (아래로 갈수록 index 증가)

        def same(a, b):  # 둘 다 배경이거나, 둘 다 색이고 차이가 작으면 같은 층 (비슷한 파랑 층 차이 ≈ 25 라 15 로 나눈다)
            return (a is None and b is None) or (a is not None and b is not None and np.abs(a - b).max() <= 15)

        runs: list[list] = []  # [색 또는 None(배경), 길이]
        for c in rows[::-1]:  # 아래 → 위
            key = None if np.abs(c - bg).max() <= 20 else c
            if runs and same(key, runs[-1][0]):
                runs[-1][1] += 1
            else:
                runs.append([key, 1])
        # 얇은 줄(줄 두께 절반 미만)이 이어진 곳: 짧으면 테두리라 빼고, 길면 빗금·무늬 층("?")으로 본다.
        # 실제 사례(빗금 층): 회색·흰 줄이 한 줄씩 번갈아 나와 모두 얇은 줄이라, 빼 버리면 그 층이 통째로 사라졌다
        merged: list[list] = []
        thin = 0
        for r in runs + [[None, 10 ** 6]]:
            if r[1] < 0.5 * lh:
                thin += r[1]
                continue
            if thin >= 0.5 * lh:
                merged.append(["?", thin])
            thin = 0
            if merged and not isinstance(merged[-1][0], str) and not isinstance(r[0], str) and same(r[0], merged[-1][0]):
                merged[-1][1] += r[1]
            else:
                merged.append(r)
        merged.pop()  # 끝 표시
        while merged and merged[-1][0] is None:  # 막대 위쪽 배경
            merged.pop()
        while merged and merged[0][0] is None:  # 축 아래쪽 여백
            merged.pop(0)
        layers = [r for r in merged if r[0] is not None and not isinstance(r[0], str)]
        if any(r[0] is None or isinstance(r[0], str) for r in merged) or len(layers) != len(vs):
            return False
    return True


def _bar_color_below(img: np.ndarray, bg, num: dict, cat: dict):
    """숫자 바로 아래부터 항목 이름 위까지의 막대 색. 아주 짧은 막대(0.8 처럼 몇 픽셀)도 잰다. 막대가 없으면 None."""
    top, bottom = int(num["box"][3]) + 1, int(cat["box"][1]) - 2
    w = num["box"][2] - num["box"][0]
    x0, x1 = int(num["box"][0] + 0.3 * w), int(num["box"][2] - 0.3 * w)
    if bottom <= top or x1 <= x0:
        return None
    px = img[top:bottom, x0:x1, :3].reshape(-1, 3).astype(int)
    px = px[np.abs(px - bg).max(axis=1) > 25]
    return np.median(px, axis=0) if len(px) >= 6 else None


def _uneven_bars_by_color(img: np.ndarray, lines: list[dict], cats: list[dict], per_cat: dict,
                          threshold: float) -> dict | None:
    """
    묶은 막대인데 항목마다 값 개수가 다를 때(어떤 계열이 일부 항목에만 있음) 막대 색으로 계열을 정해 표를 만든다.
      1) 범례: 낱말 바로 왼쪽 네모 색 (그래프 아래·위 어디든)
      2) 값마다 바로 아래 막대 색 → 가장 가까운 범례 색 (차이 50 이하, 한 항목에 같은 계열은 하나만)
      3) 값이 없는 칸: 그 항목 자리에 그 계열 색 막대가 정말 없으면 빈칸(자료 없음), 막대는 있는데 숫자가 없으면 추출 실패
    실패 칸이 절반을 넘거나 하나라도 짝이 애매하면 None ([규칙 3]).
    실제 사례(모델 테스트6.pdf 14쪽 "AI 및 생성형 AI에 대한 글로벌 민간 투자액"): 생성형 AI 투자액이 2019년부터만 있어
    2013~2018년은 막대 1개, 2019~2024년은 2개라 "항목마다 값 개수가 같아야" 하는 규칙에서 표를 만들지 못했다.
    """
    heights = sorted(l["box"][3] - l["box"][1] for l in lines if l.get("text"))
    lh = heights[len(heights) // 2]
    bg = _bg_color(img)
    cat_ids = {id(c) for c in cats}
    legend = []
    for l in lines:
        name = re.sub(r"^[^A-Za-z가-힣]+|[^A-Za-z가-힣)]+$", "", l.get("text") or "").strip()
        if id(l) in cat_ids or not _HANGUL_RE.search(name) or (l.get("confidence") or 1.0) < 0.6:
            continue
        x0, y0, x1, y1 = l["box"]
        # 네모는 글자 상자 바로 앞이나 상자 앞부분 안쪽에 있다 (실제 사례: "■AI분야투자액" 의 네모가 상자 안쪽).
        # 회색·검정 글자는 빼고 색이 있는(채도 30 이상) 픽셀만 본다
        region = img[max(0, int(y0)):int(y1), max(0, int(x0 - 1.5 * lh)):int(min(x1, x0 + 1.0 * lh)), :3]
        px = region.reshape(-1, 3).astype(int)
        px = px[(np.abs(px - bg).max(axis=1) > 25) & ((px.max(axis=1) - px.min(axis=1)) >= 30)]
        if len(px) >= 0.3 * lh:
            legend.append((name, np.median(px, axis=0)))
    n_series = max((len(v) for v in per_cat.values()), default=0)
    if n_series < 2 or len(legend) != n_series or any(np.abs(a[1] - b[1]).max() <= 30 for i, a in enumerate(legend) for b in legend[i + 1:]):
        return None
    refs = np.stack([c for _, c in legend])
    grid: dict[tuple[int, int], dict] = {}
    for i, vs in per_cat.items():
        for v in vs:
            c = _bar_color_below(img, bg, v, cats[i])
            if c is None:
                return None
            diff = np.abs(refs - c).max(axis=1)
            s = int(diff.argmin())
            if diff[s] > 50 or (i, s) in grid:
                return None
            grid[(i, s)] = v
    centers = [_cx(c) for c in cats]
    spacing = min(b - a for a, b in zip(centers, centers[1:])) if len(centers) > 1 else lh * 4
    cells = [_cell(0, 0, "구분", threshold)] + [_cell(0, k + 1, n, threshold) for k, (n, _) in enumerate(legend)]
    failed = 0
    for i, cat in enumerate(cats):
        cells.append(_cell(i + 1, 0, cat["text"], threshold, cat.get("confidence")))
        for s in range(n_series):
            v = grid.get((i, s))
            if v is not None:
                cells.append(_cell(i + 1, s + 1, v["text"], threshold, v.get("confidence")))
                continue
            # 이 항목 자리(항목 이름 바로 위)에 이 계열 색 막대가 있는가
            y1, y0 = int(cat["box"][1]) - 2, int(cat["box"][1] - 3 * lh)
            x0, x1 = int(centers[i] - spacing / 2), int(centers[i] + spacing / 2)
            region = img[max(0, y0):max(0, y1), max(0, x0):x1, :3].astype(int)
            # 같은 색이 4픽셀 폭 이상 이어져야 막대다. 다른 막대 가장자리의 흐린 픽셀(1~2픽셀 폭)은 비슷한 색이라도 막대가 아니다
            # (실제 사례: 진한 파랑 막대 가장자리가 연한 생성형 막대 색과 비슷해 2013~2017년에 "막대 있음"으로 잘못 보았다)
            cols = (np.abs(region - refs[s]).max(axis=2) <= 30).sum(axis=0) >= 3
            run = best_run = 0
            for on in cols:
                run = run + 1 if on else 0
                best_run = max(best_run, run)
            has_bar = best_run >= 4
            if has_bar:
                failed += 1
                cells.append(_cell(i + 1, s + 1, None, threshold))
            else:
                cells.append({**_cell(i + 1, s + 1, "", threshold), "status": "empty"})
    if failed * 2 > len(cats) * n_series:
        return None
    return {"n_rows": len(cats) + 1, "n_cols": n_series + 1, "cells": cells}


def _segment_color(img: np.ndarray, bg, num: dict, lh: float):
    """누적 막대 칸 안에 적힌 숫자 둘레의 칸 색. 숫자 상자 양옆을 조금 넓혀 재고, 흰 글자·배경 픽셀은 뺀다."""
    x0, y0, x1, y1 = num["box"]
    w = x1 - x0
    region = img[max(0, int(y0)):int(y1), max(0, int(x0 - 0.6 * w)):int(x1 + 0.6 * w), :3].reshape(-1, 3).astype(int)
    keep = (np.abs(region - bg).max(axis=1) > 15) & (region.min(axis=1) < 225)
    px = region[keep]
    return np.median(px, axis=0) if len(px) >= 6 else None


def _legend_by_color_single(img: np.ndarray, lines: list[dict], cats: list[dict], ordered: list[list[dict]],
                            n_series: int, stacked: bool) -> list[str] | None:
    """
    그래프 하나짜리 그림에서 계열 이름을 색으로 찾는다 (charts.py 의 설문 인포그래픽 색 규칙을 단일 그래프에 쓴 것).
      1) 계열마다 색: 묶은 막대는 숫자 아래 막대 색, 누적 막대는 숫자 둘레 칸 색. 항목마다 잰 색의 가운데 값
      2) 범례 줄: 계열 색 네모가 계열마다 정확히 하나씩 있는 글자 줄
      3) 네모마다 바로 오른쪽(다음 네모 전까지)의 글자를 이름으로
    하나라도 못 맞추면 None ([규칙 3]: 이름을 짐작하지 않는다).
    """
    from app.pipeline.charts import _bar_color, _swatches

    heights = sorted(l["box"][3] - l["box"][1] for l in lines)
    lh = heights[len(heights) // 2]
    border = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]]).astype(int)
    bg = np.median(border, axis=0)
    colors = []
    for s in range(n_series):
        cs = []
        for cat, vs in zip(cats, ordered):
            c = _segment_color(img, bg, vs[s], lh) if stacked else _bar_color(img, bg, vs[s], cat, lh)
            if c is not None:
                cs.append(c)
        if not cs:
            return None
        colors.append(np.median(cs, axis=0))
    # 계열 색끼리 충분히 달라야 짝을 지을 수 있다
    if any(np.abs(a - b).max() <= 30 for i, a in enumerate(colors) for b in colors[i + 1:]):
        return None
    cat_ids = {id(c) for c in cats}
    words = []
    for l in lines:
        if id(l) in cat_ids or not _LETTER_RE.search(l["text"] or ""):
            continue
        # 범례가 한 줄로 읽힌 것("초등학교 중학교 고등학교")은 낱말마다 나눈다 (위치는 글자 수 비율)
        text = l["text"]
        chunks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        x0, y0, x1, y1 = l["box"]
        n = max(1, len(text))
        # 범례 네모를 글자로 잘못 읽은 조각("L"(0.5), "¤")은 뺀다: 신뢰도 0.6 미만이거나, 한글 없이 영문 1글자 이하
        if (l.get("confidence") or 1.0) < 0.6:
            continue
        words += [{**l, "text": text[a:b], "box": [x0 + (x1 - x0) * a / n, y0, x0 + (x1 - x0) * b / n, y1]}
                  for a, b in chunks
                  if _HANGUL_RE.search(text[a:b]) or len(re.findall(r"[A-Za-z]", text[a:b])) >= 2]
    rows: list[list[dict]] = []
    for w in sorted(words, key=_cy):
        if rows and abs(_cy(w) - _cy(rows[-1][0])) <= 0.5 * lh:
            rows[-1].append(w)
        else:
            rows.append([w])
    for row in rows:
        box = [min(w["box"][0] for w in row), min(w["box"][1] for w in row),
               max(w["box"][2] for w in row), max(w["box"][3] for w in row)]
        found = {i: runs[0] for i, runs in _swatches(img, bg, colors, box, lh).items() if len(runs) == 1}
        if len(found) != n_series:
            continue
        left_to_right = sorted(found, key=lambda i: found[i][0])
        names: dict[int, str] = {}
        for k, i in enumerate(left_to_right):
            start = found[i][1] - 0.5 * lh
            end = found[left_to_right[k + 1]][0] if k + 1 < len(left_to_right) else float("inf")
            span = [w for w in row if start <= _cx(w) < end and _LETTER_RE.search(w["text"])]
            if len(span) != 1:
                # 네모 하나에 범례 낱말이 둘 이상 걸리면(사이 계열의 네모를 못 찾았거나 두 낱말 이름) 짝이 애매하다 → 포기.
                # 실제 사례(빗금 누적 막대): 흰 바탕 빗금 층의 값을 OCR 이 못 읽어 계열이 2개만 남았고,
                # 파랑·초록 네모 사이 "문화예술" + "운동" 을 한 이름으로 붙였다
                break
            text = re.sub(r"^[^A-Za-z가-힣]+|[^A-Za-z가-힣)]+$", "", span[0]["text"]).strip()
            if not text:
                break
            names[i] = text
        if len(names) == n_series:
            return [names[i] for i in range(n_series)]
    return None


_LETTER_RE = re.compile(r"[A-Za-z가-힣]")
_HANGUL_RE = re.compile(r"[가-힣]")


def _cell(row: int, col: int, text: str | None, threshold: float, conf=None) -> dict:
    """값 표 칸 하나. 신뢰도 미달이면 글자를 넣지 않고 실패로 둔다 ([규칙 2]). text 가 None 이면 못 읽은 칸."""
    if text is None:
        return {"row": row, "col": col, "rowspan": 1, "colspan": 1, "text": None, "raw_text": None,
                "confidence": None, "status": "failed"}
    ok = conf is None or conf >= threshold
    c = {"row": row, "col": col, "rowspan": 1, "colspan": 1, "text": text if ok else None,
         "raw_text": text, "confidence": conf, "status": "done" if ok else "failed"}
    if not ok:
        c["uncertain_text"] = text
    return c


def _bg_color(img: np.ndarray):
    border = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]]).astype(int)
    return np.median(border, axis=0)


def hbar_to_table(lines: list[dict], threshold: float, img: np.ndarray | None = None) -> dict | None:
    """
    가로 막대그래프 → 표 (| 구분 | 값 |). 모양이 안 맞으면 None.
      왼쪽에 항목 이름이 세로로 늘어서고(오른쪽 끝이 나란함), 같은 높이 오른쪽에 숫자가 하나씩 있으면 가로 막대로 본다.
      그림이 있으면 이름과 숫자 사이에 막대(배경과 다른 색)가 이어지는지, 없으면 아래쪽 가로축 눈금이 있는지 확인한다
      (이름: 값 이 나란한 글 상자를 그래프로 잘못 보지 않게).
    실제 사례(테스트 가로 막대 "분야별 정부 지원 사업 만족도"): 이름·값을 모두 바르게 읽었는데 세로 막대 규칙만 있어
    표를 만들지 못했다.
    """
    lines = _split_number_lines(lines)
    nums = [l for l in lines if _is_number(l["text"]) and (l.get("confidence") is None or l["confidence"] >= threshold)]
    words = [l for l in lines if _LETTER_RE.search(l["text"] or "") and not _is_number(l["text"])]
    if len(nums) < 3 or len(words) < 3:
        return None
    pairs = []
    for w in sorted(words, key=_cy):
        h = w["box"][3] - w["box"][1]
        same = [n for n in nums if abs(_cy(n) - _cy(w)) <= 0.5 * h and n["box"][0] > w["box"][2]]
        if len(same) == 1:
            pairs.append((w, same[0]))
    if len(pairs) < 3:
        return None
    heights = sorted(w["box"][3] - w["box"][1] for w, _ in pairs)
    lh = heights[len(heights) // 2]
    rights = [w["box"][2] for w, _ in pairs]
    if max(rights) - min(rights) > 1.0 * lh:  # 이름이 오른쪽 정렬로 늘어서 있어야 한다
        return None
    if img is not None:
        bg = _bg_color(img)
        for w, n in pairs:
            y = int(_cy(w))
            x0, x1 = int(max(rights) + 0.3 * lh), int(n["box"][0] - 2)
            if x1 - x0 < lh or y < 0 or y >= img.shape[0]:
                return None
            row = img[max(0, y - 2):y + 3, x0:x1, :3].astype(int)
            if (np.abs(row - bg).max(axis=2) > 15).any(axis=0).mean() < 0.6:
                return None  # 이름과 숫자 사이에 막대가 없다
    else:
        used = {id(n) for _, n in pairs}
        below = [n for n in nums if id(n) not in used and _cy(n) > max(_cy(w) for w, _ in pairs)]
        if len(below) < 3:
            return None  # 그림이 없으면 아래쪽 가로축 눈금으로라도 그래프인지 확인한다
    cells = [_cell(0, 0, "구분", threshold), _cell(0, 1, "값", threshold)]
    for r, (w, n) in enumerate(pairs, start=1):
        cells += [_cell(r, 0, w["text"], threshold, w.get("confidence")), _cell(r, 1, n["text"], threshold, n.get("confidence"))]
    return {"n_rows": len(pairs) + 1, "n_cols": 2, "cells": cells}


def _colored(px: np.ndarray) -> np.ndarray:
    """색이 있는 픽셀(채널 차이 50 이상). 검정·회색 글자와 흰 배경, 회색 눈금선은 빠진다."""
    return (px.max(axis=-1) - px.min(axis=-1)) >= 50


def _line_legend(img: np.ndarray, lines: list[dict], skip: set, lh: float) -> list[tuple[str, np.ndarray]] | None:
    """
    꺾은선 범례: 낱말 바로 왼쪽(또는 글자 상자 앞부분)에 색 선분이 있는 낱말들. 돌려주는 값: [(이름, 선 색)].
    선분은 얇아서 막대 범례 네모 찾기(_swatches)로는 안 잡힌다 (실제 사례: "—수출", "수입" 앞의 4픽셀 굵기 선).
    """
    out = []
    for l in lines:
        name = re.sub(r"^[^A-Za-z가-힣]+|[^A-Za-z가-힣)]+$", "", l["text"] or "").strip()
        if id(l) in skip or not name or (l.get("confidence") or 1.0) < 0.6:
            continue
        x0, y0, x1, y1 = l["box"]
        region = img[max(0, int(y0)):int(y1), max(0, int(x0 - 3 * lh)):int(min(x1, x0 + 1.5 * lh)), :3].astype(int)
        px = region.reshape(-1, 3)
        px = px[_colored(px)]
        if len(px) >= 0.5 * lh:
            out.append((name, np.median(px, axis=0)))
    if len(out) < 2 or any(np.abs(a[1] - b[1]).max() <= 30 for i, a in enumerate(out) for b in out[i + 1:]):
        return None
    return out


def line_to_table(lines: list[dict], threshold: float, img: np.ndarray | None = None) -> dict | None:
    """
    여러 계열 꺾은선 → 표 (| 구분 | 계열 이름… |). 그림이 있어야 한다. 모양이 안 맞으면 None.
      1) 아래쪽 이름 줄 = 항목, 숫자는 가로 위치가 가까운 항목에 (왼쪽 세로축 눈금은 뺀다)
      2) 범례: 낱말 앞 색 선분 (_line_legend)
      3) 값마다 둘레(점·선·색 글자)의 색 픽셀을 범례 색 중 가장 가까운 것으로 나눠, 한 색이 70% 이상이면 그 계열
         선이 교차하는 곳처럼 섞이면 포기 ([규칙 3]: 어느 계열 값인지 짐작하지 않는다)
      4) 못 읽은 값은 "추출 실패" 칸 ([규칙 2]). 한 항목에 같은 계열 값이 둘이거나, 빈 칸이 절반을 넘으면 포기
    실제 사례(테스트 "분기별 수출·수입 추이"): 분기마다 값이 위아래 2개인데 선이 교차해 위·아래 순서로는 계열을 알 수 없고,
    3분기 값은 OCR 이 읽지 못했다.
    """
    if img is None:
        return None
    lines = _split_number_lines(lines)
    nums = [l for l in lines if _is_number(l["text"]) and (l.get("confidence") is None or l["confidence"] >= threshold)]
    words = [l for l in lines if (l["text"] or "").strip() and not _is_number(l["text"])]
    if len(nums) < 3 or not words:
        return None
    lowest = max(_cy(n) for n in nums)
    below: dict[int, list[dict]] = {}
    for w in words:
        if _cy(w) > lowest:
            below.setdefault(w["row"], []).append(w)
    cats = next((sorted(below[r], key=_cx) for r in sorted(below) if len(below[r]) >= 2), None)
    if not cats and below:
        # 항목 이름이 한 줄로 읽힌 경우("1분기 2분기 3분기 4분기") 낱말마다 나눠 본다
        first = sorted(below[min(below)], key=_cx)
        if len(first) == 1 and len(_split_words(first[0])) >= 2:
            cats = _split_words(first[0])
    if not cats:
        return None
    heights = sorted(l["box"][3] - l["box"][1] for l in lines if l["text"])
    lh = heights[len(heights) // 2]
    # 범례가 한 줄("—수출 수입")로 읽혀도 낱말마다 나눠 앞의 색 선분을 본다.
    # 그래프 위쪽(가장 위 숫자보다 위)의 낱말만 보고, 점을 글자로 읽은 잡음("C")은 뺀다
    # (실제 사례: 파란 선 옆 점을 읽은 "C" 가 "C = 파랑" 범례가 되어 진짜 "수출 = 파랑" 과 겹쳤다)
    top = min(_cy(n) for n in nums)
    legend_words = [p for w in words if _cy(w) < top and id(w) not in {id(c) for c in cats}
                    for p in _split_words(w) if not is_mark_chunk(p["text"])]
    legend = _line_legend(img, legend_words, set(), lh)
    if not legend:
        return None
    centers = [_cx(c) for c in cats]
    spacing = min(b - a for a, b in zip(centers, centers[1:]))
    values = [n for n in nums if _cx(n) >= centers[0] - spacing / 2 and _cy(n) < _cy(cats[0])]
    refs = np.stack([c for _, c in legend])
    grid: dict[tuple[int, int], dict] = {}
    for v in values:
        i = min(range(len(cats)), key=lambda k: abs(centers[k] - _cx(v)))
        if abs(centers[i] - _cx(v)) > 0.6 * spacing:
            continue
        x0, y0, x1, y1 = v["box"]
        w, h = x1 - x0, y1 - y0
        wx0, wy0 = max(0, int(x0 - 0.5 * w)), max(0, int(y0 - h))
        window = img[wy0:int(y1 + h), wx0:int(x1 + 0.5 * w), :3].astype(int)
        mask = _colored(window)
        if mask.sum() < 5:
            return None
        if mask.mean() > 0.5:
            # 값 둘레가 절반 넘게 색이면 막대(칸) 위에 적힌 값이다 → 꺾은선이 아니다.
            # 실제 사례(빗금 누적 막대): 막대 규칙이 거절한 그래프를 꺾은선으로 보고, 못 읽은 층을 말없이 뺀 표를 만들었다
            return None
        # 둘레의 색 픽셀을 범례 색으로 나누고, 숫자 가운데에서 가장 가까운 색을 그 값의 계열로 본다.
        # 두 번째로 가까운 색보다 1.5배 넘게 가까울 때만 인정한다 (선이 여럿 지나가 애매하면 포기).
        # 실제 사례(테스트 선 7개 "도시별 월간 방문객 수"): 선 간격이 좁아 숫자 둘레에 위·아래 선이 함께 들어와,
        # "한 색이 70% 이상" 기준으로는 모든 값을 포기했다. 숫자는 자기 점 바로 옆에 적힌다
        ys, xs = np.nonzero(mask)
        px = window[ys, xs]
        diff = np.abs(px[:, None, :] - refs[None, :, :]).max(axis=2)
        series = diff.argmin(axis=1)
        # 글자 테두리의 흐린 픽셀(흰 배경과 섞인 색)은 다른 계열 색에 가깝게 나뉠 수 있어, 범례 색과 충분히 비슷한(차이 40 이하)
        # 픽셀만 쓰고, 가장 가까운 한 픽셀이 아니라 5번째로 가까운 픽셀까지의 거리로 비교한다
        # (실제 사례: 파란 "470" 의 테두리 픽셀이 보라(광주)로 나뉘어 파랑·보라가 같은 거리 1.1 로 나왔다)
        close = diff.min(axis=1) <= 40
        dist = np.hypot(xs + wx0 - _cx(v), ys + wy0 - _cy(v))
        best = sorted((float(np.sort(dist[close & (series == k)])[4]), k) for k in range(len(legend))
                      if (close & (series == k)).sum() >= 5)
        if not best or (len(best) > 1 and best[1][0] < 1.5 * best[0][0]):
            return None
        s = best[0][1]
        if (i, s) in grid:
            return None
        grid[(i, s)] = v
    if len(grid) * 2 < len(cats) * len(legend):
        return None
    cells = [_cell(0, 0, "구분", threshold)] + [_cell(0, k + 1, name, threshold) for k, (name, _) in enumerate(legend)]
    for i, cat in enumerate(cats, start=1):
        cells.append(_cell(i, 0, cat["text"], threshold, cat.get("confidence")))
        for k in range(len(legend)):
            v = grid.get((i - 1, k))
            cells.append(_cell(i, k + 1, v["text"] if v else None, threshold, v.get("confidence") if v else None))
    return {"n_rows": len(cats) + 1, "n_cols": len(legend) + 1, "cells": cells}


def _left_run(img: np.ndarray, bg, line: dict) -> tuple[int, np.ndarray | None]:
    """글자 상자 바로 왼쪽으로 이어진 색 픽셀 길이와 그 색. 막대 끝에 적힌 값이면 길고, 범례 네모면 짧다."""
    x0, y0, x1, y1 = line["box"]
    cy = int((y0 + y1) / 2)
    h = max(2, int(0.15 * (y1 - y0)))
    band = img[max(0, cy - h):cy + h + 1, :max(0, int(x0) - 1), :3].astype(int)
    if band.size == 0:
        return 0, None
    row = np.median(band, axis=0)  # 줄마다 가운데 값 → 글자 획보다 막대·네모가 남는다
    colored = (np.abs(row - bg).max(axis=1) > 25) & ((row.max(axis=1) - row.min(axis=1)) >= 30)
    gap = 0
    x = len(colored) - 1
    while x >= 0 and not colored[x] and gap < 6:  # 글자와 막대 사이 몇 픽셀 틈
        x -= 1
        gap += 1
    end = x
    while x >= 0 and colored[x]:
        x -= 1
    run = end - x
    return run, (np.median(row[x + 1:end + 1], axis=0) if run > 0 else None)


def hbar_grouped_to_table(lines: list[dict], threshold: float, img: np.ndarray | None = None) -> dict | None:
    """
    가로 묶은 막대 → 표 (| 구분 | 계열… |). 항목 이름이 여러 줄이어도, 일부 항목에 막대가 빠져도 된다. 그림이 있어야 한다.
      1) 값: 바로 왼쪽에 긴 막대(줄 높이 2배 넘게)가 붙은 숫자. 축 눈금·범례 연도는 왼쪽에 막대가 없거나 작은 네모뿐
      2) 범례: 왼쪽에 작은 색 네모가 있는 글자(연도 숫자도 된다). 계열 이름
      3) 값마다 막대 색 → 가장 가까운 범례 색 (차이 50 이하)
      4) 항목: 위→아래로 보며 계열 순서가 처음으로 돌아가면 새 항목 (막대가 빠진 항목도 나뉜다)
      5) 이름: 항목 높이에 있는 왼쪽 글자 줄(오른쪽 끝이 나란함)을 이어 붙인다
      6) 값이 없는 칸은 그 항목 높이에 그 색 막대가 없으면 빈칸, 있으면 추출 실패
    하나라도 애매하면 None ([규칙 3]).
    실제 사례(모델 테스트6.pdf 23쪽 AI 인식 설문): 항목 이름이 2~3줄, 막대가 최대 3개(2024·2023·2022)이고 일부 항목은 1~2개.
    """
    if img is None:
        return None
    lines = _split_number_lines(lines)
    texts = [l for l in lines if (l.get("text") or "").strip() and (l.get("confidence") or 0) >= threshold]
    if not texts:
        return None
    heights = sorted(l["box"][3] - l["box"][1] for l in texts)
    lh = heights[len(heights) // 2]
    bg = _bg_color(img)
    values, legend = [], []
    for l in texts:
        run, color = _left_run(img, bg, l)
        if color is not None and _is_number(l["text"]) and run >= 2 * lh:
            values.append((l, color))
            continue
        # 범례: 글자 바로 앞(또는 상자 앞부분 안쪽)의 작은 색 네모, 그보다 왼쪽은 색이 없어야 한다(막대 끝 값이 아님).
        # 실제 사례: 범례 "■2024" 의 네모가 글자 상자 안쪽에 있었다
        x0, y0, x1, y1 = l["box"]
        near = img[int(y0):int(y1), max(0, int(x0 - 1.5 * lh)):int(min(x1, x0 + 1.2 * lh)), :3].reshape(-1, 3).astype(int)
        far = img[int(y0):int(y1), max(0, int(x0 - 4 * lh)):max(0, int(x0 - 1.5 * lh)), :3].reshape(-1, 3).astype(int)
        sat = lambda px: px[(np.abs(px - bg).max(axis=1) > 25) & ((px.max(axis=1) - px.min(axis=1)) >= 30)]
        sq = sat(near)
        if len(sq) >= 0.3 * lh and len(sat(far)) < 0.3 * lh:
            legend.append(((l["text"] or "").strip(), np.median(sq, axis=0), l))
    if len(values) < 3 or len(legend) < 2:
        return None
    if any(np.abs(a[1] - b[1]).max() <= 30 for i, a in enumerate(legend) for b in legend[i + 1:]):
        return None
    legend.sort(key=lambda e: (_cy(e[2]), _cx(e[2])))  # 범례 순서(위→아래, 왼→오른쪽)
    refs = np.stack([c for _, c, _ in legend])
    series_of = []
    for v, c in sorted(values, key=lambda vc: _cy(vc[0])):
        diff = np.abs(refs - c).max(axis=1)
        s = int(diff.argmin())
        if diff[s] > 50:
            return None
        series_of.append((v, s))
    groups: list[list[tuple[dict, int]]] = []
    for v, s in series_of:
        if not groups or s <= groups[-1][-1][1]:
            groups.append([])
        groups[-1].append((v, s))
    if len(groups) < 2:
        return None
    # 항목 이름: 오른쪽 끝이 나란한 왼쪽 글자 줄을 가장 가까운 항목에
    value_ids = {id(v) for v, _ in values} | {id(e[2]) for e in legend}
    left_edge = min(v["box"][0] for v, _ in values)
    words = [l for l in texts if id(l) not in value_ids and l["box"][2] < left_edge and _LETTER_RE.search(l["text"])]
    if not words:
        return None
    rights = sorted(w["box"][2] for w in words)
    edge = rights[len(rights) // 2]
    words = [w for w in words if abs(w["box"][2] - edge) <= 1.5 * lh]
    centers = [(min(_cy(v) for v, _ in g) + max(_cy(v) for v, _ in g)) / 2 for g in groups]
    names: dict[int, list[dict]] = {}
    for w in words:
        k = min(range(len(groups)), key=lambda i: abs(centers[i] - _cy(w)))
        names.setdefault(k, []).append(w)
    if len(names) != len(groups):
        return None
    n_series = len(legend)
    cells = [_cell(0, 0, "구분", threshold)] + [_cell(0, k + 1, n, threshold) for k, (n, _, _) in enumerate(legend)]
    failed = 0
    for r, g in enumerate(groups, start=1):
        label = " ".join(w["text"].strip() for w in sorted(names[r - 1], key=_cy))
        cells.append(_cell(r, 0, label, threshold, min(w.get("confidence") or 1.0 for w in names[r - 1])))
        got = {s: v for v, s in g}
        # 이 항목의 막대 자리: 이웃 항목과의 중간선까지 (여유를 주면 이웃 항목 막대가 들어와 "막대 있음"으로 잘못 보았다)
        first, last = min(v["box"][1] for v, _ in g), max(v["box"][3] for v, _ in g)
        top = (max(v["box"][3] for v, _ in groups[r - 2]) + first) / 2 if r > 1 else first - lh
        bottom = (min(v["box"][1] for v, _ in groups[r]) + last) / 2 if r < len(groups) else last + lh
        for s in range(n_series):
            v = got.get(s)
            if v is not None:
                cells.append(_cell(r, s + 1, v["text"], threshold, v.get("confidence")))
                continue
            band = img[max(0, int(top)):int(bottom), int(edge + 0.5 * lh):int(left_edge), :3].astype(int)
            rows_hit = (np.abs(band - refs[s]).max(axis=2) <= 30).sum(axis=1) if band.size else np.array([0])
            if rows_hit.max(initial=0) >= 2 * lh:
                failed += 1
                cells.append(_cell(r, s + 1, None, threshold))
            else:
                cells.append({**_cell(r, s + 1, "", threshold), "status": "empty"})
    if failed * 2 > len(groups) * n_series:
        return None
    return {"n_rows": len(groups) + 1, "n_cols": n_series + 1, "cells": cells}


def rotated_bars_to_table(lines: list[dict], threshold: float) -> dict | None:
    """
    항목 이름이 비스듬히(45° 등) 적힌 세로 막대 → 표 (| 구분 | 값 |). 모양이 안 맞으면 None.
      값: 막대 위 숫자(왼쪽 세로축 눈금보다 오른쪽), 이름: 값보다 아래에 있는 기운 글자(상자가 가로·세로 모두 긴 것).
      왼쪽부터 순서대로 짝짓고, 짝마다 "값 가운데 - 이름 상자 왼쪽" 차이가 거의 같아야 한다(간격 확인).
    실제 사례(모델 테스트6.pdf 13쪽 최신 모델별 환각 비율): 모델 이름 15개가 45° 로 적혀, 이름이 한 줄로 늘어서지 않아
    세로 막대 규칙이 항목 줄을 찾지 못했다. 이름은 OCR 이 읽은 그대로 둔다(앞 글자가 잘려 읽힌 것도 고치지 않는다).
    """
    texts = [l for l in lines if (l.get("text") or "").strip() and (l.get("confidence") or 0) >= threshold]
    if not texts:
        return None
    heights = sorted(l["box"][3] - l["box"][1] for l in texts if _is_number(l["text"]))
    if len(heights) < 3:
        return None
    lh = heights[len(heights) // 2]
    labels = [l for l in texts if not _is_number(l["text"]) and _LETTER_RE.search(l["text"])
              and l["box"][3] - l["box"][1] > 2 * lh and l["box"][2] - l["box"][0] > 2 * lh]
    if len(labels) < 3:
        return None
    left = min(l["box"][0] for l in labels)
    top = min(l["box"][1] for l in labels)
    values = [l for l in texts if _is_number(l["text"]) and _cx(l) >= left and l["box"][3] <= top]
    if len(values) != len(labels):
        return None
    labels.sort(key=lambda l: l["box"][0])
    values.sort(key=_cx)
    xs = [_cx(v) for v in values]
    spacing = min(b - a for a, b in zip(xs, xs[1:]))
    offsets = [_cx(v) - l["box"][0] for v, l in zip(values, labels)]
    if spacing <= 0 or max(offsets) - min(offsets) > 0.5 * spacing:
        return None  # 이름과 막대의 간격이 들쭉날쭉하면 짝이 맞는지 알 수 없다
    cells = [_cell(0, 0, "구분", threshold), _cell(0, 1, "값", threshold)]
    for r, (v, l) in enumerate(zip(values, labels), start=1):
        cells += [_cell(r, 0, l["text"].strip(), threshold, l.get("confidence")), _cell(r, 1, v["text"], threshold, v.get("confidence"))]
    return {"n_rows": len(labels) + 1, "n_cols": 2, "cells": cells}


_END_LABEL_RE = re.compile(r"^\s*([+-]?\d[\d.,]*%?)\s*,\s*(.*[A-Za-z가-힣].*)$")


def end_labels_to_table(lines: list[dict], threshold: float) -> dict | None:
    """
    선 끝에 "값, 이름" 이 붙은 꺾은선("69.70%, China") → 표 (| 구분 | 맨 오른쪽 항목 |). 모양이 안 맞으면 None.
      이름표 2개 이상이 모두 맨 오른쪽 항목(아래 이름 줄의 마지막) 근처나 그보다 오른쪽에 있어야 한다 → 그 항목의 값으로 본다.
      선 중간의 값은 그림에 없으므로 만들지 않는다 ([규칙 3]). OCR 이 못 읽은 이름표는 빠진다.
    실제 사례(모델 테스트6.pdf 8쪽 국가별 AI 특허 비율): 연도별 값은 없고 2023년 끝에만 "69.70%, China" 등이 적혀 있다.
    """
    texts = [l for l in lines if (l.get("text") or "").strip() and (l.get("confidence") or 0) >= threshold]
    pairs = []
    for l in texts:
        m = _END_LABEL_RE.match(l["text"])
        if m:
            pairs.append((m.group(2).strip(), m.group(1), l))
    if len(pairs) < 2:
        return None
    # 맨 아래 줄의 항목 이름(연도 등) 중 가장 오른쪽
    bottom = max(texts, key=lambda l: l["box"][3])
    row = [l for l in texts if abs(_cy(l) - _cy(bottom)) <= 0.5 * (bottom["box"][3] - bottom["box"][1])]
    if len(row) < 2:
        return None
    last = max(row, key=_cx)
    spacing = (max(_cx(l) for l in row) - min(_cx(l) for l in row)) / (len(row) - 1)
    if any(l["box"][0] < _cx(last) - spacing for _, _, l in pairs):
        return None  # 이름표가 선 끝(맨 오른쪽 항목)에 있어야 한다
    pairs.sort(key=lambda p: _cy(p[2]))
    cells = [_cell(0, 0, "구분", threshold), _cell(0, 1, last["text"].strip(), threshold)]
    for r, (name, value, l) in enumerate(pairs, start=1):
        cells += [_cell(r, 0, name, threshold, l.get("confidence")), _cell(r, 1, value, threshold, l.get("confidence"))]
    return {"n_rows": len(pairs) + 1, "n_cols": 2, "cells": cells}


def pie_legend_to_table(lines: list[dict], threshold: float) -> dict | None:
    """
    원그래프·도넛 → 표 (| 항목 | 비율 |): 한 줄에 이름과 비율이 붙어 있는 이름표("지하철38.5%", "1인가구 34.5%")를 모은다.
    3개 이상이고 비율 합이 100(±1.5)일 때만 원그래프로 본다 (다른 글을 원그래프로 잘못 보지 않게). 모양이 안 맞으면 None.
    실제 사례(테스트 "출퇴근 교통수단 비율"): 조각 위 흰 숫자는 거의 못 읽었지만 오른쪽 범례에 이름·비율이 모두 있었다.
    기존 parse_pie 는 조각 위 숫자와 그 위 이름을 짝짓는 방식이라 이 모양을 못 읽었다.
    """
    from app.pipeline.charts import tokenize

    pairs = []
    for l in lines:
        if (l.get("confidence") or 0) < threshold:
            continue
        toks = tokenize([l])
        if len(toks) == 2 and toks[0]["kind"] == "word" and toks[1]["kind"] == "num" and _LETTER_RE.search(toks[0]["text"]):
            pairs.append((toks[0]["text"].strip(), toks[1]["text"].strip().rstrip("%"), l))
    if len(pairs) < 3 or len({n for n, _, _ in pairs}) != len(pairs):
        return None
    try:
        total = sum(float(v.replace(",", ".")) for _, v, _ in pairs)
    except ValueError:
        return None
    if abs(total - 100) > 1.5:
        return None
    pairs.sort(key=lambda p: (_cy(p[2]), _cx(p[2])))
    cells = [_cell(0, 0, "항목", threshold), _cell(0, 1, "비율", threshold)]
    for r, (name, value, l) in enumerate(pairs, start=1):
        cells += [_cell(r, 0, name, threshold, l.get("confidence")), _cell(r, 1, value, threshold, l.get("confidence"))]
    return {"n_rows": len(pairs) + 1, "n_cols": 2, "cells": cells}


def dark_background(img: np.ndarray) -> bool:
    """
    바탕이 어두운 단색 그림인지: 가장자리 3% 띠의 밝기가 80 미만이고, 80% 이상이 어둡고(100 미만), 고르게(흩어짐 30 미만) 어둡다.
    저장된 그림 160개를 재 보니 배너 4개만 0~31 이고 나머지는 96 이상(사진 섞인 것 96~191, 흰 바탕 192~)이라 80 으로 나눴다.
    사진처럼 일부만 어둡거나 밝고 어두운 게 섞인 그림은 빼려고 어두운 비율·흩어짐도 함께 본다.
    """
    if img is None or img.ndim < 2 or min(img.shape[:2]) < 10:
        return False
    gray = img[..., :3].mean(axis=2) if img.ndim == 3 else img.astype(float)
    k = max(2, int(0.03 * min(gray.shape)))
    ring = np.concatenate([gray[:k].ravel(), gray[-k:].ravel(), gray[:, :k].ravel(), gray[:, -k:].ravel()])
    return float(np.median(ring)) < 80 and float((ring < 100).mean()) >= 0.8 and float(ring.std()) < 30


def _read_score(lines: list[dict], settings) -> float:
    """잘 읽힌 정도: 잡음 거르기를 통과하는 줄(신뢰도 기준 이상)의 글자 수 × 신뢰도 합."""
    floor = getattr(settings, "IMAGE_OCR_MIN_CONFIDENCE", 0.8)
    return sum(len((l.get("text") or "").strip()) * (l.get("confidence") or 0)
               for l in lines if (l.get("confidence") or 0) >= floor)


def _is_year(text: str) -> bool:
    t = text.strip()
    return t.isdigit() and len(t) == 4 and 1900 <= int(t) <= 2100


def _split_number_lines(lines: list[dict]) -> list[dict]:
    """
    숫자 여러 개가 한 줄로 읽힌 것("135 129", "2021 2022 2023 2024")을 숫자 하나씩으로 나눈다.
    위치는 글자 수 비율로 나눈다 (OCR 이 글자 위치를 주지 않으므로). 행 번호·신뢰도는 그대로 둔다.
    실제 사례(묶은 막대 "연도별 학교급 학생 수"): 같은 높이의 막대 값 8개가 한 줄로 읽혔고,
    _is_number 가 띄어쓰기를 지우고 보아서 "135129…" 숫자 하나로 여겨 표를 만들지 못했다.
    아울러 숫자 앞뒤에 붙은 잡음 글자(꺾은선 점을 읽은 "C 1,550" 의 "C")는 떼어 낸다.
    """
    out = []
    for l in lines:
        text = l["text"] or ""
        chunks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        numeric = [(a, b) for a, b in chunks if _NUMBER_RE.match(text[a:b])]
        noise = [(a, b) for a, b in chunks if (a, b) not in numeric and is_mark_chunk(text[a:b])]
        if len(chunks) < 2 or not numeric or len(numeric) + len(noise) != len(chunks):
            out.append(l)
            continue
        x0, y0, x1, y1 = l["box"]
        n = len(text)
        for a, b in numeric:
            out.append({**l, "text": text[a:b], "box": [x0 + (x1 - x0) * a / n, y0, x0 + (x1 - x0) * b / n, y1]})
    return out


def _split_words(line: dict) -> list[dict]:
    """한 줄로 읽힌 항목 이름 줄("1분기 2분기 3분기 4분기")을 낱말마다 나눈다 (위치는 글자 수 비율)."""
    text = line["text"] or ""
    chunks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    x0, y0, x1, y1 = line["box"]
    n = max(1, len(text))
    return [{**line, "text": text[a:b], "box": [x0 + (x1 - x0) * a / n, y0, x0 + (x1 - x0) * b / n, y1]} for a, b in chunks]


def _value_layout(values: list[dict]) -> str:
    """
    한 항목 안의 값들 모양: "single"(값 1개) / "side"(옆으로 나란함: 묶은 막대) / "stacked"(같은 세로줄: 누적 막대) / "mixed".
    두 값의 가로 가운데 차이가 값 글자 폭의 절반보다 작으면 같은 세로줄로 본다.
    """
    if len(values) <= 1:
        return "single"
    same_column = [abs(_cx(a) - _cx(b)) < 0.5 * min(a["box"][2] - a["box"][0], b["box"][2] - b["box"][0])
                   for i, a in enumerate(values) for b in values[i + 1:]]
    if all(same_column):
        return "stacked"
    if not any(same_column):
        return "side"
    return "mixed"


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
          for l in stored if (l.get("text") or "").strip() and meaningful_chars(l["text"])]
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


def chart_from_lines(lines: list[dict], threshold: float, crop) -> dict | None:
    """
    그래프 글자 줄 → 값 표. 아래 규칙을 차례로 해 보고 처음으로 모양이 맞는 표를 쓴다 (안 맞으면 None).
    PDF·이미지(레이아웃이 chart 로 본 그림)와 HWP 그림이 같은 목록을 쓴다.
    예전에는 두 곳에 목록이 따로 있어서, 새 그래프 종류를 한쪽에만 넣는 일이 생겼다 (HWP 에는 기운 이름·선 끝 값 규칙이 없었다).
    순서: 세로 막대 → 가로 막대 → 묶은 가로 막대 → 꺾은선 → 원그래프(가운데 값, 범례 값) → 기운 이름 막대 → 선 끝 값
    """
    builders = (
        lambda: chart_to_table(lines, threshold, crop),
        lambda: hbar_to_table(lines, threshold, crop),
        lambda: hbar_grouped_to_table(lines, threshold, crop),
        lambda: line_to_table(lines, threshold, crop),
        lambda: parse_pie(lines, threshold),
        lambda: pie_legend_to_table(lines, threshold),
        lambda: rotated_bars_to_table(lines, threshold),
        lambda: end_labels_to_table(lines, threshold),
    )
    for build in builders:
        table = build()
        if table:
            return table
    return None


IMAGE_REREAD_MAX_BANDS = 5  # 그림 하나에서 놓친 줄을 다시 읽는 띠 수 (사진의 무늬 띠가 많으면 오래 걸린다)


def reread_image_text(ctx: ProcessContext, img: np.ndarray, lines: list[dict], block: dict,
                      offset: tuple[float, float]) -> tuple[list[dict], list[str], list[dict]]:
    """
    그림 속 글자 중 잘 안 읽힌 것을 다시 읽고, 그림 무늬를 글자로 읽은 조각을 뺀다 (글 블록과 같은 장치를 쓴다: common.py).
    돌려주는 값: (줄 목록, 한 일 목록, 뺀 줄 목록)
      - "upscaled"   : 글자가 하나도 없거나 작으면 그림을 2배로 키워 다시 읽고, 글자가 더 많이 읽혔으면 그것을 쓴다
      - "missed_band": 글자 같은 잉크가 있는데 검출 상자가 없는 가로 띠를 잘라 다시 읽어 더한다
      - "split_word" : 바짝 붙은 한두 글자 조각을 합쳐 다시 읽는다
      - "recheck"    : 한글 없는 짧은 조각을 키워 다시 읽어 한글로 더 확실히 읽히면 바꾼다 (흔들리는 조각은 뺀 줄로)
      - 다른 줄 상자 안에 든 짧은 영문·숫자 조각은 뺀 줄로
    [규칙 2] 다시 읽은 줄도 신뢰도는 그대로 남고, 낮으면 아래 잡음 거르기·"추출 실패" 판정을 똑같이 받는다.
    """
    s = ctx.settings
    done = []
    h, w = img.shape[:2]
    # 글자(한글·영문·숫자)가 없는 줄(" " 등)만 있으면 못 읽은 것으로 본다
    # (실제 사례: HWP 로고 "대체불가 대한민국" 210×44px — 두 줄이 상자 하나로 잡혀 영문 " "(0.72)로 읽혔다. 3배로 키우니 "대한민국"(0.98))
    real = [l for l in lines if meaningful_chars(l["text"])]
    heights = sorted(l["box"][3] - l["box"][1] for l in real)
    tiny = min(h, w) < 2 * s.IMAGE_REREAD_SMALL_PX  # 그림 자체가 아주 작으면(로고) 글자 높이와 상관없이 키운다
    small = not real or tiny or heights[len(heights) // 2] < s.IMAGE_REREAD_SMALL_PX
    if small and max(h, w) <= s.IMAGE_REREAD_MAX_SIDE:
        bigger = ocr_upscaled(ctx, img, 3 if tiny else 2)

        def sure_chars(ls):  # 신뢰도 기준을 넘는 줄의 글자만 센다 (잡음 조각까지 세면 "OPEN" 이 "PEN" + "X0" 으로 바뀌었다)
            return sum(meaningful_chars(l["text"]) for l in ls
                       if l.get("confidence") is None or l["confidence"] >= s.IMAGE_OCR_MIN_CONFIDENCE)

        if sure_chars(bigger) > sure_chars(lines):
            lines = bigger
            done.append("upscaled")
    # 블록 안쪽만 (자를 때 둔 여백에 걸린 옆 블록 글자는 빼고). HWP 그림은 그림 전체가 블록이다
    if block.get("bbox"):
        inside_y = (block["bbox"][1] - offset[1], block["bbox"][3] - offset[1])
    else:
        inside_y = (0, h)
    # 큰 그림은 띠마다 그림 폭 그대로 다시 검출해 매우 느리다 (실제: 3240×3240 HWP 그림 하나에 약 10분). 키워 읽기와 같은 크기 제한을 쓴다
    missed = reread_missed_bands(ctx, img, lines, inside_y, max_bands=IMAGE_REREAD_MAX_BANDS) if max(h, w) <= s.IMAGE_REREAD_MAX_SIDE else []
    if missed:
        lines = sort_lines(lines + missed)
        done.append("missed_band")
    joined = rejoin_split_words(ctx, img, lines)
    if len(joined) < len(lines):
        lines = joined
        done.append("split_word")
    # 그림 무늬를 글자로 읽은 조각 빼기 (오류 리스트 A2: 스프링 고리 → "111111110111", 큰 글자 획 → "LLL")
    lines, inner = drop_inner_fragments(lines)
    lines, unstable = recheck_short_pieces(ctx, img, lines, s.IMAGE_OCR_MIN_CONFIDENCE)
    if any(l.get("reread") == "recheck" for l in lines):
        done.append("recheck")
    dropped = [{**l, "drop_reason": "inner_fragment"} for l in inner] + [{**l, "drop_reason": "unstable_reread"} for l in unstable]
    return lines, done, dropped


def process_image_block(ctx: ProcessContext, block: dict) -> dict:
    """
    받는 값: 처리 상자, 이미지 블록
    돌려주는 값: 블록 결과 dict (image_path, ocr_text, ocr_confidence 포함)
    """
    result = base_result(block)
    crop, offset = None, (0.0, 0.0)

    if block.get("source") == "hwp":
        # HWP 안에 들어 있던 그림 파일을 PNG 로 바꿔 저장한다 (화면에서 형식 구분 없이 보여 주기 위해)
        src = read_source(ctx, block)
        name = src.get("image_file")
        if name:
            with Image.open(ctx.storage.source_dir / name) as im:
                im = flatten_on_white(im)  # 투명 부분은 흰 바탕 (그냥 RGB 로 바꾸면 검정이 될 수 있다)
                im.save(ctx.storage.block_image(block["block_id"]))
                crop = np.asarray(im)
    else:
        crop, offset = crop_block(ctx, block)

    image_path = ctx.storage.block_image(block["block_id"])
    lines, ocr_error = [], None
    if crop is not None:
        try:
            lines = ocr_lines(ctx, crop)
            if getattr(ctx.settings, "IMAGE_OCR_INVERT_DARK", False) and dark_background(crop):
                # 어두운 바탕 그림: 색을 뒤집은 그림도 읽어 더 잘 읽힌 쪽을 쓴다 (글자 위치는 같다).
                # 표 변환의 색 판단(범례·막대 색)은 아래에서 원본 crop 으로 한다
                inverted = ocr_lines(ctx, 255 - crop)
                if _read_score(inverted, ctx.settings) > _read_score(lines, ctx.settings):
                    lines = inverted
                    result["ocr_inverted"] = True
        except Exception as e:  # 그림 속 글자는 덤이므로, OCR 이 실패해도 이미지 저장 자체는 성공으로 둔다
            ocr_error = f"{type(e).__name__}: {e}"

    # 1단계가 인포그래픽을 그래프마다 나누면서 이미 값 표를 만들어 둔 블록 (charts.py)
    chart = block.get("chart_table")
    threshold = ctx.settings.OCR_CONFIDENCE_THRESHOLD
    if chart is None and block.get("label") == "chart" and lines:
        chart = chart_from_lines(lines, threshold, crop)
    elif chart is None and block.get("source") == "hwp" and lines:
        # HWP 그림은 레이아웃 모델을 거치지 않아 그래프인지 모른다 (label 이 hwp:picture).
        # 그래서 표 변환을 일단 시도해 보고, 모양이 맞을 때만 그래프로 본다.
        # 규칙들이 짐작해 채우지 않아서(항목마다 값 개수가 같아야, 합이 100 이어야) 인포그래픽·로고는 None 이 된다
        chart = _hwp_chart(chart_from_lines(lines, threshold, crop), lines)

    # 그래프는 막대 위 값·축 눈금이 한 줄에 나란히 읽히는 게 자연스러워 예전 줄 순서로 둔다
    # (저장된 그림 40개 비교: 칸 단위로 읽으면 도식·인포그래픽은 좋아지고 막대·꺾은선 그래프는 값과 눈금이 섞였다).
    # 표 변환이 줄의 행 번호를 쓰므로 칸 단위 정렬은 변환 뒤에 한다
    is_chart = block.get("label") == "chart" or chart is not None
    removed = []
    if not is_chart:
        if crop is not None and not ocr_error and getattr(ctx.settings, "IMAGE_OCR_REREAD", False):
            # 그래프는 빼고 다시 읽는다 (값·눈금 위치로 표를 만드므로 줄이 바뀌면 안 된다). 색을 뒤집어 읽었으면 뒤집은 그림으로
            lines, reread, removed = reread_image_text(ctx, 255 - crop if result.get("ocr_inverted") else crop, lines, block, offset)
            if reread:
                result["ocr_reread"] = reread

    # 차트 → 표 변환은 위에서 원래 줄을 그대로 쓰고, 화면에 보여 줄 "그림 속 글자"에서만 잡음을 뺀다
    lines, dropped = filter_noise_lines(lines, ctx.settings.IMAGE_OCR_MIN_CHARS, ctx.settings.IMAGE_OCR_MIN_CONFIDENCE, keep_short=is_chart,
                                        short_piece_confidence=getattr(ctx.settings, "IMAGE_OCR_SHORT_PIECE_CONFIDENCE", None))
    dropped = removed + dropped  # [규칙 2] 뺀 줄은 모두 결과 JSON 에 남긴다
    if block.get("source") == "text-layer" and crop is not None and ctx.pdf_path is not None:
        info = ctx.page_info(block["page"])
        stored = pdf_words_in_bbox(ctx.pdf_path, block["page"], block["bbox"], info["scale"])
        lines = merge_text_layer(lines, stored, offset)
    if not is_chart:
        # 칸(열) 단위 정렬은 PDF 글자 합치기 뒤에 한다. merge_text_layer 가 줄을 위→아래로 다시 정렬해서,
        # 먼저 정렬하면 열 순서가 덮어써졌다 (모델 테스트5.pdf p9-b048 ERD: 왼쪽 상자 "고객번호" 와 오른쪽 상자 "주문번호" 가 번갈아 섞임)
        lines = _sort_image_reading_order(lines)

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


FAR_PIECE_GAP = 4  # 같은 높이 조각 사이가 줄 두께의 이 배수보다 넓으면 다른 줄로 (그림 속 글자)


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
    # 줄이 아주 적으면 나눌 것이 없다. 예전 기준 6줄은 너무 커서 상자 2개짜리 ERD("카드 | 결제", 5줄)가 정렬되지 않았다
    if len(lines) < 4:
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

    leaves = cut(lines)
    if len(leaves) == 1:
        # 나눌 틈이 없으면 원래 순서·행 그대로 둔다. 다시 정렬하면 크고 작은 글자가 겹친 배너가 섞였다
        # (취학통지 HWP p1-b001 "내삶을 지키는 정부 / 국민안전 플러스" → "국민안전 내삶을 지키는 정부 플러스")
        leaves = [lines]
    # 같은 높이라도 아주 멀리(줄 두께의 FAR_PIECE_GAP 배) 떨어진 조각은 다른 줄로 둔다. 한 줄로 이어 붙이면 서로 다른 도형의 글자가 섞인다
    # (실제 사례: 모델 테스트5.pdf p7-b022 다이어그램 "대표성" 과 "존재성" 이 "대표성 존재성" 으로).
    # 영수증의 "제도샤프0.5mm  4,500" 처럼 한 줄에 짝지은 항목(틈 = 줄 두께의 약 2배)은 그대로 한 줄에 둔다
    out: list[dict] = []
    for leaf in leaves:
        r = 1 + max((l["row"] for l in out), default=-1)
        rows: dict[int, list[dict]] = {}
        for l in leaf:
            rows.setdefault(l.get("row", 0), []).append(l)
        for k in sorted(rows):
            pieces = rows[k]
            for i, l in enumerate(pieces):
                if i and box(l)[0] - box(pieces[i - 1])[2] > FAR_PIECE_GAP * lh:
                    r += 1
                out.append({**l, "row": r})
            r += 1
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
