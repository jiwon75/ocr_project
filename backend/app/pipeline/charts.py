"""
[이 파일이 하는 일]
여러 그래프를 모아 그린 설명 그림(인포그래픽)을 그래프마다 나누고, 그래프 값을 표로 만든다.
  예) "공영방송에 관한 언론학자 설문" 그림 — 막대그래프 6묶음(지상파/KBS/MBC …), 공통 범례, 원그래프 2개, 제목·설명 글

[방법] 그림 속 글자(OCR 줄)의 위치와 그림의 픽셀만 쓴다. 값을 짐작해서 채우지 않는다 ([규칙 3]).
  1) 줄을 낱말 조각으로 나눈다: "11.9 11.9" → 숫자 두 개, "의견없음2.4" → 이름 + 숫자
  2) 막대그래프 묶음: 숫자들 바로 아래(막대 밑)에 있는 짧은 글자 = 항목 이름(지상파, KBS …).
     같은 줄의 항목들이 막대 위 숫자를 같은 개수씩 가지고, 숫자와 항목 이름 사이에 막대(배경과 다른 색 기둥)가
     이어져 있어야 묶음으로 본다. 묶음마다 블록 하나, 표 한 행 (| 구분 | 범례1 | 범례2 | … |)
  3) 범례: 묶음의 값 개수와 이름 수가 맞는 글자 줄. 붙어 읽힌 이름("보통이다높다")은 다른 이름의 끝 글자("다")에서 나눈다.
     못 맞추면 "계열1, 계열2 …" 로 둔다
  4) 원그래프: 막대에 안 들어간 숫자 중 서로 가까운 것끼리 묶어 합이 100(±1.5)이면 원그래프.
     숫자마다 바로 위(또는 왼쪽)에 붙은 글자를 항목 이름으로 짝짓는다. 가운데 "100%" 는 값이 아니다.
     원그래프 바로 위의 긴 글자 줄은 표 제목(질문)으로 둔다
  5) 나머지 글자(그림 제목, 조사 설명, 범례, 로고 글자)는 가까운 것끼리 묶어 글 블록으로 둔다
"""
import re

import numpy as np

_NUM = r"[+-]?\d+(?:\.\d+)?"
_NUM_ONLY_RE = re.compile(rf"^(?:{_NUM}\s*)+$")
_TRAILING_NUM_RE = re.compile(rf"^(.*?[^\d\s.+-])\s*({_NUM})$")
_PERCENT_RE = re.compile(r"^\d+(?:\.\d+)?%$")
_LETTER_RE = re.compile(r"[A-Za-z가-힣]")


def _cx(t):
    return (t["box"][0] + t["box"][2]) / 2


def _cy(t):
    return (t["box"][1] + t["box"][3]) / 2


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _piece(line, text, start, end, kind):
    """줄의 글자 start:end 조각. 상자는 글자 수 비율로 나눈다 (OCR 이 글자 위치를 주지 않으므로)."""
    x0, y0, x1, y1 = line["box"]
    n = max(1, len(line["text"]))
    return {"text": text, "kind": kind, "confidence": line.get("confidence"),
            "box": [x0 + (x1 - x0) * start / n, y0, x0 + (x1 - x0) * end / n, y1], "line": line}


def tokenize(lines: list[dict]) -> list[dict]:
    """OCR 줄 → 조각 목록. kind: "num"(값), "pct"(가운데 100% 같은 표시), "word"(글자)."""
    out = []
    for l in lines:
        text = (l.get("text") or "").strip()
        if not text:
            continue
        if _PERCENT_RE.match(text):
            out.append(_piece(l, text, 0, len(l["text"]), "pct"))
        elif _NUM_ONLY_RE.match(text):
            for m in re.finditer(_NUM, l["text"]):
                out.append(_piece(l, m.group(), m.start(), m.end(), "num"))
        elif (m := _TRAILING_NUM_RE.match(l["text"])) and _LETTER_RE.search(m.group(1)):
            name = m.group(1).strip().lstrip("-·•").strip()
            out.append(_piece(l, name, 0, len(m.group(1)), "word"))
            out.append(_piece(l, m.group(2), m.start(2), len(l["text"]), "num"))
        else:
            out.append(_piece(l, text, 0, len(l["text"]), "word"))
    return out


def _value(t) -> float:
    return float(t["text"])


def _rows(tokens):
    """세로로 절반 이상 겹치는 조각끼리 한 행."""
    rows = []
    for t in sorted(tokens, key=_cy):
        if rows:
            r = rows[-1]
            y0, y1 = min(x["box"][1] for x in r), max(x["box"][3] for x in r)
            if min(t["box"][3], y1) - max(t["box"][1], y0) > 0.5 * min(t["box"][3] - t["box"][1], y1 - y0):
                r.append(t)
                continue
        rows.append([t])
    return [sorted(r, key=_cx) for r in rows]


def _is_label(t) -> bool:
    return t["kind"] == "word" and len(_LETTER_RE.findall(t["text"])) >= 2


def _bar_between(img, bg, num, cat) -> bool:
    """숫자 아래부터 항목 이름 위까지 막대(배경과 다른 색 기둥)가 이어져 있는지. 0 처럼 막대가 없으면 사이가 짧아야 한다."""
    lh = cat["box"][3] - cat["box"][1]
    top, bottom = int(num["box"][3]) + 1, int(cat["box"][1]) - 1
    if bottom - top <= 1.5 * lh:
        return True
    if img is None:
        return False
    w = num["box"][2] - num["box"][0]
    x0, x1 = int(num["box"][0] + 0.25 * w), int(num["box"][2] - 0.25 * w)
    strip = img[top:bottom, max(0, x0):max(x0 + 1, x1), :3].astype(int)
    if strip.size == 0:
        return False
    differs = (np.abs(strip - bg).max(axis=2) > 15).any(axis=1)
    return differs.mean() >= 0.6


def _bar_groups(tokens, img, bg, lh):
    """막대그래프 묶음 찾기. 돌려주는 값: [{"category": 조각, "values": [조각…]}] (값은 왼쪽부터)"""
    nums = [t for t in tokens if t["kind"] == "num"]
    claimed: set[int] = set()
    groups = []
    for row in _rows([t for t in tokens if _is_label(t)]):
        top = min(t["box"][1] for t in row)
        free = [n for n in nums if id(n) not in claimed and n["box"][3] <= top + 2]
        centers = [_cx(t) for t in row]
        if len(row) >= 2:
            spacing = min(b - a for a, b in zip(centers, centers[1:]))
        else:
            spacing = 4 * (row[0]["box"][2] - row[0]["box"][0])
        per = []
        for c, t in zip(centers, row):
            col = [n for n in free if abs(_cx(n) - c) <= spacing / 2]
            # 항목 바로 위 묶음만: 숫자와 항목 사이에 다른 글자 줄이 끼어 있으면 다른 그림의 숫자다
            col = sorted((n for n in col if _bar_between(img, bg, n, t)), key=_cx)
            # 막대마다 값이 하나씩 옆으로 늘어선다. 값끼리 가운데가 거의 같은 세로줄이면(위아래로 쌓인 원그래프 숫자 등) 막대 묶음이 아니다
            if any(_cx(b) - _cx(a) < 0.5 * min(a["box"][2] - a["box"][0], b["box"][2] - b["box"][0]) for a, b in zip(col, col[1:])):
                col = []
            per.append(col)
        sizes = {len(p) for p in per}
        if len(sizes) != 1 or min(sizes) < 2:
            continue
        for t, col in zip(row, per):
            claimed.update(id(n) for n in col)
            groups.append({"category": t, "values": sorted(col, key=_cx)})
    return groups, claimed


def _split_merged(names: list[str], n: int) -> list[str]:
    """범례 이름이 붙어 읽힌 경우("보통이다높다") 다른 이름들의 끝 글자에서 나눠 n 개를 맞춘다."""
    endings = {s[-1] for s in names if s}
    out = list(names)
    while len(out) < n:
        best = None
        for i, s in enumerate(out):
            cuts = [k + 1 for k in range(len(s) - 1) if s[k] in endings and s[k + 1] != " "]
            if cuts:
                best = (i, cuts[len(cuts) // 2])
                break
        if best is None:
            break
        i, k = best
        out[i:i + 1] = [out[i][:k].strip(), out[i][k:].strip()]
    return out


def _legend(tokens, n_series, used):
    """값 개수(n_series)와 이름 수가 맞는 글자 줄을 범례로 본다. 돌려주는 값: (이름 목록, 쓴 조각) 또는 (None, [])"""
    for row in _rows([t for t in tokens if t["kind"] == "word" and id(t) not in used]):
        clean = []
        for t in row:
            s = re.sub(r"^[^A-Za-z가-힣]+|[^A-Za-z가-힣)]+$", "", t["text"]).strip()
            if len(_LETTER_RE.findall(s)) >= 2:
                clean.append(s)
        if len(clean) < 2:
            continue
        names = _split_merged(clean, n_series)
        if len(names) == n_series:
            return names, row
    return None, []


def _pies(tokens, claimed, lh):
    """막대에 안 들어간 숫자를 가까운 것끼리 묶고, 합이 100 근처인 묶음을 원그래프로 본다."""
    free = [t for t in tokens if t["kind"] == "num" and id(t) not in claimed]
    clusters: list[list[dict]] = []
    for t in free:
        near = [c for c in clusters if any(abs(_cx(t) - _cx(o)) <= 6 * lh and abs(_cy(t) - _cy(o)) <= 6 * lh for o in c)]
        merged = [t] + [o for c in near for o in c]
        clusters = [c for c in clusters if c not in near] + [merged]
    # 글자가 없는 조각("-", "|" 처럼 선·기호를 읽은 것)은 이름이 될 수 없다
    words = [t for t in tokens if t["kind"] == "word" and _LETTER_RE.search(t["text"])]
    pies = []
    for c in clusters:
        if len(c) < 2 or abs(sum(_value(t) for t in c) - 100) > 1.5:
            continue
        items = []
        for n in sorted(c, key=lambda t: (_cy(t), _cx(t))):
            same_line = [w for w in words if w["line"] is n["line"]]
            if same_line:
                items.append((same_line, n))
                continue
            # 숫자 바로 위로 쌓인 글자(두 줄 이름 "매우 / 부적절" 포함). 없으면 같은 높이 왼쪽 글자
            above, y = [], n["box"][1]
            for w in sorted(words, key=lambda w: -w["box"][3]):
                overlap = min(w["box"][2], n["box"][2]) - max(w["box"][0], n["box"][0])
                if overlap > 0 and _cy(w) < _cy(n) and y - w["box"][3] <= 0.6 * lh:
                    above.insert(0, w)
                    y = w["box"][1]
            if not above:
                above = [w for w in words if abs(_cy(w) - _cy(n)) <= 0.5 * lh and 0 <= n["box"][0] - w["box"][2] <= 2 * lh][-1:]
            items.append((above, n))
        used_words = {id(w) for ws, _ in items for w in ws}
        region = _union([t["box"] for t in c] + [w["box"] for ws, _ in items for w in ws])
        centre = [t for t in tokens if t["kind"] == "pct" and region[0] <= _cx(t) <= region[2] and region[1] <= _cy(t) <= region[3]]
        # 원그래프 바로 위의 글자 줄(질문)은 제목
        title = []
        y = region[1]
        for row in reversed(_rows([w for w in words if id(w) not in used_words and w["box"][3] <= region[1] + 2])):
            if y - max(t["box"][3] for t in row) > 2 * lh:
                break
            row = [t for t in row if region[0] - 2 * lh <= _cx(t) <= region[2] + 2 * lh]
            if not row:
                break
            title = row + title
            y = min(t["box"][1] for t in row)
        pies.append({"items": items, "title": title, "centre": centre, "numbers": c})
    return pies


def _cell(row, col, text, conf, threshold):
    ok = conf is None or conf >= threshold
    c = {"row": row, "col": col, "rowspan": 1, "colspan": 1, "text": text if ok else None, "raw_text": text,
         "confidence": conf, "status": ("done" if text else "empty") if ok else "failed"}
    if not ok:
        c["uncertain_text"] = text
    return c


def _min_conf(ts):
    confs = [t["confidence"] for t in ts if t.get("confidence") is not None]
    return min(confs) if confs else None


def parse_infographic(lines: list[dict], img: np.ndarray | None, threshold: float) -> list[dict] | None:
    """
    그림 속 OCR 줄(그림 좌표) → 부분 목록. 그래프가 2개 미만이면 None (나누지 않는다).
    부분: {"kind": "bar"|"pie"|"text", "bbox": [...], "table": 표(그래프만)}
    """
    tokens = tokenize(lines)
    if not tokens:
        return None
    heights = sorted(t["box"][3] - t["box"][1] for t in tokens)
    lh = heights[len(heights) // 2]
    bg = None
    if img is not None and img.ndim == 3:
        border = np.concatenate([img[0, :, :3], img[-1, :, :3], img[:, 0, :3], img[:, -1, :3]]).astype(int)
        bg = np.median(border, axis=0)
    groups, claimed = _bar_groups(tokens, img if bg is not None else None, bg, lh)
    pies = _pies(tokens, claimed, lh)
    if len(groups) + len(pies) < 2:
        return None
    used = {id(g["category"]) for g in groups} | claimed
    n_series = len(groups[0]["values"]) if groups else 0
    names, legend_row = _legend(tokens, n_series, used) if groups else (None, [])
    if names is None:
        names = [f"계열{i + 1}" for i in range(n_series)]
    parts = []
    for g in groups:
        ts = [g["category"]] + g["values"]
        box = _union([t["box"] for t in ts])
        box = [box[0] - 0.5 * lh, box[1] - 0.5 * lh, box[2] + 0.5 * lh, box[3] + 0.3 * lh]
        cells = [_cell(0, 0, "구분", None, threshold)] + [_cell(0, i + 1, s, None, threshold) for i, s in enumerate(names)]
        cells.append(_cell(1, 0, g["category"]["text"], g["category"].get("confidence"), threshold))
        cells += [_cell(1, i + 1, v["text"], v.get("confidence"), threshold) for i, v in enumerate(g["values"])]
        parts.append({"kind": "bar", "bbox": box, "table": {"n_rows": 2, "n_cols": len(names) + 1, "cells": cells}})
    for p in pies:
        ts = p["numbers"] + p["title"] + p["centre"] + [w for ws, _ in p["items"] for w in ws]
        used |= {id(t) for t in ts}
        box = _union([t["box"] for t in ts])
        box = [box[0] - lh, box[1] - 0.5 * lh, box[2] + lh, box[3] + 0.5 * lh]
        cells = [_cell(0, 0, "항목", None, threshold), _cell(0, 1, "비율", None, threshold)]
        for r, (ws, n) in enumerate(p["items"], start=1):
            name = " ".join(w["text"] for w in ws)
            cells.append(_cell(r, 0, name, _min_conf(ws), threshold))
            cells.append(_cell(r, 1, n["text"], n.get("confidence"), threshold))
        table = {"n_rows": len(p["items"]) + 1, "n_cols": 2, "cells": cells}
        if p["title"]:
            text = " ".join(t["text"] for t in sorted(p["title"], key=lambda t: (_cy(t), _cx(t))))
            table["head_text"] = [{"text": text, "raw_text": text, "confidence": _min_conf(p["title"]), "status": "done",
                                   "failure_reason": None}]
        parts.append({"kind": "pie", "bbox": box, "table": table})
    # 남은 글자(그림 제목·설명·범례·로고 글자)는 줄 단위 상자로 넘긴다. 묶기는 layout 이 한다
    chart_boxes = [p["bbox"] for p in parts]
    rest = [t for t in tokens if id(t) not in used and t["kind"] != "pct"
            and not any(b[0] <= _cx(t) <= b[2] and b[1] <= _cy(t) <= b[3] for b in chart_boxes)]
    seen = set()
    for t in rest:
        if id(t["line"]) in seen:
            continue
        seen.add(id(t["line"]))
        parts.append({"kind": "text", "bbox": list(t["line"]["box"])})
    return parts
