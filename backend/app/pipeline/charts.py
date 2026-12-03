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
     이름이 한 덩어리로 붙어 읽혀("매우낮다낮다보통이다") 못 찾으면, 막대 색과 같은 색 네모가 늘어선 줄을 범례로 보고
     네모 순서로 이름을 짝짓는다 (_legend_by_color). 그래도 못 맞추면 "계열1, 계열2 …" 로 둔다
  4) 원그래프: 막대에 안 들어간 숫자 중 서로 가까운 것끼리 묶어 합이 100(±1.5)이면 원그래프.
     숫자마다 바로 위(또는 왼쪽)에 붙은 글자를 항목 이름으로 짝짓는다. 가운데 "100%" 는 값이 아니다.
     원그래프 바로 위의 긴 글자 줄은 표 제목(질문)으로 둔다
  5) 나머지 글자(그림 제목, 조사 설명, 범례, 로고 글자)는 가까운 것끼리 묶어 글 블록으로 둔다
"""
import re

import numpy as np

_NUM = r"[+-]?\d+(?:[.,]\d+)?"  # "11,9" 처럼 쉼표 소수점도 숫자
_NUM_RE = re.compile(rf"^{_NUM}%?$")
_CHUNK_TRAIL_RE = re.compile(rf"^(.*?[^\d\s.,+-])({_NUM}%?)$")
_LETTER_RE = re.compile(r"[A-Za-z가-힣]")
_HANGUL_RE = re.compile(r"[가-힣]")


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


def _value(t) -> float:
    return float(t["text"].rstrip("%").replace(",", "."))


def _chunk_spans(text: str) -> list[tuple[int, int, str]]:
    """띄어쓰기 단위로 숫자/가운데표시(100%)/글자를 가른다.
    붙어 읽힌 "의견없음2.4", "적절2.4" 는 이름 + 숫자로 나눈다 (줄 끝이거나 소수일 때만. "KBS1", "2TV" 는 글자로 둔다)."""
    chunks = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    spans = []
    for i, (s, e) in enumerate(chunks):
        c = text[s:e]
        if _NUM_RE.match(c):
            spans.append((s, e, "pct" if c.endswith("%") and _value({"text": c}) == 100 else "num"))
        elif ((m := _CHUNK_TRAIL_RE.match(c)) and _LETTER_RE.search(m.group(1))
              and (i == len(chunks) - 1 or re.search(r"[.,]", m.group(2)))):
            spans += [(s, s + m.end(1), "word"), (s + m.start(2), e, "num")]
        else:
            spans.append((s, e, "word"))
    return spans


def tokenize(lines: list[dict]) -> list[dict]:
    """OCR 줄 → 조각 목록. kind: "num"(값), "pct"(가운데 100% 표시), "word"(글자).
    한 줄에 숫자·글자가 섞여 읽혀도("16.7 100% 부적정") 나눈다. 이어진 글자는 한 조각("매우 적절")이고,
    띄어쓰기 단위 낱말은 "parts" 에 둔다 (원그래프 이름 짝짓기에 쓴다)."""
    out = []
    for l in lines:
        raw = l.get("text") or ""
        if not raw.strip():
            continue
        runs = []
        for s, e, k in _chunk_spans(raw):
            if k == "word" and runs and runs[-1][2] == "word":
                runs[-1][1] = e
                runs[-1][3].append((s, e))
            else:
                runs.append([s, e, k, [(s, e)]])
        for s, e, k, chunks in runs:
            text = raw[s:e].strip()
            if k == "word":
                text = text.lstrip("-·•").strip() or text
            t = _piece(l, text, s, e, k)
            if k == "word":
                t["parts"] = []
                for cs, ce in chunks:
                    ct = raw[cs:ce].lstrip("-·•") or raw[cs:ce]
                    part = _piece(l, ct, cs, ce, "word")
                    part["parent"] = t
                    t["parts"].append(part)
            out.append(t)
    return out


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
    # 막대 밑 항목 이름은 짧다. 긴 글자 줄(원그래프 질문 등)은 항목이 아니다
    for row in _rows([t for t in tokens if _is_label(t) and len(t["text"]) <= 10]):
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
        # 막대가 하나도 길게 서 있지 않으면(값이 모두 이름 바로 위) 막대그래프가 아니다.
        # 원그래프 이름·값이 위아래로 붙어 있는 것("16.7 / 47.6" 아래 "부적절")을 막대로 잘못 보지 않게 한다
        if not any(t["box"][1] - n["box"][3] > 1.5 * (t["box"][3] - t["box"][1]) for t, col in zip(row, per) for n in col):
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
            repaired_scale = _repair_five_point_scale(names, n_series)
            return (repaired_scale or names), row
    return None, []


# ---------------------------------------------------------------------
# 색으로 범례 찾기 — 위 _legend 가 못 찾았을 때만 쓴다
# ---------------------------------------------------------------------
# 실제 사례(공영방송 설문 그림): 범례가 "매우낮다낮다보통이다놓다매우높다" 한 덩어리로 읽혀 _legend 가 범례로 못 봤다
# (이름이 2개 이상 따로 읽혀야 범례로 본다). 이름 수만 맞춰 아무 글자 줄이나 범례로 보면 틀린 줄을 고를 수 있으므로,
# "막대 색과 같은 색 네모가 늘어선 줄" 만 범례로 본다. 색 네모의 왼쪽→오른쪽 순서로 어느 이름이 어느 막대인지도 확인한다.

_COLOR_TOL = 45  # 막대 색과 범례 네모 색의 차이 허용치 (RGB 한 채널 기준). JPG 압축으로 같은 색도 30 정도 달라진다


def _bar_color(img, bg, num, cat, lh):
    """숫자 아래 막대의 색 (배경과 다른 픽셀의 가운데 값). 막대가 짧으면(0 이나 아주 작은 값) None."""
    top, bottom = int(num["box"][3]) + 2, int(cat["box"][1]) - 2
    if bottom - top < 1.5 * lh:
        return None
    w = num["box"][2] - num["box"][0]
    x0, x1 = int(num["box"][0] + 0.3 * w), int(num["box"][2] - 0.3 * w)
    if x1 <= x0:
        return None
    px = img[top:bottom, x0:x1, :3].reshape(-1, 3).astype(int)
    px = px[np.abs(px - bg).max(axis=1) > 15]
    return np.median(px, axis=0) if len(px) >= 6 else None


def _series_colors(groups, img, bg, lh):
    """계열(왼쪽에서 i 번째 막대)마다 색. 묶음마다 잰 색의 가운데 값이라 한 묶음에서 잘못 잰 색은 걸러진다. 막대가 모두 짧으면 None."""
    out = []
    for i in range(len(groups[0]["values"])):
        cs = [c for g in groups if (c := _bar_color(img, bg, g["values"][i], g["category"], lh)) is not None]
        out.append(np.median(cs, axis=0) if cs else None)
    return out


def _swatches(img, bg, colors, box, lh) -> dict[int, list[tuple[int, int]]]:
    """글자 줄(box) 둘레에서 계열 색 네모 찾기. 돌려주는 값: {계열 번호: [(왼쪽 x, 오른쪽 x), …]}.
    픽셀마다 배경·계열 색 중 가장 가까운 색으로 나누고, 그 색이 세로로 줄 높이의 35% 넘게 찬 열이
    줄 높이의 0.3~2배 너비로 이어지면 네모 하나로 본다 (글자 획은 가늘거나 듬성듬성해서 걸리지 않는다)."""
    y0, y1 = max(0, int(box[1]) - 2), int(box[3]) + 2
    x0, x1 = max(0, int(box[0] - 2 * lh)), min(img.shape[1], int(box[2] + lh))
    strip = img[y0:y1, x0:x1, :3].astype(int)
    if strip.size == 0:
        return {}
    keys = [i for i, c in enumerate(colors) if c is not None]
    dist = np.stack([np.abs(strip - bg).max(axis=2)] + [np.abs(strip - colors[i]).max(axis=2) for i in keys])
    nearest, dmin = dist.argmin(axis=0), dist.min(axis=0)
    out = {}
    for k, i in enumerate(keys, start=1):
        filled = list(((nearest == k) & (dmin <= _COLOR_TOL)).sum(axis=0) >= 0.35 * strip.shape[0]) + [False]
        runs, start = [], None
        for x, on in enumerate(filled):
            if on and start is None:
                start = x
            elif not on and start is not None:
                if 0.3 * lh <= x - start <= 2 * lh:
                    runs.append((start + x0, x + x0))
                start = None
        out[i] = runs
    return out


def _legend_names(row, n):
    """범례 줄의 글자 → 이름 n 개. 붙어 읽힌 이름은 _split_merged 로 나누고, 너무 잘게 읽혔으면 가까운 낱말끼리 붙인다.
    설문 척도 이름("놓다" → 높다, "매우낮다" → 매우 낮다)은 원그래프와 같은 규칙(fix_survey_labels)으로 바로잡는다."""
    parts = [p for t in row for p in t.get("parts", [t])]
    words = []
    for p in parts:
        s = re.sub(r"^[^A-Za-z가-힣]+|[^A-Za-z가-힣)]+$", "", p["text"]).strip()
        if _LETTER_RE.search(s):
            words.append((s, p["box"]))
    while len(words) > n:  # 가장 가까운 두 낱말을 붙인다 ("매우" + "낮다")
        k = min(range(len(words) - 1), key=lambda j: words[j + 1][1][0] - words[j][1][2])
        words[k:k + 2] = [(words[k][0] + " " + words[k + 1][0], [words[k][1][0], 0, words[k + 1][1][2], 0])]
    names = _split_merged([w for w, _ in words], n)
    if len(names) != n or not all(names):
        return None
    repaired_scale = _repair_five_point_scale(names, n)
    if repaired_scale is not None:
        return repaired_scale
    fixed = fix_survey_labels(names)
    return [f or s for s, f in zip(names, fixed)]


def _legend_by_color(tokens, groups, img, bg, lh, skip):
    """
    막대 색과 같은 색 네모가 늘어선 글자 줄을 범례로 본다. 돌려주는 값: (계열 순서대로 이름, 쓴 조각) 또는 (None, []).
    - 계열 n 개 중 n-1 개 이상의 네모가 한 줄에 하나씩 있어야 한다 (흰 막대처럼 테두리만 있는 작은 네모는 못 찾을 수 있다)
    - 네모 순서가 막대 순서와 같으면 이름을 그 순서대로 쓴다. 순서가 다르면 네모를 모두 찾았을 때만 네모 순서로 짝짓는다
    - 못 맞추면 짐작하지 않고 None ([규칙 3]) → 지금처럼 "계열1, 계열2 …"
    """
    n = len(groups[0]["values"])
    colors = _series_colors(groups, img, bg, lh)
    if sum(c is not None for c in colors) < max(2, n - 1):
        return None, []
    for row in _rows([t for t in tokens if t["kind"] == "word" and id(t) not in skip]):
        sw = _swatches(img, bg, colors, _union([t["box"] for t in row]), lh)
        found = {i: runs[0] for i, runs in sw.items() if len(runs) == 1}
        if len(found) < max(2, n - 1) or any(len(r) > 1 for r in sw.values()):
            continue
        names = _legend_names(row, n)
        if names is None:
            continue
        order = sorted(found, key=lambda i: found[i][0])  # 네모 왼쪽→오른쪽 계열 번호
        if order == sorted(order):
            return names, row
        if len(found) == n:
            return [names[order.index(i)] for i in range(n)], row
    return None, []


def _run_name(n, by_line):
    """같은 줄에서 숫자 바로 앞(없으면 바로 뒤)에 붙은 글자 조각. "적절 2.4", "2.4 적절"."""
    seq = by_line[id(n["line"])]
    i = seq.index(n)
    before = seq[i - 1] if i > 0 else None
    if before is not None and before["kind"] == "word" and _LETTER_RE.search(before["text"]):
        return before
    after = seq[i + 1] if i + 1 < len(seq) else None
    # 뒤 글자가 다음 숫자의 앞 이름이면 그 숫자 것이다 ("2.4 적절 11.9")
    if (after is not None and after["kind"] == "word" and _LETTER_RE.search(after["text"])
            and not (i + 2 < len(seq) and seq[i + 2]["kind"] == "num")):
        return after
    return None


def _pies(tokens, claimed, lh, single=False):
    """막대에 안 들어간 숫자를 가까운 것끼리 묶고, 합이 100 근처인 묶음을 원그래프로 본다.
    single: 원그래프 하나만 있는 블록 — 숫자를 모두 한 묶음으로 본다."""
    free = [t for t in tokens if t["kind"] == "num" and id(t) not in claimed]
    clusters: list[list[dict]] = [free] if single else []
    for t in ([] if single else free):
        near = [c for c in clusters if any(abs(_cx(t) - _cx(o)) <= 6 * lh and abs(_cy(t) - _cy(o)) <= 6 * lh for o in c)]
        merged = [t] + [o for c in near for o in c]
        clusters = [c for c in clusters if c not in near] + [merged]
    by_line: dict[int, list[dict]] = {}
    for t in tokens:
        by_line.setdefault(id(t["line"]), []).append(t)
    # 이름 후보는 띄어쓰기 단위 낱말. 한 줄로 붙어 읽힌 "보동 매우" 도 낱말마다 제 자리에서 짝을 찾는다.
    # 글자가 없는 조각("-", "|" 처럼 선·기호를 읽은 것)은 이름이 될 수 없다
    words = [p for t in tokens if t["kind"] == "word" for p in t["parts"] if _LETTER_RE.search(p["text"])]
    pies = []
    for c in clusters:
        if len(c) < 2 or abs(sum(_value(t) for t in c) - 100) > 1.5:
            continue
        items, taken = [], set()
        for n in sorted(c, key=lambda t: (_cy(t), _cx(t))):
            run = _run_name(n, by_line)
            if run is not None:
                ws = [p for p in run["parts"] if _LETTER_RE.search(p["text"])]
                items.append((ws, n))
                taken |= {id(w) for w in ws}
                continue
            # 숫자 바로 위로 쌓인 글자(두 줄 이름 "매우 / 부적절" 포함). 없으면 같은 높이 왼쪽 글자
            above, y = [], n["box"][1]
            for w in sorted(words, key=lambda w: -w["box"][3]):
                if id(w) in taken:
                    continue
                overlap = min(w["box"][2], n["box"][2]) - max(w["box"][0], n["box"][0])
                if overlap > 0 and _cy(w) < _cy(n) and y - w["box"][3] <= 0.6 * lh:
                    above.insert(0, w)
                    y = w["box"][1]
            if not above:
                above = [w for w in words if id(w) not in taken and abs(_cy(w) - _cy(n)) <= 0.5 * lh
                         and 0 <= n["box"][0] - w["box"][2] <= 2 * lh][-1:]
            taken |= {id(w) for w in above}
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


# 설문 원그래프에 흔한 응답 이름. OCR 이 한두 글자 틀리게 읽은 이름("보동", "적집", "부적정")을 바로잡을 때만 쓴다.
# 그래프 이름 절반 이상이 이 목록에 가까울 때(설문 응답 척도일 때)만 고친다. 읽은 글자는 raw_text 에 남는다 ([규칙 2]).
SURVEY_LABELS = [
    "매우 적절", "적절", "보통", "부적절", "매우 부적절",
    "매우 그렇다", "그렇다", "그렇지 않다", "전혀 그렇지 않다", "보통이다",
    "매우 만족", "만족", "불만족", "매우 불만족",
    "매우 높다", "높다", "낮다", "매우 낮다",
    "찬성", "반대", "의견 없음", "모름", "무응답", "잘 모르겠다", "기타",
]
FIVE_POINT_SCALE = ["매우 낮다", "낮다", "보통이다", "높다", "매우 높다"]


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = ["", *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"]


def _jamo(s: str) -> str:
    """한글 음절을 자모로 푼다 ("직집" → ㅈㅣㄱㅈㅣㅂ). OCR 은 음절 전체보다 자모 한두 개를 틀리게 읽는 일이 많다."""
    out = []
    for ch in s:
        k = ord(ch) - 0xAC00
        if 0 <= k < 11172:
            out += [_CHO[k // 588], _JUNG[(k % 588) // 28], _JONG[k % 28]]
        else:
            out.append(ch)
    return "".join(out)


def _label_distance(name: str, entry: str) -> int | None:
    """이름과 목록 이름의 거리. 한글 이름 속 한글 없는 낱말("DE 부격절" 의 DE — 색 바탕 흰 글자를 잘못 읽은 것)은
    목록 이름의 낱말 하나와 맞는 자리로 본다. 낱말 수가 다르면 띄어쓰기를 빼고 비교한다."""
    toks = name.split()
    wild = [not _HANGUL_RE.search(t) for t in toks]
    if any(wild) and _HANGUL_RE.search(name):
        etoks = entry.split()
        if len(etoks) != len(toks) or all(wild):
            return None
        return sum(0 if w else _edit(_jamo(t), _jamo(e)) for t, e, w in zip(toks, etoks, wild))
    return _edit(_jamo(name.replace(" ", "")), _jamo(entry.replace(" ", "")))


def _closest_label(name: str) -> str | None:
    """자모 거리로 가장 가까운 목록 이름. 자모의 절반까지 틀려도 되지만("직집" → 적절), 두 번째로 가까운 이름과
    거리가 같으면(어느 쪽인지 모르면) 고치지 않는다."""
    scored = sorted((d, entry) for entry in SURVEY_LABELS if (d := _label_distance(name, entry)) is not None)
    if not scored:
        return None
    best_d, best = scored[0]
    if len(scored) > 1 and scored[1][0] == best_d:
        return None
    return best if best_d <= len(_jamo(best.replace(" ", ""))) / 2 else None


def fix_survey_labels(names: list[str]) -> list[str | None]:
    """이름마다 바로잡은 이름(같으면 그대로, 못 고치면 None). 절반 넘게 목록에 가까울 때만 고친다."""
    fixed = [_closest_label(n) if n else None for n in names]
    if sum(f is not None for f in fixed) * 2 <= len(names):
        return [None] * len(names)
    return fixed


def _repair_five_point_scale(names: list[str], expected_count: int) -> list[str] | None:
    """OCR 이 5점 척도의 '매우' 접두사를 낱개 범례로 나눴을 때 순서대로 복원한다.

    예: ["매우", "낮다", "낮다", "보통이다", "높다"] 는 범례 개수와
    척도 순서 단서가 모두 맞으면 표준 5점 척도로 정규화한다. 다른 이름이
    섞였거나 순서가 맞지 않으면 추정하지 않는다.
    """
    if expected_count != len(FIVE_POINT_SCALE) or len(names) != expected_count:
        return None

    compact = [re.sub(r"\s+", "", name) for name in names]
    prefix_positions = [i for i, name in enumerate(compact) if name == "매우"]
    if len(prefix_positions) != 1 or prefix_positions[0] not in (0, expected_count - 1):
        return None

    normalized = [_closest_label(name) if name != "매우" else None for name in compact]
    allowed = set(FIVE_POINT_SCALE) | {"낮다", "보통이다", "높다"}
    if any(name != "매우" and label not in allowed for name, label in zip(compact, normalized)):
        return None

    anchors = [label for label in normalized if label in {"낮다", "보통이다", "높다"}]
    if not {"낮다", "보통이다", "높다"}.issubset(anchors):
        return None
    order = {"낮다": 0, "보통이다": 1, "높다": 2}
    anchor_order = [order[label] for label in anchors]
    if anchor_order != sorted(anchor_order):
        return None
    return FIVE_POINT_SCALE.copy()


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


def _pie_table(p, threshold):
    """원그래프 → 표 (| 항목 | 비율 |), 위 질문은 head_text."""
    cells = [_cell(0, 0, "항목", None, threshold), _cell(0, 1, "비율", None, threshold)]
    names = [" ".join(w["text"] for w in ws) for ws, _ in p["items"]]
    for r, ((ws, n), name, fixed) in enumerate(zip(p["items"], names, fix_survey_labels(names)), start=1):
        cell = _cell(r, 0, name, _min_conf(ws), threshold)
        if fixed:
            cell.update(text=fixed, status="done")
            cell.pop("uncertain_text", None)
            if fixed != name:
                cell["corrected"] = True
        cells.append(cell)
        value = _cell(r, 1, n["text"], n.get("confidence"), threshold)
        if value["text"]:
            value["text"] = n["text"].replace(",", ".")  # 합이 100 이 되는 것을 확인한 소수점 쉼표
        cells.append(value)
    table = {"n_rows": len(p["items"]) + 1, "n_cols": 2, "cells": cells}
    if p["title"]:
        text = " ".join(t["text"] for t in sorted(p["title"], key=lambda t: (_cy(t), _cx(t))))
        table["head_text"] = [{"text": text, "raw_text": text, "confidence": _min_conf(p["title"]), "status": "done",
                               "failure_reason": None}]
    return table


def parse_pie(lines: list[dict], threshold: float) -> dict | None:
    """
    글 블록으로 잡힌 원그래프 하나(그림 분할 때 그래프로 못 잡혀 글로 남은 것)의 OCR 줄 → 표. 원그래프가 아니면 None.
    가운데 "100%" 가 있거나 값이 3개 이상이고, 값마다 이름이 있고, 줄이 대부분 짧을 때(문장이 아닐 때)만 본다.
    """
    tokens = tokenize(lines)
    if not tokens:
        return None
    heights = sorted(t["box"][3] - t["box"][1] for t in tokens)
    lh = heights[len(heights) // 2]
    pies = _pies(tokens, set(), lh, single=True)
    if len(pies) != 1:
        return None
    p = pies[0]
    if not (p["centre"] or len(p["items"]) >= 3) or not all(ws for ws, _ in p["items"]):
        return None
    if sum(len(l.get("text") or "") <= 12 for l in lines) * 2 < len(lines):
        return None
    return _pie_table(p, threshold)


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
    if names is None and groups and bg is not None:
        # 원그래프 글자(조각 색이 범례 색과 비슷하다)는 범례 후보에서 뺀다
        pie_ids = {id(t) for p in pies for t in p["numbers"] + p["title"] + p["centre"] + [w for ws, _ in p["items"] for w in ws]}
        pie_ids |= {id(t["parent"]) for p in pies for ws, _ in p["items"] for t in ws if "parent" in t}
        names, legend_row = _legend_by_color(tokens, groups, img, bg, lh, used | pie_ids)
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
        used |= {id(t) for t in ts} | {id(t["parent"]) for t in ts if "parent" in t}
        box = _union([t["box"] for t in ts])
        box = [box[0] - lh, box[1] - 0.5 * lh, box[2] + lh, box[3] + 0.5 * lh]
        parts.append({"kind": "pie", "bbox": box, "table": _pie_table(p, threshold)})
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
