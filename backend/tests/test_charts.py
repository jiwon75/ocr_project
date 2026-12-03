"""인포그래픽(그래프 여러 개를 모은 그림) 나누기·표 만들기 — app/pipeline/charts.py"""
import numpy as np

from app.pipeline.charts import parse_infographic, tokenize


def _line(text, box, conf=0.99):
    return {"text": text, "box": box, "confidence": conf}


def _survey():
    """'공영방송에 관한 언론학자 설문' 을 줄인 그림: 막대 묶음 2개(지상파, KBS) + 범례 + 원그래프 1개."""
    img = np.full((300, 560, 3), 230, np.uint8)
    lines = [_line("공영방송에 관한 언론학자 설문(단위:%)", [10, 5, 230, 25])]
    groups = {"지상파": [16.7, 47.6, 23.8, 11.9, 0], "KBS": [23.8, 35.7, 26.2, 11.9, 2.4]}
    for g, (name, values) in enumerate(groups.items()):
        x = 20 + g * 130
        for i, v in enumerate(values):
            bx = x + i * 22
            top = 200 - int(v * 2)
            img[top:200, bx:bx + 16] = (20, 90, 160)
            lines.append(_line(f"{v}", [bx - 4, top - 18, bx + 20, top - 2]))
        lines.append(_line(name, [x + 30, 205, x + 75, 222]))
    lines += [_line("매우 낮다", [20, 240, 70, 256]), _line("낮다", [90, 240, 115, 256]),
              _line("보통이다높다", [135, 240, 230, 256]), _line("매우 높다", [250, 240, 300, 256])]
    # 원그래프 (값 합 100, 이름은 값 바로 위)
    img[60:220, 380:540] = 255
    lines += [_line("경찰 수사를 지켜보겠다는", [390, 30, 530, 46]), _line("KBS의 도청 의혹 대처는?", [390, 46, 530, 62])]
    lines += [_line("매우 적절2.4", [460, 84, 530, 100]), _line("적절 2.4", [390, 70, 440, 86]),
              _line("보통", [410, 100, 440, 116]), _line("11.9", [408, 116, 440, 132]),
              _line("100%", [445, 140, 475, 156]),
              _line("매우", [480, 140, 505, 156]), _line("부적절", [478, 156, 515, 172]), _line("45.2", [480, 172, 515, 188]),
              _line("부적절", [405, 180, 440, 196]), _line("38.1", [405, 196, 440, 212])]
    return lines, img


def _rows(table):
    rows = {}
    for c in sorted(table["cells"], key=lambda c: (c["row"], c["col"])):
        rows.setdefault(c["row"], []).append(c["raw_text"])
    return [rows[r] for r in sorted(rows)]


def test_tokenize_splits_numbers_and_names():
    toks = tokenize([_line("11.9 11.9", [0, 0, 90, 10]), _line("의견없음2.4", [0, 20, 70, 30]), _line("100%", [0, 40, 30, 50])])
    assert [(t["kind"], t["text"]) for t in toks] == [("num", "11.9"), ("num", "11.9"), ("word", "의견없음"), ("num", "2.4"),
                                                       ("pct", "100%")]
    assert toks[0]["box"][2] <= toks[1]["box"][0]


def test_infographic_bars_and_pie_become_tables():
    lines, img = _survey()
    parts = parse_infographic(lines, img, 0.5)
    bars = [p for p in parts if p["kind"] == "bar"]
    pies = [p for p in parts if p["kind"] == "pie"]
    assert len(bars) == 2 and len(pies) == 1
    assert _rows(bars[0]["table"]) == [["구분", "매우 낮다", "낮다", "보통이다", "높다", "매우 높다"],
                                      ["지상파", "16.7", "47.6", "23.8", "11.9", "0"]]
    assert _rows(bars[1]["table"])[1] == ["KBS", "23.8", "35.7", "26.2", "11.9", "2.4"]
    pie = pies[0]["table"]
    assert pie["head_text"][0]["text"] == "경찰 수사를 지켜보겠다는 KBS의 도청 의혹 대처는?"
    assert sorted(_rows(pie)[1:]) == sorted([["매우 적절", "2.4"], ["적절", "2.4"], ["보통", "11.9"],
                                             ["매우 부적절", "45.2"], ["부적절", "38.1"]])
    # 그림 제목·범례는 글 블록 후보로 남는다
    texts = [p for p in parts if p["kind"] == "text"]
    assert any(p["bbox"] == [10, 5, 230, 25] for p in texts) and any(p["bbox"] == [135, 240, 230, 256] for p in texts)


def test_single_chart_is_not_split():
    lines = [_line("10", [10, 10, 30, 25]), _line("20", [40, 10, 60, 25]), _line("가나", [15, 30, 55, 45])]
    assert parse_infographic(lines, None, 0.5) is None


def test_layout_splits_chart_block_into_chart_and_text_blocks():
    from app.pipeline.layout import split_chart_infographics

    lines, img = _survey()
    page = np.full((320, 600, 3), 230, np.uint8)
    page[10:310, 20:580] = img  # 그림 블록은 페이지 (20, 10) 에 있다

    class Engines:
        def detect_text(self, crop):
            return [l["box"] for l in lines]

        def recognize(self, images, language):
            return [{"text": l["text"], "confidence": l["confidence"]} for l in lines]

    chart = {"type": "image", "label": "chart", "score": 0.7, "bbox": [20, 10, 580, 310], "source": "ocr"}
    other = {"type": "text", "label": "text", "score": 0.9, "bbox": [0, 0, 10, 10], "source": "ocr"}
    out = split_chart_infographics(Engines(), page, [other, chart], "auto", 0.5)
    assert out[0] is other and chart not in out
    kinds = sorted(b.get("chart_kind") or b["type"] for b in out[1:])
    assert kinds == ["bar", "bar", "pie", "text", "text"]  # 막대 2, 원그래프 1, 그림 제목, 범례
    bar = next(b for b in out if b.get("chart_kind") == "bar")
    assert bar["type"] == "image" and bar["label"] == "chart" and bar["chart_table"]["n_cols"] == 6
    assert bar["bbox"][0] >= 20 and bar["bbox"][1] >= 10  # 페이지 좌표


def test_tokenize_mixed_line_comma_decimal_and_glued_names():
    toks = tokenize([_line("16.7 100% 부적정", [0, 0, 120, 10]), _line("11,9", [0, 20, 30, 30]),
                     _line("적접 2.4 -매우 적절2.4", [0, 40, 150, 50]), _line("KBS1 2024년", [0, 60, 80, 70])])
    assert [(t["kind"], t["text"]) for t in toks] == [
        ("num", "16.7"), ("pct", "100%"), ("word", "부적정"), ("num", "11,9"),
        ("word", "적접"), ("num", "2.4"), ("word", "매우 적절"), ("num", "2.4"), ("word", "KBS1 2024년")]
    assert [p["text"] for p in toks[6]["parts"]] == ["매우", "적절"]


def _two_pies():
    """원그래프 2개 (설문 응답). 두 번째는 OCR 이 흔히 틀리는 모양: 쉼표 소수점, 붙은 이름, 한 줄로 읽힌 낱말·숫자, 두 줄 이름"""
    first = [_line("경찰 수사를 지켜보겠다는", [32, 20, 170, 40]), _line("KBS의 도청 의혹 대처는?", [32, 36, 172, 55]),
             _line("적접 2.4 -매우 적절2.4", [28, 58, 177, 81], 0.86), _line("보통", [53, 83, 79, 102]),
             _line("11.9", [48, 96, 81, 119]), _line("100%", [81, 128, 114, 147]),
             _line("DE", [120, 104, 150, 120], 0.6), _line("부격절", [118, 119, 158, 136], 0.7),
             _line("45.2", [120, 136, 157, 157]), _line("부적절", [48, 146, 81, 163]), _line("38.1", [48, 163, 81, 184])]
    dy = 230
    second = [_line(t, [b[0], b[1] + dy, b[2], b[3] + dy], c) for t, b, c in [
        ("MBC의소셜테이너출연금지", [14, 14, 171, 33], 0.98), ("조치'는 어떻게 생각하나?", [13, 30, 150, 48], 0.88),
        ("의견없음2.4", [91, 56, 158, 71], 0.95), ("적집", [43, 75, 69, 92], 0.61), ("11,9", [41, 89, 72, 106], 0.97),
        ("보동 매우", [25, 109, 127, 127], 0.85), ("16.7 100% 부적정", [24, 118, 136, 140], 0.9),
        ("47.6", [104, 134, 137, 151], 0.99), ("부적정", [42, 151, 74, 168], 0.9), ("21.4", [42, 165, 72, 183], 0.99)]]
    return first + second


def _named_rows(table):
    rows = {}
    for c in sorted(table["cells"], key=lambda c: (c["row"], c["col"])):
        rows.setdefault(c["row"], []).append(c["text"])
    return [rows[r] for r in sorted(rows)][1:]


def test_two_pies_with_ocr_mistakes():
    parts = parse_infographic(_two_pies(), None, 0.85)
    pies = [p["table"] for p in parts if p["kind"] == "pie"]
    assert [p["kind"] for p in parts].count("bar") == 0 and len(pies) == 2
    assert sorted(_named_rows(pies[0])) == sorted([["매우 적절", "2.4"], ["적절", "2.4"], ["보통", "11.9"],
                                                   ["부적절", "38.1"], ["매우 부적절", "45.2"]])
    assert sorted(_named_rows(pies[1])) == sorted([["매우 부적절", "47.6"], ["부적절", "21.4"], ["보통", "16.7"],
                                                   ["적절", "11.9"], ["의견 없음", "2.4"]])
    assert pies[1]["head_text"][0]["text"] == "MBC의소셜테이너출연금지 조치'는 어떻게 생각하나?"
    # 바로잡은 이름도 읽은 글자는 남긴다
    fixed = next(c for c in pies[1]["cells"] if c["text"] == "적절")
    assert fixed["raw_text"] == "적집" and fixed["corrected"]
    assert next(c for c in pies[1]["cells"] if c["text"] == "11.9")["raw_text"] == "11,9"


def test_survey_labels_are_fixed_only_for_survey_scales():
    from app.pipeline.charts import fix_survey_labels

    assert fix_survey_labels(["보동", "DE 부격절", "적절"]) == ["보통", "매우 부적절", "적절"]
    # 두 글자 모두 자모 하나씩 틀린 것("직집")도 자모 단위로 비교해 고친다
    assert fix_survey_labels(["직집", "보통", "부적정"]) == ["적절", "보통", "부적절"]
    # 응답 척도가 아닌 이름(지역 등)은 건드리지 않는다
    assert fix_survey_labels(["서울", "부산", "보도"]) == [None, None, None]


def test_layout_rereads_text_group_that_is_a_pie():
    """그림 전체를 읽을 때 원그래프 숫자 하나를 못 읽어(합 ≠ 100) 글 묶음으로 남은 것을, 묶음만 다시 읽어 원그래프로 만든다."""
    from app.pipeline.layout import split_chart_infographics

    lines, img = _survey()
    canvas = np.full((520, 560, 3), 230, np.uint8)
    canvas[:300] = img
    good = [_line(t, [b[0], b[1] + 300, b[2], b[3] + 300]) for t, b in [
        ("MBC의 출연금지 조치는?", [390, 0, 530, 16]), ("의견없음2.4", [470, 24, 530, 40]), ("적절", [395, 40, 425, 56]),
        ("11,9", [395, 56, 425, 72]), ("보통", [380, 80, 410, 96]), ("16.7", [380, 96, 410, 112]),
        ("100%", [430, 100, 460, 116]), ("매우", [480, 90, 505, 106]), ("부적절", [478, 106, 515, 122]),
        ("47.6", [480, 122, 515, 138]), ("부적절", [400, 140, 435, 156]), ("21.4", [400, 156, 435, 172])]]
    bad = [dict(l, text="l1g") if l["text"] == "11,9" else l for l in good]  # 그림 전체를 읽을 때는 못 읽었다
    ox, oy = min(l["box"][0] for l in good), min(l["box"][1] for l in good)
    local = [dict(l, box=[l["box"][0] - ox, l["box"][1] - oy, l["box"][2] - ox, l["box"][3] - oy]) for l in good]

    class Engines:
        def __init__(self):
            self.last = []

        def detect_text(self, crop):
            self.last = lines + bad if crop.shape == canvas.shape else local
            return [l["box"] for l in self.last]

        def recognize(self, images, language):
            return [{"text": l["text"], "confidence": l["confidence"]} for l in self.last]

    chart = {"type": "image", "label": "chart", "score": 0.7, "bbox": [0, 0, 560, 520], "source": "ocr"}
    out = split_chart_infographics(Engines(), canvas, [chart], "auto", 0.5)
    pies = [b for b in out if b.get("chart_kind") == "pie"]
    assert len(pies) == 2
    second = next(p for p in pies if p["bbox"][1] >= 290)
    assert sorted(_named_rows(second["chart_table"])) == sorted([["의견 없음", "2.4"], ["적절", "11.9"], ["보통", "16.7"],
                                                                 ["매우 부적절", "47.6"], ["부적절", "21.4"]])


# ---------------- 색으로 범례 찾기 ----------------

_COLORS = [(20, 90, 160), (40, 170, 210), (40, 40, 40)]


def _color_bars(legend_text, swatch_order=(0, 1, 2), swatches=True):
    """막대 묶음 2개(값 3개씩, 계열마다 색이 다름) + 색 네모 범례 한 줄. 범례 글자는 OCR 이 한 덩어리로 붙여 읽은 것."""
    img = np.full((280, 400, 3), 230, np.uint8)
    lines = []
    for g, (name, values) in enumerate({"지상파": [30, 50, 20], "KBS": [25, 45, 35]}.items()):
        x = 20 + g * 150
        for i, v in enumerate(values):
            bx, top = x + i * 30, 200 - v * 3
            img[top:200, bx:bx + 18] = _COLORS[i]
            lines.append(_line(f"{v}.0", [bx - 4, top - 18, bx + 22, top - 2]))
        lines.append(_line(name, [x + 25, 205, x + 70, 222]))
    if swatches:
        for k, series in enumerate(swatch_order):  # 범례 네모: 글자 높이만 한 색 네모가 이름 앞에 하나씩
            img[243:253, 22 + k * 80:32 + k * 80] = _COLORS[series]
    lines.append(_line(legend_text, [36, 240, 260, 256]))
    return lines, img


def _bar_names(parts):
    return [_rows(p["table"])[0][1:] for p in parts if p["kind"] == "bar"]


def test_glued_legend_found_by_color():
    """실제 사례: 범례가 "매우낮다낮다보통이다" 한 덩어리로 읽혀 계열1·2·3 으로 나왔다.
    막대 색과 같은 색 네모가 늘어선 줄이라 범례로 보고, 이름을 나눠 붙인다. 띄어쓰기는 설문 척도 이름으로 바로잡는다."""
    lines, img = _color_bars("매우낮다낮다보통이다")
    assert _bar_names(parse_infographic(lines, img, 0.5)) == [["매우 낮다", "낮다", "보통이다"]] * 2


def test_legend_order_differs_from_bars():
    """범례 순서가 막대 순서와 달라도 색으로 짝짓는다 (네모를 모두 찾았을 때만)."""
    lines, img = _color_bars("보통이다매우낮다낮다", swatch_order=(2, 0, 1))
    assert _bar_names(parse_infographic(lines, img, 0.5)) == [["매우 낮다", "낮다", "보통이다"]] * 2


def test_no_color_swatches_keeps_generic_names():
    """[규칙 3] 색 네모가 없으면 어느 줄이 범례인지 모르므로 이름을 짐작하지 않는다."""
    lines, img = _color_bars("매우낮다낮다보통이다", swatches=False)
    assert _bar_names(parse_infographic(lines, img, 0.5)) == [["계열1", "계열2", "계열3"]] * 2
