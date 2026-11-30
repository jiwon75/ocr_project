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
