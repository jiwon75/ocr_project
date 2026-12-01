"""
[2단계 테스트] 블록 crop 저장, 종류별 처리, 결과 JSON, 실패 격리를 확인한다.
"""
import pytest

from app.pipeline.engines import pick_language
from app.pipeline.processors.table import assign_lines_to_cells, parse_table_tokens, grid_from_lines, reread_empty_cells, structure_agrees, tidy_table
from app.pipeline.storage import read_json
from tests import samples
from tests.fakes import FakeEngines


def _results(storage, structure):
    return {b["block_id"]: read_json(storage.block_result(b["block_id"])) for b in structure["blocks"]}


def test_each_block_has_crop_and_result_json(tmp_path, run_doc):
    doc_id, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    structure = read_json(st.structure_json)
    for b in structure["blocks"]:
        assert st.block_image(b["block_id"]).exists(), b["block_id"]  # storage/{doc_id}/blocks/{block_id}.png
        assert st.block_result(b["block_id"]).exists(), b["block_id"]  # storage/{doc_id}/results/{block_id}.json


def test_text_block_ok_with_confidence(tmp_path, run_doc):
    _, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    r = read_json(st.block_result("p1-b002"))
    assert r["status"] == "done"
    assert r["text"] == "첫 번째 문단입니다."
    assert r["confidence"] == 0.97
    assert r["source"] == "ocr"


def test_table_cells_and_low_confidence_cell(tmp_path, run_doc):
    _, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    r = read_json(st.block_result("p1-b005"))
    assert r["type"] == "table" and r["status"] == "done"
    cells = {(c["row"], c["col"]): c for c in r["table"]["cells"]}
    assert cells[(0, 0)]["text"] == "항목" and cells[(1, 0)]["text"] == "사과"
    low = cells[(1, 1)]
    assert low["status"] == "failed" and low["text"] is None
    assert low["raw_text"] == "흐린셀" and low["confidence"] == 0.30  # 원본은 남긴다
    assert r["failed_cells"] == 1


def test_image_block_saves_image_and_inner_text(tmp_path, run_doc):
    _, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    r = read_json(st.block_result("p1-b006"))
    assert r["type"] == "image" and r["status"] == "done"
    assert r["image_path"] == "p1-b006.png"
    assert r["ocr_text"] == "그림 속 글자"


def test_one_block_error_does_not_stop_others(tmp_path, run_doc, monkeypatch):
    """블록 하나가 오류를 내도 그 블록만 failed 로 남고, 나머지 블록은 계속 처리된다."""
    engines = FakeEngines(flaky=True)
    from tests import fakes

    monkeypatch.setitem(fakes._flaky_state, "failed_once", False)
    _, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", engines)
    structure = read_json(st.structure_json)
    statuses = {b["block_id"]: b["status"] for b in structure["blocks"]}
    assert statuses["p1-b002"] == "failed"
    r = read_json(st.block_result("p1-b002"))
    assert r["failure_reason"] == "error" and "일시적 오류" in r["failure_detail"]
    assert statuses["p1-b001"] == "done" and statuses["p1-b006"] == "done"  # 뒤 블록도 처리됨
    assert read_json(st.status_json)["state"] == "done"  # 블록 실패는 파일 전체 실패가 아니다


def test_digital_pdf_uses_text_layer_not_ocr(tmp_path, run_doc):
    engines = FakeEngines()
    _, _, st, _ = run_doc(samples.make_digital_pdf(tmp_path / "d.pdf"), "pdf", engines)
    r = read_json(st.block_result("p1-b001"))
    assert r["source"] == "text-layer"
    assert "텍스트 레이어에서 직접 추출되는 문장입니다." in r["text"]
    assert r["confidence"] is None
    assert engines.calls["recognize"] == 0  # OCR 모델을 부르지 않았다


def test_hwpx_table_keeps_spans(tmp_path, run_doc):
    _, _, st, _ = run_doc(samples.make_hwpx(tmp_path / "d.hwpx"), "hwpx", engines=None)
    r = read_json(st.block_result("p1-b004"))
    assert r["source"] == "hwp" and r["status"] == "done"
    spans = {c["text"]: (c["rowspan"], c["colspan"]) for c in r["table"]["cells"]}
    assert spans["구분"] == (1, 2) and spans["1분기"] == (2, 1)


def test_parse_table_tokens_with_spans():
    tokens = ["<tr>", "<td", ' colspan="2"', ">", "</td>", "<td></td>", "</tr>",
              "<tr>", "<td", ' rowspan="2"', ">", "</td>", "<td></td>", "<td></td>", "</tr>",
              "<tr>", "<td></td>", "<td></td>", "</tr>"]
    cells, n_rows, n_cols = parse_table_tokens(tokens)
    assert (n_rows, n_cols) == (3, 3)
    assert [(c["row"], c["col"], c["rowspan"], c["colspan"]) for c in cells] == [
        (0, 0, 1, 2), (0, 2, 1, 1), (1, 0, 2, 1), (1, 1, 1, 1), (1, 2, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1)
    ]  # 2행의 첫 칸은 위에서 rowspan 으로 차지됐으므로 col=1 부터 배치


def test_assign_lines_does_not_guess_ambiguous_line():
    cells = [[0, 0, 100, 50], [100, 0, 200, 50]]
    lines = [{"text": "A", "box": [10, 10, 60, 40]}, {"text": "걸침", "box": [60, 10, 140, 40]}]
    per_cell, unassigned = assign_lines_to_cells(lines, cells)
    assert [l["text"] for l in per_cell[0]] == ["A"]
    assert [l["text"] for l in unassigned] == ["걸침"]  # 두 칸에 반씩 걸친 줄은 억지로 넣지 않는다


def test_auto_language_keeps_korean_when_english_drops_hangul():
    """영어 모델은 '원'을 몰라 '324'로 읽고도 점수가 더 높다. 한국어 모델이 한글을 확실히 읽었으면 한국어를 쓴다."""
    cands = {"ko": {"text": "324원", "confidence": 0.993}, "en": {"text": "324", "confidence": 0.9999}}
    assert pick_language(cands, 0.8) == "ko"
    # 한글이 없는 줄(숫자만)은 여전히 점수가 높은 쪽
    assert pick_language({"ko": {"text": "2", "confidence": 0.997}, "en": {"text": "2", "confidence": 0.99998}}, 0.8) == "en"
    # 한국어 점수가 기준 미달이면 한글이 있어도 우선하지 않는다
    assert pick_language({"ko": {"text": "가", "confidence": 0.5}, "en": {"text": "A", "confidence": 0.9}}, 0.8) == "en"


def _cell(row, col, box, texts=(), colspan=1):
    lines = [{"text": t, "confidence": 0.99, "box": box} for t in texts]
    return {"row": row, "col": col, "rowspan": 1, "colspan": colspan, "box": box, "_lines": lines}


def test_tidy_table_caption_empty_row_and_zigzag_columns():
    """실제 사례: 3열 표를 구조 모델이 4열로 나눠 가격이 3·4열에 번갈아 들어가고, 제목은 전체 병합 행, 맨 아래는 빈 병합 행."""
    cells = [
        _cell(0, 0, [0, 0, 880, 58], ["가격 비교"], colspan=4),
        _cell(1, 0, [7, 77, 241, 125], ["순위"]), _cell(1, 1, [223, 78, 518, 123], ["브랜드"]),
        _cell(1, 2, [480, 78, 726, 124]), _cell(1, 3, [630, 77, 870, 124], ["100mL당 가격"]),
        _cell(2, 0, [12, 125, 237, 172], ["1"]), _cell(2, 1, [230, 123, 532, 171], ["줌"]),
        _cell(2, 2, [502, 123, 764, 171], ["168원"]), _cell(2, 3, [714, 122, 877, 171]),
        _cell(3, 0, [8, 170, 215, 220], ["2"]), _cell(3, 1, [228, 168, 520, 219], ["탐사"]),
        _cell(3, 2, [483, 169, 713, 215]), _cell(3, 3, [629, 168, 875, 212], ["180원"]),
        _cell(4, 0, [3, 569, 849, 605], colspan=4),
    ]
    cells, n_rows, n_cols, caption = tidy_table(cells, 5, 4)
    assert caption["_lines"][0]["text"] == "가격 비교"
    assert (n_rows, n_cols) == (3, 3)
    grid = {(c["row"], c["col"]): [l["text"] for l in c["_lines"]] for c in cells}
    assert grid == {(0, 0): ["순위"], (0, 1): ["브랜드"], (0, 2): ["100mL당 가격"],
                    (1, 0): ["1"], (1, 1): ["줌"], (1, 2): ["168원"],
                    (2, 0): ["2"], (2, 1): ["탐사"], (2, 2): ["180원"]}


def test_tidy_table_keeps_real_sparse_columns():
    """칸이 나란히 붙어 있을 뿐 겹치지 않는 진짜 두 열은 행마다 한쪽만 차 있어도 합치지 않는다."""
    cells = [_cell(0, 0, [0, 0, 100, 30], ["예"]), _cell(0, 1, [100, 0, 200, 30]),
             _cell(1, 0, [0, 30, 100, 60]), _cell(1, 1, [100, 30, 200, 60], ["아니오"])]
    _, n_rows, n_cols, caption = tidy_table(cells, 2, 2)
    assert (n_rows, n_cols, caption) == (2, 2, None)


def test_reread_empty_cell_fills_missed_digit():
    """글자 검출이 놓친 칸만 그 열·행 범위로 잘라 다시 읽고, 기준 미달·의미 없는 글자는 채우지 않는다."""
    import numpy as np

    class _Ctx:
        language = "auto"

        class engines:
            @staticmethod
            def recognize(images, language):
                assert len(images) == 12  # 빈 칸 3개 (1,0) (2,1) (3,0) × 자르는 폭 2가지 × (원본, 보정)
                def r(t, c):
                    return {"text": t, "confidence": c, "lang": "en", "candidates": None}
                return [r("1", 0.70), r("1", 0.60), r("1", 0.99), r("1", 0.50),  # 넷 중 점수가 높은 쪽을 쓴다
                        r("—", 0.95), r("", 0.0), r("", 0.0), r("", 0.0),
                        r("7", 0.30), r("7", 0.40), r("7", 0.20), r("7", 0.10)]

    cells = [_cell(0, 0, [0, 0, 50, 30], ["순위"]), _cell(0, 1, [50, 0, 150, 30], ["브랜드"]),
             _cell(1, 0, [0, 30, 50, 60]), _cell(1, 1, [50, 30, 150, 60], ["줌"]),
             _cell(2, 0, [0, 60, 50, 90], ["2"]), _cell(2, 1, [50, 60, 150, 90]),
             _cell(3, 0, [0, 90, 50, 120]), _cell(3, 1, [50, 90, 150, 120], ["탐사"])]
    cells[1 * 2 + 1]["_lines"][0]["box"] = [60, 33, 100, 57]
    cells[3 * 2 + 1]["_lines"][0]["box"] = [60, 93, 100, 117]
    found = reread_empty_cells(_Ctx(), np.zeros((120, 150, 3), np.uint8), cells, 0.8)
    assert [l["text"] for l in found] == ["1"]
    assert [l["text"] for l in cells[2]["_lines"]] == ["1"] and cells[2]["_lines"][0]["reread"]
    assert cells[5]["_lines"] == []  # "—" 는 글자·숫자가 아니라 채우지 않는다
    assert cells[6]["_lines"] == []  # 점수가 기준 미달이면 채우지 않는다


def test_reread_replaces_partially_detected_digit():
    """흐린 "9" 의 일부만 검출돼 "•" 로 읽힌 칸은 다시 읽은 결과로 바꾼다. 긴 글자 칸은 건드리지 않는다."""
    import numpy as np

    class _Ctx:
        language = "auto"

        class engines:
            @staticmethod
            def recognize(images, language):
                assert len(images) == 4  # "•" 칸 하나 × 폭 2가지 × (원본, 보정)
                return [{"text": "9", "confidence": 0.98, "lang": "en", "candidates": None}] * 4

    cells = [_cell(0, 0, [0, 0, 50, 60], ["8"]), _cell(0, 1, [50, 0, 150, 60], ["카포드"]),
             _cell(1, 0, [0, 60, 50, 120], ["9"]), _cell(1, 1, [50, 60, 150, 120], ["피.잉크.우유"])]
    cells[0]["_lines"][0]["box"] = [20, 22, 30, 32]  # 행 높이(60)의 절반도 안 되는 조각 상자
    cells[0]["_lines"][0]["text"] = "•"
    cells[1]["_lines"][0]["box"] = [60, 0, 140, 60]
    cells[2]["_lines"][0]["box"] = [15, 60, 35, 120]
    cells[3]["_lines"][0].update(box=[55, 60, 145, 120], confidence=0.7)  # 길어서 다시 읽지 않는다
    found = reread_empty_cells(_Ctx(), np.zeros((120, 150, 3), np.uint8), cells, 0.8)
    assert [l["text"] for l in cells[0]["_lines"]] == ["9"] and found[0]["replaced"] == ["•"]
    assert cells[3]["_lines"][0]["text"] == "피.잉크.우유"


def _row_lines(texts_xs, y, row):
    return [{"text": t, "confidence": 0.99, "box": [x, y, x + 30, y + 30], "row": row} for t, x in texts_xs]


def test_grid_from_lines_rebuilds_rows_and_caption():
    """구조 모델이 행을 잘못 나눠도, 글자 줄 위치만으로 행·열과 제목·표 밖 글자를 나눈다."""
    lines = (
        [{"text": "곰", "confidence": 0.53, "box": [0, 0, 60, 60], "row": 0},
         {"text": "종합 순위", "confidence": 0.98, "box": [110, 10, 225, 50], "row": 0}]  # 두 열에 걸친 제목
        + _row_lines([("순위", 0), ("브랜드", 100), ("와인", 200)], 70, 1)
        + _row_lines([("1", 0), ("프로쉬", 100), ("1", 200)], 110, 2)
        + _row_lines([("2", 0), ("퍼실", 100)], 150, 3)  # 와인 칸을 검출이 놓침
        + _row_lines([("3", 0), ("다우니", 100), ("2", 200)], 190, 4)
        + [{"text": "다만 혈흔 제거 능력은", "confidence": 0.99, "box": [0, 240, 260, 270], "row": 5}]
    )
    grid = grid_from_lines(lines)
    assert (grid["n_rows"], grid["n_cols"]) == (4, 3)
    cells = {(c["row"], c["col"]): [l["text"] for l in c["_lines"]] for c in grid["cells"]}
    assert cells[(0, 0)] == ["순위"] and cells[(1, 1)] == ["프로쉬"] and cells[(2, 2)] == [] and cells[(3, 2)] == ["2"]
    assert [l["text"] for l in grid["head"]] == ["곰", "종합 순위"]
    assert [l["text"] for l in grid["tail"]] == ["다만 혈흔 제거 능력은"]

    # 구조 모델이 순위 1~3 을 한 칸에 넣었다면 = 서로 다른 행이 한 칸에 → 구조 모델 결과를 쓰지 않는다
    rank_lines = [l for c in grid["cells"] if c["col"] == 0 for l in c["_lines"]]
    assert not structure_agrees([{"_lines": rank_lines}], grid)
    assert structure_agrees([{"_lines": c["_lines"]} for c in grid["cells"]], grid)


def test_grid_from_lines_merged_label_column():
    """병합 칸 열("월 25만원" 이 두 행에 걸침)은 새 열이 되고, 병합 글자는 그룹의 첫 행에 들어간다."""
    def L(t, x, y, row, w=30):
        return {"text": t, "confidence": 0.99, "box": [x, y, x + w, y + 30], "row": row}

    lines = [
        L("구분", 90, 0, 0), L("1년차", 200, 0, 0), L("5년차", 300, 0, 0),
        L("배당재투자O", 100, 50, 1, 60), L("1", 200, 50, 1), L("5", 300, 50, 1),
        L("월 25만원", 0, 75, 2, 60),  # 두 행 사이 높이
        L("배당재투자X", 100, 100, 3, 60), L("1", 200, 100, 3), L("5", 300, 100, 3),
        L("배당재투자O", 100, 150, 4, 60), L("2", 200, 150, 4), L("11", 300, 150, 4),
        L("월 50만원", 0, 175, 5, 60),
        L("배당재투자X", 100, 200, 6, 60), L("2", 200, 200, 6), L("10", 300, 200, 6),
    ]
    grid = grid_from_lines(lines)
    assert (grid["n_rows"], grid["n_cols"]) == (5, 4)
    rows = {}
    for c in grid["cells"]:
        rows.setdefault(c["row"], {})[c["col"]] = " ".join(l["text"] for l in c["_lines"])
    assert [rows[r][0] for r in range(5)] == ["", "월 25만원", "", "월 50만원", ""]
    assert rows[0][1] == "구분"
    assert rows[1][1] == "배당재투자O" and rows[2][1] == "배당재투자X"


def test_drop_duplicate_lines_keeps_one():
    from app.pipeline.processors.common import drop_duplicate_lines

    lines = [{"text": "구분", "confidence": 1.0, "box": [24, 258, 400, 336]},
             {"text": "구분", "confidence": 1.0, "box": [310, 264, 405, 332]},
             {"text": "1년차", "confidence": 1.0, "box": [665, 264, 785, 330]}]
    kept = drop_duplicate_lines(lines)
    assert [l["box"] for l in kept] == [[310, 264, 405, 332], [665, 264, 785, 330]]  # 같은 점수면 작은 상자


def test_chart_to_table_from_bar_labels():
    """막대 위 값·항목 이름·범례로 값 표를 만들고, 세로축 눈금과 신뢰도 미달 숫자(포인터 점)는 뺀다."""
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    def L(t, x, y, c=0.99):
        return {"text": t, "confidence": c, "box": [x, y, x + 30, y + 20]}

    lines = sort_lines([
        L("20", 5, 10), L("10", 5, 110), L("0", 5, 210),  # 세로축 눈금
        L("18", 100, 20), L("12", 140, 80), L("0", 160, 30, 0.5),  # 0 은 포인터 점(신뢰도 미달)
        L("9", 300, 120), L("4.5", 340, 160),
        L("25만원", 120, 240), L("50만원", 320, 240),
        L("1번2번", 200, 280),  # 범례가 한 줄로 붙어 읽힘
    ])
    t = chart_to_table(lines, 0.8)
    rows = {}
    for c in t["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    assert rows == {0: ["구분", "1번", "2번"], 1: ["25만원", "18", "12"], 2: ["50만원", "9", "4.5"]}


def test_chart_to_table_stacked_bars_bottom_to_top():
    """
    실제 사례(테스트 누적 막대 "연령대별 여가 활동 비율"): 한 항목 값이 같은 세로줄에 쌓였는데 왼→오른쪽 순서로 넣어
    30대가 실제(아래부터 28·32·40)와 다른 28·40·32 로 들어갔다. 쌓인 값은 아래→위 순서로, 열 이름은 "아래에서 몇 번째".
    나란한 값과 쌓인 값이 섞이면 순서를 정할 수 없어 표를 만들지 않는다 ([규칙 3]).
    """
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    def L(t, x, y):
        return {"text": t, "confidence": 0.99, "box": [x, y, x + 30, y + 20]}

    stacked = sort_lines([
        L("35", 101, 50), L("30", 99, 120), L("35", 100, 190),  # 20대: 위→아래로 35·30·35 (아래가 35)
        L("40", 300, 40), L("32", 302, 110), L("28", 298, 180),  # 30대: 위 40, 가운데 32, 아래 28
        L("20대", 100, 240), L("30대", 300, 240),
    ])
    rows = {}
    for c in chart_to_table(stacked, 0.8)["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    assert rows == {0: ["구분", "아래에서 1번째", "아래에서 2번째", "아래에서 3번째"],
                    1: ["20대", "35", "30", "35"], 2: ["30대", "28", "32", "40"]}

    mixed = sort_lines([
        L("10", 100, 50), L("20", 100, 120),  # 20대: 쌓임
        L("30", 280, 120), L("40", 330, 120),  # 30대: 나란함
        L("20대", 100, 240), L("30대", 300, 240),
    ])
    assert chart_to_table(mixed, 0.8) is None


def test_strip_sparse_edge_rows_moves_title_and_unit_out():
    from app.pipeline.processors.table import _strip_sparse_edge_rows

    cells = [_cell(0, 0, [0, 0, 50, 30], ["표 제목"]), _cell(0, 1, [50, 0, 100, 30]),
             _cell(1, 0, [0, 30, 50, 60], ["a"]), _cell(1, 1, [50, 30, 100, 60], ["b"]),
             _cell(2, 0, [0, 60, 50, 90], ["c"]), _cell(2, 1, [50, 60, 100, 90], ["d"]),
             _cell(3, 0, [0, 90, 50, 120]), _cell(3, 1, [50, 90, 100, 120], ["*단위: 만원"])]
    cells, n_rows, head, tail = _strip_sparse_edge_rows(cells, 4)
    assert n_rows == 2 and [l["text"] for l in head] == ["표 제목"] and [l["text"] for l in tail] == ["*단위: 만원"]
    assert sorted((c["row"], c["col"]) for c in cells) == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_grid_from_lines_none_for_plain_paragraph():
    lines = [{"text": "문장 하나", "confidence": 0.99, "box": [0, 0, 300, 30], "row": 0},
             {"text": "문장 둘", "confidence": 0.99, "box": [0, 40, 280, 70], "row": 1}]
    assert grid_from_lines(lines) is None


# ---------------- 실제 모델 ----------------


@pytest.mark.models
def test_real_ocr_korean_english_and_table(tmp_path, run_doc, real_engines):
    _, _, st, _ = run_doc(samples.make_document_image(tmp_path / "doc.png"), "png", real_engines)
    structure = read_json(st.structure_json)
    results = _results(st, structure)
    texts = "\n".join(r.get("raw_text") or "" for r in results.values())
    assert "파이프라인" in texts
    assert "Korean and English text are mixed" in texts
    table = next(r for r in results.values() if r["type"] == "table")
    cell_texts = {c.get("raw_text") for c in table["table"]["cells"]}
    assert {"항목", "사과", "Banana"} <= cell_texts
    assert (table["table"]["n_rows"], table["table"]["n_cols"]) == (3, 3)


@pytest.mark.models
def test_real_ocr_english_only_language(tmp_path, run_doc, real_engines):
    _, _, st, _ = run_doc(samples.make_document_image(tmp_path / "doc.png"), "png", real_engines, language="en")
    structure = read_json(st.structure_json)
    assert structure["language"] == "en"
    langs = {l.get("lang") for b in structure["blocks"] for l in (read_json(st.block_result(b["block_id"])) or {}).get("lines", [])}
    assert langs <= {"en", None}


# ---------------- 칸 선 표 / 워터마크 (그랑 콜레오스 오일 제원 사례) ----------------


def _ruled_image():
    """흰 바탕에 연한 회색 칸 선 표: 3열 × 4행, 첫 열 2~3행은 병합(가운데 가로 선 없음)."""
    import numpy as np

    img = np.full((220, 400, 3), 255, np.uint8)
    xs, ys = [10, 130, 260, 390], [10, 60, 110, 160, 210]
    for x in xs:
        img[10:211, x] = 180
    for i, y in enumerate(ys):
        x_from = 130 if i == 2 else 10  # 첫 열은 y=110 선이 없다 → 1~2행 병합
        img[y, x_from:391] = 180
    return img, xs, ys


def _line(text, box, gray=30, img=None):
    if img is not None:
        x1, y1, x2, y2 = box
        img[y1 + 4:y2 - 4, x1 + 4:x2 - 4:3] = gray  # 글자 획 흉내
    return {"text": text, "confidence": 0.99, "box": list(box)}


def test_ruled_grid_reads_merged_cells_from_rules():
    from app.pipeline.processors.table import ruled_grid

    img, xs, ys = _ruled_image()
    lines = [
        _line("항목", (30, 20, 100, 50), img=img), _line("값", (150, 20, 220, 50), img=img), _line("규격", (280, 20, 360, 50), img=img),
        _line("냉각수", (30, 95, 100, 125), img=img),  # 두 행에 걸친 병합 칸 가운데
        _line("GV120", (150, 70, 240, 100), img=img), _line("7.5", (280, 70, 330, 100), img=img),
        _line("GV115", (150, 120, 240, 150), img=img), _line("13.9", (280, 120, 330, 150), img=img),
        _line("연료", (30, 170, 100, 200), img=img), _line("2륜", (150, 170, 240, 200), img=img), _line("55", (280, 170, 330, 200), img=img),
    ]
    g = ruled_grid(img, lines)
    assert g is not None and (g["n_rows"], g["n_cols"]) == (4, 3)
    by_text = {l["text"]: c for c in g["cells"] for l in c["_lines"]}
    assert by_text["냉각수"]["rowspan"] == 2 and by_text["냉각수"]["row"] == 1
    assert (by_text["13.9"]["row"], by_text["13.9"]["col"]) == (2, 2)  # 값이 아래 행으로 밀리지 않는다


def test_ruled_grid_needs_rules():
    import numpy as np

    from app.pipeline.processors.table import ruled_grid

    img = np.full((200, 300, 3), 255, np.uint8)  # 선 없는 표
    assert ruled_grid(img, [_line("a", (10, 10, 50, 40), img=img)]) is None


def test_drop_stray_lines_removes_watermark_and_padding_text():
    from app.pipeline.processors.table import drop_stray_lines

    img, _, _ = _ruled_image()
    real = _line("7.5", (280, 70, 330, 100), img=img)
    mark = _line("Oiltop", (150, 70, 240, 100), gray=225, img=img)  # 연한 회색 워터마크
    above = _line("확인하십시오", (20, 0, 200, 8), img=img)  # 블록 위 여백(위 블록의 글자)
    keep, dropped = drop_stray_lines([real, mark, above], img, [12, 12, 400, 220], (0.0, 0.0))
    assert [l["text"] for l in keep] == ["7.5"]
    assert {d["text"]: d["drop_reason"] for d in dropped} == {"Oiltop": "faint_watermark", "확인하십시오": "outside_block"}


def test_text_layer_table_line_grid_and_row_span():
    """SQLD 요약노트 3쪽 표: 구조 모델이 "과락기준" 열을 놓쳐 4열이 됐다. 글자 줄로 5열을 만들고, 두 행에 걸친 "90분" 은 병합 칸."""
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.table import grid_from_lines, mark_row_spans

    raw = [("과목", 168, 25, 218, 61), ("문항 수", 419, 25, 501, 61), ("배점", 701, 25, 753, 61), ("과락기준", 956, 25, 1057, 61),
           ("검정시간", 1174, 25, 1276, 61), ("데이터 모델링의 이해", 73, 81, 313, 118), ("10", 447, 81, 473, 118),
           ("20 (문항당 2점)", 638, 81, 816, 118), ("8점 미만", 957, 81, 1056, 118), ("90분", 1198, 110, 1253, 146),
           ("SQL 기본 및 활용", 97, 138, 289, 175), ("40", 444, 138, 475, 175), ("80 (문항당 2점)", 638, 138, 816, 175),
           ("32점 미만", 950, 138, 1063, 175)]
    lines = sort_lines([{"text": t, "confidence": None, "box": [a, b, c, d]} for t, a, b, c, d in raw])
    grid = grid_from_lines(lines)
    assert (grid["n_rows"], grid["n_cols"]) == (3, 5) and not grid["head"] and not grid["tail"]
    cells = {(c["row"], c["col"]): c for c in mark_row_spans(grid["cells"], grid["n_rows"])}
    assert [l["text"] for l in cells[(1, 3)]["_lines"]] == ["8점 미만"]
    assert [l["text"] for l in cells[(2, 3)]["_lines"]] == ["32점 미만"]
    assert cells[(1, 4)]["rowspan"] == 2 and (2, 4) not in cells


def test_table_bullet_marks_are_removed():
    """SQLD 요약노트 3쪽 "변경 후" 표: 따로 잡힌 "·" 조각 때문에 칸 선 표 나누기가 포기됐다. 기호 조각은 빼고 앞 기호는 뗀다."""
    from app.pipeline.processors.table import drop_bullet_marks

    lines = [{"text": "·", "confidence": 0.36, "box": [261, 228, 282, 242]},
             {"text": "GROUP BY, HAVING 절", "confidence": 0.94, "box": [270, 221, 502, 251]},
             {"text": "·함수", "confidence": 0.87, "box": [251, 148, 329, 188]},
             {"text": "• GROUP BY", "confidence": 0.9, "box": [0, 0, 1, 1]},
             {"text": "-", "confidence": 0.9, "box": [0, 0, 1, 1]}]
    kept, dropped = drop_bullet_marks(lines)
    assert [l["text"] for l in kept] == ["GROUP BY, HAVING 절", "함수", "GROUP BY", "-"]  # "-" 는 값일 수 있어 둔다
    assert [l["text"] for l in dropped] == ["·"] and kept[1]["ocr_raw_text"] == "·함수"


def test_table_missed_edge_row_is_recovered():
    """SQLD 요약노트 4쪽 "모델링의 3단계": 구조 모델이 첫 행(개념적 모델링)을 놓쳐 그 글자가 표 위로 나왔다. 열 자리에 맞으면 행으로 되살린다."""
    from app.pipeline.processors.table import recover_edge_rows

    def line(t, box):
        return {"text": t, "box": box}

    cells = [{"row": 0, "col": 0, "rowspan": 1, "colspan": 1, "box": [7, 133, 222, 226], "_lines": [line("논리적 모델링", [68, 126, 183, 153])]},
             {"row": 0, "col": 1, "rowspan": 1, "colspan": 1, "box": [214, 127, 739, 219], "_lines": [line("식별자를 도출", [244, 126, 693, 153])]},
             {"row": 1, "col": 0, "rowspan": 1, "colspan": 1, "box": [5, 222, 230, 306], "_lines": [line("물리적 모델링", [68, 226, 183, 253])]},
             {"row": 1, "col": 1, "rowspan": 1, "colspan": 1, "box": [211, 215, 739, 297], "_lines": [line("데이터베이스 실제 구축", [244, 226, 436, 253])]}]
    above = [line("개념적 모델링", [67, 26, 184, 53]), line("업무적 & 전사적 관점에서 모델링", [244, 26, 518, 53]),
             line("엔터티, 속성 도출하여 ERD 작성", [244, 79, 505, 106])]
    out, n_rows, head, tail = recover_edge_rows([dict(c) for c in cells], 2, 2, above, [])
    assert n_rows == 3 and head == [] and tail == []
    first = {c["col"]: [l["text"] for l in c["_lines"]] for c in out if c["row"] == 0}
    assert first == {0: ["개념적 모델링"], 1: ["업무적 & 전사적 관점에서 모델링", "엔터티, 속성 도출하여 ERD 작성"]}
    assert sorted(c["row"] for c in out if c["col"] == 0) == [0, 1, 2]

    # 여러 열에 걸친 제목은 표 밖에 그대로 둔다
    title = [line("모델링의 3단계", [150, 90, 400, 115])]
    out, n_rows, head, _ = recover_edge_rows([dict(c) for c in cells], 2, 2, title, [])
    assert n_rows == 2 and head == title


def test_table_continuation_lines_and_label_first_row():
    """SQLD 요약노트 5쪽 "단일/복합/다중값 속성" 표: 칸 상자가 첫 줄에만 맞아 "ex) ..." 줄이 표 밖으로 나왔고, 첫 행이 머리 행으로 그려졌다."""
    from app.pipeline.processors.table import attach_continuation_lines, header_rows

    def line(t, box):
        return {"text": t, "box": box}

    def cell(r, c, box, *ls):
        return {"row": r, "col": c, "rowspan": 1, "colspan": 1, "box": box, "_lines": list(ls)}

    cells = [cell(0, 0, [7, 18, 140, 81], line("단일 속성", [46, 24, 125, 51])),
             cell(0, 1, [216, 32, 604, 54], line("하나의 의미로 구성", [175, 24, 331, 51])),
             cell(1, 0, [31, 107, 143, 124], line("복합 속성", [46, 98, 124, 124])),
             cell(1, 1, [199, 100, 631, 127], line("여러 의미가 있음", [175, 98, 315, 124]))]
    rest = [line("ex) 직원 테이블의 이름", [175, 51, 530, 78]),
            line("ex) 주소 속성은 도시", [175, 124, 629, 151]),
            line("표 아래 자막", [175, 200, 400, 227])]  # 위 줄과 떨어져 있다 → 표 밖
    left = attach_continuation_lines(cells, 2, rest)
    assert [l["text"] for l in left] == ["표 아래 자막"]
    assert [l["text"] for l in cells[1]["_lines"]] == ["하나의 의미로 구성", "ex) 직원 테이블의 이름"]
    assert [l["text"] for l in cells[3]["_lines"]] == ["여러 의미가 있음", "ex) 주소 속성은 도시"]
    assert header_rows(cells, 2) == 0

    plain = [cell(0, 0, [0, 0, 1, 1], line("과목", [0, 0, 1, 1])), cell(0, 1, [0, 0, 1, 1], line("배점", [0, 0, 1, 1])),
             cell(1, 0, [0, 2, 1, 3], line("데이터 모델링", [0, 2, 1, 3])), cell(1, 1, [0, 2, 1, 3], line("10", [0, 2, 1, 3]))]
    assert header_rows(plain, 2) == 1  # 보통 머리 행은 그대로


def test_markdown_table_without_header_row():
    from app.pipeline.merge import table_to_markdown

    table = {"n_rows": 2, "n_cols": 2, "header_rows": 0, "cells": [
        {"row": r, "col": c, "rowspan": 1, "colspan": 1, "status": "done", "text": f"r{r}c{c}"} for r in range(2) for c in range(2)]}
    md = table_to_markdown("b", table).splitlines()
    assert md[0].replace(" ", "") == "|||" and md[2] == "| r0c0 | r0c1 |" and len(md) == 4


def test_ruled_grid_nested_table_without_side_borders():
    """SQLD 요약노트 8쪽 "삽입/갱신/삭제 이상" 표: 양옆 테두리가 없고, "갱신 이상" 칸 안에 작은 표가 있다."""
    import numpy as np
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.table import ruled_grid

    img = np.full((300, 600, 3), 255, np.uint8)
    for y in (5, 100, 240, 295):
        img[y, :] = 120  # 바깥 가로 선 (양 끝까지)
    img[5:296, 150] = 120  # 가운데 세로 선 하나
    for y in (140, 170, 200):
        img[y, 200:500] = 160  # 안쪽 표 가로 선
    for x in (200, 300, 400, 500):
        img[140:201, x] = 160

    def line(t, box):
        return {"text": t, "box": box, "confidence": None}

    lines = [line("삽입 이상", [20, 20, 100, 40]), line("추가될 때 생기는 현상", [170, 20, 450, 40]),
             line("갱신 이상", [20, 110, 100, 130]), line("ex) 학생+수강", [170, 112, 400, 132]),
             line("학번", [220, 145, 280, 165]), line("이름", [320, 145, 380, 165]), line("과목", [420, 145, 480, 165]),
             line("1001", [220, 175, 280, 195]), line("민수", [320, 175, 380, 195]), line("통계", [420, 175, 480, 195]),
             line("데이터 불일치가 발생", [170, 210, 450, 230]),
             line("삭제 이상", [20, 250, 100, 270]), line("다른 정보까지 삭제되는 현상", [170, 250, 500, 270])]
    g = ruled_grid(img, sort_lines(lines))
    assert g is not None and (g["n_rows"], g["n_cols"]) == (3, 2) and not g["head"] and not g["tail"]
    mid = next(c for c in g["cells"] if c["row"] == 1 and c["col"] == 1)
    assert mid["sub_tables"] == [{"n_rows": 2, "n_cols": 3, "rows": [["학번", "이름", "과목"], ["1001", "민수", "통계"]],
                                  "text": "학번 | 이름 | 과목\n1001 | 민수 | 통계"}]
    assert [l["text"] for l in sort_lines(mid["_lines"])] == ["ex) 학생+수강", "학번 | 이름 | 과목", "1001 | 민수 | 통계", "데이터 불일치가 발생"]
    last = next(c for c in g["cells"] if c["row"] == 2 and c["col"] == 0)
    assert [l["text"] for l in last["_lines"]] == ["삭제 이상"]


def test_entity_boxes_in_cell_become_sub_tables():
    """SQLD 요약노트 10쪽 "IE 표기법 / 바커 표기법": 칸 안의 개체 상자를 칸 안의 작은 표로 남긴다."""
    import numpy as np
    from app.pipeline.processors.table import nest_boxes

    img = np.full((360, 600, 3), 255, np.uint8)
    # IE 상자: 위 칸(회색 배경) / 칸막이 / 아래 칸(연회색 배경)
    img[80:180, 167:295] = 240
    img[81:120, 168:294] = 190
    img[120, 167:295] = 100
    img[80, 167:295] = img[180, 167:295] = 100
    img[80:181, 167] = img[80:181, 294] = 100
    # 바커 상자: 칸막이 없는 상자
    img[243, 170:338] = img[351, 170:338] = 30
    img[248:347, 166] = img[248:347, 341] = 30

    def line(t, box):
        return {"text": t, "box": box, "confidence": None}

    ie = [line("NULL 허용 여부를 알 수 없음", [172, 24, 410, 51]), line("주문", [172, 54, 199, 74]),
          line("주문번호", [187, 92, 241, 112]), line("주문금액", [187, 131, 241, 152]), line("주문최소금액", [187, 152, 269, 172])]
    barker = [line("속성 앞 동그라미가 NULL 허용 속성을 의미", [172, 204, 525, 231]), line("주문", [193, 258, 219, 278]),
              line("□ # 주문번호", [193, 278, 274, 298]), line("□ ○ 주문금액", [193, 298, 277, 318]),
              line("□ ○ 주문최소금액", [193, 318, 304, 338])]
    cells = [{"row": 0, "col": 1, "rowspan": 1, "colspan": 1, "box": [152, 0, 600, 190], "_lines": ie},
             {"row": 1, "col": 1, "rowspan": 1, "colspan": 1, "box": [152, 190, 600, 360], "_lines": barker}]
    nest_boxes(cells, img)
    # IE: "주문" 은 상자 위 글자라 안쪽 표에 넣지 않는다 (상자 안 2칸만)
    assert cells[0]["sub_tables"][0]["rows"] == [["주문번호"], ["주문금액\n주문최소금액"]]
    assert cells[1]["sub_tables"][0]["rows"] == [["주문\n□ # 주문번호\n□ ○ 주문금액\n□ ○ 주문최소금액"]]
    assert cells[1]["sub_tables"][0]["text"].startswith("주문\n")  # 칸 설명 글은 상자에 넣지 않는다


def test_image_text_reads_column_by_column():
    """
    실제 사례(보도자료 인포그래픽): 세로 칸이 여러 개인 그림에서 같은 높이의 칸 글자가 한 줄로 섞였다.
    가장 넓은 빈 틈 하나씩 나눠 제목 → 왼쪽 칸 1·2·3 → 오른쪽 칸 1·2·3 순서로 읽는다. 띄어 쓴 제목은 한 줄로 남는다.
    """
    from app.pipeline.processors.common import join_lines
    from app.pipeline.processors.image import _sort_image_reading_order

    def line(text, x1, y1, x2, y2):
        return {"text": text, "box": [x1, y1, x2, y2], "confidence": 0.99}

    lines = [line("오른쪽 1", 400, 100, 600, 120), line("왼쪽 1", 0, 100, 200, 120),
             line("오른쪽 2", 400, 150, 600, 170), line("왼쪽 2", 0, 150, 200, 170),
             line("오른쪽 3", 400, 200, 600, 220), line("왼쪽 3", 0, 200, 200, 220),
             line("그림 제목", 100, 20, 300, 40), line("전체", 320, 20, 500, 40)]
    assert join_lines(_sort_image_reading_order(lines)).split("\n") == [
        "그림 제목 전체", "왼쪽 1", "왼쪽 2", "왼쪽 3", "오른쪽 1", "오른쪽 2", "오른쪽 3"]


def test_hwp_picture_chart_needs_most_text_in_table():
    """
    HWP 그림은 그래프인지 몰라서 표 변환을 일단 시도한다. 표에 그림 글자 대부분이 쓰이고 항목이 3개 이상일 때만 그래프로 본다.
    실제 사례: 보도자료 인포그래픽(줄 81개)의 카드 번호 "3" 두 개를 막대 값으로 보고 2줄짜리 표를 만들었다.
    """
    from app.pipeline.processors.image import _hwp_chart

    def table(n_items):
        return {"n_rows": n_items + 1, "n_cols": 2, "cells": []}

    lines = [{"text": str(i), "box": [0, 0, 1, 1]} for i in range(15)]
    assert _hwp_chart(table(6), lines) is not None  # 막대 6개: 12/15 줄이 표에 쓰임
    assert _hwp_chart(table(2), lines) is None  # 항목 2개
    assert _hwp_chart(table(3), lines * 6) is None  # 6/90 줄만 표에 쓰임 (인포그래픽)
    assert _hwp_chart(None, lines) is None


def test_chart_to_table_names_series_by_legend_color():
    """
    그래프 하나짜리 그림도 범례 이름을 색으로 찾는다: 누적 막대 칸 색 ↔ 범례 네모 색.
    실제 사례(테스트 누적 막대): 열 이름이 "아래에서 1번째…" 로만 나왔다 → 문화예술 / 운동 / 휴식.
    범례 네모가 없으면 짐작하지 않고 "아래에서 몇 번째" 로 둔다.
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44)]
    img = np.full((300, 400, 3), 255, np.uint8)
    lines = []
    for col, (x, vals) in enumerate([(80, ["35", "30", "35"]), (230, ["28", "32", "40"])]):
        for k, v in enumerate(vals):  # 아래 칸부터 쌓기
            y0 = 230 - (k + 1) * 50
            img[y0:y0 + 50, x - 30:x + 30] = colors[k]
            lines.append({"text": v, "confidence": 0.99, "box": [x - 10, y0 + 15, x + 10, y0 + 35]})
        lines.append({"text": ["20대", "30대"][col], "confidence": 0.99, "box": [x - 15, 240, x + 15, 260]})
    legend = [{"text": n, "confidence": 0.99, "box": [x + 20, 20, x + 70, 40]} for x, n in [(60, "문화예술"), (160, "운동"), (260, "휴식")]]

    def table_names(with_swatches):
        im = img.copy()
        if with_swatches:
            for (x, _), c in zip([(60, 0), (160, 0), (260, 0)], colors):
                im[22:38, x:x + 16] = c
        t = chart_to_table(sort_lines(lines + legend), 0.8, im)
        rows = {}
        for c in t["cells"]:
            rows.setdefault(c["row"], []).append(c["text"])
        return rows

    rows = table_names(True)
    assert rows[0] == ["구분", "문화예술", "운동", "휴식"] and rows[2] == ["30대", "28", "32", "40"]
    assert table_names(False)[0] == ["구분", "아래에서 1번째", "아래에서 2번째", "아래에서 3번째"]


def test_chart_to_table_stacked_refuses_unread_layer():
    """
    실제 사례(빗금 누적 막대): 흰 바탕 빗금 층의 흰 숫자를 OCR 이 못 읽어 값이 두 층만 남았고, 맨 위 층 값이
    "아래에서 2번째" 로 들어갔다. 그림 속 층(색 칸·무늬)이 읽은 값보다 많으면 층 순서를 단정할 수 없어 표를 만들지 않는다.
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    img = np.full((300, 400, 3), 255, np.uint8)
    lines = []
    for col, x in enumerate((80, 230)):
        img[180:230, x - 30:x + 30] = (31, 119, 180)  # 아래 층 (값 읽힘)
        img[130:180:2, x - 30:x + 30] = (90, 90, 90)  # 가운데 빗금 층 (값 못 읽음)
        img[80:130, x - 30:x + 30] = (44, 160, 44)  # 위 층 (값 읽힘)
        lines += [{"text": "35", "confidence": 0.99, "box": [x - 10, 195, x + 10, 215]},
                  {"text": "40", "confidence": 0.99, "box": [x - 10, 95, x + 10, 115]},
                  {"text": ["20대", "30대"][col], "confidence": 0.99, "box": [x - 15, 240, x + 15, 260]}]
    assert chart_to_table(sort_lines(lines), 0.8, img) is None
    assert chart_to_table(sort_lines(lines), 0.8) is not None  # 그림이 없으면 확인할 수 없어 예전처럼 표를 만든다


def test_chart_to_table_splits_numbers_read_as_one_line():
    """
    실제 사례(묶은 막대 "연도별 학교급 학생 수"): 같은 높이의 막대 값이 "135 129 132 126" 처럼 한 줄로,
    연도가 "2021 2022" 처럼 한 줄로 읽혀 표를 못 만들었다 (띄어쓰기를 지우고 숫자 하나로 보았다).
    숫자 여러 개인 줄은 하나씩 나누고, 맨 아래 줄의 연도는 항목 이름으로 쓴다.
    """
    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    def L(t, x0, y, x1):
        return {"text": t, "confidence": 0.99, "box": [x0, y, x1, y + 20]}

    lines = sort_lines([
        L("267", 85, 40, 115), L("266", 285, 40, 315),
        L("135 129", 120, 150, 200), L("132 126", 320, 150, 400),  # 중학교·고등학교 값이 한 줄로
        L("2021 2022", 110, 260, 340),  # 연도도 한 줄로
    ])
    rows = {}
    for c in chart_to_table(lines, 0.8)["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    assert rows == {0: ["구분", "계열1", "계열2", "계열3"], 1: ["2021", "267", "135", "129"], 2: ["2022", "266", "132", "126"]}


def _rows_of(table):
    rows = {}
    for c in table["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    return rows


def test_hbar_to_table_horizontal_bars():
    """
    실제 사례(테스트 가로 막대 "분야별 정부 지원 사업 만족도"): 이름·값을 바르게 읽었는데 세로 막대 규칙만 있어 표를 못 만들었다.
    왼쪽 이름(오른쪽 끝이 나란함) + 같은 높이 오른쪽 숫자 + 그 사이 막대 → | 구분 | 값 |. 막대가 없으면(글 상자) 표를 만들지 않는다.
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import hbar_to_table

    img = np.full((300, 500, 3), 255, np.uint8)
    lines = []
    for i, (name, v, length) in enumerate([("청년 일자리", "4.2", 250), ("디지털교육", "3.9", 230), ("문화바우처", "4.5", 270)]):
        y = 40 + i * 60
        img[y:y + 24, 130:130 + length] = (44, 160, 44)
        lines += [{"text": name, "confidence": 0.99, "box": [20, y, 120, y + 24]},
                  {"text": v, "confidence": 0.99, "box": [140 + length, y, 170 + length, y + 24]}]
    assert _rows_of(hbar_to_table(sort_lines(lines), 0.8, img)) == {
        0: ["구분", "값"], 1: ["청년 일자리", "4.2"], 2: ["디지털교육", "3.9"], 3: ["문화바우처", "4.5"]}
    assert hbar_to_table(sort_lines(lines), 0.8, np.full((300, 500, 3), 255, np.uint8)) is None  # 막대 없음


def test_line_to_table_series_by_line_color():
    """
    실제 사례(테스트 "분기별 수출·수입 추이"): 분기마다 값이 위아래 2개인데 선이 교차해 위·아래로는 계열을 알 수 없었다.
    값 둘레의 선 색을 범례(낱말 앞 색 선분) 색과 짝짓는다. 못 읽은 값은 실패 칸으로 둔다 ([규칙 2]).
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import line_to_table

    blue, orange = (31, 119, 180), (255, 127, 14)
    img = np.full((320, 600, 3), 255, np.uint8)
    img[24:28, 100:130] = blue
    img[24:28, 300:330] = orange  # 범례 선분
    lines = [{"text": "수출", "confidence": 0.99, "box": [135, 15, 185, 38]},
             {"text": "수입", "confidence": 0.99, "box": [335, 15, 385, 38]}]
    points = {0: [("1,520", blue, 120), ("1,480", orange, 200)],  # 1분기: 수출이 위
              1: [("1,600", orange, 110), ("1,580", blue, 190)],  # 2분기: 교차해서 수입이 위
              2: [("1,720", blue, 120)]}  # 3분기: 수입 값은 못 읽음
    for i, pts in points.items():
        x = 120 + i * 180
        for text, color, y in pts:
            img[y + 24:y + 32, x - 4:x + 4] = color  # 값 바로 아래 점
            lines.append({"text": text, "confidence": 0.99, "box": [x - 25, y, x + 25, y + 22]})
        lines.append({"text": f"{i + 1}분기", "confidence": 0.99, "box": [x - 25, 280, x + 25, 300]})
    rows = _rows_of(line_to_table(sort_lines(lines), 0.8, img))
    assert rows == {0: ["구분", "수출", "수입"], 1: ["1분기", "1,520", "1,480"],
                    2: ["2분기", "1,580", "1,600"], 3: ["3분기", "1,720", None]}


def test_pie_legend_to_table_name_value_labels():
    """
    실제 사례(테스트 원그래프 "출퇴근 교통수단 비율"): 조각 위 숫자는 못 읽었지만 범례 "지하철38.5%" 처럼 이름·비율이 붙어 있었다.
    이름+비율 줄이 3개 이상이고 합이 100(±1.5)이면 | 항목 | 비율 | 표. 하나라도 잘못 읽혀 합이 안 맞으면 표를 만들지 않는다.
    """
    from app.pipeline.processors.image import pie_legend_to_table

    def L(t, y):
        return {"text": t, "confidence": 0.99, "box": [600, y, 760, y + 25], "row": y}

    lines = [L("지하철38.5%", 150), L("버스27.1%", 190), L("자가용22.4%", 230), L("자전거6.8%", 270), L("도보5.2%", 310),
             {"text": "27.1", "confidence": 0.99, "box": [280, 370, 350, 400], "row": 370}]  # 조각 위 숫자는 쓰지 않는다
    assert _rows_of(pie_legend_to_table(lines, 0.8)) == {
        0: ["항목", "비율"], 1: ["지하철", "38.5"], 2: ["버스", "27.1"], 3: ["자가용", "22.4"], 4: ["자전거", "6.8"], 5: ["도보", "5.2"]}
    lines[4] = L("도보5.%", 310)  # OCR 이 숫자 하나를 빠뜨림 → 합 94.8
    assert pie_legend_to_table(lines, 0.8) is None


def test_chart_to_table_uneven_grouped_bars_by_color():
    """
    실제 사례(모델 테스트6.pdf 14쪽 민간 AI 투자액): 생성형 AI 투자액이 2019년부터만 있어 연도마다 막대 수가 달라 표를 못 만들었다.
    막대 색 ↔ 범례 네모 색으로 계열을 정하고, 그 계열 막대가 없는 칸은 빈칸(자료 없음), 막대는 있는데 숫자가 없으면 실패 칸.
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import chart_to_table

    dark, light = (69, 116, 196), (160, 194, 230)
    img = np.full((320, 520, 3), 255, np.uint8)
    lines = []
    for i, (year, a, b) in enumerate([("2018", "43.1", None), ("2019", "58.2", "0.8"), ("2020", "73.8", "nolabel")]):
        x = 80 + i * 150
        img[100:240, x - 30:x - 6] = dark
        lines.append({"text": a, "confidence": 0.99, "box": [x - 34, 75, x - 2, 95]})
        if b:
            img[200:240, x + 6:x + 30] = light
            if b != "nolabel":
                lines.append({"text": b, "confidence": 0.99, "box": [x + 2, 175, x + 34, 195]})
        lines.append({"text": year, "confidence": 0.99, "box": [x - 20, 250, x + 20, 270]})
    img[290:300, 100:110] = dark
    img[290:300, 300:310] = light  # 범례 네모 (글자 상자 앞부분 안쪽)
    lines += [{"text": "AI분야투자액", "confidence": 0.99, "box": [95, 283, 200, 305]},
              {"text": "생성형AI투자액", "confidence": 0.99, "box": [295, 283, 420, 305]}]
    t = chart_to_table(sort_lines(lines), 0.8, img)
    rows = {}
    for c in t["cells"]:
        rows.setdefault(c["row"], []).append({"failed": "X", "empty": "-"}.get(c["status"], c["text"]))
    assert rows == {0: ["구분", "AI분야투자액", "생성형AI투자액"], 1: ["2018", "43.1", "-"], 2: ["2019", "58.2", "0.8"],
                    3: ["2020", "73.8", "X"]}


def test_hbar_grouped_to_table_multiline_names_and_missing_bars():
    """
    실제 사례(모델 테스트6.pdf 23쪽 AI 인식 설문): 가로 묶은 막대, 이름이 여러 줄, 범례는 연도("■2024"),
    일부 항목은 막대가 빠졌다. 계열은 막대 색, 항목은 계열 순서가 처음으로 돌아갈 때 나눈다. 막대가 없는 칸은 빈칸.
    """
    import numpy as np

    from app.pipeline.processors.common import sort_lines
    from app.pipeline.processors.image import hbar_grouped_to_table

    blue, pink = (30, 121, 192), (240, 180, 254)
    img = np.full((300, 700, 3), 255, np.uint8)
    lines = [{"text": "2024", "confidence": 0.99, "box": [600, 240, 660, 262]},
             {"text": "2023", "confidence": 0.99, "box": [600, 266, 660, 288]}]
    img[246:256, 604:614] = blue
    img[272:282, 604:614] = pink  # 범례 네모 (글자 상자 안쪽)
    groups = [(["I have a good", "understanding"], [("67%", blue, 400), ("64%", pink, 380)]),
              (["I trust people"], [("45%", blue, 300)])]
    y = 20
    for names, bars in groups:
        top = y
        for text, color, length in bars:
            img[y:y + 16, 200:200 + length] = color
            lines.append({"text": text, "confidence": 0.99, "box": [205 + length, y - 2, 245 + length, y + 18]})
            y += 22
        for k, n in enumerate(names):
            lines.append({"text": n, "confidence": 0.99, "box": [40, top + k * 20, 190, top + k * 20 + 18]})
        y += 40
    rows = {}
    for c in hbar_grouped_to_table(sort_lines(lines), 0.8, img)["cells"]:
        rows.setdefault(c["row"], []).append({"failed": "X", "empty": "-"}.get(c["status"], c["text"]))
    assert rows == {0: ["구분", "2024", "2023"], 1: ["I have a good understanding", "67%", "64%"], 2: ["I trust people", "45%", "-"]}


def test_rotated_bars_to_table_pairs_slanted_names_in_order():
    """
    실제 사례(모델 테스트6.pdf 13쪽 모델별 환각 비율): 모델 이름이 45° 로 적혀 한 줄로 늘어서지 않았다.
    값과 기운 이름을 왼쪽부터 짝짓고, 짝마다 간격이 거의 같을 때만 표를 만든다.
    """
    from app.pipeline.processors.image import rotated_bars_to_table

    def L(t, box):
        return {"text": t, "confidence": 0.99, "box": box}

    lines = [L("3.00%", [10, 20, 60, 40]), L("0.00%", [10, 300, 60, 320]),  # 세로축 눈금 (이름보다 왼쪽)
             L("2.90%", [90, 30, 140, 50]), L("2.80%", [160, 40, 210, 60]), L("2.60%", [230, 60, 280, 80]),
             L("ai21labs/Jamba", [100, 330, 260, 450]), L("Qwen/Qwen2.5", [170, 330, 320, 440]), L("Intel/neural", [240, 330, 380, 430])]
    rows = {}
    for c in rotated_bars_to_table(lines, 0.8)["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    assert rows == {0: ["구분", "값"], 1: ["ai21labs/Jamba", "2.90%"], 2: ["Qwen/Qwen2.5", "2.80%"], 3: ["Intel/neural", "2.60%"]}
    lines[-1] = L("Intel/neural", [380, 330, 520, 430])  # 간격이 들쭉날쭉 → 짝을 단정할 수 없다
    assert rotated_bars_to_table(lines, 0.8) is None


def test_end_labels_to_table_uses_last_category():
    """
    실제 사례(모델 테스트6.pdf 8쪽 국가별 AI 특허 비율): 연도별 값은 없고 선 끝(2023년)에만 "69.70%, China" 가 적혀 있다.
    맨 오른쪽 항목의 값으로 | 구분 | 2023 | 표. 선 중간 값은 만들지 않는다.
    """
    from app.pipeline.processors.image import end_labels_to_table

    def L(t, box):
        return {"text": t, "confidence": 0.99, "box": box}

    lines = [L("2021", [800, 620, 850, 650]), L("2022", [870, 620, 920, 650]), L("2023", [940, 620, 990, 650]),
             L("69.70%, China", [960, 80, 1100, 110]), L("14.16%, United States", [960, 460, 1150, 490])]
    rows = {}
    for c in end_labels_to_table(lines, 0.8)["cells"]:
        rows.setdefault(c["row"], []).append(c["text"])
    assert rows == {0: ["구분", "2023"], 1: ["China", "69.70%"], 2: ["United States", "14.16%"]}


def test_dark_background_only_for_dark_solid_images():
    """
    어두운 단색 바탕 그림(보도자료 배너)만 색 뒤집기 대상. 흰 바탕, 일부만 어두운 그림, 사진처럼 섞인 바탕은 아니다.
    실제 사례: 검정 바탕 배너 "국민안전 플러스" 의 굵은 노란 "플러스" 가 조각나 잡음으로 버려졌다 (뒤집으면 "플러스" 0.96).
    """
    import numpy as np

    from app.pipeline.processors.image import _read_score, dark_background

    banner = np.zeros((200, 600, 3), np.uint8)
    banner[60:140, 100:500] = (250, 200, 60)  # 노란 글자 자리
    assert dark_background(banner)
    assert not dark_background(np.full((200, 600, 3), 255, np.uint8))  # 흰 바탕
    half = np.full((200, 600, 3), 255, np.uint8)
    half[:, :300] = 0  # 왼쪽만 어두움 → 어두운 비율 부족
    assert not dark_background(half)
    noisy = np.random.default_rng(0).integers(0, 160, (200, 600, 3)).astype(np.uint8)  # 고르지 않은 어두운 사진
    assert not dark_background(noisy)

    class S:
        IMAGE_OCR_MIN_CONFIDENCE = 0.8

    good = [{"text": "국민안전", "confidence": 0.99}, {"text": "플러스", "confidence": 0.96}]
    bad = [{"text": "국민안전", "confidence": 0.99}, {"text": "MI.", "confidence": 0.52}, {"text": "7", "confidence": 0.63}]
    assert _read_score(good, S) > _read_score(bad, S)
