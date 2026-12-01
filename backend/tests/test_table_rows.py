"""
[표 줄 기록 테스트] 표를 "줄 하나 = 기록 하나" 로 바꾸는 규칙(열 이름, 합쳐진 칸, 실패 칸, 그래프 표, 표 안의 표)과
파일·DB 저장, API, 큰 표 청크의 머리 행 반복을 확인한다.
"""
import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import create_app
from app.pipeline.chunking import build_chunks, build_units
from app.pipeline.storage import read_json
from app.pipeline.table_rows import build_records
from tests import samples
from tests.fakes import FakeEngines
from tests.test_runtime import _upload, _wait, _wait_ready


def _block(i, btype="table", page=1):
    return {"block_id": f"p{page}-b{i:03d}", "order": i, "page": page, "type": btype}


def _table(rows, **kw):
    return {"n_rows": len(rows), "n_cols": len(rows[0]), **kw, "cells": [
        {"row": r, "col": c, "text": v, "status": "done"} for r, row in enumerate(rows) for c, v in enumerate(row)
    ]}


def _records(table, btype="table", key="table", **result):
    structure = {"blocks": [_block(1, btype)]}
    return build_records(structure, {"p1-b001": {"status": "done", key: table, **result}}, True)


def test_each_row_gets_column_names():
    recs = _records(_table([["구분", "매우 낮다", "낮다"], ["지상파", "16.7", "47.6"], ["MBC", "26.2", "50.0"]]))
    assert [r["values"] for r in recs] == [
        {"구분": "지상파", "매우 낮다": "16.7", "낮다": "47.6"},
        {"구분": "MBC", "매우 낮다": "26.2", "낮다": "50.0"},
    ]
    assert recs[1]["text"] == "MBC — 매우 낮다: 26.2, 낮다: 50.0"
    assert [r["record_index"] for r in recs] == [1, 2] and recs[0]["row"] == 1
    assert recs[0]["block_id"] == "p1-b001" and recs[0]["source"] == "표" and recs[0]["failed_cells"] == 0


def test_rowspan_filled_down_colspan_left_blank():
    """위아래로 합쳐진 칸은 아래 줄에도 같은 값, 옆으로 합쳐진 칸은 첫 열에만."""
    cells = [
        {"row": 0, "col": 0, "text": "구분", "status": "done"}, {"row": 0, "col": 1, "text": "학교", "status": "done"},
        {"row": 0, "col": 2, "text": "졸업", "status": "done"},
        {"row": 1, "col": 0, "text": "학력", "status": "done", "rowspan": 2},
        {"row": 1, "col": 1, "text": "백석대", "status": "done"}, {"row": 1, "col": 2, "text": "2025", "status": "done"},
        {"row": 2, "col": 1, "text": "해당 없음", "status": "done", "colspan": 2},
    ]
    recs = _records({"n_rows": 3, "n_cols": 3, "cells": cells})
    assert recs[1]["values"] == {"구분": "학력", "학교": "해당 없음", "졸업": ""}


def test_header_names_never_guessed():
    """[규칙 3] 빈 이름·실패한 이름은 "열N", 같은 이름은 "(2)" 를 붙여 겹치지 않게 한다."""
    table = _table([["이름", "", "이름", "x"], ["가", "나", "다", "라"]])
    table["cells"][3]["status"] = "failed"
    recs = _records(table)
    assert recs[0]["columns"] == ["이름", "열2", "이름 (2)", "열4"]


def test_no_header_row_uses_column_numbers():
    recs = _records(_table([["삽입 이상", "설명1"], ["삭제 이상", "설명2"]], header_rows=0))
    assert len(recs) == 2 and recs[0]["values"] == {"열1": "삽입 이상", "열2": "설명1"}
    assert recs[0]["text"] == "삽입 이상 | 설명1"


def test_failed_cell_marked_and_counted():
    """[규칙 2] 실패한 칸은 짐작해 채우지 않고 .txt 와 같은 [추출 실패] 표시를 그대로 쓴다."""
    table = _table([["항목", "값"], ["가격", "???"]])
    table["cells"][3].update(status="failed", text=None)
    rec = _records(table)[0]
    assert rec["values"]["값"] == "[추출 실패: p1-b001 r2c2]" and rec["failed_cells"] == 1


def test_edited_cell_used():
    table = _table([["항목", "값"], ["가격", "1OO"]])
    table["cells"][3]["edited_text"] = "100"
    assert _records(table)[0]["values"]["값"] == "100"


def test_skipped_tables():
    """블록 전체를 글로 고친 표, 열 1개짜리 표(HWP 글상자), 실패한 표는 기록을 만들지 않는다."""
    assert _records(_table([["a", "b"], ["c", "d"]]), edited_text="글로 고침") == []
    assert _records(_table([["제목"], ["본문"]])) == []
    structure = {"blocks": [_block(1)]}
    assert build_records(structure, {"p1-b001": {"status": "failed", "table": _table([["a", "b"], ["c", "d"]])}}, True) == []


def test_chart_table_with_title():
    """그래프 값 표(그림 블록의 chart_table)도 기록이 된다. 범례를 못 읽은 "계열1" 이름은 그대로 둔다."""
    chart = _table([["구분", "계열1", "계열2"], ["지상파", "16.7", "47.6"]])
    chart["head_text"] = [{"text": "공영성 수준", "status": "done"}]
    rec = _records(chart, btype="image", key="chart_table")[0]
    assert rec["source"] == "그래프" and rec["title"] == "공영성 수준"
    assert rec["values"] == {"구분": "지상파", "계열1": "16.7", "계열2": "47.6"}
    assert rec["text"] == "[공영성 수준] 지상파 — 계열1: 16.7, 계열2: 47.6"


def test_sub_table_records():
    """표 안의 작은 표(cell["sub_tables"])도 따로 기록이 된다. 어느 칸 안의 표인지 source 에 적는다."""
    table = _table([["이상", "설명"], ["갱신 이상", "예시"]])
    table["cells"][3]["sub_tables"] = [{"n_rows": 2, "n_cols": 2, "rows": [["학번", "이름"], ["1001", "민수"]]},
                                       {"n_rows": 2, "n_cols": 1, "rows": [["상자"], ["글"]]}]  # 열 1개는 뺀다
    recs = _records(table)
    sub = [r for r in recs if r["source"] != "표"]
    assert len(sub) == 1 and sub[0]["source"] == "r2c2 표1" and sub[0]["values"] == {"학번": "1001", "이름": "민수"}


def test_big_table_chunks_repeat_header():
    """큰 표를 줄 단위로 나눈 청크는 조각마다 머리 행(열 이름)으로 시작한다."""
    rows = [["번호", "내용"]] + [[str(i), "가나다라마바사" * 3] for i in range(40)]
    structure = {"blocks": [_block(1)]}
    chunks = build_chunks(build_units(structure, {"p1-b001": {"status": "done", "table": _table(rows)}}, True), 300, 50)
    assert len(chunks) > 1 and all(c["text"].startswith("번호\t내용\n") for c in chunks)
    assert all(c["char_count"] <= 300 for c in chunks)
    body = [line for c in chunks for line in c["text"].split("\n")[1:]]
    assert body == ["\t".join(r) for r in rows[1:]]  # 줄이 빠지거나 겹치지 않는다


# ---------------- 저장 (파일 + DB) · API ----------------


def test_records_saved_to_file_and_db(tmp_path, run_doc, settings):
    _, file_id, st, _ = run_doc(samples.make_digital_pdf(tmp_path / "d.pdf", pages=1), "pdf", FakeEngines())
    saved = read_json(st.table_rows_json)
    rows = db.get_table_rows(settings.DB_PATH, file_id)
    assert saved["count"] == len(rows)
    assert [r["data"] for r in rows] == [r["values"] for r in saved["records"]]


def test_save_replace_and_delete(settings):
    db.init_db(settings.DB_PATH)
    file_id = db.insert_uploaded_file(settings.DB_PATH, "doc-1", "a.pdf", "/x/a.pdf", "pdf")
    rec = {"record_index": 1, "block_id": "p1-b001", "page": 1, "source": "표", "row": 1, "title": None,
           "columns": ["구분", "값"], "values": {"구분": "MBC", "값": "26.2"}, "failed_cells": 0, "text": "MBC — 값: 26.2"}
    db.save_table_rows(settings.DB_PATH, file_id, [rec, {**rec, "record_index": 2}])
    db.save_table_rows(settings.DB_PATH, file_id, [rec])  # 다시 저장하면 통째로 바뀐다
    got = db.get_table_rows(settings.DB_PATH, file_id)
    assert len(got) == 1 and got[0]["data"] == {"구분": "MBC", "값": "26.2"} and got[0]["columns"] == ["구분", "값"]
    assert db.delete_document(settings.DB_PATH, "doc-1")
    assert db.get_table_rows(settings.DB_PATH, file_id) == []


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, "tests.fakes:make_fake_engines")) as c:
        _wait_ready(c)
        yield c


def test_table_rows_api(client, tmp_path):
    doc = _upload(client, samples.make_fake_page(tmp_path / "p.png"))
    assert _wait(client, doc["doc_id"])["status"] == "done"
    data = client.get(f"/api/documents/{doc['doc_id']}/table-rows").json()
    assert data["doc_id"] == doc["doc_id"] and data["count"] == len(data["records"])
    for r in data["records"]:
        assert set(r) >= {"block_id", "page", "columns", "values", "text"}


def test_failed_file_table_rows_409(client, tmp_path):
    doc = _upload(client, samples.make_corrupted_pdf(tmp_path / "bad.pdf"), "application/pdf")
    assert _wait(client, doc["doc_id"])["status"] == "failed"
    assert client.get(f"/api/documents/{doc['doc_id']}/table-rows").status_code == 409


def test_full_width_first_row_is_title():
    """실제 사례(SQLD 4쪽 "변경 전" 표): 맨 윗줄이 표 전체 폭 칸 하나면 제목으로 보고, 다음 줄을 열 이름으로 쓴다."""
    cells = [{"row": 0, "col": 0, "text": "변경 전", "status": "done", "colspan": 2},
             {"row": 1, "col": 0, "text": "주요항목", "status": "done"}, {"row": 1, "col": 1, "text": "세부항목", "status": "done"},
             {"row": 2, "col": 0, "text": "SQL기본", "status": "done", "rowspan": 2},
             {"row": 2, "col": 1, "text": "DDL", "status": "done"}, {"row": 3, "col": 1, "text": "DML", "status": "done"}]
    recs = _records({"n_rows": 4, "n_cols": 2, "cells": cells})
    assert [r["text"] for r in recs] == ["[변경 전] SQL기본 — 세부항목: DDL", "[변경 전] SQL기본 — 세부항목: DML"]
    assert recs[0]["title"] == "변경 전" and recs[0]["row"] == 2
