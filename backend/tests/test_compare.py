"""
[게시판 두 문서 비교 테스트] 줄 단위 비교(같음·바뀜·삭제·추가), 바뀐 줄 안의 글자 표시, 공백 무시, API 오류 처리를 확인한다.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline.compare import compare_texts
from tests.test_board import _add
from tests.test_runtime import _wait_ready


def _types(result):
    return [r["type"] for r in result["rows"]]


def test_identical_texts():
    r = compare_texts("가\n나\n다", "가\n나\n다")
    assert _types(r) == ["equal"] * 3
    assert r["stats"]["identical"] and r["stats"]["similarity"] == 1.0


def test_change_delete_insert():
    a = "제목\n매출 1,200원\n지울 줄\n끝"
    b = "제목\n매출 1,300원\n끝\n새 줄"
    r = compare_texts(a, b)
    assert _types(r) == ["equal", "change", "delete", "equal", "insert"]
    change = r["rows"][1]
    # 바뀐 글자만 표시하고 나머지는 같음으로 둔다
    assert ["del", "2"] in change["a"]["segs"] and ["ins", "3"] in change["b"]["segs"]
    assert "".join(t for _, t in change["a"]["segs"]) == "매출 1,200원"
    assert "".join(t for _, t in change["b"]["segs"]) == "매출 1,300원"
    assert r["rows"][2]["b"] is None and r["rows"][4]["a"] is None
    assert r["rows"][4]["b"]["no"] == 4  # 줄 번호는 1부터
    s = r["stats"]
    assert (s["equal"], s["change"], s["delete"], s["insert"]) == (2, 1, 1, 1)
    assert not s["identical"] and 0 < s["similarity"] < 1


def test_very_different_lines_become_delete_and_insert():
    r = compare_texts("가나다라마바사", "XYZ 123 ABC")
    assert _types(r) == ["delete", "insert"]


def test_ignore_space():
    a, b = "합계 금액\n끝", "합계금액\n끝"
    assert _types(compare_texts(a, b)) == ["change", "equal"]
    r = compare_texts(a, b, ignore_space=True)
    assert _types(r) == ["equal", "equal"] and r["stats"]["identical"]
    # 화면에는 원래 줄을 그대로 보여 주고, 공백 차이는 글자 조각으로 남긴다
    assert r["rows"][0]["a"]["text"] == "합계 금액" and ["del", " "] in r["rows"][0]["a"]["segs"]


def test_empty_and_crlf():
    assert compare_texts("", "")["stats"]["identical"]
    r = compare_texts("", "한 줄")
    assert _types(r) == ["insert"] and r["stats"]["similarity"] == 0
    assert compare_texts("가\r\n나", "가\n나")["stats"]["identical"]


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, "tests.fakes:make_fake_engines")) as c:
        _wait_ready(c)
        yield c


def test_compare_api(client, settings):
    a = _add(settings, "원본.pdf", "2026-11-01T09:00:00", "제목\n금액 100")
    b = _add(settings, "수정본.pdf", "2026-11-02T09:00:00", "제목\n금액 200")
    r = client.get("/api/documents/compare", params={"a": a, "b": b})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["a"]["file_name"] == "원본.pdf" and body["b"]["file_name"] == "수정본.pdf"
    assert "extracted_text" not in body["a"]
    assert [row["type"] for row in body["rows"]] == ["equal", "change"]
    assert body["ignore_space"] is False


def test_compare_api_errors(client, settings):
    a = _add(settings, "원본.pdf", "2026-11-01T09:00:00")
    not_converted = _add(settings, "변환전.pdf", "2026-11-01T09:00:00", converted=False)
    assert client.get("/api/documents/compare", params={"a": a, "b": a}).status_code == 400
    assert client.get("/api/documents/compare", params={"a": a, "b": not_converted}).status_code == 404
    assert client.get("/api/documents/compare", params={"a": a, "b": "../x"}).status_code == 404
    assert client.get("/api/documents/compare", params={"a": a}).status_code == 422
