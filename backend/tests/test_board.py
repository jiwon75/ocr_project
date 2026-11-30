"""
[변환 결과 게시판 테스트] 목록(파일명 LIKE, 업로드 날짜 기간, 페이지)과 상세보기 API 를 확인한다.
DB 에 행을 직접 넣고 업로드 시각을 바꿔서, 날짜 검색을 실제 시계와 상관없이 시험한다.
"""
import sqlite3
import uuid

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import create_app
from tests import samples
from tests.test_runtime import _upload, _wait, _wait_ready


def _add(settings, file_name, uploaded_at, text="변환 결과", converted=True):
    doc_id = str(uuid.uuid4())
    file_id = db.insert_uploaded_file(settings.DB_PATH, doc_id, file_name, f"/x/{doc_id}", "png")
    if converted:
        db.save_extracted_text(settings.DB_PATH, file_id, file_name, text)
    with sqlite3.connect(settings.DB_PATH) as conn:
        conn.execute("UPDATE uploaded_files SET created_at = ? WHERE id = ?", (uploaded_at, file_id))
    return doc_id


@pytest.fixture
def board(settings):
    _add(settings, "보고서_2026.pdf", "2026-11-01T09:00:00", "첫 보고서 내용")
    _add(settings, "회의록.hwp", "2026-11-15T10:00:00")
    _add(settings, "주간보고서.png", "2026-11-27T23:59:59")
    _add(settings, "100%_완료.jpg", "2026-11-20T08:00:00")
    _add(settings, "100x완료.jpg", "2026-11-21T08:00:00")
    _add(settings, "변환전_보고서.pdf", "2026-11-22T08:00:00", converted=False)  # 결과 없음 → 목록에 안 나온다
    return settings


@pytest.fixture
def client(board):
    with TestClient(create_app(board, "tests.fakes:make_fake_engines")) as c:
        _wait_ready(c)
        yield c


def _names(client, **params):
    r = client.get("/api/documents", params=params)
    assert r.status_code == 200, r.text
    return [i["file_name"] for i in r.json()["items"]]


def test_list_only_converted_newest_first(client):
    body = client.get("/api/documents").json()
    assert body["total"] == 5
    assert [i["file_name"] for i in body["items"]] == ["주간보고서.png", "100x완료.jpg", "100%_완료.jpg", "회의록.hwp", "보고서_2026.pdf"]
    first = body["items"][-1]
    assert first["preview"] == "첫 보고서 내용" and first["text_length"] == len("첫 보고서 내용") and first["converted_at"]


def test_file_name_like_partial_match(client):
    assert _names(client, file_name="보고서") == ["주간보고서.png", "보고서_2026.pdf"]
    assert _names(client, file_name="  .HWP ") == ["회의록.hwp"]  # 앞뒤 공백 무시, 영문 대소문자 무시
    assert _names(client, file_name="없는이름") == []


def test_file_name_like_special_chars_are_literal(client):
    """% 와 _ 는 LIKE 의 와일드카드지만, 사용자가 입력한 글자는 그대로 찾아야 한다."""
    assert _names(client, file_name="100%") == ["100%_완료.jpg"]
    assert _names(client, file_name="0_") == []  # '_' 가 아무 글자 하나로 해석되면 100x완료 도 걸렸을 것
    assert _names(client, file_name="'; DROP TABLE uploaded_files; --") == []
    assert client.get("/api/documents").json()["total"] == 5


def test_date_range_inclusive(client):
    assert _names(client, date_from="2026-11-15", date_to="2026-11-20") == ["100%_완료.jpg", "회의록.hwp"]
    assert _names(client, date_from="2026-11-27") == ["주간보고서.png"]  # 그날 23:59:59 도 포함
    assert _names(client, date_to="2026-11-01") == ["보고서_2026.pdf"]
    assert _names(client, file_name="보고서", date_from="2026-11-02") == ["주간보고서.png"]


def test_bad_dates(client):
    assert client.get("/api/documents", params={"date_from": "2026-13-01"}).status_code == 422
    r = client.get("/api/documents", params={"date_from": "2026-11-20", "date_to": "2026-11-01"})
    assert r.status_code == 400 and "시작 날짜" in r.json()["detail"]


def test_paging(client):
    body = client.get("/api/documents", params={"page": 2, "size": 2}).json()
    assert body["total"] == 5 and body["page"] == 2 and [i["file_name"] for i in body["items"]] == ["100%_완료.jpg", "회의록.hwp"]
    assert client.get("/api/documents", params={"size": 0}).status_code == 422


def test_detail_text_from_db(client, settings, tmp_path):
    doc = _upload(client, samples.make_fake_page(tmp_path / "board.png"))
    assert _wait(client, doc["doc_id"])["status"] == "done"
    r = client.get(f"/api/documents/{doc['doc_id']}/text")
    assert r.status_code == 200
    body = r.json()
    assert body["file_name"] == "board.png" and body["uploaded_at"] and body["converted_at"]
    assert body["extracted_text"] == db.get_extracted_texts(settings.DB_PATH, doc["file_id"])[0]["extracted_text"]
    assert _names(client, file_name="board") == ["board.png"]


def test_detail_404(client):
    assert client.get(f"/api/documents/{uuid.uuid4()}/text").status_code == 404
    assert client.get("/api/documents/not-a-uuid/text").status_code == 404


# ---- 삭제 (게시판 상세 화면 [삭제]) ----

def test_delete_removes_db_rows_and_files(client, settings, tmp_path):
    from app.pipeline.storage import DocStorage

    doc = _upload(client, samples.make_fake_page(tmp_path / "지울문서.png"))
    _wait(client, doc["doc_id"])
    doc_id = doc["doc_id"]
    root = DocStorage(settings.STORAGE_DIR, doc_id).root
    assert root.exists() and client.get(f"/api/documents/{doc_id}/text").status_code == 200

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert not root.exists()                                                   # 저장 폴더 전체 삭제
    assert client.get(f"/api/documents/{doc_id}/text").status_code == 404     # 상세 없음
    assert doc_id not in [i["doc_id"] for i in client.get("/api/documents?size=100").json()["items"]]  # 목록에서 사라짐
    with sqlite3.connect(settings.DB_PATH) as conn:                            # DB 세 테이블 모두 비었는지
        assert conn.execute("SELECT COUNT(*) FROM uploaded_files WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM extracted_texts e LEFT JOIN uploaded_files u ON u.id = e.file_id"
                            " WHERE u.id IS NULL").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM text_chunks c LEFT JOIN uploaded_files u ON u.id = c.file_id"
                            " WHERE u.id IS NULL").fetchone()[0] == 0
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404     # 두 번 지우면 404


def test_delete_other_documents_untouched(client):
    before = client.get("/api/documents?size=100").json()["total"]
    assert client.delete("/api/documents/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.delete("/api/documents/../../etc").status_code in (404, 405)   # 이상한 id 는 거절
    assert client.get("/api/documents?size=100").json()["total"] == before


def test_delete_refused_while_busy(client, tmp_path, monkeypatch):
    from app.assist import jobs

    doc = _upload(client, samples.make_fake_page(tmp_path / "p.png"))
    _wait(client, doc["doc_id"])
    monkeypatch.setattr(client.app.state.pool, "is_busy", lambda d: d == doc["doc_id"])
    r = client.delete(f"/api/documents/{doc['doc_id']}")
    assert r.status_code == 409 and "변환 중" in r.json()["detail"]
    monkeypatch.setattr(client.app.state.pool, "is_busy", lambda d: False)
    monkeypatch.setattr(jobs, "is_running", lambda d, k: k == "ocr")
    r = client.delete(f"/api/documents/{doc['doc_id']}")
    assert r.status_code == 409 and "AI 도우미" in r.json()["detail"]
    assert client.get(f"/api/documents/{doc['doc_id']}/text").status_code == 200  # 거절됐으니 그대로 남음


def test_delete_many_with_skips(client, settings, tmp_path, monkeypatch):
    docs = [_upload(client, samples.make_fake_page(tmp_path / f"묶음{i}.png")) for i in range(3)]
    for d in docs:
        _wait(client, d["doc_id"])
    ids = [d["doc_id"] for d in docs]
    busy = ids[2]
    monkeypatch.setattr(client.app.state.pool, "is_busy", lambda d: d == busy)   # 세 번째는 변환 중인 것처럼
    missing = str(uuid.uuid4())
    r = client.post("/api/documents/delete", json={"doc_ids": [ids[0], ids[1], ids[0], busy, missing, "not-a-uuid"]})
    assert r.status_code == 200
    body = r.json()
    assert body["deleted"] == [ids[0], ids[1]]                          # 같은 id 두 번 → 한 번만
    assert [s["doc_id"] for s in body["skipped"]] == [busy] and "변환 중" in body["skipped"][0]["reason"]
    assert body["not_found"] == [missing, "not-a-uuid"]
    left = [i["doc_id"] for i in client.get("/api/documents?size=100").json()["items"]]
    assert ids[0] not in left and ids[1] not in left and busy in left  # 건너뛴 문서는 남음


def test_delete_many_validates_body(client):
    assert client.post("/api/documents/delete", json={"doc_ids": []}).status_code == 422          # 빈 목록
    assert client.post("/api/documents/delete", json={"doc_ids": ["x"] * 101}).status_code == 422  # 100개 초과
