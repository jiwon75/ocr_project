"""
[LLM 도우미 테스트] Ollama 없이 가짜 chat 함수로 요약·교정 제안·적용을 확인한다.
- 제안 검사(엉뚱한 단어, 숫자 자릿수 변경 거르기)
- 긴 문서 나눠 보내기(청크)
- [규칙 2] 수락한 제안은 edited_text(블록/표 칸)에만 저장되고 원본은 그대로
- Ollama 가 꺼져 있어도 API 가 안내 문장만 돌려주고 다른 기능은 그대로
"""
import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.assist import core, jobs, ollama
from app.main import create_app
from app.pipeline import runner
from app.pipeline.merge import load_results, merge_document
from app.pipeline.storage import read_json, write_json
from tests import samples
from tests.fakes import FakeEngines
from tests.test_runtime import _upload, _wait, _wait_ready

UNITS = {u["id"]: u for u in [
    {"id": "a", "block_id": "p1-b001", "text": "짧뽕 곱빼기"},
    {"id": "b", "block_id": "p1-b002", "text": "1DD"},
    {"id": "c", "block_id": "p1-b003", "text": "가걱은 8,000원"},
]}


@pytest.mark.parametrize("item, ok", [
    ({"id": "a", "wrong": "짧뽕", "right": "짬뽕"}, True),  # 받침 하나 다른 한글
    ({"id": "b", "wrong": "1DD", "right": "100"}, True),  # 숫자 자리의 D → 0
    ({"id": "c", "wrong": "가걱", "right": "가격"}, True),
    ({"id": "a", "wrong": "짧뽕", "right": "떡볶이"}, False),  # 전혀 다른 단어
    ({"id": "b", "wrong": "1DD", "right": "1D"}, False),  # 자릿수가 바뀜
    ({"id": "c", "wrong": "8,000", "right": "80,00"}, False),  # 쉼표 위치가 바뀜
    ({"id": "a", "wrong": "없는글자", "right": "없는 글자"}, False),  # 원문에 없음
    ({"id": "z", "wrong": "짧뽕", "right": "짬뽕"}, False),  # 없는 조각
    ({"id": "a", "wrong": "짧뽕", "right": "짧뽕"}, False),  # 바뀐 것 없음
])
def test_validate_suggestion(item, ok):
    assert (core.validate_suggestion(item, UNITS, 0.6) is None) == ok


# 위 UNITS 는 다른 테스트(제안 순서·규칙 제안)도 같이 써서, 숫자 테스트용 조각은 따로 둔다
YEAR_UNITS = {"y": {"id": "y", "block_id": "p1-b001", "text": "2025년 141만 명, 2O26년 계획"}}


@pytest.mark.parametrize("wrong, right, ok", [
    # [규칙 2] 이미 숫자인 글자를 다른 숫자로 바꾸면 내용 추측이다 (실제 LLM 이 "문맥상 2023년" 이라며 낸 제안)
    ("2025년", "2023년", False),
    ("2O26년", "2026년", True),  # 숫자 자리의 영문자 O → 0 은 그대로 허용
])
def test_validate_suggestion_keeps_real_digits(wrong, right, ok):
    item = {"id": "y", "wrong": wrong, "right": right}
    assert (core.validate_suggestion(item, YEAR_UNITS, 0.6) is None) == ok


@pytest.mark.parametrize("text, expected", [
    ("미국나스닥1DD+15%", [("1DD", "100")]),
    ("가격 5OO원, 1O5번", [("5OO", "500"), ("1O5", "105")]),
    ("3D 프린터 10G 요금 B2B", []),  # 숫자 뒤 영문자 하나·영어 단어는 건드리지 않는다
    ("DO8 2026년", []),  # 숫자로 시작하지 않음
])
def test_rule_suggestions(text, expected):
    out = core.rule_suggestions([{"id": "a", "block_id": "p1-b001", "text": text}])
    assert [(s["wrong"], s["right"]) for s in out] == expected


def test_chunk_texts_keeps_order_and_limit():
    chunks = core.chunk_texts(["a" * 40, "b" * 40, "c" * 40, "d" * 200], 100)
    assert chunks == [["a" * 40, "b" * 40], ["c" * 40], ["d" * 200]]


def test_summarize_short_and_long():
    calls = []

    def chat(system, user, json_mode=False):
        calls.append(user)
        return f"요약{len(calls)}"

    assert core.summarize(chat, "짧은 글", 100) == {"summary": "요약1", "chunks": 1}
    calls.clear()
    long_text = "\n\n".join(f"문단{i} " + "가" * 60 for i in range(5))
    out = core.summarize(chat, long_text, 100)
    assert out["chunks"] == 5 and len(calls) == 6  # 부분 요약 5번 + 합치기 1번
    assert out["summary"] == "요약6"


def test_suggest_corrections_chunks_and_filters():
    units = list(UNITS.values()) + [{"id": "n", "block_id": "p1-b009", "text": "12,500"}]
    seen_chunks = []

    def chat(system, user, json_mode=False):
        assert json_mode
        seen_chunks.append(user)
        ids = [json.loads(line)["id"] for line in user.splitlines()]
        out = []
        if "a" in ids:
            out += [{"id": "a", "wrong": "짧뽕", "right": "떡볶이", "reason": "엉뚱함"},  # 버려져도 아래 올바른 제안은 남는다
                    {"id": "a", "wrong": "짧뽕", "right": "짬뽕", "reason": "음식 이름"},
                    {"id": "b", "wrong": "1DD", "right": "1OO", "reason": "규칙 제안과 같은 곳 → 버림"}]
        if "c" in ids:
            out.append({"id": "c", "wrong": "가걱", "right": "가격", "reason": "받침"})
        return "설명 문장 " + json.dumps({"corrections": out}, ensure_ascii=False)  # JSON 앞에 군말이 붙어도 읽는다

    out = core.suggest_corrections(chat, units, 40, 0.6)
    assert out["chunks"] == len(seen_chunks) >= 2  # 작은 청크 크기 → 나눠서 보냄
    assert not any('"n"' in c for c in seen_chunks)  # 숫자·기호뿐인 칸은 LLM 에 보내지 않는다
    # 규칙 제안(1DD → 100)이 먼저, 그다음 LLM 제안 순서
    assert [(s["id"], s["after"]) for s in out["suggestions"]] == [("b", "100"), ("a", "짬뽕 곱빼기"), ("c", "가격은 8,000원")]
    assert out["rejected"] == 1  # 짧뽕 → 떡볶이


def test_suggest_corrections_bad_json_is_empty():
    out = core.suggest_corrections(lambda *a, **k: "모르겠어요", list(UNITS.values()), 1000, 0.6)
    assert [s["wrong"] for s in out["suggestions"]] == ["1DD"] and out["rejected"] == 0  # 규칙 제안만 남는다


# ---------------- 실제 문서 결과에 적용 ----------------


def _fake_corrections(storage, suggestions):
    data = {"state": "done", "suggestions": [{"sid": i + 1, "applied": False, "reason": "", **s} for i, s in enumerate(suggestions)]}
    write_json(storage.assist_json("corrections"), data)


def test_collect_units_and_apply_keeps_original(tmp_path, run_doc, settings):
    _, _, st, job = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    structure = read_json(st.structure_json)
    units = core.collect_units(structure, load_results(st, structure))
    by_id = {u["id"]: u for u in units}
    assert by_id["p1-b002"]["text"] == "첫 번째 문단입니다."
    assert by_id["p1-b003"]["text"] == "흐릿한 글자"  # 신뢰도 미달 블록도 원본으로 제안 대상
    cell = next(u for u in units if ":r" in u["id"])

    _fake_corrections(st, [
        {"id": "p1-b002", "block_id": "p1-b002", "wrong": "문단", "right": "문장"},
        {"id": cell["id"], "block_id": cell["block_id"], "wrong": cell["text"], "right": cell["text"] + "!"},
        {"id": "p1-b002", "block_id": "p1-b002", "wrong": "없는", "right": "있는"},  # 지금 글자에 없음 → 건너뜀
    ])
    out = runner.apply_corrections(settings, job, [1, 2, 3])
    assert out["applied"] == [1, 2] and out["skipped"] == [3]

    r = read_json(st.block_result("p1-b002"))
    assert r["edited_text"] == "첫 번째 문장입니다." and r["text"] == "첫 번째 문단입니다."  # [규칙 2] 원본 유지
    table = read_json(st.block_result(cell["block_id"]))
    edited_cell = next(c for c in table["table"]["cells"] if c.get("edited_text"))
    assert edited_cell["edited_text"] == cell["text"] + "!" and edited_cell["raw_text"]
    txt = st.output("txt").read_text(encoding="utf-8")
    assert "첫 번째 문장입니다." in txt and cell["text"] + "!" in txt  # 다시 합쳐짐 (표는 탭 구분 그대로)

    # 이미 적용한 제안은 다시 적용하지 않는다
    assert runner.apply_corrections(settings, job, [1])["applied"] == []
    # "원래대로" 는 표 칸 수정도 되돌린다
    runner.apply_edit(settings, {**job, "block_id": cell["block_id"]}, None)
    table = read_json(st.block_result(cell["block_id"]))
    assert not any("edited_text" in c for c in table["table"]["cells"])


def test_document_text_drops_markers(tmp_path, run_doc):
    _, _, st, _ = run_doc(samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    structure = read_json(st.structure_json)
    results = load_results(st, structure)
    assert "[추출 실패" in merge_document(structure, results, "txt")
    text = core.document_text(structure, results)
    assert "[추출 실패" not in text and "[이미지" not in text and "첫 번째 문단입니다." in text


# ---------------- API ----------------


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, "tests.fakes:make_fake_engines")) as c:
        _wait_ready(c)
        yield c


def test_api_without_ollama(client, settings, tmp_path):
    settings.OLLAMA_URL = "http://127.0.0.1:9"  # 아무것도 없는 주소
    info = client.get("/api/assist/status").json()
    assert info["reachable"] is False and "Ollama" in info["message"]
    doc = _upload(client, samples.make_fake_page(tmp_path / "p.png"))
    _wait(client, doc["doc_id"])
    r = client.post(f"/api/documents/{doc['doc_id']}/assist/summary")
    assert r.status_code == 409 and "Ollama" in r.json()["detail"]
    assert client.get(f"/api/documents/{doc['doc_id']}/result").status_code == 200  # OCR 결과는 그대로


def test_api_summary_and_corrections_flow(client, settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ollama, "status", lambda s: {"reachable": True, "model_available": True, "message": None})

    def fake_chat(s, system, user, json_mode=False):
        if json_mode:
            return json.dumps({"corrections": [{"id": "p1-b002", "wrong": "문단", "right": "문장", "reason": "테스트"}]})
        return "가짜 요약입니다."

    monkeypatch.setattr(ollama, "chat", fake_chat)
    doc = _upload(client, samples.make_fake_page(tmp_path / "p.png"))
    _wait(client, doc["doc_id"])
    base = f"/api/documents/{doc['doc_id']}/assist"
    assert client.post(f"{base}/summary").status_code == 202
    assert client.post(f"{base}/corrections").status_code == 202
    assert client.post(f"{base}/nope").status_code == 404

    deadline = time.time() + 10
    while time.time() < deadline:
        data = client.get(base).json()
        if all(data[k] and data[k]["state"] != "running" for k in jobs.KINDS):
            break
        time.sleep(0.05)
    assert data["summary"]["state"] == "done" and data["summary"]["summary"] == "가짜 요약입니다."
    sugg = data["corrections"]["suggestions"]
    assert [(s["block_id"], s["after"]) for s in sugg] == [("p1-b002", "첫 번째 문장입니다.")]

    r = client.post(f"{base}/corrections/apply", json={"sids": [sugg[0]["sid"]]})
    assert r.status_code == 200 and r.json()["applied"] == [1]
    assert r.json()["corrections"]["suggestions"][0]["applied"] is True
    assert "첫 번째 문장입니다." in client.get(f"/api/documents/{doc['doc_id']}/result").text
    assert client.post(f"{base}/corrections/apply", json={"sids": []}).status_code == 422


# ---- 비전 모델 나누기 (OLLAMA_VISION_MODEL) ----

def test_vision_model_falls_back_to_main_model(settings):
    assert ollama.vision_model(settings.model_copy(update={"OLLAMA_VISION_MODEL": ""})) == settings.OLLAMA_MODEL
    split = settings.model_copy(update={"OLLAMA_VISION_MODEL": " qwen3-vl:4b "})
    assert ollama.vision_model(split) == "qwen3-vl:4b"
    assert jobs.model_for(split, "ocr") == "qwen3-vl:4b"
    assert jobs.model_for(split, "summary") == jobs.model_for(split, "corrections") == split.OLLAMA_MODEL


def test_chat_uses_main_model_and_chat_image_uses_vision_model(settings, monkeypatch):
    split = settings.model_copy(update={"OLLAMA_MODEL": "text-model", "OLLAMA_VISION_MODEL": "vision-model"})
    sent = []
    monkeypatch.setattr(ollama, "_request", lambda url, body, timeout: sent.append(body["model"]) or {"message": {"content": "ok"}})
    ollama.chat(split, "s", "u")
    ollama.chat_image(split, "s", "u", b"img")
    assert sent == ["text-model", "vision-model"]


def test_status_reports_vision_model_separately(settings, monkeypatch):
    split = settings.model_copy(update={"LLM_ENABLED": True, "OLLAMA_MODEL": "text-model", "OLLAMA_VISION_MODEL": "vision-model"})
    monkeypatch.setattr(ollama, "_request", lambda url, body, timeout: {"models": [{"name": "text-model:latest"}]})
    info = ollama.status(split)
    assert info["model_available"] is True and info["message"] is None
    assert info["vision_model"] == "vision-model" and info["vision_model_available"] is False
    assert "ollama pull vision-model" in info["vision_message"]


def test_api_ocr_needs_vision_model_but_summary_does_not(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ollama, "status", lambda s: {"reachable": True, "model_available": True, "message": None,
                                                     "vision_model_available": False, "vision_message": "비전 모델 없음"})
    monkeypatch.setattr(ollama, "chat", lambda s, system, user, json_mode=False: "가짜 요약입니다.")
    doc = _upload(client, samples.make_fake_page(tmp_path / "p.png"))
    _wait(client, doc["doc_id"])
    base = f"/api/documents/{doc['doc_id']}/assist"
    r = client.post(f"{base}/ocr")
    assert r.status_code == 409 and r.json()["detail"] == "비전 모델 없음"
    assert client.post(f"{base}/summary").status_code == 202


def test_api_models_shows_effective_models(client, settings, monkeypatch):
    monkeypatch.setattr(ollama, "status", lambda s: {
        "enabled": True, "reachable": True, "model": "text-model", "model_available": True,
        "vision_model": "vision-model", "vision_model_available": False, "message": None})
    data = client.get("/api/models").json()
    assert [m["key"] for m in data["ocr"]] == ["LAYOUT_MODEL", "TEXT_DET_MODEL", "TEXT_REC_MODEL_KO",
                                               "TEXT_REC_MODEL_EN", "TABLE_MODEL"]
    assert data["ocr"][1]["model"] == settings.TEXT_DET_MODEL
    assert data["judge"] == {"confidence_threshold": settings.OCR_CONFIDENCE_THRESHOLD,
                             "confidence_agg": settings.OCR_CONFIDENCE_AGG}
    text, vision = data["llm"]["items"]
    assert (text["model"], text["available"]) == ("text-model", True)
    assert (vision["model"], vision["available"], vision["shared"]) == ("vision-model", False, False)


@pytest.mark.parametrize("block, skip_on, skipped", [
    ({"type": "text", "source": "text-layer"}, True, True),    # 디지털 PDF 글자 → 이미 정확해서 뺌
    ({"type": "table", "source": "text-layer"}, True, True),
    ({"type": "image", "source": "text-layer"}, True, False),  # 디지털 PDF 안의 그림은 OCR 로 읽으므로 보냄
    ({"type": "text", "source": "ocr"}, True, False),          # 스캔 블록은 보냄
    ({"type": "text", "source": "text-layer"}, False, False),  # 설정을 끄면 예전처럼 모두 보냄
])
def test_ai_ocr_skips_text_layer_blocks(settings, block, skip_on, skipped):
    s = settings.model_copy(update={"AI_OCR_SKIP_TEXT_LAYER": skip_on})
    assert jobs._skip_text_layer(s, block) is skipped


def test_shrink_image_keeps_small_and_shrinks_large():
    import io

    from PIL import Image

    def png(w, h):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), "white").save(buf, format="PNG")
        return buf.getvalue()

    small = png(800, 600)
    assert ollama.shrink_image(small, 1600) is small            # 작으면 그대로
    big = ollama.shrink_image(png(3000, 4000), 1600)
    assert Image.open(io.BytesIO(big)).size == (1200, 1600)      # 긴 변 1600, 비율 유지
    assert ollama.shrink_image(png(3000, 4000), 0) != big          # 0 이면 줄이지 않음


def test_chat_image_sends_shrunk_image_and_bigger_context(settings, monkeypatch):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (3000, 2000), "white").save(buf, format="PNG")
    sent = {}
    monkeypatch.setattr(ollama, "_request", lambda url, body, timeout: sent.update(body) or {"message": {"content": "ok"}})
    ollama.chat_image(settings.model_copy(update={"AI_OCR_MAX_IMAGE_SIDE": 1500, "AI_OCR_NUM_CTX": 8192}), "s", "u", buf.getvalue())
    img = Image.open(io.BytesIO(base64.b64decode(sent["messages"][1]["images"][0])))
    assert img.size == (1500, 1000) and sent["options"]["num_ctx"] == 8192


# ---------------- AI OCR 전처리: 글자 많은 그림을 조각으로 나눠 읽기 ----------------


def _infographic(tmp_path):
    """세로 2칸 × 칸마다 줄 8개 + 위쪽 제목 줄. 줄 위치는 블록 그림 좌표."""
    from PIL import Image as PILImage

    path = tmp_path / "info.png"
    PILImage.new("RGB", (600, 500), "white").save(path)
    lines = [{"text": "제목", "box": [200, 10, 400, 30], "confidence": 0.99}]
    for col, x in enumerate((20, 340)):
        lines += [{"text": f"칸{col + 1}-{i}", "box": [x, 60 + i * 50, x + 240, 80 + i * 50], "confidence": 0.99}
                  for i in range(8)]
    return path, lines


def test_split_image_regions_by_column(tmp_path):
    from app.pipeline.processors.image import split_image_regions

    path, lines = _infographic(tmp_path)
    regions = split_image_regions(lines, 600, 500, max_lines=10)
    assert len(regions) == 3  # 제목 띠, 왼쪽 칸, 오른쪽 칸 (읽기 순서)
    assert regions[0][3] < 60 and regions[1][2] < regions[2][0] + 30  # 위→아래, 왼→오른쪽 (경계는 조금 겹침)
    assert split_image_regions(lines[:5], 600, 500, max_lines=10) == [[0.0, 0.0, 600.0, 500.0]]  # 줄이 적으면 통째로


def test_ai_ocr_reads_big_image_piece_by_piece(settings, tmp_path, monkeypatch):
    """
    실제 사례(보도자료 인포그래픽, 줄 81개): 그림 전체를 한 번에 보내면 작은 글씨가 뭉개지고 중간을 빼먹었다.
    조각마다 읽고 우리가 자른 순서대로 이어 붙인다. 조각 이미지는 원본보다 작다.
    """
    from PIL import Image as PILImage

    from app.assist import jobs

    path, lines = _infographic(tmp_path)
    sizes, calls = [], []

    def fake_chat_image(s, system, user, image):
        sizes.append(PILImage.open(io.BytesIO(image)).size)
        calls.append(user)
        return f"조각{len(calls)}"

    monkeypatch.setattr(ollama, "chat_image", fake_chat_image)
    settings.AI_OCR_SPLIT_MAX_LINES = 10
    block = {"block_id": "p1-b001", "type": "image"}
    assert jobs._recognize(settings, "읽어 주세요.", path, block, {"lines": lines}) == "조각1\n조각2\n조각3"
    assert all(w < 600 or h < 500 for w, h in sizes) and "3조각 중 1번째" in calls[0]

    # 끄거나, 표·글 블록이거나, 줄이 적으면 지금처럼 통째로 한 번
    calls.clear()
    settings.AI_OCR_SPLIT_IMAGES = False
    assert jobs._recognize(settings, "읽어 주세요.", path, block, {"lines": lines}) == "조각1" and len(calls) == 1
    settings.AI_OCR_SPLIT_IMAGES = True
    calls.clear()
    jobs._recognize(settings, "읽어 주세요.", path, {**block, "type": "table"}, {"lines": lines})
    assert len(calls) == 1
    calls.clear()
    jobs._recognize(settings, "읽어 주세요.", path, {**block, "label": "chart"}, {"lines": lines})
    assert len(calls) == 1  # 그래프는 자르면 눈금·값·이름이 흩어지므로 통째로
