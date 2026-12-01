"""
[이 파일이 하는 일]
요약·교정 제안을 백그라운드 스레드에서 실행하고, 결과를 storage/{doc_id}/assist/*.json 에 저장한다.
사용자가 고른 교정 제안을 블록 결과에 적용하고 결과를 다시 합친다.

[왜 이렇게 나눴는지]
- LLM 답변은 수십 초~몇 분 걸린다. API 요청 안에서 기다리면 브라우저가 멈춘 것처럼 보이므로,
  "시작" 요청은 바로 돌려주고 화면이 상태(state)를 몇 초마다 확인하게 한다 (OCR 처리와 같은 방식).
- OCR 워커 프로세스가 아니라 API 서버 안의 스레드에서 돌린다. 실제 계산은 Ollama 프로그램이 하고,
  여기서는 HTTP 로 기다리기만 하므로 무거운 모델을 따로 불러올 필요가 없다. OCR 시간 제한과도 섞이지 않는다.
- 서버가 꺼지면 실행 중이던 작업은 사라진다. 그래서 "실행 중" 기록이 있어도 실제 스레드가 없으면 중단됨으로 본다.

assist/{kind}.json 모양
  {"state": "running"|"done"|"failed", "model", "started_at", "finished_at", "error", ...결과}
  summary     → "summary", "chunks"
  corrections → "suggestions", "rejected", "chunks"
"""
import io
import threading

from PIL import Image

from app.assist import core, ollama
from app.logger import log_ctx, logger
from app.pipeline.merge import load_results, table_to_tsv
from app.pipeline.processors.common import now
from app.pipeline.processors.image import split_image_regions
from app.pipeline.storage import DocStorage, read_json, write_json
from app.pipeline.structure import load_structure

KINDS = ("summary", "corrections", "ocr")
OCR_BLOCK_TYPES = {"title", "text", "caption", "header", "footer", "table", "image"}

_running: set[tuple[str, str]] = set()  # 지금 실제로 돌고 있는 (doc_id, kind)
_running_lock = threading.Lock()


def read_job(storage: DocStorage, kind: str) -> dict | None:
    """저장된 결과. 실행 중 기록인데 실제로는 돌고 있지 않으면(서버 재시작 등) 실패로 바꿔 보여 준다."""
    data = read_json(storage.assist_json(kind))
    if data and data.get("state") == "running" and not is_running(storage.doc_id, kind):
        data = {**data, "state": "failed", "error": "작업이 중단되었습니다 (서버가 다시 시작됨). 다시 실행해 주세요."}
    return data


def is_running(doc_id: str, kind: str) -> bool:
    with _running_lock:
        return (doc_id, kind) in _running


def model_for(settings, kind: str) -> str:
    """작업 종류별로 쓰는 모델 이름. AI OCR 만 비전 모델(OLLAMA_VISION_MODEL)을 따로 쓸 수 있다."""
    return ollama.vision_model(settings) if kind == "ocr" else settings.OLLAMA_MODEL


def start(settings, storage: DocStorage, file_name: str, kind: str, block_ids: list[str] | None = None) -> bool:
    """작업을 시작한다. 같은 문서의 같은 작업이 이미 돌고 있으면 False."""
    key = (storage.doc_id, kind)
    with _running_lock:
        if key in _running:
            return False
        _running.add(key)
    write_json(storage.assist_json(kind), {"state": "running", "model": model_for(settings, kind), "started_at": now(),
                                           "finished_at": None, "error": None,
                                           **({"requested_block_ids": block_ids} if kind == "ocr" else {})})
    thread = threading.Thread(target=_run, args=(settings, storage, file_name, kind, block_ids), daemon=True, name=f"assist-{kind}")
    thread.start()
    return True


def _run(settings, storage: DocStorage, file_name: str, kind: str, block_ids: list[str] | None = None) -> None:
    ctx = log_ctx(storage.doc_id, file_name, f"assist_{kind}")
    path = storage.assist_json(kind)
    base = read_json(path) or {}
    try:
        structure = load_structure(storage)
        results = load_results(storage, structure)

        def chat(system, user, json_mode=False):
            return ollama.chat(settings, system, user, json_mode)

        if kind == "summary":
            out = core.summarize(chat, core.document_text(structure, results), settings.LLM_CHUNK_CHARS)
        elif kind == "corrections":
            units = core.collect_units(structure, results)
            out = core.suggest_corrections(chat, units, settings.LLM_CHUNK_CHARS, settings.LLM_CORRECTION_MIN_SIMILARITY)
            out["units"] = len(units)
        else:
            out = _run_ocr(settings, storage, structure, results, path, base, block_ids or [])
        write_json(path, {**base, **out, "state": "done", "finished_at": now()})
        logger.info(f"LLM {kind} 완료 ({model_for(settings, kind)}, 청크 {out.get('chunks')}개)", extra=ctx)
    except ollama.LLMError as e:
        latest = read_json(path) or base
        write_json(path, {**latest, "state": "failed", "finished_at": now(), "error": str(e)})
        logger.warning(f"LLM {kind} 실패: {e}", extra=ctx)
    except Exception as e:  # 예상하지 못한 오류도 "실행 중"으로 남지 않게 기록한다
        latest = read_json(path) or base
        write_json(path, {**latest, "state": "failed", "finished_at": now(), "error": "LLM 도우미 처리 중 오류가 났습니다."})
        logger.error(f"LLM {kind} 오류: {type(e).__name__}: {e}", exc_info=True, extra=ctx)
    finally:
        with _running_lock:
            _running.discard((storage.doc_id, kind))


OCR_SYSTEM = """너는 문서 이미지의 OCR 엔진이다.
이미지에 실제로 보이는 글자만 그대로 옮겨 적는다. 맞춤법이나 오타를 고치거나 문맥으로 빈 글자를 추측하지 않는다.
읽기 순서와 문단 줄바꿈을 보존한다. 표는 행마다 한 줄, 칸 사이는 탭으로 구분한다.
설명, 요약, 머리말, Markdown 코드 블록 없이 인식한 내용만 출력한다. 판독할 수 없는 부분은 [판독 불가]로 표시한다."""


def _current_ocr_text(block: dict, result: dict) -> str:
    """후보를 비교하고 적용할 때 쓸 현재 결과. 사용자 수정이 있으면 수정본을 기준으로 삼는다."""
    if result.get("edited_text") is not None:
        return str(result["edited_text"])
    if block["type"] == "table" and result.get("table"):
        return table_to_tsv(block["block_id"], result["table"])
    if block["type"] == "image":
        if result.get("chart_table"):
            return table_to_tsv(block["block_id"], result["chart_table"])
        return str(result.get("ocr_text") or result.get("text") or result.get("raw_text") or "")
    if result.get("status") == "done":
        return str(result.get("text") or "")
    return str(result.get("raw_text") or result.get("text") or "")


def ocr_targets(settings, storage: DocStorage) -> list[dict]:
    """AI OCR 에 보낼 수 있는 블록 목록. 화면 선택과 실행 검증이 같은 기준을 쓴다."""
    structure = load_structure(storage)
    if structure is None:
        return []
    results = load_results(storage, structure)
    targets = []
    for block in sorted(structure["blocks"], key=lambda b: b["order"]):
        block_id = block["block_id"]
        image_path = storage.block_image(block_id)
        if (block.get("type") not in OCR_BLOCK_TYPES
                or not image_path.is_file()
                or results.get(block_id) is None
                or _skip_text_layer(settings, block)):
            continue
        try:
            with Image.open(image_path) as image:
                width, height = image.size
        except OSError:
            width, height = 0, 0
        confidence = results[block_id].get("confidence")
        # 크기만으로 판단하면 짧은 한 줄 블록까지 전부 경고하게 된다.
        # 원본 crop 이 작고 PaddleOCR 신뢰도도 낮은 텍스트 블록만 미리 알린다.
        low_resolution = (confidence is not None and confidence < 0.9
                          and (width < 320 or height < 48))
        targets.append({"block_id": block_id, "page": block.get("page"), "type": block.get("type"),
                        "order": block.get("order"), "width": width, "height": height,
                        "confidence": confidence, "low_resolution": low_resolution})
    return targets


def _run_ocr(settings, storage: DocStorage, structure: dict, results: dict, path, base: dict,
             block_ids: list[str] | None = None) -> dict:
    """각 블록 crop을 비전 모델에 보내 재인식 후보를 만든다. 기존 OCR 결과 파일은 수정하지 않는다."""
    eligible_ids = {item["block_id"] for item in ocr_targets(settings, storage)}
    # 비교 스크립트에서 기존처럼 전체 대상 처리를 쓸 수 있도록 생략 시 전체를 선택한다.
    wanted = set(block_ids) if block_ids is not None else eligible_ids
    targets = [block for block in sorted(structure["blocks"], key=lambda b: b["order"])
               if block["block_id"] in wanted and block["block_id"] in eligible_ids]
    skipped = len(wanted - eligible_ids)
    candidates = []
    progress = {"done": 0, "total": len(targets)}
    write_json(path, {**base, "candidates": candidates, "progress": progress, "skipped_text_layer": skipped})
    for block in targets:
        block_id = block["block_id"]
        original = _current_ocr_text(block, results[block_id])
        kind_hint = "표" if block["type"] == "table" else "문서 영역"
        table = results[block_id].get("table") or {}
        table_shape = f" 표는 {table.get('n_rows', 0)}행 {table.get('n_cols', 0)}열을 유지하고 병합된 칸은 빈칸으로 두세요." if block["type"] == "table" else ""
        prompt = f"첨부한 {kind_hint} 이미지에서 글자만 정확히 옮겨 적어 주세요.{table_shape} 블록 ID: {block_id}"
        recognized = _recognize(settings, prompt, storage.block_image(block_id), block, results[block_id])
        candidate = {"block_id": block_id, "type": block["type"], "original": original,
                     "recognized": recognized, "applied": False, "applicable": bool(recognized)}
        if block["type"] == "table":
            rows = [line.split("\t") for line in recognized.strip().splitlines()] if recognized.strip() else []
            shape_ok = (len(rows) == table.get("n_rows") and
                        all(len(row) == table.get("n_cols") for row in rows))
            candidate["table_grid"] = rows if shape_ok else None
            candidate["applicable"] = bool(recognized and shape_ok)
            if recognized and not shape_ok:
                candidate["apply_note"] = "AI가 읽은 표의 행·열 수가 원본 표와 달라 표 구조를 보존해 적용할 수 없습니다."
        candidates.append(candidate)
        progress = {"done": len(candidates), "total": len(targets)}
        write_json(path, {**base, "candidates": candidates, "progress": progress, "skipped_text_layer": skipped})
    return {"candidates": candidates, "progress": progress, "total": len(targets), "skipped_text_layer": skipped}


def _recognize(settings, prompt: str, image_path, block: dict, result: dict) -> str:
    """
    블록 이미지를 비전 모델로 읽는다. 글자가 많은 그림 블록은 칸·카드 조각으로 나눠(전처리) 조각마다 읽고,
    우리가 자른 순서대로 이어 붙인다(후처리). 순서를 모델이 아니라 우리가 정한다.
    표 블록은 행·열을 지켜야 해서, 글 블록은 이미 작아서 나누지 않는다.
    그래프(chart)도 나누지 않는다: 자르면 축 눈금·막대 값·항목 이름이 다른 조각으로 흩어진다 (그림 속 글자 순서와 같은 예외).
    """
    image = image_path.read_bytes()
    lines = result.get("lines") or []
    if (block["type"] != "image" or block.get("label") == "chart" or result.get("chart_table")
            or not getattr(settings, "AI_OCR_SPLIT_IMAGES", False)
            or len(lines) <= settings.AI_OCR_SPLIT_MAX_LINES):
        return ollama.chat_image(settings, OCR_SYSTEM, prompt, image).strip()
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        regions = split_image_regions(lines, img.width, img.height, settings.AI_OCR_SPLIT_MAX_LINES)
        if len(regions) <= 1:
            return ollama.chat_image(settings, OCR_SYSTEM, prompt, image).strip()
        parts = []
        for k, (x0, y0, x1, y1) in enumerate(regions, start=1):
            buf = io.BytesIO()
            img.crop((round(x0), round(y0), round(x1), round(y1))).save(buf, format="PNG")
            piece = f"{prompt} (그림을 나눈 {len(regions)}조각 중 {k}번째 조각입니다. 이 조각에 보이는 글자만 옮겨 적으세요.)"
            text = ollama.chat_image(settings, OCR_SYSTEM, piece, buf.getvalue()).strip()
            if text:
                parts.append(text)
    return "\n".join(parts)


def _skip_text_layer(settings, block: dict) -> bool:
    """AI OCR 에서 뺄 블록인지: 디지털 PDF 텍스트 레이어에서 바로 꺼낸 글자 블록 (그림 블록은 제외하지 않음)."""
    return (getattr(settings, "AI_OCR_SKIP_TEXT_LAYER", True)
            and block.get("source") == "text-layer" and block.get("type") != "image")


def apply_corrections(storage: DocStorage, sids: list[int]) -> dict:
    """
    사용자가 고른 교정 제안(sid 목록)을 블록 결과에 적용한다. 다시 합치기는 부르는 쪽(runner.remerge)이 한다.
    돌려주는 값: {"applied": [sid...], "skipped": [sid...], "blocks": [바뀐 block_id...]}
    """
    path = storage.assist_json("corrections")
    data = read_json(path) or {}
    wanted = set(sids)
    applied, skipped, changed, touched = [], [], {}, set()
    for s in data.get("suggestions", []):
        if s["sid"] not in wanted or s.get("applied"):
            continue
        block_id = s["block_id"]
        if block_id not in changed:
            changed[block_id] = read_json(storage.block_result(block_id))
        result = changed[block_id]
        if result is not None and core.apply_to_result(result, s["id"], s["wrong"], s["right"]):
            s["applied"] = True
            applied.append(s["sid"])
            touched.add(block_id)
        else:
            skipped.append(s["sid"])
    for block_id in touched:
        changed[block_id]["edited_at"] = now()
        write_json(storage.block_result(block_id), changed[block_id])
    write_json(path, data)
    return {"applied": applied, "skipped": skipped, "blocks": sorted(touched)}


def apply_ocr(storage: DocStorage, block_ids: list[str]) -> dict:
    """사용자가 고른 AI OCR 후보만 edited_text 로 적용한다. 기존 OCR 필드는 보존한다."""
    path = storage.assist_json("ocr")
    data = read_json(path) or {}
    if data.get("state") != "done":
        return {"applied": [], "skipped": block_ids, "blocks": [], "ocr": data}
    wanted = set(block_ids)
    applied, skipped, unapplicable, touched = [], [], [], []
    for candidate in data.get("candidates", []):
        block_id = candidate["block_id"]
        if block_id not in wanted or candidate.get("applied"):
            continue
        if not candidate.get("applicable", True):
            unapplicable.append(block_id)
            continue
        result = read_json(storage.block_result(block_id))
        block = {"type": candidate["type"], "block_id": block_id}
        if (result is None or not candidate.get("recognized", "").strip()
                or _current_ocr_text(block, result) != candidate.get("original", "")):
            skipped.append(block_id)
            continue
        if candidate["type"] == "table":
            table = result.get("table") or {}
            grid = candidate.get("table_grid") or []
            if len(grid) != table.get("n_rows") or any(len(row) != table.get("n_cols") for row in grid):
                unapplicable.append(block_id)
                continue
            result["edited_text"] = None
            for cell in table.get("cells", []):
                cell["edited_text"] = grid[cell["row"]][cell["col"]]
        else:
            result["edited_text"] = candidate["recognized"]
        result["edited_at"] = now()
        write_json(storage.block_result(block_id), result)
        candidate["applied"] = True
        applied.append(block_id)
        touched.append(block_id)
    write_json(path, data)
    return {"applied": applied, "skipped": skipped, "unapplicable": unapplicable, "blocks": touched, "ocr": data}
