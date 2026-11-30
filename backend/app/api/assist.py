"""
[이 파일이 하는 일]
LLM 도우미(Ollama) API. 선택 기능이라 Ollama 가 꺼져 있으면 409 와 안내 문장을 돌려줄 뿐, 다른 API 에는 영향이 없다.

  GET  /api/assist/status                                Ollama 연결·모델 설치 여부
  GET  /api/documents/{doc_id}/assist                    요약·교정·AI OCR 결과와 진행 상태
  POST /api/documents/{doc_id}/assist/{kind}             요약 / 교정 제안 / AI OCR 시작 → 202
  POST /api/documents/{doc_id}/assist/corrections/apply  고른 교정 제안 적용 {"sids": [1, 3]}
  POST /api/documents/{doc_id}/assist/ocr/apply          고른 AI OCR 결과 적용 {"block_ids": ["p1-b001"]}
"""
from fastapi import APIRouter, HTTPException, Request

from app.api.documents import _ensure_editable, _file_row, _job, _storage
from app.assist import jobs, ollama
from app.models.schemas import ApplyCorrectionsRequest, ApplyOcrRequest, StartOcrRequest
from app.pipeline import runner

router = APIRouter()


@router.get("/assist/status")
def assist_status(request: Request):
    return ollama.status(request.app.state.settings)


@router.get("/documents/{doc_id}/assist")
def get_assist(request: Request, doc_id: str):
    storage = _storage(request, doc_id)
    return {kind: jobs.read_job(storage, kind) for kind in jobs.KINDS}


@router.get("/documents/{doc_id}/assist/ocr/targets")
def get_ocr_targets(request: Request, doc_id: str):
    storage = _storage(request, doc_id)
    return {"targets": jobs.ocr_targets(request.app.state.settings, storage)}


@router.post("/documents/{doc_id}/assist/corrections/apply")
def apply_corrections(request: Request, doc_id: str, body: ApplyCorrectionsRequest):
    storage = _storage(request, doc_id)
    _ensure_editable(request, storage, doc_id)
    if jobs.is_running(doc_id, "corrections"):
        raise HTTPException(409, "교정 제안을 아직 만드는 중입니다.")
    out = runner.apply_corrections(request.app.state.settings, _job(_file_row(request, doc_id)), body.sids)
    return {**out, "corrections": jobs.read_job(storage, "corrections")}


@router.post("/documents/{doc_id}/assist/ocr/apply")
def apply_ocr(request: Request, doc_id: str, body: ApplyOcrRequest):
    storage = _storage(request, doc_id)
    _ensure_editable(request, storage, doc_id)
    if jobs.is_running(doc_id, "ocr"):
        raise HTTPException(409, "AI OCR 재인식이 아직 진행 중입니다.")
    row = _file_row(request, doc_id)
    out = jobs.apply_ocr(storage, body.block_ids)
    if out["applied"]:
        runner.remerge(request.app.state.settings, storage, _job(row))
    return out


@router.post("/documents/{doc_id}/assist/{kind}", status_code=202)
def start_assist(request: Request, doc_id: str, kind: str, body: StartOcrRequest | None = None):
    settings = request.app.state.settings
    if kind not in jobs.KINDS:
        raise HTTPException(404, "summary, corrections 또는 ocr 만 가능합니다.")
    storage = _storage(request, doc_id)
    _ensure_editable(request, storage, doc_id)
    info = ollama.status(settings)
    if not info["reachable"]:
        raise HTTPException(409, info["message"])
    # AI OCR 은 비전 모델(OLLAMA_VISION_MODEL, 비어 있으면 OLLAMA_MODEL)이, 요약·교정은 OLLAMA_MODEL 이 설치돼 있어야 한다
    if kind == "ocr" and not info.get("vision_model_available", info["model_available"]):
        raise HTTPException(409, info.get("vision_message") or info["message"])
    if kind != "ocr" and not info["model_available"]:
        raise HTTPException(409, info["message"])
    row = _file_row(request, doc_id)
    block_ids = None
    if kind == "ocr":
        if body is None:
            raise HTTPException(422, "AI OCR 로 보낼 블록을 선택해 주세요.")
        eligible_ids = {item["block_id"] for item in jobs.ocr_targets(settings, storage)}
        if not set(body.block_ids).issubset(eligible_ids):
            raise HTTPException(422, "선택한 블록 중 AI OCR 을 보낼 수 없는 블록이 있습니다. 목록을 새로고침해 주세요.")
        block_ids = list(dict.fromkeys(body.block_ids))
    if not jobs.start(settings, storage, row["file_name"], kind, block_ids):
        raise HTTPException(409, "이미 실행 중입니다. 잠시 기다려 주세요.")
    return jobs.read_job(storage, kind)
