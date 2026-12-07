"""
[이 파일이 하는 일]
문서 업로드·상태·결과 조회·블록 retry/수정 API.

  POST  /api/documents                              파일 1개 업로드 (+language) → doc_id. 처리는 백그라운드에서
  GET   /api/documents?file_name=&date_from=&date_to=&page=&size=   변환 결과 게시판 목록 (파일명 LIKE, 업로드 날짜 기간)
  GET   /api/documents/compare?a=&b=&ignore_space=   게시판에서 고른 두 문서의 변환 텍스트 비교 (줄·글자 단위)
  GET   /api/documents/{doc_id}/text                DB 에 저장된 변환 텍스트 (게시판 상세보기)
  GET   /api/documents/{doc_id}/status              진행 상태
  GET   /api/documents/{doc_id}/structure           블록 구조 (structure.json)
  GET   /api/documents/{doc_id}/blocks              모든 블록 + 결과 (화면 그리기용)
  GET   /api/documents/{doc_id}/blocks/{block_id}   블록 하나 결과 + crop 이미지 URL
  GET   /api/documents/{doc_id}/blocks/{block_id}/image
  POST  /api/documents/{doc_id}/blocks/{block_id}/retry
  PATCH /api/documents/{doc_id}/blocks/{block_id}   사용자 수정(edited_text)
  GET   /api/documents/{doc_id}/pages/{page}/image  원본 페이지 이미지
  GET   /api/documents/{doc_id}/result?format=txt|md|pdf|pptx&page_separator=&debug=
  GET   /api/documents/{doc_id}/chunks              검색·RAG 용 청크 목록 (DB text_chunks)
  GET   /api/documents/{doc_id}/table-rows          표를 줄 단위로 나눈 기록 (output/table_rows.json)

[왜 이렇게 나눴는지]
API 함수는 "요청이 올바른지 검사하고, pipeline 의 함수를 부르고, 응답을 만드는 것"만 한다.
실제 처리는 app/pipeline 에 있어서, 나중에 작업 큐(Celery 등)로 바꿔도 이 파일은 거의 그대로 둘 수 있다.
"""
import io
import shutil
import uuid
from datetime import date
import zipfile

import pymupdf
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response

from app import db
from app.assist import jobs as assist_jobs
from app.logger import log_ctx, logger, stage_log
from app.models.schemas import DeleteDocumentsRequest, EditRequest, StatusResponse, UploadResponse
from app.pipeline import runner
from app.pipeline.engines import LANGUAGES
from app.pipeline import export
from app.pipeline.compare import compare_texts
from app.pipeline.merge import clean_result, load_results, merge_document, render_block
from app.pipeline.processors.common import join_lines
from app.pipeline.processors.image import _sort_image_reading_order
from app.pipeline.status import read_status, update_status
from app.pipeline.storage import DocStorage, is_valid_block_id, is_valid_doc_id, read_json
from app.pipeline.structure import find_block, load_structure, set_block_status

router = APIRouter()

# 지원 형식. 이 목록은 "코드가 처리할 줄 아는 형식"이라 설정값(.env)이 아니라 코드에 둔다.
# (.env 에 docx 를 추가해도 처리 코드가 없으면 동작하지 않기 때문)
EXTENSIONS = {"png": "png", "jpg": "jpg", "jpeg": "jpg", "pdf": "pdf", "hwp": "hwp", "hwpx": "hwpx"}
# 브라우저가 보내는 MIME 종류. HWP 는 브라우저가 형식을 몰라 octet-stream(그냥 바이너리)이나 빈 값으로 보내는 경우가 많아 허용한다
MIME_TYPES = {
    "png": {"image/png"},
    "jpg": {"image/jpeg", "image/jpg", "image/pjpeg"},
    "pdf": {"application/pdf"},
    "hwp": {"application/x-hwp", "application/haansofthwp", "application/vnd.hancom.hwp", "application/octet-stream", ""},
    "hwpx": {"application/hwp+zip", "application/haansofthwpx", "application/vnd.hancom.hwpx", "application/x-hwpx", "application/zip", "application/octet-stream", ""},
}


def sniff_type(data: bytes) -> str | None:
    """
    파일 앞부분의 "매직 넘버"(형식마다 정해진 시작 바이트)로 실제 형식을 알아낸다.
    확장자나 브라우저가 보낸 MIME 은 이름만 바꾸면 속일 수 있어서, 실제 내용으로 한 번 더 확인하기 위해서다.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):  # OLE 복합 문서 (HWP 5.x)
        return "hwp"
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if "mimetype" in names and b"hwp" in zf.read("mimetype").lower():
                    return "hwpx"
                if any(n.startswith("Contents/section") for n in names):
                    return "hwpx"
        except zipfile.BadZipFile:
            return None
    return None


def _storage(request: Request, doc_id: str) -> DocStorage:
    if not is_valid_doc_id(doc_id):
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    storage = DocStorage(request.app.state.settings.STORAGE_DIR, doc_id)
    if not storage.root.exists():
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    return storage


def _file_row(request: Request, doc_id: str) -> dict:
    row = db.get_uploaded_file(request.app.state.settings.DB_PATH, doc_id)
    if not row:
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    return row


def _job(row: dict, **extra) -> dict:
    return {"doc_id": row["doc_id"], "file_id": row["id"], "file_name": row["file_name"], "file_type": row["file_type"], "file_path": row["file_path"], **extra}


# ---------------------------------------------------------------------
# 업로드
# ---------------------------------------------------------------------


@router.post("", response_model=UploadResponse, status_code=202)
async def upload_document(
    request: Request,
    file: list[UploadFile] = File(..., description="업로드할 파일 1개"),
    language: str = Form("auto", description="auto | ko | en"),
):
    """
    파일 1개를 받아 검사 → 저장 → uploaded_files 에 기록 → 백그라운드 처리 시작.
    202(Accepted) 를 돌려주는 이유: 처리가 아직 끝난 게 아니라 "접수만" 됐다는 뜻이기 때문.
    """
    settings = request.app.state.settings

    # 1) 한 번에 1개만. 여러 개를 받으면 어떤 파일 결과인지 헷갈리고 시간 제한 계산도 꼬인다
    if len(file) != 1:
        raise HTTPException(400, "한 번에 파일 1개만 업로드할 수 있습니다.")
    upload = file[0]
    name = upload.filename or "upload"

    if language not in LANGUAGES:
        raise HTTPException(400, "language 는 auto, ko, en 중 하나여야 합니다.")

    # 2) 확장자 검사
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    file_type = EXTENSIONS.get(ext)
    if not file_type:
        raise HTTPException(400, f"지원하지 않는 파일 형식입니다: .{ext or '(없음)'} (png, jpg, pdf, hwp, hwpx 만 가능)")

    # 3) 크기 검사. 제한보다 1바이트 더 읽어 보고 넘치면 거절한다 (파일 전체를 다 읽지 않아도 판단할 수 있다)
    data = await upload.read(settings.max_file_size_bytes + 1)
    if len(data) > settings.max_file_size_bytes:
        # [규칙 4] 메시지 속 숫자도 설정값에서 가져온다
        raise HTTPException(413, f"파일 크기는 {settings.MAX_FILE_SIZE_MB}MB 이하만 가능합니다.")
    if not data:
        raise HTTPException(400, "빈 파일입니다.")

    # 4) MIME 검사: 브라우저가 알려 준 형식 + 파일 내용(매직 넘버) 둘 다 확인
    declared = (upload.content_type or "").split(";")[0].strip().lower()
    if declared not in MIME_TYPES[file_type]:
        raise HTTPException(400, f"파일 형식(MIME: {declared or '없음'})이 확장자 .{ext} 와 맞지 않습니다.")
    actual = sniff_type(data)
    if actual != file_type:
        raise HTTPException(400, f"파일 내용이 .{ext} 형식이 아닙니다. 확장자만 바꾼 파일인지 확인해 주세요.")

    # 5) 최대 페이지 수 (PDF). 열리지 않는 PDF 는 여기서 거절하지 않고 처리 단계에서 "손상된 파일"로 실패를 기록한다
    if file_type == "pdf":
        try:
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                pages = pdf.page_count
        except Exception:
            pages = None
        if pages is not None and pages > settings.MAX_PAGES:
            raise HTTPException(400, f"페이지 수가 너무 많습니다. 최대 {settings.MAX_PAGES}페이지까지 가능합니다. (현재 {pages}페이지)")

    # 6) 저장 + DB 기록 + 작업 등록
    doc_id = str(uuid.uuid4())
    storage = DocStorage(settings.STORAGE_DIR, doc_id)
    with stage_log("upload", doc_id, name, detail=f"{len(data)} bytes, {file_type}, lang={language}"):
        storage.create_dirs()
        path = storage.original(file_type)
        path.write_bytes(data)
        file_id = db.insert_uploaded_file(settings.DB_PATH, doc_id, name, str(path), file_type)
        update_status(storage, doc_id=doc_id, file_name=name, state="queued", stage="queued", progress={"done": 0, "total": 0}, error=None)

    request.app.state.pool.submit(
        "document",
        {"doc_id": doc_id, "file_id": file_id, "file_name": name, "file_type": file_type, "file_path": str(path), "language": language},
    )
    return {"doc_id": doc_id, "file_id": file_id, "file_name": name, "status": "queued"}


# ---------------------------------------------------------------------
# 변환 결과 게시판
# ---------------------------------------------------------------------


@router.get("")
def list_documents(
    request: Request,
    file_name: str | None = Query(None, max_length=255, description="파일명 일부 (LIKE 부분 일치)"),
    date_from: date | None = Query(None, description="업로드 날짜 시작 YYYY-MM-DD (포함)"),
    date_to: date | None = Query(None, description="업로드 날짜 끝 YYYY-MM-DD (포함)"),
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
):
    """
    변환이 끝난 문서 목록. 날짜를 date 형식으로 받는 이유: '2026-13-01' 같은 잘못된 값은 FastAPI 가 422 로 자동 거절해 준다.
    """
    if date_from and date_to and date_from > date_to:
        raise HTTPException(400, "시작 날짜가 끝 날짜보다 늦습니다.")
    name = (file_name or "").strip() or None
    total, items = db.search_converted(
        request.app.state.settings.DB_PATH,
        file_name=name,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        limit=size,
        offset=(page - 1) * size,
    )
    return {"total": total, "page": page, "size": size, "items": items}


@router.get("/compare")
def compare_documents(
    request: Request,
    a: str = Query(..., description="왼쪽(기준) 문서 doc_id"),
    b: str = Query(..., description="오른쪽(비교) 문서 doc_id"),
    ignore_space: bool = Query(False, description="띄어쓰기·공백 차이는 같은 줄로 본다"),
):
    """
    게시판에서 체크한 두 문서의 변환 텍스트(DB extracted_texts)를 줄 단위로 비교한다 (게시판 [선택 비교]).
    결과 모양은 app/pipeline/compare.py 설명 참고. 두 문서 정보(파일명·날짜)도 함께 돌려준다.
    """
    if a == b:
        raise HTTPException(400, "서로 다른 두 문서를 선택해 주세요.")
    path = request.app.state.settings.DB_PATH
    docs = []
    for doc_id in (a, b):
        row = db.get_converted(path, doc_id) if is_valid_doc_id(doc_id) else None
        if not row:
            raise HTTPException(404, "변환 결과가 없는 문서입니다.")
        docs.append(row)
    result = compare_texts(docs[0]["extracted_text"] or "", docs[1]["extracted_text"] or "", ignore_space=ignore_space)
    keys = ("doc_id", "file_name", "file_type", "uploaded_at", "converted_at")
    a_info, b_info = ({k: r[k] for k in keys} for r in docs)
    return {"a": a_info, "b": b_info, "ignore_space": ignore_space, **result}


def _busy_reason(request: Request, doc_id: str) -> str | None:
    """지금 지우면 안 되는 이유. 괜찮으면 None. 작업이 쓰고 있는 폴더를 지우면 그 작업이 오류로 끝나기 때문."""
    if request.app.state.pool.is_busy(doc_id):
        return "이 문서는 지금 변환 중입니다. 끝난 뒤에 삭제해 주세요."
    if any(assist_jobs.is_running(doc_id, kind) for kind in assist_jobs.KINDS):
        return "AI 도우미 작업이 진행 중입니다. 끝난 뒤에 삭제해 주세요."
    return None


def _remove(request: Request, row: dict) -> None:
    """DB 기록(세 테이블, 한 트랜잭션) + 저장 폴더를 지운다. 로그에는 삭제했다는 기록을 남긴다."""
    settings = request.app.state.settings
    db.delete_document(settings.DB_PATH, row["doc_id"])
    shutil.rmtree(DocStorage(settings.STORAGE_DIR, row["doc_id"]).root, ignore_errors=True)
    logger.info("문서 삭제 (DB 기록 + 저장 폴더)", extra=log_ctx(row["doc_id"], row["file_name"], "delete"))


@router.post("/delete")
def delete_documents(request: Request, body: DeleteDocumentsRequest):
    """
    게시판에서 체크한 문서들을 한 번에 지운다 (목록의 [선택 삭제]). 되돌릴 수 없다.
    문서마다 아래 DELETE /{doc_id} 와 같은 규칙으로 지우고, 지울 수 없는 문서는 건너뛰어 나머지는 계속 지운다.
    돌려주는 값: {"deleted": [doc_id...], "skipped": [{"doc_id", "file_name", "reason"}], "not_found": [doc_id...]}
    """
    out = {"deleted": [], "skipped": [], "not_found": []}
    for doc_id in dict.fromkeys(body.doc_ids):  # 같은 id 가 두 번 와도 한 번만
        row = db.get_uploaded_file(request.app.state.settings.DB_PATH, doc_id) if is_valid_doc_id(doc_id) else None
        if not row:
            out["not_found"].append(doc_id)
            continue
        reason = _busy_reason(request, doc_id)
        if reason:
            out["skipped"].append({"doc_id": doc_id, "file_name": row["file_name"], "reason": reason})
            continue
        _remove(request, row)
        out["deleted"].append(doc_id)
    return out


@router.delete("/{doc_id}", status_code=204)
def delete_document(request: Request, doc_id: str):
    """
    문서를 완전히 지운다 (게시판 상세 화면의 [삭제]). 되돌릴 수 없다.
    - DB: uploaded_files · extracted_texts · text_chunks 의 이 문서 기록
    - 파일: storage/{doc_id}/ 폴더 전체 (원본, 페이지·블록 이미지, 블록 결과, AI 도우미 결과, 다운로드 파일)
    - 로그(logs/app.log)는 남긴다. 언제 무엇을 처리·삭제했는지 기록이 필요하기 때문
    처리 중(대기·변환)이거나 AI 도우미가 도는 중이면 409 로 거절한다.
    """
    if not is_valid_doc_id(doc_id):
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    row = _file_row(request, doc_id)
    reason = _busy_reason(request, doc_id)
    if reason:
        raise HTTPException(409, reason)
    _remove(request, row)
    return Response(status_code=204)


@router.get("/{doc_id}/text")
def get_document_text(request: Request, doc_id: str):
    """게시판 상세보기. 화면에서 다시 합치지 않고 DB(extracted_texts)에 저장된 결과를 그대로 돌려준다."""
    if not is_valid_doc_id(doc_id):
        raise HTTPException(404, "문서를 찾을 수 없습니다.")
    row = db.get_converted(request.app.state.settings.DB_PATH, doc_id)
    if not row:
        raise HTTPException(404, "변환 결과가 없는 문서입니다.")
    return row


# ---------------------------------------------------------------------
# 조회
# ---------------------------------------------------------------------


@router.get("/{doc_id}/status", response_model=StatusResponse)
def get_status(request: Request, doc_id: str):
    storage = _storage(request, doc_id)
    status = read_status(storage) or {}
    progress = status.get("progress") or {"done": 0, "total": 0}
    total = progress.get("total") or 0
    progress["percent"] = int(progress.get("done", 0) * 100 / total) if total else (100 if status.get("state") == "done" else 0)
    return {
        "doc_id": doc_id,
        "file_name": status.get("file_name", ""),
        "status": status.get("state", "queued"),
        "stage": status.get("stage"),
        "progress": progress,
        "failed_blocks": status.get("failed_blocks"),
        "error": status.get("error"),
        "updated_at": status.get("updated_at"),
    }


@router.get("/{doc_id}/structure")
def get_structure(request: Request, doc_id: str):
    structure = load_structure(_storage(request, doc_id))
    if structure is None:
        raise HTTPException(404, "아직 구조 분석이 끝나지 않았습니다.")
    return structure


def _block_view(request: Request, doc_id: str, storage: DocStorage, block: dict, result: dict | None) -> dict:
    """화면에 필요한 블록 정보: 구조 + 결과 + 이미지 주소 + 최종 결과에 들어갈 글자(rendered)."""
    image = storage.block_image(block["block_id"])
    # HWP/HWPX 는 페이지 이미지 대신 파싱한 원문을 보관한다. 왼쪽 원문 미리보기에서 사용한다.
    original = read_json(storage.block_source(block["block_id"])) if block.get("source") == "hwp" else None
    # 기존에 저장된 한글 그림 OCR 결과도 새 정렬 규칙을 화면에 적용한다 (재 OCR 불필요).
    # 그래프로 알아본 그림(chart_table)은 값·눈금이 한 줄에 나란히 읽히도록 다시 정렬하지 않는다
    if (block.get("source") == "hwp" and block.get("type") == "image" and result and result.get("lines")
            and not result.get("chart_table")):
        lines = _sort_image_reading_order(result["lines"])
        if lines is not result["lines"]:
            result = {**result, "lines": lines, "ocr_text": join_lines(lines)}
    return {
        **block,
        "original": original,
        "result": result,
        "rendered": render_block(block, result, "txt"),
        "image_url": str(request.url_for("get_block_image", doc_id=doc_id, block_id=block["block_id"])) if image.exists() else None,
    }


@router.get("/{doc_id}/blocks")
def list_blocks(request: Request, doc_id: str):
    storage = _storage(request, doc_id)
    structure = load_structure(storage)
    if structure is None:
        raise HTTPException(404, "아직 구조 분석이 끝나지 않았습니다.")
    results = load_results(storage, structure)
    blocks = [_block_view(request, doc_id, storage, b, results.get(b["block_id"])) for b in sorted(structure["blocks"], key=lambda b: b["order"])]
    return {"doc_id": doc_id, "pages": structure["pages"], "kind": structure.get("kind"), "blocks": blocks}


def _get_block(request: Request, doc_id: str, block_id: str):
    storage = _storage(request, doc_id)
    if not is_valid_block_id(block_id):
        raise HTTPException(404, "블록을 찾을 수 없습니다.")
    structure = load_structure(storage)
    block = find_block(structure, block_id) if structure else None
    if block is None:
        raise HTTPException(404, "블록을 찾을 수 없습니다.")
    return storage, structure, block


@router.get("/{doc_id}/blocks/{block_id}")
def get_block(request: Request, doc_id: str, block_id: str):
    storage, _, block = _get_block(request, doc_id, block_id)
    return _block_view(request, doc_id, storage, block, clean_result(read_json(storage.block_result(block_id))))


@router.get("/{doc_id}/blocks/{block_id}/image", name="get_block_image")
def get_block_image(request: Request, doc_id: str, block_id: str):
    storage, _, _ = _get_block(request, doc_id, block_id)
    path = storage.block_image(block_id)
    if not path.exists():
        raise HTTPException(404, "이 블록에는 이미지가 없습니다.")
    return FileResponse(path, media_type="image/png")


@router.get("/{doc_id}/pages/{page}/image")
def get_page_image(request: Request, doc_id: str, page: int):
    storage = _storage(request, doc_id)
    path = storage.page_image(page)
    if not path.exists():
        raise HTTPException(404, "페이지 이미지가 없습니다. (HWP 문서는 페이지 이미지가 없습니다)")
    return FileResponse(path, media_type="image/png")


BINARY_TYPES = {
    "pdf": "application/pdf",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


@router.get("/{doc_id}/result", response_class=PlainTextResponse)
def get_result(request: Request, doc_id: str, format: str = "txt", page_separator: bool | None = None, debug: bool = False):
    """
    최종 결과. page_separator 를 주지 않으면 .env 의 MERGE_PAGE_SEPARATOR 를 따른다.
    pdf(글자 선택·편집 가능한 PDF) / pptx(PowerPoint) 는 파일로 돌려준다 (app/pipeline/export.py).
    """
    settings = request.app.state.settings
    storage = _storage(request, doc_id)
    if format not in ("txt", "md", *BINARY_TYPES):
        raise HTTPException(400, "format 은 txt, md, pdf, pptx 중 하나여야 합니다.")
    status = read_status(storage) or {}
    if status.get("state") != "done":
        raise HTTPException(409, "아직 처리가 끝나지 않았거나 실패한 문서입니다.")
    structure = load_structure(storage)
    if format in BINARY_TYPES:
        results = load_results(storage, structure)
        skip = settings.MERGE_SKIP_PAGE_FURNITURE
        with stage_log("export", doc_id, status.get("file_name", ""), detail=format):
            data = (export.to_pdf(structure, results, storage, skip, debug) if format == "pdf"
                    else export.to_pptx(structure, results, storage, skip))
        return Response(data, media_type=BINARY_TYPES[format])
    sep = settings.MERGE_PAGE_SEPARATOR if page_separator is None else page_separator
    text = merge_document(structure, load_results(storage, structure), format, sep, debug, settings.MERGE_SKIP_PAGE_FURNITURE)
    media = "text/markdown; charset=utf-8" if format == "md" else "text/plain; charset=utf-8"
    return PlainTextResponse(text, media_type=media)


@router.get("/{doc_id}/chunks")
def get_chunks(request: Request, doc_id: str):
    """
    추출 텍스트를 나눈 청크 목록 (app/pipeline/chunking.py). DB text_chunks 에 저장된 것을 그대로 돌려준다.
    블록을 고치거나 retry 하면 3단계와 함께 다시 만들어진다.
    """
    settings = request.app.state.settings
    storage = _storage(request, doc_id)
    if (read_status(storage) or {}).get("state") != "done":
        raise HTTPException(409, "아직 처리가 끝나지 않았거나 실패한 문서입니다.")
    row = _file_row(request, doc_id)
    chunks = [
        {k: c[k] for k in ("chunk_index", "kind", "text", "char_count", "overlap_chars", "page_start", "page_end", "block_ids")}
        for c in db.get_text_chunks(settings.DB_PATH, row["id"])
    ]
    return {
        "doc_id": doc_id,
        "file_name": row["file_name"],
        "chunk_size": settings.CHUNK_SIZE_CHARS,
        "chunk_overlap": settings.CHUNK_OVERLAP_CHARS,
        "count": len(chunks),
        "chunks": chunks,
    }


@router.get("/{doc_id}/table-rows")
def get_table_rows(request: Request, doc_id: str):
    """
    표를 "줄 하나 = 기록 하나" 로 나눈 목록 (app/pipeline/table_rows.py). 3단계가 만든 output/table_rows.json 을 그대로 돌려준다.
    (DB table_rows 테이블은 쓰는 기능이 없어 뺐다. 이 파일이 원본이다)
    기록마다 열 이름 → 칸 글자(values)가 붙어 있고, block_id 로 원래 표 블록을 찾아갈 수 있다.
    """
    storage = _storage(request, doc_id)
    if (read_status(storage) or {}).get("state") != "done":
        raise HTTPException(409, "아직 처리가 끝나지 않았거나 실패한 문서입니다.")
    row = _file_row(request, doc_id)
    records = (read_json(storage.table_rows_json) or {}).get("records", [])
    return {"doc_id": doc_id, "file_name": row["file_name"], "count": len(records), "records": records}


# ---------------------------------------------------------------------
# retry / 수정
# ---------------------------------------------------------------------


def _ensure_editable(request: Request, storage: DocStorage, doc_id: str) -> None:
    """처리 중인 문서는 고치거나 다시 처리할 수 없다. 워커가 쓰는 파일을 동시에 고치면 결과가 서로 덮어써지기 때문."""
    if request.app.state.pool.is_busy(doc_id):
        raise HTTPException(409, "이 문서는 지금 처리 중입니다. 잠시 후 다시 시도해 주세요.")
    if (read_status(storage) or {}).get("state") != "done":
        raise HTTPException(409, "처리가 끝난 문서만 수정하거나 다시 처리할 수 있습니다.")


@router.post("/{doc_id}/blocks/{block_id}/retry", status_code=202)
def retry_block(request: Request, doc_id: str, block_id: str):
    """
    블록 하나를 다시 처리한다. [규칙 1] block_id 와 order 는 그대로 유지된다 (structure 의 블록을 그대로 다시 처리).
    """
    storage, _, block = _get_block(request, doc_id, block_id)
    _ensure_editable(request, storage, doc_id)
    row = _file_row(request, doc_id)
    set_block_status(storage, {block_id: "pending"})  # 화면에 "처리 중"으로 보이게 한다 (status 만 바뀜)
    request.app.state.pool.submit("retry", _job(row, block_id=block_id))
    logger.info(f"retry 요청 {block_id}", extra=log_ctx(doc_id, row["file_name"], "retry"))
    return {"doc_id": doc_id, "block_id": block_id, "order": block["order"], "status": "pending"}


@router.patch("/{doc_id}/blocks/{block_id}")
def edit_block(request: Request, doc_id: str, block_id: str, body: EditRequest):
    """
    사용자가 고친 텍스트를 edited_text 에 저장한다. [규칙 2] 원본(raw_text, text)은 지우지 않는다.
    저장 후 결과를 다시 합치고 DB 도 갱신한다.
    """
    storage, _, block = _get_block(request, doc_id, block_id)
    _ensure_editable(request, storage, doc_id)
    if read_json(storage.block_result(block_id)) is None:
        raise HTTPException(409, "아직 처리되지 않은 블록입니다.")
    row = _file_row(request, doc_id)
    result = runner.apply_edit(request.app.state.settings, _job(row, block_id=block_id), body.edited_text)
    return _block_view(request, doc_id, storage, block, result)
