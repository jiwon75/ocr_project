/**
 * [이 파일이 하는 일]
 * backend API 를 부르는 함수 모음. 컴포넌트는 fetch 를 직접 쓰지 않고 이 함수들만 쓴다.
 *
 * [왜 이렇게 나눴는지]
 * API 주소나 오류 처리 방식이 바뀌어도 이 파일만 고치면 된다.
 */
import { API_URL } from '../config'

/** API 호출 공통 함수. 실패하면 backend 가 보낸 한국어 오류 문장(detail)을 담아 Error 를 던진다. */
async function request(path, { raw = false, blob = false, ...options } = {}) {
  const isForm = options.body instanceof FormData
  const res = await fetch(`${API_URL}${path}`, {
    ...options,
    // FormData(파일 업로드)는 브라우저가 Content-Type 을 직접 정해야 한다 (파일 구분선 정보가 들어가기 때문)
    headers: isForm || !options.body ? {} : { 'Content-Type': 'application/json' },
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    const error = new Error(body?.detail ?? `서버 오류 (${res.status})`)
    error.status = res.status
    throw error
  }
  if (blob) return res.blob()
  return raw ? res.text() : res.json()
}

export const api = {
  /** 서버 준비 상태. 준비 전에는 503 이 오므로 오류로 던지지 않고 { ready: false } 로 돌려준다 */
  async health() {
    try {
      const res = await fetch(`${API_URL}/health`)
      const data = await res.json()
      return { ready: res.ok && data.status === 'ready', data }
    } catch {
      return { ready: false, data: null, offline: true }
    }
  },

  upload(file, language) {
    const form = new FormData()
    form.append('file', file)
    form.append('language', language)
    return request('/documents', { method: 'POST', body: form })
  },

  /** 변환 결과 게시판 목록. fileName 은 부분 일치(LIKE), dateFrom/dateTo 는 'YYYY-MM-DD' (업로드 날짜, 양 끝 포함) */
  documents({ fileName = '', dateFrom = '', dateTo = '', page = 1, size = 20 } = {}) {
    const q = new URLSearchParams({ page, size })
    if (fileName) q.set('file_name', fileName)
    if (dateFrom) q.set('date_from', dateFrom)
    if (dateTo) q.set('date_to', dateTo)
    return request(`/documents?${q}`)
  },
  /** 게시판 두 문서 비교: 줄 단위 비교 결과 { a, b, stats, rows } (backend/app/pipeline/compare.py) */
  compareDocuments(a, b, { ignoreSpace = false } = {}) {
    const q = new URLSearchParams({ a, b, ignore_space: ignoreSpace })
    return request(`/documents/compare?${q}`)
  },
  /** 게시판 상세보기: DB 에 저장된 변환 텍스트 */
  documentText: (docId) => request(`/documents/${docId}/text`),
  /** 문서 완전 삭제 (DB 기록 + 저장 파일). 성공하면 204 라 본문이 없어서 raw 로 받는다 */
  deleteDocument: (docId) => request(`/documents/${docId}`, { method: 'DELETE', raw: true }),
  /** 여러 문서 한 번에 삭제. 돌려주는 값: { deleted: [id], skipped: [{doc_id, file_name, reason}], not_found: [id] } */
  deleteDocuments: (docIds) => request('/documents/delete', { method: 'POST', body: JSON.stringify({ doc_ids: docIds }) }),

  status: (docId) => request(`/documents/${docId}/status`),
  blocks: (docId) => request(`/documents/${docId}/blocks`),
  block: (docId, blockId) => request(`/documents/${docId}/blocks/${blockId}`),
  retry: (docId, blockId) => request(`/documents/${docId}/blocks/${blockId}/retry`, { method: 'POST' }),
  edit: (docId, blockId, editedText) =>
    request(`/documents/${docId}/blocks/${blockId}`, { method: 'PATCH', body: JSON.stringify({ edited_text: editedText }) }),

  result(docId, { format = 'txt', pageSeparator = true, debug = false } = {}) {
    const q = new URLSearchParams({ format, page_separator: pageSeparator, debug })
    return request(`/documents/${docId}/result?${q}`, { raw: true })
  },

  /** 편집 가능한 PDF / PowerPoint 파일(Blob). 서버가 그때그때 만든다 (backend/app/pipeline/export.py) */
  resultFile(docId, format, { debug = false } = {}) {
    const q = new URLSearchParams({ format, debug })
    return request(`/documents/${docId}/result?${q}`, { blob: true })
  },

  /** 추출 텍스트를 검색·RAG 용으로 나눈 청크 목록 (backend/app/pipeline/chunking.py, DB text_chunks) */
  chunks: (docId) => request(`/documents/${docId}/chunks`),

  // ---- LLM 도우미 (Ollama) — 선택 기능. 꺼져 있으면 assistStatus 의 message 에 이유가 온다 ----
  assistStatus: () => request('/assist/status'),
  /** 지금 서버가 쓰는 OCR·LLM 모델 이름 (.env 와 기본값이 합쳐진 실제 값) */
  models: () => request('/models'),
  assist: (docId) => request(`/documents/${docId}/assist`),
  ocrTargets: (docId) => request(`/documents/${docId}/assist/ocr/targets`),
  startAssist: (docId, kind, blockIds) => request(`/documents/${docId}/assist/${kind}`, {
    method: 'POST',
    ...(kind === 'ocr' ? { body: JSON.stringify({ block_ids: blockIds }) } : {}),
  }),
  applyCorrections: (docId, sids) =>
    request(`/documents/${docId}/assist/corrections/apply`, { method: 'POST', body: JSON.stringify({ sids }) }),
  applyOcr: (docId, blockIds) =>
    request(`/documents/${docId}/assist/ocr/apply`, { method: 'POST', body: JSON.stringify({ block_ids: blockIds }) }),

  pageImageUrl: (docId, page) => `${API_URL}/documents/${docId}/pages/${page}/image`,
}
