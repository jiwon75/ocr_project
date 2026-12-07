/**
 * [이 파일이 하는 일]
 * 변환 결과 게시판. 변환이 끝난 문서를 표(번호·파일명·형식·업로드일·변환일·글자 수)로 보여 주고,
 * 줄을 누르면 DB 에 저장된 변환 텍스트를 상세보기로 연다.
 *
 * 검색 조건
 * - 파일명: 일부만 넣어도 찾는다 (서버에서 SQL LIKE '%입력%')
 * - 날짜: 업로드 날짜 기간 (시작일·끝일 모두 포함). 둘 중 하나만 넣어도 된다
 *
 * 체크박스로 문서를 정확히 2개 고르면 [선택 비교]로 두 문서의 변환 텍스트를 나란히 비교한다 (ComparePage).
 *
 * 상세보기에서 [결과 화면에서 열기]를 누르면 원본 이미지·블록 수정·다운로드가 있는 기존 결과 화면으로 간다.
 *
 * [주소(URL)]
 * - /board?file_name=보고서&date_from=2026-11-01&date_to=2026-11-30&page=2 : 검색 조건과 페이지를 주소에 둔다.
 *   그래서 상세보기에서 [← 목록](뒤로 가기)을 누르면 보던 검색 결과·페이지로 그대로 돌아온다.
 * - /board/:docId : 상세보기
 * - /board/compare?a=&b= : 두 문서 비교
 */
import { useCallback, useEffect, useState } from 'react'
import { useLocation, useNavigate, useParams, useSearchParams } from 'react-router'
import { api } from '../api/client'

const PAGE_SIZE = 20 // 한 페이지에 보여 줄 글 수
const PAGE_GROUP = 10 // 아래에 한 번에 보여 줄 페이지 번호 수 (1~10, 11~20, ...)
const EMPTY = { fileName: '', dateFrom: '', dateTo: '' }

/** '2026-11-27T16:40:01' → '2026-11-27 16:40' */
const fmt = (iso) => (iso ? iso.replace('T', ' ').slice(0, 16) : '')

/**
 * 탭으로 나뉜 줄(표를 .txt 로 저장한 모양)이 이어지면 표로, 나머지는 글로 그린다.
 * 파일은 탭 구분 그대로 두고 화면에서만 표로 보여 주는 결과 화면과 같은 방식이다.
 */
function TextBody({ text }) {
  const parts = []
  for (const line of text.split('\n')) {
    const isRow = line.includes('\t')
    const last = parts[parts.length - 1]
    if (last && last.table === isRow) last.lines.push(line)
    else parts.push({ table: isRow, lines: [line] })
  }
  return (
    <div className="board-text">
      {parts.map((p, i) =>
        p.table ? (
          <div key={i} className="table-view table-scroll">
            <table>
              <tbody>
                {p.lines.map((l, r) => (
                  <tr key={r}>
                    {l.split('\t').map((c, k) => (r === 0 ? <th key={k}>{c}</th> : <td key={k}>{c}</td>))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <pre key={i} className="rendered">{p.lines.join('\n')}</pre>
        ),
      )}
    </div>
  )
}

function Detail({ docId }) {
  const navigate = useNavigate()
  const location = useLocation()
  // 목록에서 들어왔으면 뒤로 가기(검색 조건 유지), 주소로 바로 들어왔으면 게시판 첫 화면으로
  const back = () => (location.state?.fromList ? navigate(-1) : navigate('/board'))
  const [doc, setDoc] = useState(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    api.documentText(docId).then(setDoc, (err) => setError(err.message))
  }, [docId])

  const [deleting, setDeleting] = useState(false)

  // 완전 삭제: 원본·변환 결과가 모두 지워지고 되돌릴 수 없으므로 확인창으로 한 번 더 묻는다
  const remove = async () => {
    if (!window.confirm(`'${doc.file_name}' 을(를) 삭제할까요?\n원본 파일과 변환 결과가 모두 지워지고 되돌릴 수 없습니다.`)) return
    setDeleting(true)
    setError('')
    try {
      await api.deleteDocument(docId)
      back() // 목록으로 돌아가면 목록을 새로 불러와서 지운 문서가 사라진다
    } catch (err) {
      setError(err.message) // 변환 중·AI 도우미 작업 중이면 서버가 이유를 알려 준다
      setDeleting(false)
    }
  }

  const copy = async () => {
    await navigator.clipboard.writeText(doc.extracted_text)
    setNotice('복사했습니다')
    setTimeout(() => setNotice(''), 2000)
  }

  return (
    <section className="board-detail">
      <div className="toolbar card">
        <button onClick={back}>← 목록</button>
        <strong className="grow">{doc?.file_name ?? ''}</strong>
        {doc && (
          <>
            <span className="muted">
              업로드 {fmt(doc.uploaded_at)} · 변환 {fmt(doc.converted_at)}
            </span>
            <button onClick={copy}>복사</button>
            <button className="primary" onClick={() => navigate(`/documents/${docId}`)} title="원본 이미지, 블록 수정·재시도, 다운로드">
              결과 화면에서 열기
            </button>
            <button className="danger" onClick={remove} disabled={deleting} title="원본 파일과 변환 결과를 모두 지웁니다 (되돌릴 수 없음)">
              {deleting ? '삭제 중...' : '삭제'}
            </button>
          </>
        )}
        {notice && <span className="notice">{notice}</span>}
      </div>
      {error && <p className="error">{error}</p>}
      {doc && <div className="card">{doc.extracted_text ? <TextBody text={doc.extracted_text} /> : <p className="muted">(추출된 글자가 없습니다)</p>}</div>}
    </section>
  )
}

/**
 * 페이지 번호 줄:  « 처음  ‹ 이전   1 2 3 … 10   다음 ›  끝 »
 * - 번호는 버튼 모양이 아닌 그냥 숫자(글자)로 보여 주고, 누르면 그 페이지로 간다. 지금 페이지는 굵게 표시한다
 * - 번호는 PAGE_GROUP(10)개씩 묶어서 보여 준다. 지금 페이지가 13 이면 11~20 이 보인다
 * - [이전]/[다음]은 한 페이지씩 움직인다. 묶음 끝에서 [다음]을 누르면 다음 묶음(11~20)이 보인다
 */
function Pager({ page, pages, onGo }) {
  if (pages <= 1) return null
  const first = Math.floor((page - 1) / PAGE_GROUP) * PAGE_GROUP + 1
  const last = Math.min(first + PAGE_GROUP - 1, pages)
  const numbers = Array.from({ length: last - first + 1 }, (_, i) => first + i)
  return (
    <nav className="pager" aria-label="페이지">
      <button disabled={page === 1} onClick={() => onGo(1)} title="첫 페이지">
        « 처음
      </button>
      <button disabled={page === 1} onClick={() => onGo(page - 1)} title="이전 페이지">
        ‹ 이전
      </button>
      <span className="page-numbers">
        {numbers.map((n) =>
          n === page ? (
            <strong key={n} aria-current="page">
              {n}
            </strong>
          ) : (
            <a
              key={n}
              href={`?page=${n}`}
              onClick={(e) => {
                e.preventDefault() // 주소 이동은 onGo(검색 조건 유지)가 하므로 브라우저 기본 이동은 막는다
                onGo(n)
              }}
            >
              {n}
            </a>
          ),
        )}
      </span>
      <button disabled={page === pages} onClick={() => onGo(page + 1)} title="다음 페이지">
        다음 ›
      </button>
      <button disabled={page === pages} onClick={() => onGo(pages)} title="마지막 페이지">
        끝 »
      </button>
    </nav>
  )
}

/** 주소의 ?file_name=&date_from=&date_to= → 검색 조건 */
const readQuery = (params) => ({
  fileName: params.get('file_name') ?? '',
  dateFrom: params.get('date_from') ?? '',
  dateTo: params.get('date_to') ?? '',
})

export default function BoardPage() {
  const { docId } = useParams()
  return docId ? <Detail key={docId} docId={docId} /> : <BoardList />
}

function BoardList() {
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  // [검색]을 누른 조건과 페이지는 주소에 있다 (입력할 때마다 서버에 묻지 않도록, 입력 중인 값 form 과 나눠 둔다)
  const fileName = params.get('file_name') ?? ''
  const dateFrom = params.get('date_from') ?? ''
  const dateTo = params.get('date_to') ?? ''
  const page = Math.max(1, Number(params.get('page')) || 1)
  const [form, setForm] = useState(() => readQuery(params))
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  // 체크한 문서 (선택 삭제용). 페이지·검색 조건이 바뀌면 비운다 — 안 보이는 문서가 선택된 채 지워지는 일을 막기 위해서다
  const [selected, setSelected] = useState(() => new Set())
  const [deleting, setDeleting] = useState(false)
  const [notice, setNotice] = useState('')

  // 메뉴를 다시 누르거나 뒤로 가기로 주소가 바뀌면 입력칸도 주소의 조건으로 맞춘다
  useEffect(() => {
    setForm({ fileName, dateFrom, dateTo })
  }, [fileName, dateFrom, dateTo])

  /** 검색 조건·페이지를 주소에 쓴다. 빈 값은 주소에서 뺀다 */
  const go = (q, p) => {
    const next = new URLSearchParams()
    if (q.fileName) next.set('file_name', q.fileName)
    if (q.dateFrom) next.set('date_from', q.dateFrom)
    if (q.dateTo) next.set('date_to', q.dateTo)
    if (p > 1) next.set('page', String(p))
    setParams(next)
  }
  const open = (id) => navigate(`/board/${id}`, { state: { fromList: true } })

  // 선택 비교: 체크한 순서와 상관없이 목록 위(최신)쪽 문서를 B, 아래(예전)쪽을 A 로 둔다 — 보통 "예전 → 새것" 으로 보기 때문
  const compareSelected = () => {
    const picked = (data?.items ?? []).filter((it) => selected.has(it.doc_id))
    if (picked.length !== 2) return
    const q = new URLSearchParams({ a: picked[1].doc_id, b: picked[0].doc_id })
    navigate(`/board/compare?${q}`, { state: { fromList: true } })
  }

  const load = useCallback(async () => {
    setError('')
    try {
      setData(await api.documents({ fileName, dateFrom, dateTo, page, size: PAGE_SIZE }))
    } catch (err) {
      setError(err.message)
    }
  }, [fileName, dateFrom, dateTo, page])

  useEffect(() => {
    load()
    setSelected(new Set())
  }, [load])

  const items = data?.items ?? []
  const allChecked = items.length > 0 && items.every((it) => selected.has(it.doc_id))
  const someChecked = items.some((it) => selected.has(it.doc_id))

  const toggle = (id) =>
    setSelected((s) => {
      const next = new Set(s)
      next.has(id) ? next.delete(id) : next.add(id)
      return next
    })
  // 머리줄 체크박스: 이 페이지 문서를 모두 선택 / 모두 해제
  const toggleAll = () => setSelected(allChecked ? new Set() : new Set(items.map((it) => it.doc_id)))

  // 선택 삭제: 몇 개·어떤 파일인지 확인창에 보여 주고, 지울 수 없는 문서(변환 중 등)는 건너뛴 결과를 알려 준다
  const removeSelected = async () => {
    const picked = items.filter((it) => selected.has(it.doc_id))
    if (picked.length === 0) return
    const names = picked.slice(0, 5).map((it) => `· ${it.file_name}`).join('\n') + (picked.length > 5 ? `\n… 외 ${picked.length - 5}개` : '')
    if (!window.confirm(`${picked.length}개 문서를 삭제할까요?\n\n${names}\n\n원본 파일과 변환 결과가 모두 지워지고 되돌릴 수 없습니다.`)) return
    setDeleting(true)
    setError('')
    try {
      const res = await api.deleteDocuments(picked.map((it) => it.doc_id))
      const skipped = res.skipped.map((s) => `${s.file_name}: ${s.reason}`)
      setNotice(`${res.deleted.length}개 삭제했습니다` + (skipped.length ? ` · ${skipped.length}개 건너뜀` : ''))
      if (skipped.length) setError(`건너뛴 문서 — ${skipped.join(' / ')}`)
      setTimeout(() => setNotice(''), 4000)
      // 이 페이지를 다 지웠으면 앞 페이지로 (빈 페이지가 보이지 않게)
      if (res.deleted.length === items.length && page > 1) go({ fileName, dateFrom, dateTo }, page - 1)
      else await load()
      setSelected(new Set())
    } catch (err) {
      setError(err.message)
    } finally {
      setDeleting(false)
    }
  }

  const search = (e) => {
    e.preventDefault()
    if (form.dateFrom && form.dateTo && form.dateFrom > form.dateTo) {
      setError('시작 날짜가 끝 날짜보다 늦습니다.')
      return
    }
    go({ ...form, fileName: form.fileName.trim() }, 1)
  }

  const clear = () => {
    setForm(EMPTY)
    go(EMPTY, 1)
  }

  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }))

  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1

  return (
    <section className="board">
      <form className="card board-search" onSubmit={search}>
        <label>
          파일명
          <input type="search" value={form.fileName} onChange={set('fileName')} placeholder="일부만 입력해도 됩니다" maxLength={255} />
        </label>
        <label>
          업로드 날짜
          <input type="date" value={form.dateFrom} onChange={set('dateFrom')} max={form.dateTo || undefined} />
        </label>
        <span>~</span>
        <label>
          <input type="date" value={form.dateTo} onChange={set('dateTo')} min={form.dateFrom || undefined} aria-label="업로드 날짜 끝" />
        </label>
        <button type="submit" className="primary">
          검색
        </button>
        <button type="button" onClick={clear}>
          초기화
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {data && (
        <div className="card">
          <div className="board-count board-actions">
            <span className="grow">
              전체 <strong>{data.total}</strong>건{selected.size > 0 && <> · <strong>{selected.size}</strong>개 선택</>}
            </span>
            {notice && <span className="notice">{notice}</span>}
            {selected.size > 0 && (
              <button type="button" onClick={() => setSelected(new Set())} disabled={deleting}>
                선택 해제
              </button>
            )}
            <button
              type="button"
              className="primary"
              onClick={compareSelected}
              disabled={selected.size !== 2 || deleting}
              title={selected.size === 2 ? '체크한 두 문서의 변환 텍스트를 나란히 비교합니다' : '비교할 문서를 정확히 2개 체크해 주세요'}
            >
              선택 비교{selected.size === 2 ? ' (2)' : ''}
            </button>
            <button type="button" className="danger" onClick={removeSelected} disabled={selected.size === 0 || deleting} title="체크한 문서의 원본 파일과 변환 결과를 모두 지웁니다 (되돌릴 수 없음)">
              {deleting ? '삭제 중...' : `선택 삭제${selected.size ? ` (${selected.size})` : ''}`}
            </button>
          </div>
          <div className="table-scroll">
            <table className="board-table">
              <thead>
                <tr>
                  <th className="check">
                    <input
                      type="checkbox"
                      aria-label="이 페이지 모두 선택"
                      title="이 페이지 모두 선택"
                      checked={allChecked}
                      ref={(el) => el && (el.indeterminate = someChecked && !allChecked)}
                      onChange={toggleAll}
                      disabled={items.length === 0 || deleting}
                    />
                  </th>
                  <th className="num">번호</th>
                  <th>파일명</th>
                  <th>형식</th>
                  <th>업로드</th>
                  <th>변환</th>
                  <th className="num">글자 수</th>
                </tr>
              </thead>
              <tbody>
                {data.items.length === 0 && (
                  <tr>
                    <td colSpan={7} className="empty">
                      조건에 맞는 변환 결과가 없습니다.
                    </td>
                  </tr>
                )}
                {data.items.map((item, i) => (
                  <tr key={item.doc_id} onClick={() => open(item.doc_id)} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && open(item.doc_id)}>
                    {/* 체크박스 칸을 눌러도 상세 화면으로 넘어가지 않게 행의 클릭을 막는다 */}
                    <td className="check" onClick={(e) => e.stopPropagation()}>
                      <input type="checkbox" aria-label={`${item.file_name} 선택`} checked={selected.has(item.doc_id)} onChange={() => toggle(item.doc_id)} disabled={deleting} />
                    </td>
                    {/* 번호: 최신 글이 가장 큰 번호 (게시판 관례) */}
                    <td className="num">{data.total - (page - 1) * PAGE_SIZE - i}</td>
                    <td className="title">
                      <span className="file-name">{item.file_name}</span>
                      <small>{item.preview.replace(/\s+/g, ' ')}</small>
                    </td>
                    <td>{item.file_type.toUpperCase()}</td>
                    <td className="date">{fmt(item.uploaded_at)}</td>
                    <td className="date">{fmt(item.converted_at)}</td>
                    <td className="num">{item.text_length.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager page={page} pages={pages} onGo={(p) => go({ fileName, dateFrom, dateTo }, p)} />
        </div>
      )}
    </section>
  )
}
