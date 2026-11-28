/**
 * [이 파일이 하는 일]
 * 변환 결과 게시판. 변환이 끝난 문서를 표(번호·파일명·형식·업로드일·변환일·글자 수)로 보여 주고,
 * 줄을 누르면 DB 에 저장된 변환 텍스트를 상세보기로 연다.
 *
 * 검색 조건
 * - 파일명: 일부만 넣어도 찾는다 (서버에서 SQL LIKE '%입력%')
 * - 날짜: 업로드 날짜 기간 (시작일·끝일 모두 포함). 둘 중 하나만 넣어도 된다
 *
 * 상세보기에서 [결과 화면에서 열기]를 누르면 원본 이미지·블록 수정·다운로드가 있는 기존 결과 화면으로 간다.
 */
import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client'

const PAGE_SIZE = 20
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

function Detail({ docId, onBack, onOpen }) {
  const [doc, setDoc] = useState(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    api.documentText(docId).then(setDoc, (err) => setError(err.message))
  }, [docId])

  const copy = async () => {
    await navigator.clipboard.writeText(doc.extracted_text)
    setNotice('복사했습니다')
    setTimeout(() => setNotice(''), 2000)
  }

  return (
    <section className="board-detail">
      <div className="toolbar card">
        <button onClick={onBack}>← 목록</button>
        <strong className="grow">{doc?.file_name ?? ''}</strong>
        {doc && (
          <>
            <span className="muted">
              업로드 {fmt(doc.uploaded_at)} · 변환 {fmt(doc.converted_at)}
            </span>
            <button onClick={copy}>복사</button>
            <button className="primary" onClick={() => onOpen(docId)} title="원본 이미지, 블록 수정·재시도, 다운로드">
              결과 화면에서 열기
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

export default function BoardPage({ onOpen }) {
  const [form, setForm] = useState(EMPTY) // 입력 중인 검색 조건
  const [query, setQuery] = useState(EMPTY) // [검색]을 누른 조건 (입력할 때마다 서버에 묻지 않도록 나눠 둔다)
  const [page, setPage] = useState(1)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [openId, setOpenId] = useState(null)

  const load = useCallback(async () => {
    setError('')
    try {
      setData(await api.documents({ ...query, page, size: PAGE_SIZE }))
    } catch (err) {
      setError(err.message)
    }
  }, [query, page])

  useEffect(() => {
    load()
  }, [load])

  const search = (e) => {
    e.preventDefault()
    if (form.dateFrom && form.dateTo && form.dateFrom > form.dateTo) {
      setError('시작 날짜가 끝 날짜보다 늦습니다.')
      return
    }
    setQuery({ ...form, fileName: form.fileName.trim() })
    setPage(1)
  }

  const clear = () => {
    setForm(EMPTY)
    setQuery(EMPTY)
    setPage(1)
  }

  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }))

  if (openId) return <Detail docId={openId} onBack={() => setOpenId(null)} onOpen={onOpen} />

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
          <p className="board-count">
            전체 <strong>{data.total}</strong>건
          </p>
          <div className="table-scroll">
            <table className="board-table">
              <thead>
                <tr>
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
                    <td colSpan={6} className="empty">
                      조건에 맞는 변환 결과가 없습니다.
                    </td>
                  </tr>
                )}
                {data.items.map((item, i) => (
                  <tr key={item.doc_id} onClick={() => setOpenId(item.doc_id)} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && setOpenId(item.doc_id)}>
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
          {pages > 1 && (
            <div className="pager">
              <button disabled={page <= 1} onClick={() => setPage(page - 1)}>
                이전
              </button>
              <span>
                {page} / {pages}
              </span>
              <button disabled={page >= pages} onClick={() => setPage(page + 1)}>
                다음
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
