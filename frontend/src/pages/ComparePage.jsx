/**
 * [이 파일이 하는 일]
 * 변환 결과 게시판에서 체크한 두 문서의 변환 텍스트를 나란히 놓고 비교한다 (게시판 [선택 비교]).
 *
 * - 왼쪽 A(기준) · 오른쪽 B(비교). 같은 줄끼리 같은 높이에 맞춰 보여 준다
 * - 줄 색: 바뀜(노랑) · A 에만 있음(빨강, 삭제) · B 에만 있음(초록, 추가). 바뀐 줄 안에서는 바뀐 글자만 진하게 표시
 * - 같은 줄이 길게 이어지면 앞뒤 CONTEXT 줄만 남기고 접는다. 접힌 줄을 누르면 펼친다
 * - [이전 차이]/[다음 차이]로 바뀐 곳을 차례로 찾아간다
 * - [공백 차이 무시]: OCR 은 띄어쓰기가 조금씩 달라지는 일이 많아서, 켜면 띄어쓰기만 다른 줄은 같은 줄로 본다
 * 실제 비교는 서버가 한다 (backend/app/pipeline/compare.py). 이 화면은 결과를 그리기만 한다.
 *
 * [주소(URL)]
 * - /board/compare?a=<doc_id>&b=<doc_id>&ignore_space=1 : 새로고침·즐겨찾기해도 같은 비교가 다시 열린다
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router'
import { api } from '../api/client'

const CONTEXT = 3 // 바뀐 줄 앞뒤로 접지 않고 남겨 둘 같은 줄 수
const MIN_FOLD = 2 // 이보다 적은 줄은 접지 않는다 (한 줄 접기는 오히려 번거롭다)

const fmt = (iso) => (iso ? iso.replace('T', ' ').slice(0, 16) : '')
const LABEL = { change: '바뀜', delete: 'A에만', insert: 'B에만' }

/** 줄 하나. segs(글자 조각)가 있으면 바뀐 글자만 진하게 칠한다 */
function LineText({ side, showEmpty }) {
  if (!side) return null
  if (!side.segs) return side.text === '' && showEmpty ? <span className="cmp-empty-line">(빈 줄)</span> : side.text
  return side.segs.map(([op, text], i) =>
    op === 'eq' ? <span key={i}>{text}</span> : <mark key={i} className={`cmp-${op}`}>{text}</mark>,
  )
}

/**
 * 서버가 준 줄 목록 → 화면에 그릴 목록. 같은 줄이 길게 이어지면 { fold: true, from, to } 한 칸으로 접는다.
 * 바뀐 덩어리(같은 줄이 아닌 줄이 이어진 곳)의 시작 위치도 함께 돌려준다 ([다음 차이] 이동용)
 */
function buildView(rows, expanded, foldOn) {
  const items = []
  const hunks = []
  let i = 0
  while (i < rows.length) {
    if (rows[i].type !== 'equal') {
      if (i === 0 || rows[i - 1].type === 'equal') hunks.push(i)
      items.push({ row: rows[i], index: i })
      i += 1
      continue
    }
    let j = i
    while (j < rows.length && rows[j].type === 'equal') j += 1
    // [i, j) 가 같은 줄 구간. 문서 처음/끝이 아니면 앞뒤 CONTEXT 줄은 남긴다
    const keepHead = i === 0 ? 0 : CONTEXT
    const keepTail = j === rows.length ? 0 : CONTEXT
    const from = i + keepHead
    const to = j - keepTail
    if (foldOn && to - from >= MIN_FOLD && !expanded.has(from)) {
      for (let k = i; k < from; k += 1) items.push({ row: rows[k], index: k })
      items.push({ fold: true, from, to })
      for (let k = to; k < j; k += 1) items.push({ row: rows[k], index: k })
    } else {
      for (let k = i; k < j; k += 1) items.push({ row: rows[k], index: k })
    }
    i = j
  }
  return { items, hunks }
}

function DocHead({ tag, doc }) {
  return (
    <div className="cmp-doc">
      <span className={`cmp-tag cmp-tag-${tag.toLowerCase()}`}>{tag}</span>
      <div>
        <strong>{doc.file_name}</strong>
        <div className="muted">
          {doc.file_type.toUpperCase()} · 업로드 {fmt(doc.uploaded_at)} · 변환 {fmt(doc.converted_at)}
        </div>
      </div>
    </div>
  )
}

export default function ComparePage() {
  const navigate = useNavigate()
  const location = useLocation()
  const [params, setParams] = useSearchParams()
  const a = params.get('a') ?? ''
  const b = params.get('b') ?? ''
  const ignoreSpace = params.get('ignore_space') === '1'
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [foldOn, setFoldOn] = useState(true)
  const [expanded, setExpanded] = useState(() => new Set())
  const [current, setCurrent] = useState(-1) // 지금 보고 있는 차이 번호 ([이전/다음 차이])
  const rowRefs = useRef(new Map())

  // 목록에서 들어왔으면 뒤로 가기(검색 조건 유지), 주소로 바로 들어왔으면 게시판 첫 화면으로
  const back = () => (location.state?.fromList ? navigate(-1) : navigate('/board'))

  useEffect(() => {
    if (!a || !b) {
      setError('비교할 두 문서를 게시판에서 선택해 주세요.')
      return
    }
    let stop = false
    setLoading(true)
    setError('')
    api
      .compareDocuments(a, b, { ignoreSpace })
      .then(
        (res) => !stop && (setData(res), setExpanded(new Set()), setCurrent(-1)),
        (err) => !stop && setError(err.message),
      )
      .finally(() => !stop && setLoading(false))
    return () => {
      stop = true
    }
  }, [a, b, ignoreSpace])

  const view = useMemo(() => (data ? buildView(data.rows, expanded, foldOn) : null), [data, expanded, foldOn])

  /** 주소의 a·b·공백 무시를 바꾼다. replace: 뒤로 가기를 하면 비교 화면 전체를 빠져나가 목록으로 가도록 */
  const setQuery = (next) => {
    const q = new URLSearchParams({ a: next.a ?? a, b: next.b ?? b })
    if (next.ignoreSpace ?? ignoreSpace) q.set('ignore_space', '1')
    setParams(q, { replace: true, state: location.state })
  }

  const goHunk = (n) => {
    if (!view || view.hunks.length === 0) return
    const k = (n + view.hunks.length) % view.hunks.length
    setCurrent(k)
    rowRefs.current.get(view.hunks[k])?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  const s = data?.stats

  return (
    <section className="board-compare">
      <div className="toolbar card">
        <button onClick={back}>← 목록</button>
        <strong className="grow">문서 비교</strong>
        <label title="띄어쓰기·공백만 다른 줄은 같은 줄로 봅니다">
          <input type="checkbox" checked={ignoreSpace} onChange={(e) => setQuery({ ignoreSpace: e.target.checked })} />
          공백 차이 무시
        </label>
        <label title="바뀐 곳 앞뒤 몇 줄만 남기고 같은 줄은 접습니다">
          <input type="checkbox" checked={foldOn} onChange={(e) => setFoldOn(e.target.checked)} />
          같은 줄 접기
        </label>
        <button onClick={() => setQuery({ a: b, b: a })} disabled={!data} title="왼쪽(A)과 오른쪽(B)을 바꿉니다">
          A ↔ B
        </button>
        <button onClick={() => goHunk(current - 1)} disabled={!view || view.hunks.length === 0}>
          ‹ 이전 차이
        </button>
        <button onClick={() => goHunk(current + 1)} disabled={!view || view.hunks.length === 0}>
          다음 차이 ›
        </button>
      </div>

      {error && <p className="error">{error}</p>}
      {loading && !data && <p className="muted">비교하는 중...</p>}

      {data && (
        <>
          <div className="card cmp-summary">
            <div className="cmp-docs">
              <DocHead tag="A" doc={data.a} />
              <DocHead tag="B" doc={data.b} />
            </div>
            <div className="cmp-stats">
              <span className="cmp-stat">
                유사도 <strong>{(s.similarity * 100).toFixed(1)}%</strong>
              </span>
              <span className="cmp-stat">같음 {s.equal.toLocaleString()}줄</span>
              <span className="cmp-stat cmp-stat-change">바뀜 {s.change.toLocaleString()}줄</span>
              <span className="cmp-stat cmp-stat-delete">A에만 {s.delete.toLocaleString()}줄</span>
              <span className="cmp-stat cmp-stat-insert">B에만 {s.insert.toLocaleString()}줄</span>
              <span className="muted">
                (A {s.lines_a.toLocaleString()}줄 · B {s.lines_b.toLocaleString()}줄{view.hunks.length > 0 && ` · 차이 ${view.hunks.length}곳`}
                {current >= 0 && ` 중 ${current + 1}번째`})
              </span>
              {loading && <span className="muted">다시 비교하는 중...</span>}
            </div>
            {s.identical && <p className="cmp-same">두 문서의 변환 텍스트가 같습니다{ignoreSpace && ' (공백 차이 무시)'}.</p>}
          </div>

          <div className="card table-scroll">
            <table className="cmp-table">
              <colgroup>
                <col className="cmp-no-col" />
                <col />
                <col className="cmp-no-col" />
                <col />
              </colgroup>
              <thead>
                <tr>
                  <th colSpan={2}>A · {data.a.file_name}</th>
                  <th colSpan={2}>B · {data.b.file_name}</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.length === 0 && (
                  <tr>
                    <td colSpan={4} className="empty">
                      두 문서 모두 추출된 글자가 없습니다.
                    </td>
                  </tr>
                )}
                {view.items.map((it) =>
                  it.fold ? (
                    <tr key={`fold-${it.from}`} className="cmp-fold">
                      <td colSpan={4}>
                        <button type="button" className="link" onClick={() => setExpanded((e) => new Set(e).add(it.from))}>
                          ⋯ 같은 줄 {(it.to - it.from).toLocaleString()}개 펼치기
                        </button>
                      </td>
                    </tr>
                  ) : (
                    <tr
                      key={it.index}
                      ref={(el) => (el ? rowRefs.current.set(it.index, el) : rowRefs.current.delete(it.index))}
                      className={`cmp-row cmp-${it.row.type}${view.hunks[current] === it.index ? ' cmp-current' : ''}`}
                      title={LABEL[it.row.type]}
                    >
                      <td className="cmp-no">{it.row.a?.no ?? ''}</td>
                      <td className={`cmp-text${it.row.a ? '' : ' cmp-blank'}`}>
                        <LineText side={it.row.a} showEmpty={it.row.type !== 'equal'} />
                      </td>
                      <td className="cmp-no">{it.row.b?.no ?? ''}</td>
                      <td className={`cmp-text${it.row.b ? '' : ' cmp-blank'}`}>
                        <LineText side={it.row.b} showEmpty={it.row.type !== 'equal'} />
                      </td>
                    </tr>
                  ),
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  )
}
