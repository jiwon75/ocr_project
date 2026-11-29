/**
 * [이 파일이 하는 일]
 * 폴더에서 고른 파일들을 "한 개씩 차례대로" 변환하는 화면. 두 단계로 나뉜다.
 *
 *   1) 고르기:  폴더 안 파일 목록을 보여 준다. 지원 형식·크기를 통과한 파일만 체크할 수 있고,
 *              최대 VITE_MAX_BATCH_FILES 개까지 고른다.
 *              - 통과한 파일이 최대 개수 이하이면 전부 미리 체크해 둔다.
 *              - 더 많으면 아무것도 체크하지 않고 사용자가 직접 고른다. 다 고르면 나머지 체크 칸은 잠긴다.
 *              - 형식이 다르거나 너무 큰 파일은 "제외된 파일" 에 이유와 함께 접어 둔다.
 *   2) 변환:    1번 파일 업로드 → 끝날 때까지(완료/실패) 상태 확인 → 2번 파일 업로드 → ...
 *              파일마다 진행 단계·블록 처리 n/N·결과(블록 수, 텍스트 미리보기, 결과 화면 링크)를 보여 준다.
 *              한 파일이 실패해도 다음 파일은 계속 변환한다.
 *
 * [왜 서버에 한꺼번에 올리지 않는지]
 * 서버는 파일 1개짜리 업로드 API 만 있다. 브라우저가 차례대로 올리면 서버를 바꾸지 않아도 되고,
 * 앞 파일이 끝난 뒤에 다음 파일을 올리므로 워커 하나가 한 파일에 집중한다.
 * 그 대신 변환 중에 이 화면을 벗어나면 아직 안 올린 파일은 올라가지 않는다 (이미 올린 파일은 서버에서 계속 처리됨).
 * 그래서 변환 중에는 결과 화면 링크를 새 탭으로 열고, 창을 닫으려 하면 브라우저가 한 번 묻게 한다.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router'
import { api } from '../api/client'
import { LANGUAGES, MAX_BATCH_FILES, STAGE_NAMES, STATUS_POLL_MS } from '../config'
import { fileProblem, sizeText } from '../fileCheck'

// 파일 한 개의 상태 → 화면에 쓸 이름
const STATE_LABELS = {
  waiting: '차례 기다리는 중',
  uploading: '업로드 중',
  queued: '서버 대기',
  analyzing: '구조 분석',
  processing: '블록 처리',
  merging: '합치기',
  done: '완료',
  failed: '실패',
}
const FINISHED = ['done', 'failed']

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

export default function BatchPanel({ files, onClose, serverReady }) {
  // 폴더 안 파일 목록. 경로(하위 폴더 포함) 순으로 정렬하고, 숨김 파일(.DS_Store 등)은 뺀다
  const entries = useMemo(
    () =>
      files
        .filter((f) => !f.name.startsWith('.'))
        .map((f) => {
          const path = f.webkitRelativePath || f.name // '폴더/하위/파일.pdf'
          // 화면에는 고른 폴더 이름을 빼고 보여 준다 ('하위/파일.pdf')
          return { file: f, path, label: path.split('/').slice(1).join('/') || path, problem: fileProblem(f) }
        })
        .sort((a, b) => a.path.localeCompare(b.path, 'ko', { numeric: true })),
    [files],
  )
  const folderName = entries[0]?.path.split('/')[0] ?? ''
  const usable = entries.filter((e) => !e.problem)
  const excluded = entries.filter((e) => e.problem)

  // 통과한 파일이 최대 개수 이하면 전부 체크, 더 많으면 사용자가 고른다
  const [selected, setSelected] = useState(() => (usable.length <= MAX_BATCH_FILES ? usable.map((e) => e.path) : []))
  const [language, setLanguage] = useState('auto')
  const [rows, setRows] = useState(null) // null 이면 고르기 단계, 배열이면 변환 단계
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false // 화면을 벗어나면 다음 파일을 올리지 않는다
    }
  }, [])

  const running = rows !== null && rows.some((r) => !FINISHED.includes(r.state))

  // 변환 중에 창을 닫거나 새로고침하려 하면 브라우저가 "나가시겠습니까?" 를 묻는다
  useEffect(() => {
    if (!running) return
    const warn = (e) => e.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [running])

  const toggle = (path) =>
    setSelected((s) => (s.includes(path) ? s.filter((p) => p !== path) : s.length < MAX_BATCH_FILES ? [...s, path] : s))

  /** 파일 하나(i번)의 화면 상태를 바꾼다 */
  const patch = (i, values) => {
    if (alive.current) setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...values } : r)))
  }

  const start = async () => {
    // 목록에 보이는 순서대로 변환한다 (체크한 순서가 아니라)
    const picked = usable.filter((e) => selected.includes(e.path))
    setRows(picked.map((e) => ({ path: e.path, label: e.label, size: e.file.size, state: 'waiting', docId: null, status: null, error: '' })))

    for (let i = 0; i < picked.length; i++) {
      if (!alive.current) return
      patch(i, { state: 'uploading' })
      let docId
      try {
        docId = (await api.upload(picked[i].file, language)).doc_id
        patch(i, { docId, state: 'queued' })
      } catch (err) {
        patch(i, { state: 'failed', error: `업로드 실패: ${err.message}` })
        continue // 다음 파일로
      }
      // 이 파일이 완료/실패할 때까지 기다린 뒤 다음 파일을 올린다
      for (;;) {
        await sleep(STATUS_POLL_MS)
        if (!alive.current) return
        try {
          const s = await api.status(docId)
          patch(i, { state: s.status, status: s, error: s.status === 'failed' ? s.error?.message ?? '' : '' })
          if (FINISHED.includes(s.status)) break
        } catch (err) {
          patch(i, { state: 'failed', error: `상태 확인 실패: ${err.message}` })
          break
        }
      }
    }
  }

  // ---------------- 1) 고르기 ----------------
  if (rows === null) {
    return (
      <section className="card batch">
        <h2>📁 {folderName}</h2>
        <p className="batch-guide">
          <span>
            변환할 파일을 <strong>최대 {MAX_BATCH_FILES}개</strong> 고르세요. 고른 파일은 목록 순서대로 한 개씩 변환합니다.
          </span>
          <span className="batch-count">
            {selected.length}/{MAX_BATCH_FILES}개 선택
          </span>
        </p>

        {usable.length === 0 ? (
          <p className="error">이 폴더에는 변환할 수 있는 파일이 없습니다.</p>
        ) : (
          <ul className="batch-pick">
            {usable.map((e) => {
              const checked = selected.includes(e.path)
              const locked = !checked && selected.length >= MAX_BATCH_FILES
              return (
                <li key={e.path} className={locked ? 'locked' : ''}>
                  <label title={locked ? `최대 ${MAX_BATCH_FILES}개까지 고를 수 있습니다. 다른 파일의 체크를 먼저 푸세요.` : ''}>
                    <input type="checkbox" checked={checked} disabled={locked} onChange={() => toggle(e.path)} />
                    <span className="batch-path">{e.label}</span>
                    <small>{sizeText(e.file.size)}</small>
                  </label>
                </li>
              )
            })}
          </ul>
        )}

        {excluded.length > 0 && (
          <details className="batch-excluded">
            <summary>제외된 파일 {excluded.length}개 (형식 또는 크기)</summary>
            <ul>
              {excluded.map((e) => (
                <li key={e.path}>
                  <span className="batch-path">{e.label}</span> — <small>{e.problem}</small>
                </li>
              ))}
            </ul>
          </details>
        )}

        <div className="controls">
          <label>
            언어&nbsp;
            <select value={language} onChange={(e) => setLanguage(e.target.value)}>
              {LANGUAGES.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </select>
          </label>
          <span className="batch-buttons">
            <button onClick={onClose}>취소</button>
            <button className="primary" onClick={start} disabled={selected.length === 0}>
              {selected.length}개 차례대로 변환
            </button>
          </span>
        </div>
        {!serverReady && <p className="hint">OCR 모델을 불러오는 중입니다. 지금 올리면 준비가 끝난 뒤 처리됩니다.</p>}
      </section>
    )
  }

  // ---------------- 2) 변환 ----------------
  const doneCount = rows.filter((r) => r.state === 'done').length
  const failedCount = rows.filter((r) => r.state === 'failed').length
  return (
    <section className="card batch">
      <h2>📁 {folderName} — 차례대로 변환</h2>
      {running ? (
        <p className="hint">변환이 끝날 때까지 이 화면에 있어 주세요. 다른 메뉴로 가면 아직 안 올린 파일은 변환되지 않습니다. 결과 화면은 새 탭으로 열립니다.</p>
      ) : (
        <p className="batch-guide">
          <span>
            모두 끝났습니다: 완료 {doneCount}개{failedCount > 0 && <span className="danger-text">, 실패 {failedCount}개</span>}
          </span>
        </p>
      )}
      <ol className="batch-rows">
        {rows.map((r, i) => (
          <BatchRow key={r.path} index={i} row={r} />
        ))}
      </ol>
      {!running && (
        <div className="batch-buttons end">
          <Link to="/board" className="button-like">
            변환 결과 게시판
          </Link>
          <button className="primary" onClick={onClose}>
            다른 파일 올리기
          </button>
        </div>
      )}
    </section>
  )
}

/** 파일 한 개의 진행 상태와 결과 */
function BatchRow({ index, row }) {
  const [preview, setPreview] = useState(null) // null: 안 열림, '': 불러오는 중
  const s = row.status
  const progress = s?.progress
  const blank = { target: '_blank', rel: 'noopener noreferrer' } // 변환 중인 이 화면을 유지하려고 새 탭으로 연다

  const togglePreview = async () => {
    if (preview !== null) return setPreview(null)
    setPreview('')
    try {
      const text = await api.result(row.docId, { format: 'txt' })
      setPreview(text.trim() || '(추출된 글자가 없습니다)')
    } catch (err) {
      setPreview(`미리보기를 불러오지 못했습니다: ${err.message}`)
    }
  }

  return (
    <li className={`batch-row ${row.state}`}>
      <div className="batch-row-head">
        <span className="batch-no">{index + 1}</span>
        <span className="batch-path">{row.label}</span>
        <small>{sizeText(row.size)}</small>
        <span className={`batch-state ${row.state}`}>
          {STATE_LABELS[row.state] ?? row.state}
          {row.state === 'processing' && progress?.total > 0 && ` ${progress.done}/${progress.total}`}
        </span>
      </div>

      {row.state === 'processing' && progress && (
        <div className="bar">
          <div style={{ width: `${progress.percent}%` }} />
        </div>
      )}

      {row.state === 'failed' && (
        <div className="error-box">
          <strong>
            실패
            {s?.error?.stage && ` — ${STAGE_NAMES[s.error.stage] ?? s.error.stage} 단계`}
          </strong>
          <p>{row.error || '알 수 없는 오류'}</p>
          {row.docId && (
            <Link to={`/documents/${row.docId}`} {...blank}>
              자세히 보기 ↗
            </Link>
          )}
        </div>
      )}

      {row.state === 'done' && (
        <div className="batch-result">
          <span>
            {progress?.total ?? 0}개 블록 처리
            {s?.failed_blocks > 0 && <span className="danger-text"> · 추출 실패 블록 {s.failed_blocks}개</span>}
          </span>
          <button onClick={togglePreview}>{preview === null ? '텍스트 미리보기' : '미리보기 닫기'}</button>
          <Link to={`/documents/${row.docId}`} className="button-like" {...blank}>
            결과 화면 ↗
          </Link>
          {preview !== null && <pre className="batch-preview">{preview === '' ? '불러오는 중...' : preview}</pre>}
        </div>
      )}
    </li>
  )
}
