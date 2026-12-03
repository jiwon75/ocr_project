/**
 * [이 파일이 하는 일]
 * 폴더에서 고른 파일들을 변환하는 화면. 실행 방식은 두 가지 중에서 고른다 (MODES).
 *   - 순서대로(동기): 앞 파일이 끝난 뒤에 다음 파일을 올린다.
 *   - 동시에(비동기): 고른 파일을 한꺼번에 올리고, 서버 워커들이 함께 처리한다.
 *     서버가 실제로 동시에 처리하는 수는 backend/.env 의 WORKER_COUNT 다. 워커보다 파일이 많으면 남는 파일은 대기한다.
 * 화면은 두 단계로 나뉜다.
 *
 *   1) 고르기:  폴더 안 파일 목록을 보여 준다. 지원 형식·크기를 통과한 파일만 체크할 수 있고,
 *              최대 VITE_MAX_BATCH_FILES 개까지 고른다.
 *              - 통과한 파일이 최대 개수 이하이면 전부 미리 체크해 둔다.
 *              - 더 많으면 아무것도 체크하지 않고 사용자가 직접 고른다. 다 고르면 나머지 체크 칸은 잠긴다.
 *              - 형식이 다르거나 너무 큰 파일은 "제외된 파일" 에 이유와 함께 접어 둔다.
 *   2) 변환:    순서대로: 1번 파일 업로드 → 끝날 때까지(완료/실패) 상태 확인 → 2번 파일 업로드 → ...
 *              동시에:   모든 파일 업로드 → 파일마다 끝날 때까지 상태 확인
 *              파일마다 진행 단계·블록 처리 n/N·결과(블록 수, 텍스트 미리보기, 결과 화면 링크)를 보여 준다.
 *              한 파일이 실패해도 다음 파일은 계속 변환한다.
 *
 * [업로드 방식]
 * 서버는 파일 1개짜리 업로드 API 만 있다. 두 방식 모두 브라우저가 그 API 를 파일마다 부른다.
 * 순서대로 방식은 변환 중에 이 화면을 벗어나면 아직 안 올린 파일은 올라가지 않는다 (이미 올린 파일은 서버에서 계속 처리됨).
 * 그래서 변환 중에는 결과 화면 링크를 새 탭으로 열고, 창을 닫으려 하면 브라우저가 한 번 묻게 한다.
 *
 * [목록을 주소에 남기는 이유]
 * 올린 파일의 doc_id 는 주소에 /?batch=id1,id2 로 남긴다 (onIds). 결과 화면(/documents/id?batch=id1,id2)에 갔다가
 * 뒤로 가기나 [← 일괄 변환 목록] 으로 돌아오면, 메모리의 파일 목록은 사라졌어도 docIds 로 목록을 다시 그린다.
 * 이때는 파일을 올리지 않고 서버에 상태만 물어본다.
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

// 실행 방식
const MODES = [
  { value: 'sequential', label: '순서대로 (동기)', help: '앞 파일이 끝나면 다음 파일을 올립니다. 컴퓨터 부담이 적습니다.' },
  { value: 'parallel', label: '동시에 (비동기)', help: '고른 파일을 한꺼번에 올려 함께 처리합니다. OCR 이 CPU·메모리를 많이 써서 크게 빨라지지 않을 수 있습니다.' },
]

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

export default function BatchPanel({ files = null, docIds = null, onIds, onClose, serverReady }) {
  // 폴더 안 파일 목록. 경로(하위 폴더 포함) 순으로 정렬하고, 숨김 파일(.DS_Store 등)은 뺀다
  const entries = useMemo(
    () =>
      (files ?? [])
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
  const [mode, setMode] = useState('sequential')
  const [workerTotal, setWorkerTotal] = useState(null) // 서버 워커 수 (동시에 처리할 수 있는 파일 수)
  // null 이면 고르기 단계, 배열이면 변환 단계. 주소의 docIds 로 열면 바로 변환(결과) 단계
  const [runMode, setRunMode] = useState(null) // 실제로 실행한 방식 (변환 단계 제목에 씀)
  const [rows, setRows] = useState(() =>
    docIds ? docIds.map((id) => ({ path: id, label: '', size: null, state: 'queued', docId: id, status: null, error: '' })) : null,
  )
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false // 화면을 벗어나면 다음 파일을 올리지 않는다
    }
  }, [])

  const running = rows !== null && rows.some((r) => !FINISHED.includes(r.state))
  // 이 화면이 파일을 올리는 중인지 (docIds 로 다시 연 목록은 상태만 보므로 벗어나도 괜찮다)
  const sending = files !== null && running

  // 변환 중에 창을 닫거나 새로고침하려 하면 브라우저가 "나가시겠습니까?" 를 묻는다
  useEffect(() => {
    if (!sending) return
    const warn = (e) => e.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [sending])

  const toggle = (path) =>
    setSelected((s) => (s.includes(path) ? s.filter((p) => p !== path) : s.length < MAX_BATCH_FILES ? [...s, path] : s))

  /** 파일 하나(i번)의 화면 상태를 바꾼다 */
  const patch = (i, values) => {
    if (alive.current) setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...values } : r)))
  }

  // 고르기 단계에서 서버 워커 수를 한 번 물어본다. "동시에" 를 골라도 워커가 1개면 실제로는 차례대로 처리되기 때문
  useEffect(() => {
    if (!files) return
    api.health().then((h) => alive.current && setWorkerTotal(h.data?.workers?.total ?? null))
  }, [files])

  /** 서버 상태 → 화면 값 */
  const fromStatus = (s) => ({ state: s.status, status: s, label: s.file_name, error: s.status === 'failed' ? s.error?.message ?? '' : '' })

  // 주소(docIds)로 다시 연 목록: 끝나지 않은 파일만 일정 간격으로 상태를 물어본다
  const idsKey = docIds?.join(',') ?? ''
  useEffect(() => {
    if (!idsKey) return
    const ids = idsKey.split(',')
    const finished = ids.map(() => false)
    let stop = false
    ;(async () => {
      while (!stop) {
        await Promise.all(
          ids.map(async (id, i) => {
            if (finished[i]) return
            try {
              const s = await api.status(id)
              if (stop) return
              const v = fromStatus(s)
              if (FINISHED.includes(v.state)) finished[i] = true
              patch(i, v)
            } catch (err) {
              finished[i] = true
              if (!stop) patch(i, { state: 'failed', error: `상태 확인 실패: ${err.message}` })
            }
          }),
        )
        if (finished.every(Boolean)) return
        await sleep(STATUS_POLL_MS)
      }
    })()
    return () => {
      stop = true
    }
  }, [idsKey]) // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    // 목록에 보이는 순서대로 변환한다 (체크한 순서가 아니라)
    const picked = usable.filter((e) => selected.includes(e.path))
    setRunMode(mode)
    setRows(picked.map((e) => ({ path: e.path, label: e.label, size: e.file.size, state: 'waiting', docId: null, status: null, error: '' })))

    const ids = picked.map(() => null) // 올린 파일의 doc_id (목록 순서). 주소(?batch=)에 남긴다

    /** i번 파일: 업로드 → 완료/실패할 때까지 상태 확인 */
    const runOne = async (i) => {
      if (!alive.current) return
      patch(i, { state: 'uploading' })
      let docId
      try {
        docId = (await api.upload(picked[i].file, language)).doc_id
        patch(i, { docId, state: 'queued' })
        ids[i] = docId
        onIds?.(ids.filter(Boolean))
      } catch (err) {
        patch(i, { state: 'failed', error: `업로드 실패: ${err.message}` })
        return
      }
      for (;;) {
        await sleep(STATUS_POLL_MS)
        if (!alive.current) return
        try {
          const s = await api.status(docId)
          patch(i, { ...fromStatus(s), label: picked[i].label })
          if (FINISHED.includes(s.status)) return
        } catch (err) {
          patch(i, { state: 'failed', error: `상태 확인 실패: ${err.message}` })
          return
        }
      }
    }

    if (mode === 'parallel') {
      // 동시에: 모든 파일을 한꺼번에 시작한다. 한 파일이 실패해도 다른 파일은 그대로 진행된다
      await Promise.all(picked.map((_, i) => runOne(i)))
    } else {
      // 순서대로: 앞 파일이 끝난 뒤에 다음 파일을 올린다. 실패해도 다음 파일로 넘어간다
      for (let i = 0; i < picked.length; i++) await runOne(i)
    }
  }

  // ---------------- 1) 고르기 ----------------
  if (rows === null) {
    return (
      <section className="card batch">
        <h2>📁 {folderName}</h2>
        <p className="batch-guide">
          <span>
            변환할 파일을 <strong>최대 {MAX_BATCH_FILES}개</strong> 고르고, 아래에서 실행 방식을 고르세요.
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

        <fieldset className="batch-mode">
          <legend>실행 방식</legend>
          {MODES.map((m) => (
            <label key={m.value}>
              <input type="radio" name="batch-mode" value={m.value} checked={mode === m.value} onChange={() => setMode(m.value)} />
              <strong>{m.label}</strong> <small>{m.help}</small>
            </label>
          ))}
          {mode === 'parallel' && workerTotal !== null && workerTotal < Math.max(2, selected.length) && (
            <p className="hint">
              지금 서버 워커가 {workerTotal}개라 동시에 {workerTotal}개만 처리하고 나머지는 대기합니다. 함께 처리하려면 backend/.env 의
              WORKER_COUNT 를 {Math.max(2, selected.length)} 이상으로 바꾸고 서버를 다시 시작하세요.
            </p>
          )}
        </fieldset>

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
              {selected.length}개 {mode === 'parallel' ? '동시에' : '차례대로'} 변환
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
  const batchIds = rows.filter((r) => r.docId).map((r) => r.docId) // 결과 화면에서 이 목록으로 돌아오고, 파일끼리 넘겨 볼 때 쓴다
  return (
    <section className="card batch">
      <h2>{folderName ? `📁 ${folderName} — ${runMode === 'parallel' ? '동시에' : '차례대로'} 변환` : '📁 일괄 변환 결과'}</h2>
      {sending ? (
        <p className="hint">
          변환이 끝날 때까지 이 화면에 있어 주세요.
          {runMode === 'sequential' && ' 다른 메뉴로 가면 아직 안 올린 파일은 변환되지 않습니다.'} 결과 화면은 새 탭으로 열립니다.
        </p>
      ) : running ? (
        <p className="batch-guide">
          <span>처리 중인 파일이 있습니다. 끝나면 자동으로 바뀝니다.</span>
        </p>
      ) : (
        <p className="batch-guide">
          <span>
            모두 끝났습니다: 완료 {doneCount}개{failedCount > 0 && <span className="danger-text">, 실패 {failedCount}개</span>}
          </span>
        </p>
      )}
      <ol className="batch-rows">
        {rows.map((r, i) => (
          <BatchRow key={r.path} index={i} row={r} batchIds={batchIds} newTab={sending} />
        ))}
      </ol>
      {!sending && (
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
function BatchRow({ index, row, batchIds, newTab }) {
  const [preview, setPreview] = useState(null) // null: 안 열림, '': 불러오는 중
  const s = row.status
  const progress = s?.progress
  // 올리는 중에는 이 화면을 유지하려고 새 탭으로 연다. 다 올린 뒤에는 같은 탭에서 열고, 결과 화면의 [← 일괄 변환 목록] 으로 돌아온다
  const linkProps = newTab ? { target: '_blank', rel: 'noopener noreferrer' } : {}
  const resultUrl = `/documents/${row.docId}?batch=${batchIds.join(',')}`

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
        <span className="batch-path">{row.label || '불러오는 중...'}</span>
        {row.size !== null && <small>{sizeText(row.size)}</small>}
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
            <Link to={resultUrl} {...linkProps}>
              자세히 보기{newTab && ' ↗'}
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
          <Link to={resultUrl} className="button-like" {...linkProps}>
            결과 화면{newTab && ' ↗'}
          </Link>
          {preview !== null && <pre className="batch-preview">{preview === '' ? '불러오는 중...' : preview}</pre>}
        </div>
      )}
    </li>
  )
}
