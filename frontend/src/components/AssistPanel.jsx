/**
 * [이 파일이 하는 일]
 * 결과 화면 오른쪽 맨 위의 "AI 도우미"(Ollama LLM) 상자: 문서 요약 + OCR 오타 교정 제안.
 *
 * - 선택 기능이다. Ollama 가 꺼져 있거나 모델이 없으면 이유만 보여 주고 버튼을 막는다. OCR 결과 화면은 그대로 쓸 수 있다.
 * - [규칙 2] 교정은 "제안"만 보여 준다. 사용자가 체크해서 [적용] 한 것만 edited_text 로 저장된다 (원본은 그대로, "원래대로"로 되돌릴 수 있음).
 * - LLM 답변은 오래 걸려서(첫 요청은 모델 로딩 때문에 1~3분) 시작 요청 후 STATUS_POLL_MS 마다 결과를 확인한다.
 */
import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client'
import { STATUS_POLL_MS } from '../config'

const isRunning = (job) => job?.state === 'running'

export default function AssistPanel({ docId, onApplied, onSelectBlock }) {
  const [info, setInfo] = useState(null) // Ollama 상태
  const [jobs, setJobs] = useState({ summary: null, corrections: null, ocr: null })
  const [checked, setChecked] = useState(new Set())
  const [checkedOcr, setCheckedOcr] = useState(new Set())
  const [ocrTargets, setOcrTargets] = useState([])
  const [selectedOcr, setSelectedOcr] = useState(new Set())
  const [loadingOcrTargets, setLoadingOcrTargets] = useState(true)
  const [open, setOpen] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const usable = info?.reachable && info?.model_available
  // AI OCR 은 비전 모델(OLLAMA_VISION_MODEL)을 따로 쓸 수 있다. 예전 백엔드처럼 값이 없으면 요약·교정과 같게 본다
  const visionUsable = info?.reachable && (info?.vision_model_available ?? info?.model_available)
  const separateVision = info?.vision_model && info.vision_model !== info.model

  const refresh = useCallback(async () => setJobs(await api.assist(docId)), [docId])

  const refreshOcrTargets = useCallback(async () => {
    setLoadingOcrTargets(true)
    try {
      const res = await api.ocrTargets(docId)
      setOcrTargets(res.targets ?? [])
      setSelectedOcr((previous) => new Set([...previous].filter((id) => res.targets?.some((target) => target.block_id === id))))
    } catch (err) {
      setError(err.message)
    } finally {
      setLoadingOcrTargets(false)
    }
  }, [docId])

  useEffect(() => {
    api.assistStatus().then(setInfo).catch(() => setInfo({ message: 'LLM 도우미 상태를 확인하지 못했습니다.' }))
    refresh().catch(() => {})
    refreshOcrTargets()
  }, [refresh, refreshOcrTargets])

  // 실행 중인 작업이 있으면 끝날 때까지 확인한다
  useEffect(() => {
    if (!isRunning(jobs.summary) && !isRunning(jobs.corrections) && !isRunning(jobs.ocr)) return
    const timer = setTimeout(() => refresh().catch((err) => setError(err.message)), STATUS_POLL_MS)
    return () => clearTimeout(timer)
  }, [jobs, refresh])

  const start = async (kind) => {
    setError('')
    setNotice('')
    try {
      if (kind === 'ocr' && selectedOcr.size === 0) {
        setError('AI OCR 로 보낼 블록을 하나 이상 선택해 주세요.')
        return
      }
      const job = await api.startAssist(docId, kind, kind === 'ocr' ? [...selectedOcr] : undefined)
      setJobs((j) => ({ ...j, [kind]: job }))
      if (kind === 'corrections') setChecked(new Set())
      if (kind === 'ocr') setCheckedOcr(new Set())
    } catch (err) {
      setError(err.message)
    }
  }

  const suggestions = jobs.corrections?.state === 'done' ? jobs.corrections.suggestions ?? [] : []
  const pendingSuggestions = suggestions.filter((s) => !s.applied)
  const ocrCandidates = jobs.ocr?.candidates ?? []
  const pendingOcr = ocrCandidates.filter((item) => !item.applied && item.applicable !== false && item.recognized?.trim())
  const selectedLowResolution = ocrTargets.filter((target) => selectedOcr.has(target.block_id) && target.low_resolution)

  const toggle = (sid) =>
    setChecked((prev) => {
      const next = new Set(prev)
      next.has(sid) ? next.delete(sid) : next.add(sid)
      return next
    })

  const apply = async () => {
    setBusy(true)
    setError('')
    try {
      const res = await api.applyCorrections(docId, [...checked])
      setJobs((j) => ({ ...j, corrections: res.corrections }))
      setChecked(new Set())
      setNotice(
        `${res.applied.length}건 적용했습니다` +
          (res.skipped.length ? ` (${res.skipped.length}건은 그사이 글자가 바뀌어 건너뜀)` : ''),
      )
      await onApplied()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const toggleOcr = (blockId) =>
    setCheckedOcr((prev) => {
      const next = new Set(prev)
      next.has(blockId) ? next.delete(blockId) : next.add(blockId)
      return next
    })

  const toggleOcrTarget = (blockId) =>
    setSelectedOcr((previous) => {
      const next = new Set(previous)
      next.has(blockId) ? next.delete(blockId) : next.add(blockId)
      return next
    })

  const applyOcr = async () => {
    setBusy(true)
    setError('')
    try {
      const res = await api.applyOcr(docId, [...checkedOcr])
      setJobs((j) => ({ ...j, ocr: res.ocr }))
      setCheckedOcr(new Set())
      setNotice(
        `AI OCR 결과 ${res.applied.length}개 블록을 적용했습니다` +
          (res.skipped.length ? ` (${res.skipped.length}개는 원문이 바뀌어 건너뜀)` : '') +
          (res.unapplicable?.length ? ` (${res.unapplicable.length}개는 표 구조가 달라 적용할 수 없음)` : ''),
      )
      await onApplied()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const summary = jobs.summary
  const corrections = jobs.corrections

  return (
    <section className="assist card">
      <header className="row">
        <strong className="grow">AI 도우미 {info?.model && <small className="muted">({info.model}{separateVision ? ` · 이미지: ${info.vision_model}` : ''})</small>}</strong>
        <button className="link" onClick={() => setOpen((v) => !v)}>
          {open ? '접기' : '펼치기'}
        </button>
      </header>

      {open && (
        <>
          {info && !usable && <p className="assist-off">{info.message}</p>}
          {info && usable && !visionUsable && info.vision_message && <p className="assist-off">{info.vision_message}</p>}
          <div className="assist-ocr-targets">
            <div className="row">
              <strong>AI OCR에 보낼 블록 선택</strong>
              <button
                onClick={() => setSelectedOcr(selectedOcr.size === ocrTargets.length ? new Set() : new Set(ocrTargets.map((target) => target.block_id)))}
                disabled={loadingOcrTargets || ocrTargets.length === 0 || isRunning(jobs.ocr)}
              >
                {selectedOcr.size === ocrTargets.length && selectedOcr.size > 0 ? '선택 해제' : '모두 선택'}
              </button>
              <small className="muted">{selectedOcr.size} / {ocrTargets.length}개 선택</small>
            </div>
            {loadingOcrTargets ? (
              <p className="muted">AI OCR 대상 블록을 불러오는 중...</p>
            ) : ocrTargets.length === 0 ? (
              <p className="muted">AI OCR에 보낼 수 있는 블록 이미지가 없습니다.</p>
            ) : (
              <ul className="assist-ocr-target-list">
                {ocrTargets.map((target) => (
                  <li key={target.block_id}>
                    <label>
                      <input
                        type="checkbox"
                        checked={selectedOcr.has(target.block_id)}
                        disabled={isRunning(jobs.ocr)}
                        onChange={() => toggleOcrTarget(target.block_id)}
                      />
                      <span>{target.block_id} · {target.page}쪽 · {target.type}</span>
                    </label>
                    <button className="link" onClick={() => onSelectBlock(target.block_id)} title="이 블록으로 이동">보기</button>
                  </li>
                ))}
              </ul>
            )}
          </div>
          {selectedLowResolution.length > 0 && (
            <p className="assist-ocr-warning" role="status">
              <strong>결과 개선이 어려울 수 있어요:</strong> {selectedLowResolution.map((target) => `${target.block_id} (${target.width}×${target.height}px, 기존 OCR 신뢰도 ${Math.round(target.confidence * 100)}%)`).join(', ')} 블록은 원본 crop 이 작고 기본 OCR 신뢰도도 낮습니다. AI에 확대해 보내도 원본에 없는 글자 정보가 복원되지는 않아, 결과가 기존 OCR보다 나아지지 않거나 더 틀릴 수 있습니다. 그래도 AI OCR은 실행할 수 있습니다.
            </p>
          )}
          <div className="row">
            <button onClick={() => start('summary')} disabled={!usable || isRunning(summary)}>
              {isRunning(summary) ? '요약 중...' : summary?.state === 'done' ? '요약 다시 만들기' : '요약 만들기'}
            </button>
            <button onClick={() => start('corrections')} disabled={!usable || isRunning(corrections)}>
              {isRunning(corrections) ? '오타 찾는 중...' : '오타 교정 제안'}
            </button>
            <button className="primary" onClick={() => start('ocr')} disabled={!visionUsable || loadingOcrTargets || selectedOcr.size === 0 || isRunning(jobs.ocr)}>
              {isRunning(jobs.ocr) ? 'AI가 이미지 읽는 중...' : jobs.ocr?.state === 'done' ? 'AI OCR 다시 맡기기' : 'AI한테 OCR 맡기기'}
            </button>
            {(isRunning(summary) || isRunning(corrections) || isRunning(jobs.ocr)) && (
              <small className="muted">처음 실행은 모델을 불러오느라 1~3분 걸릴 수 있습니다</small>
            )}
          </div>
          <small className="muted">선택한 블록 이미지만 AI가 다시 읽습니다. 결과는 비교 후 적용할 수 있어요.</small>

          {summary?.state === 'failed' && <p className="error">요약 실패: {summary.error}</p>}
          {summary?.state === 'done' && (
            <div className="assist-summary">
              <p>{summary.summary || '(요약할 글자가 없습니다)'}</p>
              {summary.chunks > 1 && <small className="muted">긴 문서라 {summary.chunks}부분으로 나눠 요약했습니다</small>}
            </div>
          )}

          {corrections?.state === 'failed' && <p className="error">교정 제안 실패: {corrections.error}</p>}
          {corrections?.state === 'done' && (
            <div className="assist-corrections">
              {suggestions.length === 0 ? (
                <p className="muted">고칠 만한 오타를 찾지 못했습니다.</p>
              ) : (
                <>
                  <ul>
                    {suggestions.map((s) => (
                      <li key={s.sid} className={s.applied ? 'applied' : ''}>
                        <label>
                          <input
                            type="checkbox"
                            disabled={s.applied}
                            checked={s.applied || checked.has(s.sid)}
                            onChange={() => toggle(s.sid)}
                          />
                          <span className="fix">
                            <del>{s.wrong}</del> → <ins>{s.right}</ins>
                          </span>
                        </label>
                        <button className="link" onClick={() => onSelectBlock(s.block_id)} title="이 블록으로 이동">
                          {s.id}
                        </button>
                        {s.applied && <span className="badge edited">적용됨</span>}
                        {s.reason && <small className="muted reason">{s.reason}</small>}
                      </li>
                    ))}
                  </ul>
                  <div className="row">
                    <button
                      onClick={() =>
                        setChecked(checked.size === pendingSuggestions.length ? new Set() : new Set(pendingSuggestions.map((s) => s.sid)))
                      }
                      disabled={pendingSuggestions.length === 0}
                    >
                      {checked.size === pendingSuggestions.length && checked.size > 0 ? '선택 해제' : '모두 선택'}
                    </button>
                    <button className="primary" onClick={apply} disabled={busy || checked.size === 0}>
                      선택한 {checked.size}건 적용
                    </button>
                  </div>
                </>
              )}
              {corrections.rejected > 0 && (
                <small className="muted">
                  원래 글자와 너무 다르거나 숫자 자릿수를 바꾸는 제안 {corrections.rejected}건은 자동으로 뺐습니다
                </small>
              )}
            </div>
          )}

          {jobs.ocr?.state === 'running' && (
            <p className="muted">
              AI OCR 처리 중: {jobs.ocr.progress?.done ?? 0} / {jobs.ocr.progress?.total ?? 0} 블록
              {jobs.ocr.skipped_text_layer > 0 && ` (디지털 PDF 글자 블록 ${jobs.ocr.skipped_text_layer}개는 이미 정확해서 제외)`}
            </p>
          )}
          {jobs.ocr?.state === 'failed' && <p className="error">AI OCR 실패: {jobs.ocr.error}</p>}
          {jobs.ocr?.state === 'done' && (
            <div className="assist-ocr">
              <strong>기존 OCR과 AI 재인식 비교</strong>
              {ocrCandidates.length === 0 ? (
                <p className="muted">AI에 보낼 블록 이미지가 없습니다. 이미지가 저장된 문서 블록에서만 재인식할 수 있어요.</p>
              ) : (
                <>
                  <ul>
                    {ocrCandidates.map((item) => (
                      <li key={item.block_id} className={item.applied ? 'applied' : ''}>
                        <header className="row">
                          <button className="link" onClick={() => onSelectBlock(item.block_id)}>{item.block_id}</button>
                          {item.applied && <span className="badge edited">AI 결과 적용됨</span>}
                        </header>
                        <div className="assist-ocr-compare">
                          <div><small>기존 OCR</small><pre>{item.original || '(인식된 글자 없음)'}</pre></div>
                          <div><small>AI 재인식</small><pre>{item.recognized || '(AI가 글자를 읽지 못함)'}</pre></div>
                        </div>
                        {item.apply_note && <small className="muted">{item.apply_note}</small>}
                        {item.recognized?.trim() && (
                          <label className="assist-ocr-select">
                            <input
                              type="checkbox"
                              disabled={item.applied || item.applicable === false}
                              checked={item.applied || checkedOcr.has(item.block_id)}
                              onChange={() => toggleOcr(item.block_id)}
                            />
                            이 블록은 AI 결과 사용
                          </label>
                        )}
                      </li>
                    ))}
                  </ul>
                  <div className="row">
                    <button
                      onClick={() => setCheckedOcr(checkedOcr.size === pendingOcr.length ? new Set() : new Set(pendingOcr.map((item) => item.block_id)))}
                      disabled={pendingOcr.length === 0}
                    >
                      {checkedOcr.size === pendingOcr.length && checkedOcr.size > 0 ? '선택 해제' : '읽은 AI 결과 모두 선택'}
                    </button>
                    <button className="primary" onClick={applyOcr} disabled={busy || checkedOcr.size === 0}>
                      선택한 {checkedOcr.size}개 블록 적용
                    </button>
                  </div>
                </>
              )}
            </div>
          )}

          {notice && <p className="notice">{notice}</p>}
          {error && <p className="error">{error}</p>}
        </>
      )}
    </section>
  )
}
