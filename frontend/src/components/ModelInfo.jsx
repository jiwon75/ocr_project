/**
 * 상단 오른쪽 "모델 정보" 버튼. 누르면 지금 서버가 실제로 쓰는 모델을 작은 카드로 보여 준다.
 * - OCR 모델 5개 (PaddleOCR), 신뢰도 판정 기준, AI 도우미 모델(요약·교정 / 이미지)
 * - 값은 GET /api/models 에서 받는다. .env 와 config.py 기본값이 합쳐진 "실제 적용 값"이라
 *   .env 를 고친 뒤 백엔드를 다시 켜지 않았다면 여기서 바로 알 수 있다.
 */
import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'

export default function ModelInfo() {
  const [open, setOpen] = useState(false)
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const boxRef = useRef(null)

  // 열 때마다 새로 불러온다 (백엔드를 다시 켜서 모델이 바뀌었을 수 있으므로)
  useEffect(() => {
    if (!open) return
    setError('')
    api.models().then(setData).catch((err) => setError(err.message || '모델 정보를 불러오지 못했습니다.'))
  }, [open])

  // 카드 바깥을 누르면 닫는다
  useEffect(() => {
    if (!open) return
    const close = (e) => boxRef.current && !boxRef.current.contains(e.target) && setOpen(false)
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])

  return (
    <div className="model-info" ref={boxRef}>
      <button className={`model-info-toggle ${open ? 'active' : ''}`} onClick={() => setOpen((v) => !v)}>
        🧩 모델 정보
      </button>
      {open && (
        <div className="model-info-card">
          {error && <p className="error">{error}</p>}
          {!data && !error && <p className="muted">불러오는 중...</p>}
          {data && (
            <>
              <h4>OCR (PaddleOCR)</h4>
              <table>
                <tbody>
                  {data.ocr.map((m) => (
                    <tr key={m.key} title={m.key}>
                      <th>{m.role}</th>
                      <td><code>{m.model}</code></td>
                    </tr>
                  ))}
                  <tr title="OCR_CONFIDENCE_THRESHOLD / OCR_CONFIDENCE_AGG">
                    <th>추출 실패 기준</th>
                    <td>
                      신뢰도 {data.judge.confidence_threshold} 미만{' '}
                      <span className="muted">
                        ({data.judge.confidence_agg === 'min' ? '가장 낮은 줄 점수' : '줄 점수 평균'})
                      </span>
                    </td>
                  </tr>
                </tbody>
              </table>

              <h4>AI 도우미 (Ollama)</h4>
              {!data.llm.enabled ? (
                <p className="muted">꺼져 있음 (LLM_ENABLED=false)</p>
              ) : (
                <table>
                  <tbody>
                    {data.llm.items.map((m) => (
                      <tr key={m.key} title={m.key}>
                        <th>{m.role}</th>
                        <td>
                          <code>{m.model}</code>
                          {m.shared && <span className="muted"> (요약·교정과 같은 모델)</span>}{' '}
                          {data.llm.reachable && (
                            <span className={`badge ${m.available ? '' : 'danger'}`}>
                              {m.available ? '설치됨' : '설치 안 됨'}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {data.llm.enabled && !data.llm.reachable && <p className="muted">{data.llm.message}</p>}
              <small className="muted">.env 를 고쳤다면 백엔드를 다시 켜야 여기에 반영됩니다.</small>
            </>
          )}
        </div>
      )}
    </div>
  )
}
