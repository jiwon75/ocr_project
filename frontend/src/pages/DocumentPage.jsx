/**
 * [이 파일이 하는 일]
 * 화면 전체의 흐름을 관리한다:  업로드 → 진행 상태(1초마다 확인) → 결과 화면
 *
 * [주소(URL)]
 * - /                  : docId 없음 → 업로드 화면
 * - /documents/:docId  : 그 문서의 진행 상태 → 끝나면 결과 화면
 * 업로드가 접수되면 /documents/:docId 로 이동한다. 그래서 게시판에 다녀오거나 새로고침해도 같은 문서가 다시 열린다.
 *
 * [폴더 선택 일괄 변환]
 * 업로드 화면에서 폴더를 고르면 folderFiles 에 그 폴더의 파일 목록이 들어가고, UploadPanel 대신 BatchPanel 이 보인다.
 * BatchPanel 이 고르기 → 차례대로 업로드·상태 확인을 직접 한다. 주소는 / 그대로다.
 *
 * [왜 이렇게 나눴는지]
 * "지금 어느 화면인지, 어떤 문서인지" 같은 상태는 이 파일 한 곳에서만 들고 있고,
 * 아래 컴포넌트(UploadPanel/ProgressPanel/ResultView)는 받은 값을 그리기만 한다.
 * 상태가 여러 곳에 흩어지면 서로 어긋나는 버그가 생기기 쉽기 때문이다.
 */
import { useCallback, useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { api } from '../api/client'
import { STATUS_POLL_MS } from '../config'
import BatchPanel from '../components/BatchPanel'
import ProgressPanel from '../components/ProgressPanel'
import ResultView from '../components/ResultView'
import UploadPanel from '../components/UploadPanel'

export default function DocumentPage({ serverReady, docId = null }) {
  const navigate = useNavigate()
  const [status, setStatus] = useState(null)
  const [data, setData] = useState(null) // 블록 목록 (결과 화면용)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [folderFiles, setFolderFiles] = useState(null) // 폴더 선택으로 고른 파일 목록 (null 이면 단일 업로드 화면)

  // 다른 파일 올리기: 업로드 화면(/)으로. 주소가 바뀌면 App 이 새 화면을 그려서 상태도 처음부터 시작한다
  const reset = () => navigate('/')

  const upload = async (file, language) => {
    setUploading(true)
    try {
      const res = await api.upload(file, language)
      navigate(`/documents/${res.doc_id}`)
    } finally {
      setUploading(false)
    }
  }

  const loadBlocks = useCallback(async (id) => setData(await api.blocks(id)), [])

  // /documents/:docId 로 들어오면 (업로드 직후, 게시판의 [결과 화면에서 열기], 새로고침) 상태를 먼저 한 번 받아 온다.
  // 아직 처리 중이면 아래 폴링이 이어서 확인하고, 끝났으면 블록을 바로 불러온다
  useEffect(() => {
    if (!docId) return
    api
      .status(docId)
      .then(async (s) => {
        setStatus(s)
        if (s.status === 'done') await loadBlocks(docId)
      })
      .catch((err) => setError(err.message))
  }, [docId, loadBlocks])

  // 진행 상태 폴링(일정 간격으로 물어보기). 끝나거나 실패하면 멈춘다
  useEffect(() => {
    if (!docId || !status || ['done', 'failed'].includes(status.status)) return
    const timer = setTimeout(async () => {
      try {
        const s = await api.status(docId)
        setStatus(s)
        if (s.status === 'done') await loadBlocks(docId)
      } catch (err) {
        setError(err.message)
      }
    }, STATUS_POLL_MS)
    return () => clearTimeout(timer)
  }, [docId, status, loadBlocks])

  /** 블록 재시도: 요청 후 그 블록이 pending 에서 벗어날 때까지 기다렸다가 목록을 새로 받는다 */
  const retry = async (blockId) => {
    await api.retry(docId, blockId)
    setData((d) => ({ ...d, blocks: d.blocks.map((b) => (b.block_id === blockId ? { ...b, status: 'pending' } : b)) }))
    for (;;) {
      await new Promise((r) => setTimeout(r, STATUS_POLL_MS))
      const b = await api.block(docId, blockId)
      if (b.status !== 'pending') break
    }
    await loadBlocks(docId)
  }

  const edit = async (blockId, editedText) => {
    await api.edit(docId, blockId, editedText)
    await loadBlocks(docId)
  }

  return (
    <>
      {!docId && !folderFiles && <UploadPanel onUpload={upload} onFolder={setFolderFiles} busy={uploading} serverReady={serverReady} />}
      {!docId && folderFiles && <BatchPanel files={folderFiles} onClose={() => setFolderFiles(null)} serverReady={serverReady} />}
      {docId && status && status.status !== 'done' && <ProgressPanel status={status} onReset={reset} />}
      {docId && status?.status === 'done' && data && (
        <ResultView docId={docId} data={data} fileName={status.file_name} onRetry={retry} onEdit={edit} onReset={reset} onReload={() => loadBlocks(docId)} />
      )}
      {error && <p className="error">{error}</p>}
    </>
  )
}
