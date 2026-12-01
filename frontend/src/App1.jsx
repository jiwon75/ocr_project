/**
 * [이 파일이 하는 일]
 * 화면 맨 위 메뉴바(TOP 메뉴) + 주소(URL)에 따라 바뀌는 본문.
 *
 * [화면 주소 (React Router)]
 *   /                    OCR 변환 (파일 업로드)
 *   /documents/:docId    문서 하나의 진행 상태 → 결과 화면
 *   /board               변환 결과 게시판 (검색 조건은 ?file_name=&date_from=&date_to=&page= 로 주소에 남는다)
 *   /board/:docId        게시판 상세보기
 * 주소로 화면을 나누면 새로고침·뒤로 가기·즐겨찾기를 해도 같은 화면이 다시 열린다.
 */
import { useState } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation, useParams } from 'react-router'
// import { useEffect } from 'react'
// import { api } from './api/client'
// import { HEALTH_POLL_MS } from './config'
import { CONFIG_ERRORS } from './config'
import ModelInfo from './components/ModelInfo'
import BoardPage from './pages/BoardPage'
import DocumentPage from './pages/DocumentPage'
import './App.css'

export default function App() {
  // [health 체크 주석 처리] 서버 상태를 주기적으로 묻지 않는다. 준비된 것으로 보고 화면을 띄운다.
  // 다시 쓰려면 아래 초기값을 { ready: false, offline: false } 로 되돌리고 useEffect 주석을 풀면 된다.
  const [health] = useState({ ready: true, offline: false })
  const { pathname } = useLocation()

  // useEffect(() => {
  //   if (CONFIG_ERRORS.length) return
  //   let stopped = false
  //   const check = async () => {
  //     const h = await api.health()
  //     if (!stopped) setHealth(h)
  //   }
  //   check()
  //   const timer = setInterval(check, HEALTH_POLL_MS)
  //   return () => {
  //     stopped = true
  //     clearInterval(timer)
  //   }
  // }, [])

  if (CONFIG_ERRORS.length) {
    return (
      <div className="app">
        <main className="container">
          <div className="card error-card">
            <p className="error">
              frontend/.env 설정이 없습니다: {CONFIG_ERRORS.join(', ')}
              <br />
              frontend 폴더에서 <code>copy .env.example .env</code> 를 실행한 뒤 개발 서버를 다시 시작하세요.
            </p>
          </div>
        </main>
      </div>
    )
  }

  // const label = health.offline ? '서버 연결 안 됨' : health.ready ? 'OCR 준비 완료' : 'OCR 모델 불러오는 중...'
  return (
    <div className="app">
      <main className="container">
        <header className="app-header">
          <div className="brand">
            <h1>문서 OCR</h1>
          </div>

          {/* TOP 메뉴. NavLink 는 지금 주소에 맞는 메뉴에 active 클래스를 붙여 준다 */}
          <nav className="top-menu">
            {/* /documents/... (결과 화면)도 OCR 변환 메뉴에 속한다 */}
            <NavLink
              to="/"
              className={({ isActive }) => (isActive || pathname.startsWith('/documents/') ? 'active' : '')}
              end
            >
              OCR 변환
            </NavLink>
            <NavLink to="/board">변환 결과 게시판</NavLink>
          </nav>

          <div className="header-right">
            <ModelInfo />
          </div>
          {/* <span className={`health ${health.ready ? 'ok' : health.offline ? 'down' : 'wait'}`}>● {label}</span> */}
        </header>

        <section className="card">
          <Routes>
            <Route path="/" element={<DocumentPage serverReady={health.ready} />} />
            <Route path="/documents/:docId" element={<DocumentRoute serverReady={health.ready} />} />
            <Route path="/board" element={<BoardPage />} />
            <Route path="/board/:docId" element={<BoardPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </section>
      </main>
    </div>
  )
}

/** 문서가 바뀌면(key) 화면 상태를 새로 시작한다. 이전 문서의 블록이 잠깐 보이는 일을 막기 위해서다 */
function DocumentRoute({ serverReady }) {
  const { docId } = useParams()
  return <DocumentPage key={docId} serverReady={serverReady} docId={docId} />
}
