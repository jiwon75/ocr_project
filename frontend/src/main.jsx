import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router'
import App from './App.jsx'
import './index.css'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    {/* 주소(URL)로 화면을 나눈다: / = OCR 변환, /board = 변환 결과 게시판 (App.jsx 참고) */}
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
)
