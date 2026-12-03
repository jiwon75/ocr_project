# 문서 OCR — 문서 구조를 읽어 텍스트로

이미지(PNG·JPG), PDF, 한글(HWP·HWPX) 문서를 올리면 **제목·본문·표·그림·그래프를 먼저 나눠서 알아본 뒤**,
원래 읽는 순서대로 글자를 뽑아 **텍스트(.txt)·마크다운(.md)** 으로 만들어 주는 웹 서비스입니다.
모든 모델이 **내 컴퓨터에서** 돌아가므로 문서가 외부 서버로 나가지 않습니다.

- **표는 표로**: 칸·병합 칸을 그대로 살려 표로 출력
- **그래프는 값 표로**: 막대·꺾은선·원그래프 그림에 적힌 값을 읽어 `구분 | 2021 | 2022 …` 표로
- **틀린 글자는 숨기지 않고 표시**: 확실하지 않은 글자는 `[추출 실패]` 로 남기고 사람이 고칠 수 있게
- **AI 도우미**: 요약, 오타 교정 제안, AI 재인식 (Ollama, 선택)

---

## 목차
1. [시연 화면](#1-시연-화면)
2. [주요 기능](#2-주요-기능)
3. [처리 흐름](#3-처리-흐름)
4. [기술 스택과 모델](#4-기술-스택과-모델)
5. [지키는 원칙](#5-지키는-원칙)
6. [DB 구조](#6-db-구조)
7. [폴더 구조](#7-폴더-구조)
8. [설치와 실행](#8-설치와-실행)
9. [처리 시간](#9-처리-시간)
10. [더 자세한 문서](#10-더-자세한-문서)

---

## 1. 시연 화면

### 업로드
파일 1개를 끌어다 놓거나, 폴더에서 골라 여러 개를 차례대로·동시에 변환합니다. 언어는 자동(한국어+영어)·한국어·영어 중에서 고릅니다.

![업로드](docs/images/01_upload.png)

### 진행 상황
대기 → 구조 분석 → 블록 처리 → 합치기 → 완료 단계와 진행률을 보여 줍니다.

![진행](docs/images/02_progress.png)

### 결과 화면 (PDF)
왼쪽 원본 위에 블록 상자(제목·본문·표·그림을 색으로 구분, 블록 번호)를, 오른쪽에 블록별 결과를 보여 줍니다. 상자를 누르면 해당 결과로 이동하고, 결과는 txt·md·PDF·PPT·청크 JSON 으로 내려받습니다.

![결과 화면](docs/images/03_result_pdf.png)

### 그래프 → 값 표 (JPG)
그래프 그림의 값·항목 이름·범례를 읽어 표로 만듭니다. 계열 이름(매우 낮다·낮다·보통이다…)은 막대 색과 범례 색을 맞춰 붙입니다. 확실하지 않은 블록은 빨간 점선과 "추출 실패" 로 표시합니다.

![그래프 값 표](docs/images/04_chart_table.png)

### 한글 문서 (HWPX)
한글 파일은 페이지 그림 대신 원문 미리보기(문단·표·그림 순서)와 블록 번호를 보여 줍니다. 그림 속 로고 글자도 읽습니다.

![한글 원문 미리보기](docs/images/05_hwp_preview.png)

### AI 재인식
기존 OCR 결과와 AI 재인식 결과를 나란히 비교하고, 사람이 골라서 적용합니다 (자동으로 덮어쓰지 않음).

![AI 재인식 비교](docs/images/06_ai_reocr.png)

### 변환 결과 게시판
변환한 문서를 파일 이름·업로드 날짜로 검색하고, 상세 보기·삭제합니다.

![게시판](docs/images/07_board.png)

---

## 2. 주요 기능

| 기능 | 내용 |
|---|---|
| 지원 형식 | PNG, JPG, PDF(디지털·스캔), HWP, HWPX — 최대 20MB, PDF 30쪽 |
| 문서 구조 분석 | 제목·본문·표·그림·그래프·머리말·꼬리말을 블록으로 나누고 읽는 순서(2단 편집 포함)를 정함 |
| 글자 인식 | 디지털 PDF 는 파일에 저장된 글자를 그대로, 스캔·사진은 한국어·영어 OCR. 기울어진 사진은 방향·기울기 보정 |
| 표 | 칸·병합 칸 인식. 선 있는 표는 선 위치로 칸을 나눔. 붙어 있는 표 여러 개는 표마다 나눔 |
| 그래프 → 값 표 | 세로·가로·묶은·누적 막대, 꺾은선, 원그래프. 막대 색과 범례 색을 맞춰 열 이름을 붙임 |
| 그림 속 글자 | 그림 안의 글자를 읽어 함께 보여 줌. 작은 로고 글자는 키워서 다시 읽고, 무늬를 글자로 읽은 조각은 거름 |
| 한글 문서 | 파일을 직접 읽어 글자·표를 정확하게. 원문 미리보기 화면 제공 |
| 추출 실패 표시 · 수정 | 확실하지 않은 글자는 `[추출 실패: p1-b003]` 로 표시. 화면에서 직접 고치거나 블록만 다시 처리 |
| 결과 내려받기 | txt, md, 청크 JSON(검색·AI 용 조각), PDF, PPT |
| AI 도우미 (선택) | 문서 요약, 오타 교정 제안, 블록 그림 AI 재인식 — 자동으로 덮어쓰지 않고 사람이 골라 적용 |
| 일괄 변환 · 게시판 | 폴더에서 골라 여러 파일 변환, 변환 결과 검색·상세 보기·삭제 |

---

## 3. 처리 흐름

```
 업로드 ─▶ 작업 대기열 ─▶ 워커 프로세스 (모델은 시작할 때 한 번만 불러옴)
                         │
                         ├─ 전처리   파일 → 페이지 그림 (PDF 저장 글자 확인, 사진 방향·기울기 보정)
                         │            HWP·HWPX 는 파일 구조를 직접 읽음
                         ├─ 1단계    레이아웃 분석 → 블록 나누기 → 읽는 순서 → 블록 번호(p1-b001)
                         ├─ 2단계    블록 종류별 처리
                         │            글: 저장 글자 또는 OCR + 신뢰도 판정
                         │            표: 칸 구조 + 칸별 글자
                         │            그림: 그림 속 글자, 그래프면 값 표
                         └─ 3단계    읽는 순서대로 합치기 → result.txt / result.md → DB 저장
```

- 파일 하나에 시간 제한(기본 500초)이 있고, 넘으면 그 파일만 실패로 처리하고 다음 파일을 계속 처리합니다.
- 블록 하나가 실패해도 문서 전체가 실패하지 않고, 그 자리에 실패 표시만 남습니다.

---

## 4. 기술 스택과 모델

| 구분 | 사용 기술 |
|---|---|
| 화면 | React 19, Vite 7, React Router 7 (JavaScript) |
| 서버 | FastAPI, Python 3.12, SQLite |
| 문서 처리 | PaddleOCR 3.7 (paddlepaddle 3.2.2), PyMuPDF(PDF), olefile·XML 직접 파싱(HWP·HWPX), OpenCV |
| 내보내기 | PyMuPDF(PDF), python-pptx(PPT) |
| AI 도우미 | Ollama (내 컴퓨터에서 실행) |

| 역할 | 모델 |
|---|---|
| 레이아웃 (블록 나누기) | PP-DocLayout_plus-L |
| 글자 위치 찾기 | PP-OCRv6_tiny_det |
| 글자 읽기 | korean_PP-OCRv5_mobile_rec, en_PP-OCRv5_mobile_rec (줄마다 더 확실한 쪽 선택) |
| 표 구조 | SLANet_plus |
| 문서 방향 판별 | PP-LCNet_x1_0_doc_ori |
| AI 요약·교정·재인식 | gemma4:e2b (기본값. 요약·교정과 재인식을 다른 모델로 나눠 쓸 수 있음) |

> 그래프 → 값 표 변환은 AI 모델이 아니라, OCR 이 읽은 글자 위치와 그림의 막대 색을 이용한 **규칙 코드**로 합니다. 그래서 그림에 없는 값을 만들어 내지 않습니다.

---

## 5. 지키는 원칙

| 원칙 | 내용 |
|---|---|
| 1. 블록 번호는 바뀌지 않는다 | 블록 번호와 순서는 1단계에서 한 번만 정합니다. 블록을 다시 처리하거나 고쳐도 번호는 그대로입니다 |
| 2. 틀린 글자를 고치지 않는다 | 신뢰도가 낮은 글자는 `[추출 실패]` 로 표시하고 원본은 남깁니다. 사용자 수정은 따로 저장합니다 |
| 3. 모르는 것은 지어내지 않는다 | 위치를 모르면 비워 두고(HWP), 그래프 값이 그림에 없으면 값을 짐작하지 않습니다 |
| 4. 설정은 `.env` 에 | 기준값은 모두 설정 파일에 두고, 비밀 값이 담길 수 있는 `.env` 는 git 에 올리지 않습니다 |

네 원칙은 자동 테스트(`backend/tests/test_rules.py`)로 검사합니다.

---

## 6. DB 구조

```mermaid
erDiagram
    uploaded_files ||--o| extracted_texts : "변환 결과 (0..1)"
    uploaded_files ||--o{ text_chunks : "검색용 조각 (0..N)"
    uploaded_files {
        INTEGER id PK
        TEXT doc_id UK
        TEXT file_name
        TEXT file_path
        TEXT file_type
        TEXT created_at
    }
    extracted_texts {
        INTEGER id PK
        INTEGER file_id FK
        TEXT file_name
        TEXT extracted_text
        TEXT created_at
    }
    text_chunks {
        INTEGER id PK
        INTEGER file_id FK
        INTEGER chunk_index
        TEXT kind
        TEXT text
        INTEGER char_count
        INTEGER overlap_chars
        INTEGER page_start
        INTEGER page_end
        TEXT block_ids
        TEXT created_at
    }
```

- **uploaded_files**: 올린 파일 1개 = 1줄
- **extracted_texts**: 변환이 끝난 최종 텍스트. 파일마다 최대 1줄이며, 다시 처리·수정하면 같은 줄을 갱신합니다. 실패한 파일은 저장하지 않습니다
- **text_chunks**: 최종 텍스트를 검색·AI(RAG) 용으로 1000자 안팎씩 나눈 조각
- 블록 구조와 블록별 상세 결과(칸, 줄 위치, 신뢰도 등)는 DB 가 아니라 문서마다 `storage/{doc_id}/` 폴더에 JSON 파일로 저장합니다

---

## 7. 폴더 구조

```
backend/
  app/
    main.py            서버 시작 (DB·워커·모델 준비)
    config.py          설정 (.env)
    db.py              SQLite 테이블과 저장·조회
    api/               API (문서, AI 도우미, 상태)
    assist/            AI 도우미 (Ollama 요약·교정·재인식)
    pipeline/
      preprocess.py    전처리
      hwp.py           HWP·HWPX 직접 읽기
      layout.py        1단계: 레이아웃, 읽는 순서, 블록 번호
      processors/      2단계: 글(text)·표(table)·그림(image)·공통(common)
      charts.py        그래프 나누기
      merge.py         3단계: 합치기
      chunking.py      검색·AI 용 조각 나누기
      export.py        PDF·PPT 내보내기
      runner.py worker.py   단계 실행, 시간 제한
  tests/               자동 테스트 (약 280개)
frontend/
  src/
    pages/             업로드·결과 화면, 변환 결과 게시판
    components/        업로드, 진행, 원본 보기, 블록 결과, AI 도우미
eval/                  성능 비교·점검 스크립트
docs/                  개발 문서, 설계서, 화면 캡처
```

---

## 8. 설치와 실행

### 준비물
- Python 3.12, Node.js 20 이상
- 첫 실행 때 OCR 모델(약 170MB)을 자동으로 내려받으므로 인터넷 연결 필요
- 메모리: 워커 1개당 약 1.5GB (기본 2개)
- AI 도우미를 쓰려면 [Ollama](https://ollama.com) 설치 후 `ollama pull gemma4:e2b` (선택)

### backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS: source .venv/bin/activate
pip install -r requirements.txt
# Windows: copy .env.example .env       macOS: cp .env.example .env
python -m uvicorn app.main:app --port 8000
```

### frontend

```bash
cd frontend
npm install
# Windows: copy .env.example .env       macOS: cp .env.example .env
npm run dev
```

브라우저에서 http://localhost:5173 을 열고, 오른쪽 위에 **"● OCR 준비 완료"** 가 뜨면 파일을 올립니다.
API 문서는 http://localhost:8000/docs 에서 볼 수 있습니다.

### 테스트

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest
```

---

## 9. 처리 시간

| 문서 | 측정 환경 | 시간 |
|---|---|---|
| 스캔 이미지 1장 | Windows, i5-6500 (CPU) | 약 5초 |
| 디지털 PDF 2쪽 | Windows, i5-6500 (CPU) | 약 3.5초 |
| HWPX (블록 5개) | Windows, i5-6500 (CPU) | 약 0.2초 |
| 정부 보도자료 디지털 PDF 14쪽 (표 7개, 그림 19개) | macOS, Apple Silicon 16GB | 약 45초 |
| 보고서 디지털 PDF 30쪽 (그림·그래프 15개) | macOS, Apple Silicon 16GB | 약 6분 30초 |

그림·그래프가 많을수록 그림마다 다시 읽기와 그래프 → 표 변환을 해서 오래 걸립니다.

---

## 10. 더 자세한 문서

- [개발 문서](docs/개발_문서.md) — 설계 이유(라이브러리·HWP 처리 방식 선택), 설정 전체, API 목록, 테스트 목록, 알려진 한계, 저사양 PC 실험 기록
- [설계서](docs/OCR_앱_설계서.docx)
