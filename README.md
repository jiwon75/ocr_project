# 문서 OCR 웹 서비스

이미지, PDF, 한글(HWP/HWPX) 문서를 올리면 **문서의 구조(제목·본문·표·그림)를 먼저 파악한 뒤, 읽는 순서대로 텍스트를 뽑아 주는** 웹 서비스입니다.
결과는 화면에서 바로 확인·수정할 수 있고, `.txt`, `.md`, `.pdf`, `.pptx` 파일로 내려받을 수 있습니다.

> 한 줄 요약: **"문서 파일 → 블록으로 나누기 → 블록별로 글자 읽기 → 순서대로 합치기"** 를 자동으로 해 주는 OCR 도구입니다.

---

## 목차

1. [주요 기능](#1-주요-기능)
2. [기술 스택](#2-기술-스택)
3. [동작 방식](#3-동작-방식)
4. [폴더 구조](#4-폴더-구조)
5. [설치](#5-설치)
6. [실행](#6-실행)
7. [환경 변수 (.env)](#7-환경-변수-env)
8. [화면 구성](#8-화면-구성)
9. [API 목록](#9-api-목록)
10. [데이터베이스](#10-데이터베이스)
11. [테스트](#11-테스트)
12. [모델 비교 도구 (eval)](#12-모델-비교-도구-eval)
13. [지켜야 할 규칙과 알아 둘 점](#13-지켜야-할-규칙과-알아-둘-점)

---

## 1. 주요 기능

| 기능 | 설명 |
|---|---|
| **여러 형식 지원** | PNG, JPG, PDF, HWP, HWPX 파일을 처리합니다. |
| **구조 분석** | 페이지를 제목·본문·표·그림 같은 "블록"으로 나누고, 2단 편집 문서도 사람이 읽는 순서대로 정렬합니다. |
| **한국어·영어 OCR** | 한국어/영어/자동 중에서 고를 수 있습니다. 자동이면 줄마다 더 잘 읽힌 쪽 결과를 씁니다. |
| **표 인식** | 표의 행·열과 합쳐진 칸(병합 셀)까지 살려서 표로 출력합니다. |
| **그래프를 표로** | 막대·원 그래프의 값을 읽어 표로 바꿔 줍니다. |
| **기울어진 사진 보정** | 문서 방향(90°/180°/270°), 기울기, 원근(비스듬히 찍은 사진)을 자동으로 바로잡습니다. |
| **디지털 PDF는 OCR 없이** | 글자가 들어 있는 PDF는 글자를 그대로 꺼내 쓰므로 빠르고 오타가 없습니다. |
| **HWP 직접 읽기** | 한글 프로그램이나 LibreOffice 없이 HWP/HWPX 파일 안의 글자·표·그림을 직접 읽습니다. |
| **틀린 글자는 표시만** | 확신이 낮은 부분은 임의로 고치지 않고 `[추출 실패: p1-b003]` 처럼 표시합니다. 사용자가 화면에서 직접 고칠 수 있습니다. |
| **다양한 결과 파일** | `.txt`, `.md`, `.pdf`(글자 선택·검색 가능), `.pptx`(블록을 원래 위치에 배치)로 내려받을 수 있습니다. |
| **폴더 일괄 변환** | 폴더를 골라 그 안의 파일 여러 개(기본 최대 2개)를 차례대로 또는 동시에 변환합니다. |
| **변환 결과 게시판** | 변환한 문서를 파일명·날짜로 검색하고, 다시 보거나 삭제할 수 있습니다. |
| **검색·RAG용 데이터** | 결과를 일정 크기 조각(청크)으로 나누고, 표는 "한 줄 = 기록 하나" 형태의 JSON으로도 저장합니다. |
| **AI 도우미 (선택)** | 내 PC의 [Ollama](https://ollama.com)를 연결하면 문서 요약, 오타 교정 제안, AI로 다시 읽기(AI OCR)를 쓸 수 있습니다. 없어도 OCR은 그대로 동작합니다. |

---

## 2. 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 프론트엔드 | React 19, Vite 7, React Router 7 (JavaScript) |
| 백엔드 | Python 3.12, FastAPI, Uvicorn, pydantic-settings |
| OCR·레이아웃 | PaddleOCR 3.7 / PaddlePaddle 3.2.2 (CPU) |
| 사용 모델 | 레이아웃 `PP-DocLayout_plus-L`, 글자 찾기 `PP-OCRv6_tiny_det`, 글자 읽기 `korean_PP-OCRv5_mobile_rec`·`en_PP-OCRv5_mobile_rec`, 표 구조 `SLANet_plus`, 방향 판별 `PP-LCNet_x1_0_doc_ori` |
| 문서 처리 | PyMuPDF (PDF 읽기·PDF 만들기), Pillow, olefile (HWP), python-pptx (PPT 만들기) |
| 데이터베이스 | SQLite (파이썬 기본 `sqlite3`, ORM 없음) |
| AI 도우미 (선택) | Ollama (로컬 LLM) |
| 테스트 | pytest, httpx |

> PaddlePaddle은 3.2.2로 고정되어 있습니다. 3.3.x 버전에서는 일부 CPU에서 레이아웃 모델이 오류(oneDNN 관련)로 실행되지 않았기 때문입니다.

---

## 3. 동작 방식

파일 하나는 아래 순서로 처리됩니다.

```
[업로드] → DB에 기록 → 작업 대기열
                         │
     ┌──────────── 워커 프로세스 (모델은 시작할 때 한 번만 불러옴) ────────────┐
     │ 전처리  파일 → 페이지 이미지로 변환, 방향·기울기·원근 보정             │
     │ 1단계   레이아웃 분석 → 블록 나누기 → 읽기 순서 정하기 → 블록 번호 부여   │
     │ 2단계   블록마다 잘라서 처리 (글: OCR / 표: 칸별 OCR / 그림: 저장+글자 읽기) │
     │ 3단계   순서대로 합치기 → result.txt·md, 청크, 표 줄 기록 → DB 저장       │
     └────────────────────────────────────────────────────────────────────┘
```

- **블록 번호**는 `p1-b001`(1페이지 1번째 블록) 형식이며 1단계에서 한 번 정하면 바뀌지 않습니다.
- **시간 제한**: OCR은 별도 프로세스(워커)에서 돌아갑니다. 정해진 시간(`PROCESS_TIMEOUT_SEC`)을 넘기면 서버가 워커를 강제로 종료하고, 그 파일만 실패 처리한 뒤 새 워커를 띄웁니다.
- **동시 처리**: `WORKER_COUNT` 만큼 워커가 떠서 파일 여러 개를 함께 처리합니다. 워커 하나당 메모리를 약 1.5GB 씁니다.
- 처리 중간 결과는 `backend/storage/{doc_id}/` 폴더에 파일로 남습니다 (`structure.json`, 블록 이미지, 블록별 결과, 최종 결과 등).

---

## 4. 폴더 구조

```
ocr_project/
├─ backend/                     # 서버 (FastAPI)
│  ├─ .env.example              # 설정 예시 (복사해서 .env 로 사용)
│  ├─ requirements.txt          # 실행에 필요한 패키지
│  ├─ requirements-dev.txt      # 테스트용 패키지 포함
│  ├─ pytest.ini
│  ├─ app/
│  │  ├─ main.py                # 앱 시작점: 로그·DB·워커 준비
│  │  ├─ config.py              # .env 설정 읽기
│  │  ├─ db.py                  # SQLite 연결·테이블·저장/조회
│  │  ├─ logger.py              # 로그 설정 (날짜별 파일)
│  │  ├─ api/                   # API: health, documents, assist, models
│  │  ├─ models/schemas.py      # API 요청/응답 형식
│  │  ├─ assist/                # AI 도우미 (Ollama 연동, 요약·교정·AI OCR)
│  │  └─ pipeline/              # OCR 처리 흐름
│  │     ├─ preprocess.py       #   전처리 (파일 → 페이지 이미지, 보정)
│  │     ├─ hwp.py              #   HWP·HWPX 직접 읽기
│  │     ├─ engines.py          #   PaddleOCR 모델 묶음
│  │     ├─ layout.py           #   1단계: 레이아웃·읽기 순서·블록 번호
│  │     ├─ processors/         #   2단계: 글(text)·표(table)·그림(image) 처리
│  │     ├─ process.py          #   2단계 실행
│  │     ├─ charts.py           #   그래프 → 표 변환
│  │     ├─ merge.py            #   3단계: 결과 합치기 (.txt/.md) + DB 저장
│  │     ├─ chunking.py         #   3단계: 청크 나누기
│  │     ├─ table_rows.py       #   3단계: 표를 줄 단위 기록으로
│  │     ├─ export.py           #   PDF·PPT 내보내기
│  │     ├─ runner.py           #   단계 실행·재시도·수정 반영
│  │     └─ worker.py           #   워커 프로세스·시간 제한
│  ├─ tests/                    # 테스트 코드 (가짜 엔진, 샘플 생성 포함)
│  └─ data/                     # SQLite DB 파일이 생기는 곳
│
├─ frontend/                    # 화면 (React + Vite)
│  ├─ .env.example              # 설정 예시
│  ├─ package.json
│  ├─ vite.config.js
│  └─ src/
│     ├─ main.jsx, App.jsx      # 시작점, 상단 메뉴와 화면 주소
│     ├─ config.js              # VITE_ 설정 읽기
│     ├─ fileCheck.js           # 업로드 전 파일 형식·크기 검사
│     ├─ api/client.js          # 백엔드 호출
│     ├─ pages/                 # DocumentPage(변환), BoardPage(게시판)
│     └─ components/            # 업로드, 일괄 변환, 진행 상태, 결과, AI 도우미 등
│
├─ eval/                        # 모델 비교용 스크립트와 설정
└─ docs/                        # 설계 문서 (.docx)
```

실행하면 `backend/storage/`, `backend/logs/`, `backend/data/app.db` 가 생깁니다. 이 파일들과 `.env` 는 git에 올리지 않습니다.

---

## 5. 설치

### 준비물

- **Python 3.12** (64bit)
- **Node.js 20 이상**
- 인터넷 연결: 처음 실행할 때 OCR 모델(약 300MB)을 자동으로 내려받습니다.
- 메모리: 워커 1개당 약 1.5GB (기본 설정 `WORKER_COUNT=2` 이면 약 3GB)
- LibreOffice, Tesseract 같은 별도 프로그램은 **필요 없습니다.**

### 백엔드

Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # 테스트까지 하려면 requirements-dev.txt
copy .env.example .env
```

macOS / Linux
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # 테스트까지 하려면 requirements-dev.txt
cp .env.example .env
```

### 프론트엔드

```bash
cd frontend
npm install
cp .env.example .env                   # Windows: copy .env.example .env
```

> `frontend/.env` 가 없으면 화면에 "설정이 없습니다" 오류가 뜹니다. 꼭 만들어 주세요.

### AI 도우미를 쓰려면 (선택)

[Ollama](https://ollama.com)를 설치하고 모델을 한 번 받아 둡니다.

```bash
ollama pull gemma4:e2b
```

Ollama가 꺼져 있거나 모델이 없으면 AI 도우미만 비활성화되고, OCR 기능은 정상 동작합니다.

---

## 6. 실행

터미널 두 개를 열어 백엔드와 프론트엔드를 각각 실행합니다.

**터미널 1: 백엔드**
```bash
cd backend
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
python -m uvicorn app.main:app --port 8000
```

- 서버는 바로 뜨고, OCR 모델은 워커가 백그라운드에서 불러옵니다 (보통 십여 초, 첫 실행은 다운로드 때문에 몇 분).
- 모델 준비 전에는 `GET /api/health` 가 `503 not_ready`, 준비되면 `200 ready` 를 돌려줍니다.
- API 문서는 http://localhost:8000/docs 에서 볼 수 있습니다.

**터미널 2: 프론트엔드**
```bash
cd frontend
npm run dev
```

브라우저에서 **http://localhost:5173** 에 접속해 파일을 올리면 됩니다.

> `--reload` 옵션을 붙이면 코드를 고칠 때마다 서버와 모델이 다시 뜨므로 개발할 때만 쓰세요.

### 처리 시간 참고 (CPU i5-6500 기준)

| 파일 | 처리 시간 |
|---|---|
| 스캔 이미지 1장 | 약 5초 |
| 디지털 PDF 1쪽 | 약 2초 |
| HWPX | 약 0.2초 |

스캔 문서는 페이지당 약 5초가 걸리므로, 긴 문서를 처리하려면 `PROCESS_TIMEOUT_SEC` 를 늘려 주세요.

---

## 7. 환경 변수 (.env)

설정은 모두 `.env` 파일에 둡니다. `.env.example` 을 복사해 쓰면 되고, 아래 표의 값은 `.env.example` 기준입니다.
`.env` 에 없는 항목은 `backend/app/config.py` 의 기본값이 쓰입니다.

### 백엔드 (`backend/.env`)

**서버·경로·로그**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `APP_NAME` | `"Document OCR"` | 앱 이름 |
| `CORS_ORIGINS` | `["http://localhost:5173","http://127.0.0.1:5173"]` | 접속을 허용할 프론트 주소 (JSON 배열) |
| `STORAGE_DIR` | `./storage` | 처리 결과 파일 저장 폴더 |
| `DB_PATH` | `./data/app.db` | SQLite DB 파일 위치 |
| `LOG_DIR` | `./logs` | 로그 폴더 |
| `LOG_LEVEL` | `INFO` | 로그 수준 |
| `LOG_BACKUP_DAYS` | `14` | 로그 파일 보관 일수 |

**업로드·처리 제한**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `MAX_FILE_SIZE_MB` | `20` | 업로드 최대 크기(MB). 넘으면 413 오류 |
| `MAX_PAGES` | `50` | PDF 최대 페이지 수 |
| `PROCESS_TIMEOUT_SEC` | `500` | 파일 하나 처리 시간 제한(초) |
| `WORKER_COUNT` | `2` | 동시에 처리할 파일 수 (워커당 메모리 약 1.5GB) |
| `WORKER_START_TIMEOUT_SEC` | `600` | 모델 로딩을 기다릴 최대 시간(초) |

**OCR 판정·세부 조정**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `OCR_CONFIDENCE_THRESHOLD` | `0.8` | 이 점수보다 낮으면 "추출 실패"로 표시 |
| `OCR_CONFIDENCE_AGG` | `min` | 블록 점수 계산 방식: `mean`(평균) 또는 `min`(가장 낮은 줄) |
| `TABLE_STRUCTURE_THRESHOLD` | `0.5` | 표 구조 인식 점수 기준 |
| `TABLE_CELL_CONFIDENCE_THRESHOLD` | `0.7` | 표 칸 글자 점수 기준 |
| `TABLE_SHOW_UNCERTAIN_TEXT` | `true` | 기준 미달 칸을 실패 대신 `글자 (?)` 로 보여 줄지 |
| `IMAGE_SPLIT_MIN_GAP_PX` | `8` | 붙어 있는 그림들을 나눌 때 기준이 되는 빈 공간 폭 (0이면 안 나눔) |
| `LAYOUT_SPLIT_STACKED_TABLES` | `true` | 위아래로 붙은 표를 나눌지 |
| `LAYOUT_SPLIT_CHARTS` | `true` | 여러 그래프가 모인 그림을 그래프별로 나누고 값을 표로 만들지 |
| `IMAGE_OCR_MIN_CHARS` | `2` | 그림 속 글자 중 이보다 짧은 조각은 잡음으로 버림 |
| `IMAGE_OCR_MIN_CONFIDENCE` | `0.8` | 그림 속 글자 중 점수가 낮은 조각은 버림 |
| `IMAGE_OCR_SHORT_PIECE_CONFIDENCE` | `0.9` | 짧은 조각에 적용하는 점수 기준 |
| `IMAGE_OCR_INVERT_DARK` | `true` | 어두운 바탕 그림은 색을 뒤집어 한 번 더 읽음 |
| `IMAGE_OCR_REREAD` / `IMAGE_REREAD_SMALL_PX` / `IMAGE_REREAD_MAX_SIDE` | `true` / `32` / `1600` | 작은 글자가 있는 그림을 키워서 다시 읽기 |
| `LAYOUT_SWEEP_UNCOVERED_TEXT` | `true` | 레이아웃 모델이 놓친 글자를 페이지 전체에서 다시 찾을지 |
| `LAYOUT_SWEEP_MIN_HEIGHT_RATIO` | `0.03` | 그때 이 비율보다 작은 글자는 버림 |

**전처리·모델**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `PDF_RENDER_DPI` | `200` | PDF를 이미지로 바꿀 해상도 |
| `PDF_TEXT_LAYER_MIN_CHARS` | `20` | 페이지에 글자가 이만큼 있으면 디지털 PDF로 보고 OCR 생략 |
| `CROP_PADDING_PX` | `12` | 블록을 자를 때 주변 여백 |
| `LAYOUT_MODEL` / `LAYOUT_THRESHOLD` | `PP-DocLayout_plus-L` / `0.5` | 레이아웃 모델과 검출 기준 |
| `TEXT_DET_MODEL` | `PP-OCRv6_tiny_det` | 글자 줄 찾기 모델 |
| `TEXT_DET_BOX_THRESH` / `TEXT_DET_UNCLIP_RATIO` | `0.3` / `2.0` | 글자 줄 찾기 세부값 |
| `TEXT_REC_MODEL_KO` / `TEXT_REC_MODEL_EN` | `korean_PP-OCRv5_mobile_rec` / `en_PP-OCRv5_mobile_rec` | 한국어·영어 글자 읽기 모델 |
| `TABLE_MODEL` | `SLANet_plus` | 표 구조 모델 |
| `DOC_ORIENTATION_MODEL` | `PP-LCNet_x1_0_doc_ori` | 문서 방향 판별 모델 |
| `PADDLE_DISABLE_MODEL_SOURCE_CHECK` | `true` | 시작할 때 모델 서버 확인을 건너뛰어 빠르게 시작 |

**결과 합치기·청킹**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `MERGE_PAGE_SEPARATOR` | `true` | 결과 텍스트에 `--- page N ---` 구분선을 넣을지 |
| `MERGE_SKIP_PAGE_FURNITURE` | `true` | 머리말·꼬리말·쪽번호를 결과에서 뺄지 |
| `CHUNK_SIZE_CHARS` | `1000` | 청크 하나의 최대 글자 수 |
| `CHUNK_OVERLAP_CHARS` | `150` | 앞뒤 청크가 겹치는 글자 수 |

**AI 도우미 (Ollama)**

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `LLM_ENABLED` | `true` | `false` 면 AI 도우미를 끔 |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama 주소 |
| `OLLAMA_MODEL` | `gemma4:e2b` | 요약·교정에 쓸 모델 |
| `OLLAMA_VISION_MODEL` | (비어 있음) | AI OCR 전용 이미지 모델. 비우면 `OLLAMA_MODEL` 을 같이 씀 |
| `AI_OCR_SKIP_TEXT_LAYER` | `true` | 디지털 PDF 글자 블록은 AI OCR 대상에서 뺌 |
| `AI_OCR_MAX_IMAGE_SIDE` | `1600` | AI에 보내는 이미지 최대 크기(px) |
| `AI_OCR_UPSCALE_BELOW` / `AI_OCR_UPSCALE_TARGET_SIDE` | `1000` / `1200` | 작은 이미지를 확대하는 기준과 목표 크기 |
| `AI_OCR_NUM_CTX` | `8192` | AI OCR 요청 최대 토큰 수 |
| `AI_OCR_SPLIT_IMAGES` / `AI_OCR_SPLIT_MAX_LINES` | `true` / `12` | 글자가 많은 그림을 조각내서 보낼지, 조각당 최대 줄 수 |
| `OLLAMA_TIMEOUT_SEC` | `300` | 요청 하나 최대 대기 시간(초) |
| `LLM_CHUNK_CHARS` | `2500` | 긴 문서를 나눠 보낼 글자 수 |
| `LLM_CORRECTION_MIN_SIMILARITY` | `0.6` | 교정 제안이 원래 글자와 이만큼 닮아야 받아들임 |

> `.env.example` 에 없는 고급 항목도 `config.py` 에 있습니다 (`PADDLE_DEVICE`, `PADDLE_CPU_THREADS`, `PADDLE_ENABLE_MKLDNN` 등).

### 프론트엔드 (`frontend/.env`)

| 항목 | 예시 값 | 설명 |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000/api` | 백엔드 API 주소 |
| `VITE_MAX_FILE_SIZE_MB` | `20` | 업로드 전 검사할 최대 크기. 백엔드 `MAX_FILE_SIZE_MB` 와 맞춰 주세요 |
| `VITE_MAX_BATCH_FILES` | `2` | 폴더 일괄 변환 때 한 번에 고를 수 있는 파일 수 |
| `VITE_STATUS_POLL_MS` | `1000` | 진행 상태를 확인하는 간격(ms) |
| `VITE_HEALTH_POLL_MS` | `3000` | 서버 상태를 확인하는 간격(ms) |
| `VITE_DEV_PORT` | `5173` | 개발 서버 포트 |

> `VITE_` 로 시작하는 값은 브라우저에서 누구나 볼 수 있으므로 비밀 값은 넣지 마세요.

---

## 8. 화면 구성

상단 메뉴로 두 화면을 오갈 수 있습니다.

### OCR 변환 (`/`)

1. **파일 올리기**: 파일을 끌어다 놓거나 클릭해서 고르고, 언어(자동/한국어/영어)를 선택합니다.
2. **진행 상태**: 구조 분석 → 블록 처리 → 합치기 단계와 진행률을 보여 줍니다.
3. **결과 화면** (`/documents/{doc_id}`)
   - 왼쪽: 원본 페이지와 블록 위치 상자 (HWP는 원문 미리보기)
   - 오른쪽: 블록별 추출 결과. 블록마다 **다시 처리**, **직접 수정**을 할 수 있습니다.
   - 다운로드: `.txt`, `.md`, `.pdf`, `.pptx`, 청크 JSON
   - **AI 도우미**: 요약, 오타 교정 제안, 선택한 블록 AI OCR (제안만 하고, 사용자가 고른 것만 적용됨)

**폴더 일괄 변환**: 업로드 화면 아래 **📁 폴더에서 골라 변환** 을 누르면 폴더 안 파일 중 최대 2개를 골라 **순서대로**(한 개씩) 또는 **동시에**(서버 워커 여러 개로) 변환할 수 있습니다. 한 파일이 실패해도 나머지는 계속 진행됩니다.

### 변환 결과 게시판 (`/board`)

- 변환이 끝난 문서 목록을 최신순으로 보여 줍니다 (한 페이지 20건).
- 파일명(부분 일치)과 업로드 날짜 기간으로 검색할 수 있습니다.
- 상세보기(`/board/{doc_id}`)에서 저장된 텍스트를 보고, 결과 화면으로 이동하거나 **삭제**할 수 있습니다. 여러 개를 골라 한꺼번에 지울 수도 있습니다.
- 삭제하면 원본 파일, DB 기록, 결과 폴더가 모두 지워지며 **되돌릴 수 없습니다.**

---

## 9. API 목록

모든 경로는 `http://localhost:8000` 기준이며, 자세한 요청/응답 형식은 `/docs` 에서 볼 수 있습니다.

**기본·문서**

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/health` | 서버·모델 준비 상태 (준비 전 503) |
| GET | `/api/models` | 지금 적용된 OCR·AI 모델 이름 |
| POST | `/api/documents` | 파일 1개 업로드 + `language`(auto/ko/en) → `doc_id` (202, 처리는 백그라운드) |
| GET | `/api/documents` | 게시판 목록 (`file_name`, `date_from`, `date_to`, `page`, `size`) |
| GET | `/api/documents/{doc_id}/status` | 처리 상태 (`queued/analyzing/processing/merging/done/failed`), 진행률, 실패 사유 |
| GET | `/api/documents/compare?a=&b=&ignore_space=` | 게시판에서 고른 두 문서의 변환 텍스트 비교 (줄·글자 단위) |
| GET | `/api/documents/{doc_id}/text` | DB에 저장된 변환 텍스트 |
| GET | `/api/documents/{doc_id}/result?format=txt\|md\|pdf\|pptx` | 최종 결과 내려받기 |
| GET | `/api/documents/{doc_id}/structure` | 문서 구조 (structure.json) |
| GET | `/api/documents/{doc_id}/blocks` | 전체 블록과 결과 |
| GET | `/api/documents/{doc_id}/blocks/{block_id}` | 블록 하나의 결과 |
| GET | `/api/documents/{doc_id}/blocks/{block_id}/image` | 블록 잘라낸 이미지 |
| GET | `/api/documents/{doc_id}/pages/{page}/image` | 원본 페이지 이미지 |
| POST | `/api/documents/{doc_id}/blocks/{block_id}/retry` | 블록 하나 다시 처리 |
| PATCH | `/api/documents/{doc_id}/blocks/{block_id}` | 사용자 수정 저장 `{"edited_text": "..."}` (null이면 취소) |
| GET | `/api/documents/{doc_id}/chunks` | 검색·RAG용 청크 목록 |
| GET | `/api/documents/{doc_id}/table-rows` | 표를 줄 단위로 나눈 기록 |
| DELETE | `/api/documents/{doc_id}` | 문서 하나 완전 삭제 (처리 중이면 409) |
| POST | `/api/documents/delete` | 여러 문서 삭제 `{"doc_ids": [...]}` (최대 100개) |

**AI 도우미**

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/assist/status` | Ollama 연결·모델 설치 여부 |
| GET | `/api/documents/{doc_id}/assist` | 요약·교정·AI OCR 결과와 진행 상태 |
| POST | `/api/documents/{doc_id}/assist/summary` | 요약 시작 (202) |
| POST | `/api/documents/{doc_id}/assist/corrections` | 오타 교정 제안 시작 (202) |
| POST | `/api/documents/{doc_id}/assist/corrections/apply` | 고른 교정 제안 적용 `{"sids": [1, 3]}` |
| GET | `/api/documents/{doc_id}/assist/ocr/targets` | AI OCR로 보낼 수 있는 블록 목록 |
| POST | `/api/documents/{doc_id}/assist/ocr` | 선택한 블록 AI OCR 시작 `{"block_ids": ["p1-b001"]}` (202) |
| POST | `/api/documents/{doc_id}/assist/ocr/apply` | 고른 AI OCR 결과 적용 |

---

## 10. 데이터베이스

SQLite 파일 하나(`backend/data/app.db`)를 쓰며, 서버가 시작할 때 테이블을 자동으로 만듭니다.

| 테이블 | 내용 |
|---|---|
| `uploaded_files` | 올린 파일 정보 (`doc_id`, 파일명, 경로, 형식, 업로드 시각) |
| `extracted_texts` | 파일별 최종 변환 텍스트 (파일당 1행, 다시 처리하거나 수정하면 같은 행을 갱신) |
| `text_chunks` | 파일별 청크 (페이지 범위, 블록 번호 포함) |

```
uploaded_files 1 ── 0..1 extracted_texts
uploaded_files 1 ── 0..N text_chunks
```

- 처리에 실패한 파일은 `extracted_texts`·`text_chunks` 에 저장되지 않습니다.
- DB 내용은 [DB Browser for SQLite](https://sqlitebrowser.org/) 같은 도구로 `backend/data/app.db` 를 열어 확인할 수 있습니다.

---

## 11. 테스트

```bash
cd backend
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest                       # 전체 (실제 모델 테스트 포함)
python -m pytest -m "not models"       # 실제 모델 없이 빠르게
```

- 단계별(전처리·1·2·3단계), 규칙, 시간 제한·워커, API·DB, 청킹, 표 줄 기록, 게시판, 그래프, AI 도우미 등을 검사합니다.
- 규칙·DB 테스트는 결과가 매번 같도록 **가짜 OCR 엔진**(`tests/fakes.py`)을 씁니다.
- 실제 `.hwp` 파일 대신 데이터를 직접 조립해서 파서를 검사하므로, 실제 한글 파일로는 충분히 확인되지 않았을 수 있습니다.

---

## 12. 모델 비교 도구 (eval)

`eval/` 폴더에는 OCR·LLM 모델을 바꿔 가며 성능을 비교하는 스크립트가 있습니다. 자세한 사용법은 `eval/README.md` 를 참고하세요.

| 파일 | 용도 |
|---|---|
| `make_docs.py` | 정답이 있는 가상 비교 문서 5개 만들기 |
| `compare_ocr.py` | OCR 설정(모델 조합)별 정확도·처리 시간 비교 |
| `compare_llm.py` | Ollama 모델별 요약·교정 품질 비교 |
| `compare_assist.py` | AI 도우미의 요약 모델과 이미지(AI OCR) 모델 조합 비교 |
| `compare_chart.py` | 그래프 → 표 변환 방식 비교 실험 |
| `check_pdfs.py` | 폴더 안 PDF를 모두 변환해 자주 생기는 문제 점검 |
| `configs/`, `modelfiles/` | 비교용 설정과 Ollama 모델 설정 파일 |

```bash
backend/.venv/bin/python eval/make_docs.py
backend/.venv/bin/python eval/compare_ocr.py --docs "비교 문서 폴더" --configs eval/configs/저사양_OCR_후보.json
```

---

## 13. 지켜야 할 규칙과 알아 둘 점

### 프로젝트 규칙 (테스트로 검사함)

1. **블록 번호와 순서는 바꾸지 않습니다.** 1단계에서 정한 `block_id`·`order` 는 다시 처리하거나 실패해도 그대로 유지됩니다.
2. **틀린 글자는 고치지 않고 표시합니다.** 점수가 낮으면 `[추출 실패: p1-b003]` 으로 남기고, 사용자 수정은 원본과 따로 `edited_text` 에 저장합니다.
3. **위치를 모르면 비워 둡니다.** HWP처럼 좌표가 없는 경우 `bbox` 를 `null` 로 두고 화면에 상자를 그리지 않습니다.
4. **설정은 `.env` 에 둡니다.** `.env` 는 git에 올리지 않고 `.env.example` 만 올립니다. 새 설정을 추가하면 `.env.example` 과 `config.py` 에 같이 넣어야 합니다.

### 알아 둘 점

- 점수(confidence)가 높아도 오인식이 있을 수 있습니다. 결과 화면의 수정 기능으로 고쳐 주세요.
- 읽기 순서는 일반적인 1단·2단 문서를 기준으로 합니다. 잡지처럼 복잡한 배치는 순서가 틀릴 수 있습니다.
- HWP는 페이지·위치 정보 없이 모두 1페이지로 처리되며, 글상자·수식 일부는 빠질 수 있습니다. 배포용·암호 문서는 처리하지 못합니다.
- CPU만 쓰는 PC에서는 "동시에" 변환해도 전체 시간이 크게 줄지 않을 수 있습니다. 메모리가 부족하면 `WORKER_COUNT=1` 로 두세요.
- 폴더 일괄 변환은 Chrome·Edge·Firefox에서 동작하며, 최대 개수 제한은 화면에서만 적용됩니다.
- 처리 로직이 API와 분리되어 있어 `worker.py` 만 바꾸면 Celery·RQ 같은 작업 큐로 옮길 수 있습니다.
