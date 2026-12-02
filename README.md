# 문서 OCR — 업로드 → 구조 분석 → 텍스트 출력

이미지(png/jpg), PDF, HWP/HWPX 문서를 올리면 **문서 구조(제목·본문·표·이미지)를 먼저 분석**하고,
블록 단위로 텍스트를 뽑아 **읽기 순서대로 합친 결과(.txt / .md)** 를 보여 주는 웹 서비스입니다.
파일 1개씩 올리거나, **폴더를 골라 그 안의 파일 최대 2개를 순서대로(동기) 또는 동시에(비동기) 변환** 할 수 있습니다 ([폴더 선택 일괄 변환](#폴더-선택-일괄-변환)).

- **frontend**: React + Vite (JavaScript) — `http://localhost:5173`
- **backend**: FastAPI (Python 3.12.10) — `http://localhost:8000`, API 문서 `http://localhost:8000/docs`
- **OCR / 레이아웃**: PaddleOCR 3.7 (PP-DocLayout_plus-L, PP-OCRv5 한국어·영어, SLANet_plus)
- **DB**: SQLite (파이썬 기본 `sqlite3`, ORM 없음)

---

## 1. 반드시 지키는 규칙

| 규칙 | 내용 | 어디서 지키는지 | 테스트 |
|---|---|---|---|
| 1 | `block_id`·`order` 는 1단계에서만 정하고 절대 바꾸지 않는다. 실패 블록도 그 자리에 남긴다 | `pipeline/layout.py` (유일하게 번호를 만드는 곳), `pipeline/structure.py` (status 만 바꿀 수 있게 막음) | `tests/test_rules.py` |
| 2 | 잘못된 글자는 고치지 않고 `[추출 실패: p1-b003]` 로 표시. 원본·confidence 보존, 사용자 수정은 `edited_text` 에 따로 | `processors/common.py` `judge_text`, `merge.py` | `tests/test_rules.py` |
| 3 | 위치를 모르면 `"bbox": null` (HWP 등). 프론트는 상자를 그리지 않고, HWP 는 원문 미리보기로 보여 줌 | `layout.py` `_hwp_structure`, `PageViewer.jsx` | `tests/test_rules.py` |
| 4 | 설정은 `.env` 에. `.env` 는 git 에 올리지 않고 `.env.example` 만 올림 | `app/config.py`, `src/config.js` | `tests/test_rules.py` (`.env.example` 항목 = Settings 항목인지까지 검사) |

---

## 2. 전체 설계

### 처리 흐름

```
업로드(API) ─▶ uploaded_files 에 기록 ─▶ 작업 대기열
                                         │
                ┌────────────── 워커 프로세스 (모델은 시작할 때 한 번만 로딩) ──────────────┐
                │ 전처리    파일 → 페이지 이미지 → 스캔 방향·기울기·원근 보정 (PDF 텍스트 레이어 표시) │
                │ 1단계     모든 페이지 레이아웃 분석 → 읽기 순서(XY-cut) → p1-b001 / order 부여   │
                │           → storage/{doc_id}/structure.json                               │
                │ 2단계     블록 crop 저장 → 종류별 처리 (text/title: OCR+confidence,          │
                │           table: 셀 구조+셀별 OCR, image: 저장+속 글자 OCR)                 │
                │           → blocks/{block_id}.png, results/{block_id}.json                 │
                │ 3단계     order 순서로 합치기 → output/result.txt|md → extracted_texts      │
                │           + 청킹 → output/chunks.json → text_chunks                       │
                │           + 표 줄 기록 → output/table_rows.json → table_rows              │
                └──────────────────────────────────────────────────────────────────────────┘
       API 서버(메인 프로세스)가 시간을 재다가 PROCESS_TIMEOUT_SEC 를 넘으면 워커를 강제 종료(kill)
```

### 라이브러리를 고른 이유

| 역할 | 선택 | 이유 |
|---|---|---|
| 페이지 방향·기울기 보정 | PP-LCNet_x1_0_doc_ori + 글줄 검출 + OpenCV | 0°/90°/180°/270° 방향을 판별하고, 여러 글줄의 기울기가 일치하면 임의 각도를 보정. 문서/화면 네 변이 선명하게 검출될 때 원근도 보정하며, 텍스트 레이어 PDF는 좌표 보존을 위해 제외 |
| 레이아웃(1단계) | PP-DocLayout_plus-L | 이 PC(CPU)에서 직접 비교: S 모델은 제목·문단을 놓쳤고 plus-L 은 모두 찾음. 페이지당 약 2초 |
| 글자 검출/인식 | PP-OCRv6 tiny det (저사양 PC 실험값, 원래 PP-OCRv5 mobile det) + `korean_` / `en_` rec | 빠름(블록당 0.1~0.3초). 한국어 모델은 영어도 읽음. **자동** 모드는 줄마다 두 모델 중 confidence 가 높은 쪽을 고름 → 섞인 문서 처리 |
| 표 구조 | SLANet_plus | 행·열·병합(colspan/rowspan)을 HTML 구조로 줌 |
| PDF | PyMuPDF | 페이지 렌더링 + 텍스트 레이어 직접 추출을 한 라이브러리로 |
| HWP | 직접 파싱 (olefile / zip+XML) | 아래 참고 |

- **PP-StructureV3 전체 파이프라인을 쓰지 않은 이유**: 방향 보정·수식·도장 모델까지 한꺼번에 돌려 이 CPU 로는 30초 안에 끝내기 어렵고, 블록 순서를 스스로 정해서 규칙 1(우리가 1단계에서 번호를 정함)과 맞지 않습니다.
- 방향 보정은 기존 레이아웃·문자 OCR 모델을 바꾸지 않고 별도 분류기와 글줄 각도 추정으로 수행합니다. 원근은 문서/화면의 네 변이 분명하게 검출되는 경우에만 적용합니다. 테두리가 사진 밖으로 잘렸거나 반사·복잡한 배경 때문에 경계가 불분명하면 원근 보정은 건너뛰지만, 글줄 기울기는 별도로 보정합니다. 보정 모델/검출이 실패하면 원래 이미지로 OCR 을 계속합니다.
- **Surya**: 레이아웃·읽기 순서 품질은 좋지만 트랜스포머 모델이라 CPU 에서 매우 느리고, 상업적 이용에 라이선스 제한이 있습니다.
- **docling**: 디지털 PDF 에는 아주 좋지만, 한국어 OCR 경로가 약합니다. 나중에 디지털 PDF 전용 처리기로 붙여 볼 만합니다.
- **paddlepaddle 3.2.2 로 고정한 이유**: 3.3.1 은 이 PC 에서 `NotImplementedError: ConvertPirAttribute2RuntimeAttribute` (oneDNN 오류)로 레이아웃 모델이 실행되지 않았습니다.

### HWP: (A) LibreOffice 변환 vs (B) 직접 파싱 → **(B)를 선택**

| | (A) LibreOffice + H2Orestart → PDF | (B) 직접 파싱 (선택) |
|---|---|---|
| 장점 | 페이지 이미지와 좌표가 생겨 왼쪽에 상자를 그릴 수 있음 | 파일에 저장된 글자를 그대로 → **오인식 없음**, 빠름(0.2초), 표 병합 정보 정확, 추가 설치 없음 |
| 단점 | 서버마다 LibreOffice 설치 필요, 변환이 수 초(30초 제한에 불리), 변환된 PDF 를 OCR 하면 오인식 생김 | 페이지·좌표 정보 없음 → `bbox: null`, 모두 page 1. 글상자·수식 일부 누락 가능 |

HWPX(zip 안의 XML)는 문단·제목 스타일·표(병합 셀)·머리말·그림을 읽습니다.
HWP(바이너리)는 문단·표(병합 셀)·머리말·그림을 읽습니다. 그림은 그림 목록(DocInfo)의 번호로 그림 파일(`BinData/BIN0001.jpg`)을 찾아 꺼내며, wmf 같은 벡터 그림은 자리표시자만 남깁니다.
두 형식 모두 **표 칸 안에 넣은 그림**(보도자료 인포그래픽 등)은 표 바로 뒤에 그림 블록으로 꺼냅니다. 칸 글자 없이 그림만 담던 표(그림 틀)는 빈 표 대신 그림만 남깁니다. 그림 속 글자는 PDF 그림처럼 OCR 로 읽고(여러 열이 있는 인포그래픽은 열 단위 순서로: 가장 넓은 빈 틈 하나씩 나누는 XY-cut, `image._sort_image_reading_order`. 그래프로 분류된 그림은 값·눈금이 한 줄에 나란히 읽히도록 예전 줄 순서), 레이아웃 모델을 거치지 않아 그래프인지 모르므로, 그래프 → 표 변환(막대 → 안 되면 원그래프)을 일단 시도해서 항목이 3개 이상이고 그림 글자의 40% 이상이 표에 쓰일 때만 그래프로 봅니다 (세로 막대·꺾은선은 됨, 묶은 막대·가로 막대·값이 조각 안에 있는 원그래프는 아직 안 됨). 배포용·암호 문서는 안내 문장과 함께 실패 처리합니다.
결과 화면 왼쪽에는 페이지 그림 대신 **한글 원문 미리보기**(파싱한 문단·표·그림을 순서대로)를 보여 줍니다 (`PageViewer.jsx` hwp-preview). (LibreOffice 로 PDF 를 만들어 보여 주는 방법도 실험했으나, Java·HWP 확장·한글 글꼴 설정까지 PC 마다 필요하고 그래도 원본과 모양이 달라 쓰지 않았습니다)

### 시간 제한(30초)을 "실제로 멈추는" 방법

- 파이썬 스레드는 밖에서 강제로 멈출 수 없어서, OCR 을 **별도 프로세스(워커)** 에서 돌립니다.
- 메인 프로세스의 감시 스레드가 작업을 넘긴 순간부터 시간을 재고, 넘으면 `process.kill()` → 그 파일만 `failed (timeout)` → 새 워커를 띄웁니다.
- 시간은 **워커가 작업을 받은 순간부터** 잽니다 (대기열에서 기다린 시간은 세지 않음).
- 트레이드오프: 강제 종료된 워커의 모델도 함께 사라지므로 새 워커가 모델을 다시 불러옵니다(약 12초). 그동안 health 는 `not_ready`, 새 파일은 `queued` 로 기다립니다.

### DB 테이블 관계

```
uploaded_files (id PK, doc_id UNIQUE, file_name, file_path, file_type, created_at)
      ▲ 1
      │  FOREIGN KEY (file_id → uploaded_files.id)
      │ 0..1
extracted_texts (id PK, file_id, file_name, extracted_text, created_at)

uploaded_files 1 ── 0..N text_chunks (id PK, file_id, chunk_index, kind, text, char_count,
                                      overlap_chars, page_start, page_end, block_ids, created_at)

uploaded_files 1 ── 0..N table_rows (id PK, file_id, record_index, block_id, page, source, row_index,
                                     title, columns, data(JSON), failed_cells, text, created_at)
```

- 업로드 검사 통과 → `uploaded_files` 1행. 3단계 완료 → `extracted_texts` 1행 (retry/수정 시 **같은 행 갱신**).
- 파일 전체 실패(시간 초과·손상 등) → `extracted_texts` 에 저장하지 않음 (실패 사유는 status API·로그).
- 3단계 완료 → `text_chunks` 에 청크 N행 (retry/수정 시 그 파일의 청크를 **통째로 다시 만듦**). 실패 파일은 청크도 없음.
- 3단계 완료 → `table_rows` 에 표 줄 기록 N행 (청크와 같이 통째로 다시 만듦). 아래 "표 줄 기록" 참고.
- 같은 이름의 파일이 여러 번 올라와도 `file_id` 로 연결되므로 섞이지 않습니다.
- 프로세스마다 연결을 따로 열고, WAL 모드를 켭니다. SQL 값은 모두 `?` 자리표시자로 넣습니다.

---

## 3. 폴더 구조

```
.gitignore                .env, storage/, logs/, data/*.db 제외
backend/
  .env.example            설정 예시 (모든 항목)
  requirements.txt        실행용 (버전 고정)
  requirements-dev.txt    테스트용 (pytest, httpx2)
  pytest.ini
  app/
    main.py               create_app(), lifespan: 로그·DB 테이블·워커(모델 로딩) 시작
    config.py             .env 읽기 (pydantic-settings)
    logger.py             로그 형식, 날짜별 로테이션, 워커 로그 → 큐 → 메인
    db.py                 SQLite 연결(WAL), 테이블 생성, 저장/조회
    api/                  health.py, documents.py
    models/schemas.py     API 요청/응답 모양 (Pydantic)
    pipeline/
      preprocess.py       전처리: 형식별 → 페이지 이미지 / 텍스트 레이어
      hwp.py              HWP·HWPX 직접 파싱
      engines.py          PaddleOCR 모델 묶음 (교체 가능한 한 곳)
      layout.py           1단계: 레이아웃, 읽기 순서(XY-cut), 번호 부여
      structure.py        structure.json 읽기/status 만 바꾸기 (규칙 1 보호)
      processors/         2단계: common.py, text.py, table.py, image.py
      process.py          2단계 실행 (블록 하나 / 전체)
      merge.py            3단계: 합치기 (.txt/.md) + DB 저장
      chunking.py         3단계: 합친 결과를 검색·RAG 용 청크로 나누기 (→ chunks.json, text_chunks)
      table_rows.py       3단계: 표를 줄 하나 = 기록 하나로 나누기 (→ table_rows.json, table_rows)
      runner.py           단계 순서·로그·실패 기록, retry, 수정 반영
      worker.py           워커 프로세스, 시간 제한, 강제 종료/재시작
      status.py storage.py errors.py
  tests/                  단계별·규칙·운영·API/DB 테스트, 가짜 엔진(fakes.py), 샘플 생성(samples.py)
  data/  storage/  logs/  (실행하면 생김, git 제외)
frontend/
  .env.example            VITE_API_URL, VITE_MAX_FILE_SIZE_MB, VITE_MAX_BATCH_FILES 등
  src/
    config.js             VITE_ 설정 읽기
    fileCheck.js          업로드 전 파일 검사 (형식·크기) — 단일 업로드와 폴더 일괄 변환이 함께 씀
    main.jsx              BrowserRouter (React Router)
    App.jsx               TOP 메뉴 + 화면 주소(Routes)
    api/client.js         backend 호출
    pages/DocumentPage.jsx  업로드 → 진행 → 결과 흐름 (/, /documents/:docId)
    pages/BoardPage.jsx     변환 결과 게시판: 검색·목록·페이지 번호·상세보기 (/board, /board/:docId)
    components/           UploadPanel, BatchPanel(폴더 일괄 변환), ProgressPanel, ResultView, PageViewer, BlockItem
```

---

## 4. 설치

### 준비물
- **Python 3.12.10** (64bit), **Node.js 20 이상**
- 인터넷 연결 (첫 실행 때 OCR 모델 약 300MB 를 `C:\Users\<사용자>\.paddlex\official_models` 에 내려받음)
- 시스템 프로그램 추가 설치 **없음** (LibreOffice·Tesseract 불필요)
- 메모리: 워커 1개당 약 1.5GB (기본 `WORKER_COUNT=2` → 약 3GB)

### backend
```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt     # 실행만 할 거면 requirements.txt
copy .env.example .env                  # 설정 파일 만들기 (필요하면 값 수정)
```

### frontend
```powershell
cd frontend
npm install
copy .env.example .env
```

> 게시판 메뉴를 추가하면서 `react-router` 패키지가 늘었습니다. 이전에 설치했던 PC 에서도 `git pull` 뒤 `npm install` 을 한 번 다시 실행하세요.

> `.env` 는 PC 마다 다를 수 있고 git 에 올라가지 않습니다. 새 항목을 추가하면 `.env.example` 에도 같이 추가해 주세요 (테스트가 검사합니다).

### 주요 설정 (`backend/.env`)

| 항목 | 기본값 | 설명 |
|---|---|---|
| `MAX_FILE_SIZE_MB` | 20 | 업로드 최대 크기. 넘으면 413 + "파일 크기는 20MB 이하만 가능합니다." (스캔 PDF 20쪽 기준) |
| `MAX_PAGES` | 30 | PDF 최대 페이지 |
| `PROCESS_TIMEOUT_SEC` | 200 | 파일 하나(1~3단계) 시간 제한. 스캔본 30쪽 × 약 5초 = 약 150초 |
| `OCR_CONFIDENCE_THRESHOLD` | 0.8 | 이보다 낮으면 "추출 실패" |
| `TABLE_CELL_CONFIDENCE_THRESHOLD` | 0.7 | 표 칸만 따로 쓰는 신뢰도 기준. 이보다 낮으면 칸 글자 뒤에 (?) |
| `OCR_CONFIDENCE_AGG` | min | 블록 점수 = 글자 수 가중 평균(`mean`) 또는 최솟값(`min`). 저사양 PC 실험으로 min (원래 mean) |
| `IMAGE_SPLIT_MIN_GAP_PX` | 8 | 나란히 놓인 그림 여러 개(예: 마름모 택 3개)가 그림 블록 하나로 잡히면 그림마다 블록으로 나눠 그림 속 글자를 따로 읽는다. 디지털 PDF 는 PDF 안의 그림 파일 위치로, 그 밖에는 이 폭 이상의 세로 빈 띠로 나눈다. 0 이면 나누지 않음 |
| `LAYOUT_SPLIT_CHARTS` | true | 그래프 여러 개를 모아 그린 그림(설문 인포그래픽 등)을 그래프마다 블록으로 나눈다. 막대그래프는 `구분 | 범례…` 표(범례 이름이 붙어 읽혀도 막대와 같은 색 네모로 범례 줄을 찾아 나눔. 못 찾으면 `계열1…`), 원그래프는 `항목 | 비율` 표로 만들고 제목·범례 글자는 글 블록으로 둔다. 그래프가 2개 미만이면 나누지 않음 |
| `IMAGE_OCR_INVERT_DARK` | true | 바탕이 어두운 단색 그림(검정 배너 등)은 색을 뒤집은 그림도 읽어 더 잘 읽힌 쪽(남는 글자 수×신뢰도)을 쓴다. 바탕 판단: 가장자리 3% 띠가 밝기 80 미만·80% 이상 어둡고·고른 단색일 때만 |
| `IMAGE_OCR_MIN_CHARS` / `IMAGE_OCR_MIN_CONFIDENCE` | 2 / 0.8 | 그림 속 글자 잡음 거르기. 글자가 2개보다 적은 조각("-", "S", "8")이나 신뢰도 0.8 미만 조각은 빼고, 결과 JSON `ocr_dropped_lines` 에 남긴다. 차트는 한 글자 값이 있어 길이 기준 예외. 0 이면 끔 |
| `WORKER_COUNT` | 2 | 동시에 처리할 파일 수. 폴더 일괄 변환 "동시에" 가 실제로 함께 처리되려면 2 이상 |
| `DB_PATH` / `STORAGE_DIR` / `LOG_DIR` | ./data/app.db 등 | backend 폴더 기준 |
| `CORS_ORIGINS` | 5173 포트 | 프론트 주소 (JSON 배열) |

`frontend/.env` 의 `VITE_MAX_FILE_SIZE_MB` 는 backend 의 `MAX_FILE_SIZE_MB` 와 같게 맞춰 주세요.
`VITE_MAX_BATCH_FILES`(기본 2)는 폴더 선택으로 한 번에 변환할 수 있는 최대 파일 수입니다 (순서대로·동시에 모두).
이 항목이 없으면 화면에 설정 오류가 뜨므로, 이미 쓰던 `frontend/.env` 에도 `VITE_MAX_BATCH_FILES=2` 를 추가하세요.

### PDF·PPT 내보내기

결과 화면의 **PDF 다운로드**, **PPT 다운로드** 버튼 (`backend/app/pipeline/export.py`). 내용은 .txt/.md 와 같은 규칙(순서, `[추출 실패]` 표시, 사용자 수정 우선, 머리말·꼬리말 제외)을 따릅니다.

- **PDF**: 글자가 그림이 아니라 진짜 글자로 들어가 선택·복사·검색·수정할 수 있습니다. 원본 페이지마다 새 A4 페이지에서 시작하고 제목·본문·표·그림을 위에서 아래로 다시 배치합니다. 한글은 PyMuPDF 에 들어 있는 글꼴을 쓰고, 쓴 글자만 넣어 파일을 줄입니다.
- **PPT(.pptx)**: 원본 페이지 하나가 슬라이드 하나이고, 블록을 원본 위치에 글상자·PowerPoint 표·그림으로 놓아 바로 고칠 수 있습니다. 글자 크기는 원본 줄 높이로 어림하므로 PowerPoint 에서 조금 다듬어야 할 수 있습니다. 위치 정보가 없는 HWP 는 위에서부터 차례로 쌓습니다. 차트는 그림만 넣습니다 (값 표는 PDF·txt 에 있음).

### 청킹 (검색·RAG 용 텍스트 조각)

3단계에서 추출 텍스트를 **청크**(조각)로 나눠 `storage/{doc_id}/output/chunks.json` 과 DB `text_chunks` 에 저장합니다 (`backend/app/pipeline/chunking.py`). 결과 화면의 **청크 JSON 다운로드** 버튼이나 `GET /api/documents/{doc_id}/chunks` 로 받을 수 있습니다.

| 설정 (`backend/.env`) | 기본값 | 설명 |
|---|---|---|
| `CHUNK_SIZE_CHARS` | 1000 | 청크 하나의 최대 글자 수 |
| `CHUNK_OVERLAP_CHARS` | 150 | 앞 청크 끝부분을 다음 청크 앞에 겹쳐 넣는 글자 수 (0 = 안 겹침, 크기보다 작아야 함) |

나누는 규칙
1. 블록을 order 순서로 담다가 크기를 넘으면 새 청크 (블록·문장 중간에서 끊지 않음). 긴 블록만 문장 → 글자 순으로 자름
2. 제목은 다음 블록과 붙임 (제목만 있는 청크를 만들지 않음)
3. 표는 **중간에서 자르지 않고 통째로** 앞뒤 본문과 같은 청크에 담음 (소제목 "2. 학력사항"과 학력 표가 같이 있어야 검색됨). 청크 하나보다 큰 표만 따로 행 단위로 나누고, **뒤 조각마다 머리 행(열 이름)을 다시 붙임**. 청크 `kind` 는 `text`·`table`·`mixed`(본문+표). **열이 1개인 표는 본문으로 취급** (HWP 는 본문을 칸 하나짜리 표에 넣는 경우가 많음)
4. 그림만 있는 블록은 뺌. `[추출 실패: ...]` 표시와 사용자 수정은 .txt 결과와 똑같이 들어감
5. 청크마다 `page_start`·`page_end`·`block_ids` → 원문 위치를 찾아갈 수 있음

`app/assist/core.py` 의 `chunk_texts` 는 LLM 에 잠깐 나눠 보내는 용도이고, 이 청킹은 결과로 **저장**하는 것입니다.

### 표 줄 기록 (표를 줄 단위 JSON 으로)

3단계에서 표를 **"줄 하나 = 기록 하나"** 로 바꿔 `storage/{doc_id}/output/table_rows.json` 과 DB `table_rows` 에 저장합니다 (`backend/app/pipeline/table_rows.py`). `GET /api/documents/{doc_id}/table-rows` 로 받을 수 있습니다.
청크는 표를 글자로 통째로 담기 때문에, 값 하나를 정확히 꺼내 쓰거나 열 이름과 함께 검색할 때는 이 기록을 씁니다.

```json
{"block_id": "p1-b006", "page": 1, "source": "그래프", "row": 1, "title": null,
 "columns": ["구분", "계열1", "계열2"], "values": {"구분": "MBC", "계열1": "26.2", "계열2": "50.0"},
 "failed_cells": 0, "text": "MBC — 계열1: 26.2, 계열2: 50.0"}
```

- 대상: 표 블록, 그래프 값 표(그림 블록), 표 안의 작은 표(`source` = `"r2c3 표1"`). 블록 전체를 글로 고친 표, 실패한 표, 열 1개 표는 뺌
- 값은 칸 글자 그대로 (숫자로 바꾸지 않음). 사용자 수정·`[추출 실패: ...]`·`(?)` 표시는 .txt 결과와 똑같음
- 열 이름은 짐작하지 않음: 머리 행이 없으면 `열1, 열2 …`, 이름 칸이 비었거나 실패면 `열N`, 같은 이름은 `이름 (2)`. 그래프 범례를 못 읽은 `계열1` 도 그대로 (화면 [수정] 으로 고치면 반영)
- 위아래로 합쳐진 칸은 아래 줄에도 같은 값을 채움. 맨 윗줄이 표 전체 폭 칸 하나("변경 전")면 표 제목으로 봄

### AI 도우미 (Ollama, 선택)

결과 화면 오른쪽 위 **AI 도우미** 상자에서 문서 **요약**, **오타 교정 제안**, **AI OCR 재인식**을 쓸 수 있습니다.
내 PC 의 [Ollama](https://ollama.com) 를 쓰며, 꺼져 있거나 모델이 없으면 이유만 보여 주고 OCR 은 그대로 동작합니다.

**AI한테 OCR 맡기기** 전에 블록 목록에서 체크박스로 대상 블록을 고릅니다. 선택한 블록 이미지만 Ollama 비전 모델에 보내 기존 OCR 결과와 나란히 보여 줍니다. 원본 crop 이 작고 기본 OCR 신뢰도도 낮은 블록은 실행 전에 경고합니다. 결과는 자동으로 덮어쓰지 않으며, 사용자가 고른 블록만 수정 필드에 적용합니다. 원본 OCR 결과는 그대로 남습니다. 표는 기존 행·열 수와 AI 결과가 맞을 때 셀에 적용해 표 구조를 보존합니다. 선택한 블록마다 모델을 한 번 호출하며, 이미지 crop 이 없는 HWP 직접 파싱 블록은 대상에서 제외됩니다.

```powershell
ollama pull gemma4:e2b   # 처음 한 번 (이미 있으면 생략). 맥은 hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
```

| 항목 | 기본값 | 설명 |
|---|---|---|
| `LLM_ENABLED` | true | false 면 도우미를 끈다 |
| `OLLAMA_URL` | http://localhost:11434 | Ollama 주소 |
| `OLLAMA_MODEL` | gemma4:e2b | 저사양 PC(GPU 사용 불가) 실험값, 아직 측정 전. 원래 값 gemma4:e4b 는 RTX 2060 PC 에서 요약 4~5초, 교정 3~40초. 첫 요청은 모델 로딩으로 1~3분 |
| `OLLAMA_VISION_MODEL` | (비어 있음) | AI OCR 에만 쓸 비전 모델. 비우면 `OLLAMA_MODEL` 을 같이 씀. 요약·교정과 이미지 읽기를 다른 모델로 나눌 때 사용 (예: `qwen3-vl:4b`) |
| `AI_OCR_SKIP_TEXT_LAYER` | true | AI OCR 에서 디지털 PDF 텍스트 레이어 블록을 뺀다 (이미 정확함. 그림 블록은 계속 보냄) |
| `AI_OCR_MAX_IMAGE_SIDE` | 1600 | AI OCR 로 보내는 이미지의 긴 변 최대 픽셀. 넘으면 줄여서 보냄 (qwen 계열의 컨텍스트 초과 방지) |
| `AI_OCR_UPSCALE_BELOW` / `AI_OCR_UPSCALE_TARGET_SIDE` | 1000 / 1200 | 작은 블록은 긴 변이 기준보다 짧으면 AI OCR 전에 최대 3배, 목표 크기까지 확대하고 약하게 선명하게 한다. 원본에 없던 세부 정보까지 복원하는 것은 아니며, 인식 결과가 좋아지는지 비교가 필요하다. 0 이면 확대하지 않음 |
| `AI_OCR_NUM_CTX` | 8192 | AI OCR 요청의 최대 토큰 수 (Ollama 기본 4096) |
| `AI_OCR_SPLIT_IMAGES` | true | 글자가 많은 그림 블록을 칸·카드 조각으로 나눠 조각마다 AI 에 보내고 자른 순서대로 이어 붙임 (그림 전체를 보내면 작은 글씨가 뭉개지고 중간을 빼먹음). 조각마다 한 번씩 부르므로 느려짐 |
| `AI_OCR_SPLIT_MAX_LINES` | 12 | 조각 하나의 PaddleOCR 줄 수가 이 값 이하가 될 때까지 나눔. 표·글 블록과 그래프(chart)는 나누지 않음 |
| `OLLAMA_TIMEOUT_SEC` | 300 | 요청 하나 최대 대기 시간 |
| `LLM_CHUNK_CHARS` | 2500 | 긴 문서를 이 글자 수씩 나눠 보낸다 (요약은 부분 요약 → 합치기) |
| `LLM_CORRECTION_MIN_SIMILARITY` | 0.6 | 교정 제안이 원래 글자와 (자모 기준) 이만큼 닮아야 받아 준다 |

- 교정은 **제안만** 합니다. 체크해서 [적용] 한 것만 `edited_text`(블록, 또는 표 칸)에 저장되고 원본은 남습니다. "원래대로" 로 되돌릴 수 있습니다.
- 숫자 오인식(`1DD` → `100`)은 규칙으로 찾고, 한글 오타는 LLM 이 찾습니다. LLM 이 엉뚱한 단어로 바꾸거나 숫자 자릿수를 바꾸는 제안은 자동으로 뺍니다.
- 시험해 본 결과 작은 모델(gemma4:e4b)은 한글 오타를 놓치는 경우가 많습니다. qwen3.6 은 이 PC 에서 70~200초로 너무 느리고 더 낫지도 않았습니다.

### 폴더 선택 일괄 변환

업로드 화면 아래 **📁 폴더에서 골라 변환** 을 누르면 폴더를 고를 수 있습니다. 파일 1개 업로드(끌어다 놓기·클릭)는 그대로 있습니다.

1. **고르기**: 폴더 안 파일(하위 폴더 포함)을 목록으로 보여 줍니다.
   - 지원 형식(png, jpg, jpeg, pdf, hwp, hwpx)이고 20MB 이하인 파일만 체크할 수 있습니다. 나머지는 **제외된 파일** 에 이유와 함께 접혀 있습니다.
   - 변환할 수 있는 파일이 2개 이하이면 미리 체크해 둡니다. **2개보다 많으면 아무것도 체크하지 않고 사용자가 직접 2개를 고릅니다.** 2개를 고르면 나머지 체크 칸은 잠기고, 하나를 풀면 다시 고를 수 있습니다.
   - **실행 방식** 을 고릅니다 (아래 표). 언어를 고르고 **n개 차례대로 변환** / **n개 동시에 변환** 을 누릅니다.
2. **변환**: 고른 방식대로 올립니다.
   - 파일마다 단계(차례 기다리는 중 → 업로드 중 → 서버 대기 → 구조 분석 → 블록 처리 n/N → 합치기 → 완료/실패)와 진행 막대를 따로 보여 줍니다. "차례 기다리는 중" 은 순서대로 방식에서만 나옵니다.
   - 완료: 처리한 블록 수, 추출 실패 블록 수, **텍스트 미리보기**, **결과 화면** 버튼. 실패: 실패 단계와 이유, **자세히 보기**.
   - 아직 올리는 중일 때는 결과 화면이 새 탭(↗)으로 열리고, 다 끝난 뒤에는 같은 탭에서 열립니다.
   - 한 파일이 실패해도 나머지 파일은 계속 변환합니다. 끝나면 완료/실패 개수와 **변환 결과 게시판** 버튼이 나옵니다.
3. **결과 보기**: 올린 파일의 doc_id 는 주소에 `/?batch=id1,id2` 로 남습니다. 다 끝난 뒤 **결과 화면** 을 누르면 같은 탭에서 `/documents/{doc_id}?batch=id1,id2` 가 열리고,
   위쪽 파란 막대에서 **← 일괄 변환 목록** 으로 돌아가거나 **‹ 이전 파일 / 다음 파일 ›** 로 다른 파일 결과로 넘어갈 수 있습니다. 브라우저 뒤로 가기로 돌아와도 목록이 다시 그려집니다 (서버에 상태만 다시 물어봄).

| 실행 방식 | 동작 | 언제 |
|---|---|---|
| 순서대로 (동기) | 목록 순서대로 한 개씩. 앞 파일이 완료/실패로 끝난 뒤에 다음 파일을 올림 | 기본값. 컴퓨터 부담이 적음 |
| 동시에 (비동기) | 고른 파일을 한꺼번에 올리고, 서버 워커 여러 개가 함께 처리 | 워커가 2개 이상일 때 |

- **동시에** 는 서버의 `WORKER_COUNT`(backend/.env) 만큼만 실제로 함께 처리합니다. 워커가 파일 수보다 적으면 나머지는 대기(queued)했다가 자리가 나면 처리됩니다. 고르기 화면에서 서버 워커 수를 확인해 부족하면 안내 문구가 나옵니다.
- 그래서 `backend/.env.example` 의 `WORKER_COUNT` 기본값을 **2** 로 올렸습니다. 이미 쓰던 `backend/.env` 도 `WORKER_COUNT=2` 로 바꾸고 backend 를 다시 시작하세요. 워커마다 OCR 모델을 따로 불러오므로 메모리를 약 1.5GB 더 씁니다.
- OCR 은 CPU 와 메모리를 많이 씁니다. 이 PC(i5-6500, 4코어) 처럼 CPU 로만 돌리면 두 파일이 CPU 를 나눠 쓰므로, 동시에 해도 전체 시간이 크게 줄지 않을 수 있습니다.
- 서버에는 기존의 파일 1개 업로드 API(`POST /api/documents`)를 파일마다 부릅니다. API 는 바뀌지 않았습니다.
- 순서대로 방식에서 변환 중에 다른 메뉴로 가거나 창을 닫으면 **아직 올리지 않은 파일은 변환되지 않습니다** (이미 올린 파일은 서버에서 계속 처리되고 게시판에 남습니다). 그래서 변환 중에는 결과 화면을 새 탭으로 열고, 창을 닫으려 하면 브라우저가 한 번 묻습니다.
- 폴더를 고를 때 Chrome·Edge 가 "파일 N개를 이 사이트에 업로드할까요?" 하고 묻습니다. 실제로는 체크한 파일만 서버로 보냅니다.
- 최대 개수는 `frontend/.env` 의 `VITE_MAX_BATCH_FILES` 로 바꿉니다.

### 화면 메뉴와 변환 결과 게시판

맨 위 메뉴로 화면을 바꿉니다 (React Router). 화면마다 주소가 있어서 새로고침·뒤로 가기·즐겨찾기를 해도 같은 화면이 열립니다.

| 메뉴 | 주소 | 화면 |
|---|---|---|
| OCR 변환 | `/` | 파일 업로드 (1개, 또는 폴더에서 골라 차례대로) |
| | `/documents/{doc_id}` | 업로드한 문서의 진행 상태 → 결과 화면 |
| | `/?batch=id1,id2` | 폴더 일괄 변환 목록 (결과 화면에서 돌아올 때) |
| | `/documents/{doc_id}?batch=id1,id2` | 일괄 변환한 파일의 결과 화면 + 목록/이전/다음 파일 막대 |
| 변환 결과 게시판 | `/board` | 변환이 끝난 문서 목록 (최신 업로드 순) |
| | `/board/{doc_id}` | 상세보기: DB(`extracted_texts`)에 저장된 변환 텍스트. 탭으로 나뉜 줄은 표로 보여 줌 |

- **검색**: 파일명은 SQL `LIKE '%입력%'` 부분 일치입니다 (영문 대소문자 구분 없음, 입력한 `%` `_` 는 글자 그대로 찾음). 날짜는 **업로드 날짜** 기간이고 시작일·끝일을 모두 포함하며, 둘 중 하나만 넣어도 됩니다.
- 검색 조건과 페이지는 주소에 남습니다 (예: `/board?file_name=보고서&date_from=2026-11-01&page=2`). 상세보기에서 **← 목록** 을 누르면 보던 검색 결과·페이지로 돌아옵니다.
- **페이지**: 한 페이지에 20건, 아래 페이지 번호는 10개씩 묶어 숫자로 보여 줍니다 (`« 처음 ‹ 이전 1 2 … 10 다음 › 끝 »`). 이전/다음은 한 페이지씩 움직이고, 10페이지에서 다음을 누르면 11~20 묶음이 보입니다. 건수는 `BoardPage.jsx` 의 `PAGE_SIZE`, 번호 묶음 크기는 `PAGE_GROUP` 으로 바꿉니다.
- 상세보기의 **결과 화면에서 열기** 는 원본 이미지·블록 수정·다운로드가 있는 결과 화면(`/documents/{doc_id}`)으로 갑니다.
- 상세보기의 **삭제** 는 확인창을 거친 뒤 원본 파일과 변환 결과(DB 기록, `storage/{doc_id}/` 폴더)를 **모두 지웁니다. 되돌릴 수 없습니다.** 변환 중이거나 AI 도우미 작업 중인 문서는 끝난 뒤에 지울 수 있습니다.
- 목록에서 여러 개를 지울 때는 왼쪽 체크박스로 고르고 **선택 삭제** 를 누릅니다. 머리줄 체크박스는 **이 페이지 모두 선택** 입니다 (다른 페이지는 선택되지 않음). 페이지·검색 조건을 바꾸면 선택이 풀립니다. 변환 중인 문서는 건너뛰고 몇 개 지웠는지 알려 줍니다.

---

## 5. 실행

```powershell
# 터미널 1 — backend
cd backend
.venv\Scripts\activate
python -m uvicorn app.main:app --port 8000
```
서버는 바로 뜨고, 모델은 워커에서 백그라운드로 불러옵니다 (약 12초, 첫 실행은 다운로드 포함 수 분).
그동안 `GET /api/health` 는 503 `not_ready`, 끝나면 200 `ready`.

```powershell
# 터미널 2 — frontend
cd frontend
npm run dev
```
브라우저에서 http://localhost:5173 → 오른쪽 위가 "● OCR 준비 완료" 가 되면 파일을 올립니다.
여러 파일은 업로드 화면 아래 **📁 폴더에서 골라 변환** 으로 올립니다. `WORKER_COUNT=2` 이면 backend 시작 때 워커 2개가 각각 모델을 불러오므로, 로그에 "모델 로딩 완료" 가 두 번 나옵니다.

> `--reload` 옵션은 코드를 고칠 때마다 서버와 워커(모델)를 다시 띄우므로 개발 중에만 쓰세요.

### 이 PC(i5-6500, CPU) 에서 측정한 처리 시간

| 파일 | 블록 | 시간 |
|---|---|---|
| 스캔 이미지 1장 (png/jpg/스캔 PDF) | 4 | 4.9 ~ 5.5초 |
| 2단 편집 디지털 PDF 1쪽 | 7 | 2.1초 (OCR 없이 텍스트 레이어 사용) |
| 디지털 PDF 2쪽 | 6 | 3.5초 |
| HWPX | 5 | 0.2초 |

→ 스캔본은 **페이지당 약 5초** 라서 200초 제한이면 대략 **30쪽**까지입니다 (MAX_PAGES=30 과 맞춤). 더 긴 스캔본은 `PROCESS_TIMEOUT_SEC` 를 늘리세요.

---

## 6. API

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/health` | 서버·모델 준비 상태 (준비 전 503) |
| POST | `/api/documents` | 파일 1개 + `language`(auto/ko/en) → `doc_id` (202, 처리는 백그라운드) |
| GET | `/api/documents?file_name=&date_from=&date_to=&page=1&size=20` | 변환 결과 게시판 목록. 파일명은 부분 일치(LIKE), 날짜는 업로드일 기간(YYYY-MM-DD, 양 끝 포함) |
| GET | `/api/documents/{doc_id}/text` | DB(extracted_texts)에 저장된 변환 텍스트 (게시판 상세보기) |
| DELETE | `/api/documents/{doc_id}` | 문서 완전 삭제: DB 기록(uploaded_files·extracted_texts·text_chunks·table_rows) + `storage/{doc_id}/` 폴더. 변환 중·AI 도우미 작업 중이면 409. 로그는 남김 |
| POST | `/api/documents/delete` | 여러 문서 한 번에 삭제 (`{"doc_ids": [...]}`, 최대 100개). 변환 중·AI 도우미 작업 중인 문서는 건너뛰고 `{"deleted", "skipped", "not_found"}` 로 알려 줌 |
| GET | `/api/documents/{doc_id}/status` | `queued/analyzing/processing/merging/done/failed`, 진행률, 실패 사유 |
| GET | `/api/documents/{doc_id}/structure` | structure.json |
| GET | `/api/documents/{doc_id}/blocks` | 전체 블록 + 결과 (화면용) |
| GET | `/api/documents/{doc_id}/blocks/{block_id}` | 블록 하나 결과 + crop 이미지 URL |
| POST | `/api/documents/{doc_id}/blocks/{block_id}/retry` | 블록 하나 다시 처리 (번호 유지) |
| PATCH | `/api/documents/{doc_id}/blocks/{block_id}` | `{"edited_text": "..."}` 사용자 수정 (null = 취소) |
| GET | `/api/documents/{doc_id}/pages/{page}/image` | 원본 페이지 이미지 |
| GET | `/api/documents/{doc_id}/result?format=txt\|md\|pdf\|pptx&page_separator=true&debug=false` | 최종 결과. pdf·pptx 는 파일로 (아래 "PDF·PPT 내보내기") |
| GET | `/api/documents/{doc_id}/chunks` | 검색·RAG 용 청크 목록 (`text_chunks`, 위 "청킹") |
| GET | `/api/documents/{doc_id}/table-rows` | 표를 줄 단위로 나눈 기록 (`table_rows`, 위 "표 줄 기록") |
| GET | `/api/assist/status` | Ollama 연결·모델 설치 여부 |
| GET | `/api/documents/{doc_id}/assist` | 요약·교정 제안 결과와 진행 상태 |
| POST | `/api/documents/{doc_id}/assist/summary` · `/assist/corrections` | 요약 / 교정 제안 시작 (202, 백그라운드) |
| POST | `/api/documents/{doc_id}/assist/corrections/apply` | `{"sids": [1, 3]}` 고른 제안 적용 |
| GET | `/api/documents/{doc_id}/assist/ocr/targets` | AI OCR 로 보낼 수 있는 블록 목록 |
| POST | `/api/documents/{doc_id}/assist/ocr` | `{"block_ids": ["p1-b001"]}` 선택한 블록만 AI OCR 재인식 후보 만들기 (202, 백그라운드) |
| POST | `/api/documents/{doc_id}/assist/ocr/apply` | `{"block_ids": ["p1-b001"]}` 고른 AI OCR 결과 적용 |

실패 예시: `{"status": "failed", "error": {"stage": "layout", "reason": "timeout (30s)", "message": "처리 시간이 제한(30초)을 넘어 중단되었습니다. ..."}}`

---

## 7. 테스트

```powershell
cd backend
.venv\Scripts\activate
python -m pytest                    # 전체 (실제 모델 테스트 포함, 약 1~2분)
python -m pytest -m "not models"    # 실제 모델 없이 빠르게 (약 1분)
```

| 파일 | 확인하는 것 |
|---|---|
| `test_preprocess.py` | png/jpg/pdf 페이지 변환, 텍스트 레이어 판별, 손상·페이지 초과, HWPX 파싱, HWP 레코드 파싱 |
| `test_stage1_layout.py` | 읽기 순서(1단·2단·전체 폭 그림), 번호 형식, structure.json, (실제 모델) 2단 PDF 순서 |
| `test_stage2_process.py` | crop·결과 JSON, confidence, 표 셀/병합, 이미지, 블록 실패 격리, (실제 모델) 한/영·표 인식 |
| `test_stage3_merge.py` | order 순서, txt/md, 구분선, 디버그 주석, DB 저장, (실제 모델) 30초 안에 끝나는지 |
| `test_rules.py` | 규칙 1~4 (retry 후 번호 불변, 낮은 confidence → 추출 실패, bbox null, .env/.gitignore) |
| `test_runtime.py` | health not_ready→ready, 모델 한 번만 로딩, **시간 초과 시 실제 중단 + 다음 파일 정상**, 워커 비정상 종료, 손상 파일, 로그 형식·traceback, **워커 2개면 두 파일 동시 처리** |
| `test_chunking.py` | 청크 크기·오버랩, 순서·누락 없음, 제목 붙이기, 작은 표는 소제목과 함께·표는 안 잘림·큰 표만 행 단위 분리, 열 1개 표 = 본문, 페이지 범위, 실패 표시 유지, 잘못된 설정 거절, chunks.json·DB·API, 수정 후 다시 만들기 |
| `test_table_rows.py` | 표 → 줄 기록: 열 이름 붙이기, 합쳐진 칸 채우기, 이름 짐작 안 함(열N), 머리 행 없는 표, 실패·수정 칸, 뺄 표, 그래프 표·제목, 표 안의 표, 전체 폭 제목 줄, 큰 표 청크의 머리 행 반복, 파일·DB·API |
| `test_board.py` | 게시판 목록(변환된 문서만, 최신순), 파일명 LIKE 부분 일치·특수문자, 업로드 날짜 기간(양 끝 포함), 잘못된 날짜, 페이지, 상세보기 |
| `test_api_db.py` | 크기 제한(MAX_FILE_SIZE_MB) 초과 413, 2개 업로드 거절, MIME 검사, uploaded_files/extracted_texts 행, 실패 파일은 결과 없음, retry 시 같은 행 갱신, FOREIGN KEY, WAL |

- 시간 초과 테스트는 테스트 시간을 줄이려고 `PROCESS_TIMEOUT_SEC=3` 으로 바꾸고 "120초 걸리는 가짜 파일"을 넣습니다. 30이라는 값도 설정이라 같은 코드가 동작합니다.
- 규칙·DB 테스트는 **가짜 엔진**(`tests/fakes.py`)을 씁니다. 실제 모델은 점수가 매번 조금씩 달라서 "0.42 면 실패" 같은 규칙을 정확히 검사하기 어렵기 때문입니다.
- 실제 `.hwp`(바이너리) 파일은 한글 프로그램 없이 만들 수 없어서, 레코드를 직접 조립해 파서를 검사합니다. **실제 한글 파일로는 아직 확인하지 못했습니다.**

---

## 8. DB 내용 확인

**방법 1 — 파이썬 한 줄** (추가 설치 없음)
```powershell
cd backend
.venv\Scripts\python -c "import sqlite3; c=sqlite3.connect('data/app.db'); [print(r) for r in c.execute('SELECT id, doc_id, file_name, file_type, created_at FROM uploaded_files')]"
.venv\Scripts\python -c "import sqlite3; c=sqlite3.connect('data/app.db'); [print(r[0], r[1], r[2][:80]) for r in c.execute('SELECT file_id, file_name, extracted_text FROM extracted_texts')]"
```

**방법 2 — 두 테이블 연결해서 보기**
```sql
SELECT u.id, u.file_name, u.created_at, length(e.extracted_text) AS 글자수
FROM uploaded_files u LEFT JOIN extracted_texts e ON e.file_id = u.id
ORDER BY u.id;
```
(`글자수` 가 비어 있으면 처리에 실패한 파일)

**방법 3 — 화면 도구**: [DB Browser for SQLite](https://sqlitebrowser.org/) 로 `backend/data/app.db` 를 엽니다.

---

## 9. 알아 둘 점 / 한계

- **confidence 만으로는 모든 오인식을 잡지 못합니다.** 실제 스캔 샘플에서 "문서 처리 테스트 보고서" 가 "문서 처리 **|**테스트 보고서" 로 읽혔는데 confidence 는 0.999 였습니다. 규칙 2에 따라 고치지 않고 그대로 두며, 화면의 [수정] 으로 `edited_text` 에 고칠 수 있습니다.
- 표 셀 하나가 기준 미달이면 표 전체가 아니라 그 셀만 `[추출 실패: p1-b003 r2c3]` (블록 번호 + 행/열) 로 표시합니다.
- 표 안에서 두 칸에 반씩 걸친 글자 줄이나 표 영역 안의 칸 밖 글자(영상 자막 등)는 어느 칸인지 추측하지 않고 결과 JSON 의 `unassigned_lines`/`outside_text` 에 남기며, 결과 파일에서는 표 아래에 이어 씁니다.
- `.md` 의 표는 항상 순수 Markdown 표입니다. 병합 칸의 글자는 첫 칸에 두고 가려진 칸은 빈칸으로 둡니다. 맨 윗줄이 전체 병합 칸 하나뿐이면 표 제목으로 보고 표 위에 씁니다.
- 막대 차트(레이아웃 라벨 chart)는 막대 위 값·항목 이름·범례를 읽어 그림 아래에 값 표를 붙입니다. 항목마다 값 개수가 다르면 표를 만들지 않습니다.
- 병합 칸이 있는 이미지 표는 병합 글자를 그룹의 첫 행에 두고 아래 행은 빈칸으로 둡니다. 표 위 제목·배너, 표 아래 "*단위" 같은 글자는 표 밖 줄로 씁니다.
- 이미지 표는 OCR 글자 줄 위치로도 행·열을 만들어, 표 구조 모델이 서로 다른 행의 글자를 한 칸에 넣으면 그쪽을 씁니다 (병합 칸은 표현하지 못함).
- 레이아웃 모델이 놓친 글자는 페이지 전체에서 다시 찾아 블록으로 추가합니다. 행·열로 가지런하면 표 블록 하나로 묶고, 페이지 높이의 3% 미만 작은 글자는 버립니다 (`LAYOUT_SWEEP_*`).
- 디지털 PDF 도 레이아웃 모델이 놓친 글자(소제목·목록 등)를 PDF 에 저장된 글자 위치로 다시 찾아 블록으로 추가합니다. 3열 이상으로 가지런한 "이름 / 값" 사양표는 표 블록이 됩니다. 두 단을 한 블록으로 묶었거나 다른 블록을 품은 text 블록은 버리고 다시 묶어 글자가 섞이거나 두 번 나오지 않게 합니다.
- 칸 선이 그려진 이미지 표는 선 위치로 행·열과 병합 칸을 만듭니다 (선 없는 열이 있거나 글자가 칸에 안 맞으면 예전 방법). 흰 표 바탕 위 연한 회색 워터마크 글자("oiltop" 등)와 자를 때 여백에 걸린 위·아래 블록 글자는 칸에 넣지 않습니다 (결과 JSON 의 `dropped_lines` 에는 남음).
- 높이 16px 미만의 작은 글자 블록은 위아래를 좁게 다시 잘라 2배로 키워 한 번 더 읽고, 더 많이 읽힌 쪽을 씁니다.
- 이미지·PDF 에서 머리말·꼬리말·쪽번호로 잡힌 블록은 .txt/.md 에서 뺍니다 (`MERGE_SKIP_PAGE_FURNITURE`, 화면에는 보임).
- 표 칸이 신뢰도 기준 미달이면 `[추출 실패]` 대신 `읽은 글자 (?)` 로 보여 줍니다 (`TABLE_SHOW_UNCERTAIN_TEXT=false` 로 끄면 예전처럼 실패 표시).
- 선 없는 표에서 표 구조 모델이 열을 하나 더 만들어 글자가 두 열에 번갈아 흩어지면, 칸 위치가 겹치고 같은 행에 동시에 글자가 없는 두 열을 하나로 합칩니다.
- 글자 검출이 놓친 칸(예: 반투명 배경 위 한 자리 숫자)은 그 열·행 범위만 잘라 인식을 한 번 더 돌리고, 기준 점수 이상일 때만 채웁니다.
- 언어 auto 에서는 한국어 모델이 한글을 기준 점수 이상으로 읽은 줄은 한국어 결과를 씁니다. 영어 모델은 "324원" 을 "324" 로 읽고도 점수를 더 높게 매기기 때문입니다.
- 레이아웃 모델이 블록을 하나도 못 찾은 페이지는 페이지 전체를 text 블록 하나로 처리합니다 (`layout_fallback: true`).
- 읽기 순서(XY-cut)는 일반적인 1단·2단 문서를 기준으로 합니다. 표·그림이 복잡하게 얽힌 잡지형 레이아웃은 순서가 틀릴 수 있습니다.
- **폴더 일괄 변환**
  - 폴더 고르기(`webkitdirectory`)는 Chrome·Edge·Firefox 에서 됩니다. 폴더를 끌어다 놓는 방식은 지원하지 않습니다 (버튼으로 고름).
  - 최대 개수(기본 2)는 화면에서만 막습니다. 서버는 파일을 한 개씩 받으므로 개수를 따로 검사하지 않습니다.
  - "동시에" 의 실제 동시 처리 수는 `WORKER_COUNT` 입니다. CPU 만 쓰는 PC 에서는 두 파일이 CPU 를 나눠 써서 전체 시간이 크게 줄지 않을 수 있고, 워커마다 메모리를 약 1.5GB 씁니다. 메모리가 부족한 PC 는 `WORKER_COUNT=1` 로 두고 순서대로 방식을 쓰세요.
  - 고르기 단계의 목록(체크한 파일)은 새로고침하면 사라집니다. 변환을 시작한 뒤에는 주소(`?batch=`)에 남아서 새로고침·뒤로 가기를 해도 결과 목록이 다시 보입니다.
- 처리 로직(`runner.run_document`)은 API 와 분리돼 있어, `worker.py` 만 Celery/RQ 로 바꾸면 작업 큐로 옮길 수 있습니다.

## 저사양 PC 추천 구성 실험 (wooju_test 브랜치, 2026-11-30)

기준 PC: CPU i5-6500 / GPU GTX 750(그래픽 메모리 1~2GB → 사용 불가, CPU 로 처리) / RAM 16GB, 파일당 30초 제한.
"지금 모델보다 무겁지 않은 것" 중에서 기본값 3개를 바꿨다. **아직 비교 문서로 측정하지 않은 실험값**이다.

| 설정 | 원래 값 | 실험 값 | 이유 |
|---|---|---|---|
| `TEXT_DET_MODEL` | PP-OCRv5_mobile_det (4.8MB) | PP-OCRv6_tiny_det (1.9MB) | 더 가볍고, 공식 정확도 표에서 v5 mobile 보다 높음 |
| `OCR_CONFIDENCE_AGG` | mean | min | mean 으로는 오타 있는 블록도 0.8 아래로 거의 안 떨어짐 (비교 문서 151블록 중 0개) |
| `OLLAMA_MODEL` | gemma4:e4b (6.6GB) | gemma4:e2b (4.6GB) | CPU 로 돌아 느리므로 같은 계열 작은 모델. AI OCR 때문에 이미지 지원 모델 유지 |

풀 받은 뒤 할 일
1. `backend/.env` 는 git 에 없어서 자동으로 안 바뀐다. `.env` 에 위 세 줄이 있으면 실험 값으로 고치거나 `.env.example` 을 다시 복사한다
2. `ollama pull gemma4:e2b` (맥은 `hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M`)
3. OCR 모델은 첫 실행 때 자동으로 내려받는다

비교 방법 (원래 값과 후보를 한 번에)
```
backend/.venv/bin/python eval/compare_ocr.py --docs "비교 문서 폴더" --configs eval/configs/저사양_OCR_후보.json
backend/.venv/bin/python eval/compare_llm.py --docs "비교 문서 폴더" --models gemma4:e2b gemma3:4b gemma4:e4b
```
확인할 것: 스캔 문서 CER, 실패 블록 수(min 으로 바꾸면 늘 수 있음), 문서별 최대 처리 시간(30초 이내인지는 저사양 PC 에서 직접)

