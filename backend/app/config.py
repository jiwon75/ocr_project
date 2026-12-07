"""
[이 파일이 하는 일]
.env 파일에 적힌 설정 값을 읽어서 파이썬 객체(Settings)로 만들어 준다.

[왜 이렇게 나눴는지]
[규칙 4] 시간 제한, 파일 크기, 경로 같은 값을 코드 곳곳에 직접 쓰면
값을 바꿀 때마다 코드를 찾아다니며 고쳐야 하고, 실수로 한 곳을 빼먹기 쉽다.
그래서 모든 설정을 이 파일 한 곳에서 .env 로부터 읽고, 다른 코드는 settings.XXX 로만 꺼내 쓴다.

용어
- pydantic-settings: .env 파일이나 환경변수를 읽어서, 타입(int, float 등)까지 자동으로 바꿔 주는 라이브러리.
  예) .env 에 MAX_FILE_SIZE_MB=5 라고 쓰면 문자열 "5"가 아니라 숫자 5로 들어온다.
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend 폴더의 절대 경로.
# 서버를 어느 폴더에서 실행하든 ./data, ./storage 같은 상대 경로가 항상 backend 기준이 되도록 하기 위해 쓴다.
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """
    .env 의 값을 담는 설정 객체.
    아래 적힌 기본값은 .env 에 해당 항목이 없을 때만 쓰인다. 실제 값은 .env 에서 관리한다.
    (.env.example 에도 같은 항목이 모두 있어야 한다 → tests/test_rules.py 에서 검사)
    """

    # ---- 서버 ----
    APP_NAME: str = "Document OCR"
    # CORS: 다른 주소(예: 프론트 5173 포트)에서 온 브라우저 요청을 허용할지 정하는 규칙
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    # ---- 경로 ----
    STORAGE_DIR: Path = Path("./storage")  # 원본, 페이지 이미지, 블록 crop, 결과 JSON 저장 위치
    DB_PATH: Path = Path("./data/app.db")  # SQLite DB 파일
    LOG_DIR: Path = Path("./logs")  # 로그 파일 폴더

    # ---- 로그 ----
    LOG_LEVEL: str = "INFO"
    LOG_BACKUP_DAYS: int = 14  # 날짜별 로그 파일을 며칠치 보관할지

    # ---- 업로드 제한 ----
    MAX_FILE_SIZE_MB: int = 20  # 업로드 최대 크기(MB). frontend 의 VITE_MAX_FILE_SIZE_MB 와 같게 맞춘다
    MAX_PAGES: int = 50

    # ---- 처리 시간 / 워커 ----
    PROCESS_TIMEOUT_SEC: int = 200  # 파일 하나(1~3단계 전체)의 처리 시간 제한
    WORKER_COUNT: int = 1  # 동시에 처리할 파일 수. 워커마다 모델을 따로 불러오므로 메모리를 그만큼 더 쓴다
    WORKER_START_TIMEOUT_SEC: int = 600  # 워커가 모델을 불러오는 데 기다려 줄 최대 시간(첫 실행은 모델 다운로드 포함)

    # ---- OCR 판정 기준 ----
    # confidence(신뢰도): OCR 모델이 "이 글자가 맞을 확률"을 0~1 사이로 스스로 매긴 점수
    OCR_CONFIDENCE_THRESHOLD: float = 0.8  # [규칙 2] 이 값보다 낮으면 "추출 실패"
    # 블록 안 여러 줄의 점수를 합치는 방법 (평균/최솟값).
    # [저사양 PC 추천 구성 실험, 2026-11-30] mean → min. 비교 문서 151블록에서 mean 으로는 0.8 미만이 0개였다
    # (오타 12개쯤 있는 01 문서도 모두 0.8 이상). 가장 낮은 줄 점수를 쓰면 오타 있는 블록을 더 잘 잡는지 실험한다.
    # 실패(추출 실패) 블록이 늘 수 있으니 결과를 보고 되돌릴지 정한다
    OCR_CONFIDENCE_AGG: Literal["mean", "min"] = "min"
    TABLE_STRUCTURE_THRESHOLD: float = 0.5  # 표 구조 인식 점수가 이보다 낮으면 표 블록 실패
    # 표 칸의 신뢰도가 기준 미달일 때 [추출 실패: ...] 대신 읽은 글자 뒤에 (?) 를 붙여 보여 줄지 (예: "짧뽕 (?)")
    TABLE_SHOW_UNCERTAIN_TEXT: bool = True
    # 표 칸의 "추출 실패"(또는 (?) 표시) 기준. 표 칸은 글자가 짧고 머리칸에 꾸밈 글꼴이 많아 점수가 낮게 나온다
    # (실제 사례: 머리칸 "피. 잉크. 우유" 가 0.71 로 기준 0.8 에 걸려 "(?)" 가 붙었다). 다른 블록은 OCR_CONFIDENCE_THRESHOLD 를 쓴다
    TABLE_CELL_CONFIDENCE_THRESHOLD: float = 0.7
    # 레이아웃 모델이 나란히 놓인 그림 여러 개(예: 마름모 택 3개)를 그림 블록 하나로 묶었을 때 그림마다 블록으로 나눈다.
    # 디지털 PDF 는 PDF 에 들어 있는 그림 파일 위치로, 그 밖에는 그림 사이의 세로 빈 띠(이 픽셀 폭 이상)로 나눈다. 0 이면 나누지 않는다
    IMAGE_SPLIT_MIN_GAP_PX: int = 8
    # 위아래로 붙은 선 있는 표 여러 개를 레이아웃이 표 하나로 잡으면, 표 사이 빈 띠(위아래에 테두리 선이 있는 곳)에서 나눈다
    # (실제 사례: 오류 리스트 10행 모델 테스트5.pdf p8-b048 — 표 3개가 8행짜리 표 하나로 합쳐짐). false 면 예전처럼 나누지 않는다
    LAYOUT_SPLIT_STACKED_TABLES: bool = True
    # 그래프 여러 개를 모아 그린 그림(레이아웃 모델이 chart 하나로 잡은 블록)을 그래프마다 블록으로 나누고,
    # 막대그래프·원그래프 값을 표로 만든다 (app/pipeline/charts.py). 그래프가 2개 미만이면 나누지 않는다
    LAYOUT_SPLIT_CHARTS: bool = True
    # 그림 속 글자 잡음 거르기. 사진의 머리카락·끈 같은 무늬가 글자로 잘못 검출되면 "- 1 S V 8" 처럼 한 글자짜리 조각이 생긴다.
    # 글자(한글·영문·숫자)가 이 개수보다 적은 조각은 버린다 (차트 그림은 막대 값 "1", "4" 가 있으므로 예외). 0 이면 끔
    IMAGE_OCR_MIN_CHARS: int = 2
    # 신뢰도가 이보다 낮은 조각도 버린다. 0 이면 끔
    IMAGE_OCR_MIN_CONFIDENCE: float = 0.8
    # 그림 속 글자 중 한글 없는 숫자·영문 2글자 이하 조각("88")은 이 신뢰도 이상이어야 본문에 넣는다.
    # 못 미치면 지우지 않고 화면의 "신뢰도가 낮아 빠진 글자" 에 보여 준다 (그림 무늬가 숫자로 읽히는 일이 많아서: 운동화 → "88")
    IMAGE_OCR_SHORT_PIECE_CONFIDENCE: float = 0.9
    # 바탕이 어두운 그림(검정·남색 바탕에 밝은 글자, 보도자료 배너 등)은 색을 뒤집은 그림도 읽어 더 잘 읽힌 쪽을 쓴다.
    # OCR 이 "밝은 바탕에 어두운 글자" 에 맞춰져 있어, 굵은 꾸밈 글자("국민안전 플러스" 의 "플러스")가 조각나 버려졌다.
    # 바탕 판단: 그림 가장자리 3% 띠가 어둡고(밝기 80 미만, 80% 이상 어두움) 고른(흩어짐 30 미만) 단색일 때만.
    # 저장된 그림 160개 중 4개(배너)만 해당했다 (밝기 0~31 과 96 이상 사이가 비어 있음)
    IMAGE_OCR_INVERT_DARK: bool = True
    # 그림 블록(HWP 그림, PDF·PNG·JPG 의 그림 영역)도 글 블록처럼 잘 안 읽힌 글자를 다시 읽을지 (그래프는 빼고)
    #   - 글자가 하나도 안 읽혔거나 글자가 작으면(줄 높이 가운데값 < IMAGE_REREAD_SMALL_PX) 그림을 2배로 키워 다시 읽는다
    #   - 글자 같은 잉크가 있는데 검출이 안 된 가로 띠를 잘라 다시 읽는다
    #   - 바짝 붙은 한두 글자 조각("S" + "ling")을 합쳐 다시 읽는다
    # (실제 사례: 오류 리스트 — HWP 로고 "교육부" → "교육", "대체불가 대한민국"·"정책브리핑" 글자가 안 나옴)
    # 다시 읽는 만큼 그림이 많은 문서는 느려진다. false 면 예전처럼 한 번만 읽는다
    IMAGE_OCR_REREAD: bool = True
    IMAGE_REREAD_SMALL_PX: int = 32
    # 이보다 큰 그림(긴 변, 픽셀)은 키워 읽지 않는다 (2배로 키우면 너무 오래 걸린다)
    IMAGE_REREAD_MAX_SIDE: int = 1600
    # 레이아웃 블록 어디에도 속하지 않은 글자(예: 영상 자막)를 페이지 전체에서 다시 찾아 글자 블록으로 추가할지
    LAYOUT_SWEEP_UNCOVERED_TEXT: bool = True
    # 그렇게 찾은 글자 중 높이가 페이지 높이의 이 비율보다 작은 것은 버린다 (영상 플레이어의 재생 시간 같은 작은 화면 글자).
    # 표 모양으로 묶이는 글자는 이 기준과 상관없이 표 블록이 된다
    LAYOUT_SWEEP_MIN_HEIGHT_RATIO: float = 0.03

    # ---- 전처리 ----
    PDF_RENDER_DPI: int = 200  # PDF 페이지를 이미지로 바꿀 해상도. 높을수록 정확하지만 느려진다
    PDF_TEXT_LAYER_MIN_CHARS: int = 20  # 페이지에 이만큼 글자가 있으면 "디지털 원본 PDF"로 보고 OCR 대신 직접 추출
    CROP_PADDING_PX: int = 12  # 블록을 잘라낼 때 주변 여백. 너무 딱 맞게 자르면 글자 검출 모델이 가장자리 글자를 놓친다

    # ---- 모델 ----
    LAYOUT_MODEL: str = "PP-DocLayout_plus-L"
    LAYOUT_THRESHOLD: float = 0.5  # 레이아웃 검출 점수가 이보다 낮은 블록은 버린다
    # [저사양 PC 추천 구성 실험, 2026-11-30] PP-OCRv5_mobile_det(4.8MB) → PP-OCRv6_tiny_det(1.9MB).
    # 기준 PC: i5-6500 / GTX 750(사용 불가) / RAM 16GB, 파일당 30초 제한 → 지금보다 무겁지 않은 모델 중에서 고름.
    # 공식 정확도 표에서 v5 mobile 보다 높다(평균 72.1 → 73.8). 비교 문서로는 아직 측정 전.
    # (맥 측정: v6 medium 이 스캔 CER 14.28% → 12.47% 로 가장 좋았지만 59MB 로 무겁고 맥에서도 최대 28.5초)
    TEXT_DET_MODEL: str = "PP-OCRv6_tiny_det"
    # 글자 검출 상자 설정. 기본값(0.6 / 1.5)은 반투명 배경 위 한 자리 숫자("1", "4")를 놓치거나
    # "6" 의 윗부분을 잘라 "b" 로 읽히게 했다. 낮은 box_thresh 로 흐린 글자도 잡고, unclip 을 키워 상자에 여유를 준다
    TEXT_DET_BOX_THRESH: float = 0.3
    TEXT_DET_UNCLIP_RATIO: float = 2.0
    TEXT_REC_MODEL_KO: str = "korean_PP-OCRv5_mobile_rec"
    TEXT_REC_MODEL_EN: str = "en_PP-OCRv5_mobile_rec"
    TABLE_MODEL: str = "SLANet_plus"
    DOC_ORIENTATION_MODEL: str = "PP-LCNet_x1_0_doc_ori"
    PADDLE_DISABLE_MODEL_SOURCE_CHECK: bool = True  # 시작할 때마다 모델 서버 연결을 확인하는 단계를 건너뛰어 시작을 빠르게 한다
    PADDLE_DEVICE: str = "cpu"
    PADDLE_ENGINE: Literal["paddle_static", "paddle", "paddle_dynamic"] = "paddle_static"
    PADDLE_CPU_THREADS: int = 1
    PADDLE_ENABLE_MKLDNN: bool = False

    # ---- 결과 합치기 ----
    MERGE_PAGE_SEPARATOR: bool = True  # DB 에 저장하는 .txt 에 페이지 구분선을 넣을지 (기본값)
    # 레이아웃 모델이 머리말·꼬리말·쪽번호로 잡은 블록(이미지·PDF)을 .txt/.md 결과에서 뺄지. 화면에는 그대로 보인다
    MERGE_SKIP_PAGE_FURNITURE: bool = True

    # ---- 청킹 (추출 텍스트를 검색·RAG 용 조각으로 나눠 저장) — app/pipeline/chunking.py ----
    # 청크 하나의 최대 글자 수. 너무 작으면 문맥이 끊기고, 너무 크면 한 청크에 여러 주제가 섞여 검색이 부정확해진다
    CHUNK_SIZE_CHARS: int = 1000
    # 앞 청크 끝부분을 다음 청크 앞에 겹쳐 넣는 글자 수 (보통 크기의 10~20%). 0 이면 겹치지 않는다. CHUNK_SIZE_CHARS 보다 작아야 한다
    CHUNK_OVERLAP_CHARS: int = 150

    # ---- LLM 도우미 (Ollama: 내 PC 에서 돌리는 LLM 서버) — 요약·오타 교정 제안 ----
    # 꺼 두거나 Ollama 가 안 켜져 있어도 OCR 은 그대로 동작한다. 화면의 요약/교정 버튼만 쓸 수 없다고 안내된다
    LLM_ENABLED: bool = True
    OLLAMA_URL: str = "http://localhost:11434"
    # [저사양 PC 추천 구성 실험, 2026-11-30] gemma4:e4b(6.6GB) → gemma4:e2b(4.6GB).
    # 저사양 PC(GPU 사용 불가)에서는 CPU 로 돌아 느리므로 같은 계열의 작은 모델로 바꿔 본다.
    # AI OCR(블록 이미지 다시 읽기)을 쓰려면 이미지(vision) 지원 모델이어야 한다 → gemma 계열 유지.
    # 아직 측정 전. 느리거나 품질이 부족하면 gemma3:4b(3.4GB) 또는 원래 값 gemma4:e4b 로 바꿔 비교
    # (이전 메모: RTX 2060 6GB PC 에서는 gemma4:e4b 가 한국어 품질·속도가 가장 나았음)
    # 맥에서는 Ollama 기본 gemma4 가 JSON 모드를 지원하지 않아 교정이 실패한다 → 맥은 .env 에 GGUF 버전을 적는다
    # (예: hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M)
    OLLAMA_MODEL: str = "qwen3.5:4b"
    # AI OCR(블록 이미지 다시 읽기)에만 쓸 비전 모델. 비워 두면 OLLAMA_MODEL 을 같이 쓴다 (지금까지와 같은 동작).
    # 요약·교정은 글 잘 쓰는 모델(OLLAMA_MODEL), 이미지 읽기는 이미지 전용으로 학습된 모델(예: qwen3-vl:4b)로 나눠 보기 위한 설정.
    # 저사양 PC 에서는 두 모델을 번갈아 쓸 때마다 메모리에 다시 올리느라 1~3분 걸릴 수 있다
    OLLAMA_VISION_MODEL: str = "gemma4:e2b"
    # AI OCR 에서 디지털 PDF 텍스트 레이어 블록(source=text-layer)을 빼고 보낼지.
    # 이 블록은 PDF 안의 글자를 그대로 꺼낸 것이라 이미 정확하다. 비교 문서 측정(2026-11-29)에서
    # AI 가 다시 읽으면 디지털 PDF 오류율이 0% → 0.6~1% 로 오히려 늘었고, 블록마다 약 4초씩 시간만 든다.
    # 디지털 PDF 안의 그림 블록은 원래 OCR 로 읽으므로 계속 보낸다. 요약은 화면의 최종 글자를 읽으므로 영향 없음
    AI_OCR_SKIP_TEXT_LAYER: bool = True
    # AI OCR 로 보내는 블록 이미지의 긴 변 최대 픽셀. 더 크면 비율을 유지해 줄여서 보낸다.
    # qwen 계열 비전 모델은 이미지가 클수록 토큰을 많이 쓴다 (대략 28×28 픽셀당 1토큰).
    # 사진 전체 같은 큰 블록은 이미지 하나만으로 수천 토큰이 되어 "exceeds the available context size" 오류가 났다
    # (2026-11-30, qwen3-vl:4b). gemma 는 이미지 크기와 상관없이 토큰 수가 거의 같아 영향이 작다. 0 이면 줄이지 않음
    AI_OCR_MAX_IMAGE_SIDE: int = 1600
    # 작은 글자 블록을 AI에 보내기 전에 키울 기준과 목표 크기. 0 으로 두면 확대하지 않는다.
    AI_OCR_UPSCALE_BELOW: int = 1000
    AI_OCR_UPSCALE_TARGET_SIDE: int = 1200
    # AI OCR 요청 하나가 쓸 수 있는 최대 토큰 수(컨텍스트). Ollama 기본값은 4096 이라 큰 이미지 + 긴 답이 넘칠 수 있다.
    # 늘리면 메모리를 조금 더 쓴다 (4B 모델 기준 8192 면 수백 MB 정도 더). 요약·교정 요청에는 적용하지 않는다
    AI_OCR_NUM_CTX: int = 8192
    # AI OCR 전처리: 글자가 많은 그림 블록(인포그래픽 등)을 칸·카드 조각으로 나눠 조각마다 보내고 결과를 순서대로 이어 붙인다.
    # 그림 전체를 한 번에 보내면 작은 글씨가 뭉개지고 긴 답을 쓰다 중간을 빼먹었다 (보도자료 인포그래픽, 줄 81개).
    # 조각 하나의 PaddleOCR 줄 수가 AI_OCR_SPLIT_MAX_LINES 이하가 될 때까지 나눈다. 조각마다 모델을 한 번 부르므로 느려진다
    AI_OCR_SPLIT_IMAGES: bool = True
    AI_OCR_SPLIT_MAX_LINES: int = 12
    # 요청 하나를 기다려 줄 최대 시간(초). 첫 요청은 모델을 GPU/메모리에 올리느라 1~3분 걸릴 수 있다
    OLLAMA_TIMEOUT_SEC: int = 500
    # 긴 문서는 이 글자 수 단위로 나눠 LLM 에 보낸다 (한 번에 너무 많이 보내면 느려지고 뒷부분을 놓친다)
    LLM_CHUNK_CHARS: int = 2500
    # 교정 제안 안전장치: 틀린 부분과 고친 글자가 (자모 단위로) 이 비율 이상 닮아야 제안으로 받아 준다.
    # LLM 이 비슷하게 생긴 글자가 아니라 아예 다른 단어로 바꾸는 것(예: 짬뽕 → 떡볶이)을 막는다
    LLM_CORRECTION_MIN_SIMILARITY: float = 0.6

    # env_file: 읽을 .env 위치. extra="ignore": .env 에 모르는 항목이 있어도 오류 내지 않음
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    @field_validator("STORAGE_DIR", "DB_PATH", "LOG_DIR")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        """상대 경로를 backend 폴더 기준 절대 경로로 바꾼다. 실행 위치에 따라 경로가 달라지는 사고를 막기 위해서다."""
        value = Path(value)
        return value if value.is_absolute() else (BASE_DIR / value).resolve()

    @model_validator(mode="after")
    def _check_chunk_settings(self):
        """청크 설정이 말이 되는지 서버 시작 때 확인한다 (잘못되면 문서마다 실패하는 대신 바로 알 수 있게)."""
        if self.CHUNK_SIZE_CHARS < 1:
            raise ValueError("CHUNK_SIZE_CHARS 는 1 이상이어야 합니다.")
        if not 0 <= self.CHUNK_OVERLAP_CHARS < self.CHUNK_SIZE_CHARS:
            raise ValueError("CHUNK_OVERLAP_CHARS 는 0 이상, CHUNK_SIZE_CHARS 보다 작아야 합니다.")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """
    설정 객체를 돌려준다.
    lru_cache 로 한 번만 만들고 재사용한다. 매번 .env 파일을 다시 읽을 필요가 없기 때문.
    (테스트에서는 get_settings 대신 Settings(...) 를 직접 만들어 원하는 값으로 바꿔 쓴다)
    """
    return Settings()
