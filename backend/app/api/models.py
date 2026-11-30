"""
GET /api/models — 지금 서버가 쓰는 모델 이름을 알려 준다 (화면의 "모델 정보" 카드용).
.env 와 config.py 기본값이 합쳐진 "실제로 적용된 값"을 보여 주기 위해서다.
(.env 에 예전 값이 남아 있으면 config.py 기본값과 다를 수 있어서, 파일만 보고는 헷갈리기 쉽다)
비밀 값은 없다. 모델 이름과 판정 기준만 돌려준다.
"""
from fastapi import APIRouter, Request

from app.assist import ollama

router = APIRouter()


@router.get("/models")
def models(request: Request):
    s = request.app.state.settings
    llm = ollama.status(s)  # Ollama 가 꺼져 있어도 오류 없이 상태만 돌려준다
    return {
        "ocr": [
            {"role": "레이아웃 (블록 나누기)", "key": "LAYOUT_MODEL", "model": s.LAYOUT_MODEL},
            {"role": "글자 줄 찾기", "key": "TEXT_DET_MODEL", "model": s.TEXT_DET_MODEL},
            {"role": "한국어 읽기", "key": "TEXT_REC_MODEL_KO", "model": s.TEXT_REC_MODEL_KO},
            {"role": "영어 읽기", "key": "TEXT_REC_MODEL_EN", "model": s.TEXT_REC_MODEL_EN},
            {"role": "표 구조", "key": "TABLE_MODEL", "model": s.TABLE_MODEL},
        ],
        "judge": {
            "confidence_threshold": s.OCR_CONFIDENCE_THRESHOLD,
            "confidence_agg": s.OCR_CONFIDENCE_AGG,
        },
        "llm": {
            "enabled": llm["enabled"],
            "reachable": llm["reachable"],
            "items": [
                {"role": "요약·교정", "key": "OLLAMA_MODEL", "model": llm["model"],
                 "available": llm["model_available"]},
                {"role": "AI OCR (이미지)", "key": "OLLAMA_VISION_MODEL", "model": llm["vision_model"],
                 "available": llm["vision_model_available"],
                 "shared": llm["vision_model"] == llm["model"]},
            ],
            "message": llm["message"],
        },
    }
