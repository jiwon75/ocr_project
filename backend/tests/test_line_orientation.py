"""
블록마다·줄마다 방향 판단 (processors/common.ocr_lines, read_either_way, aggregate_confidence)
실제 사례: 라면 포장지 사진 — 세로 제목, 거꾸로 인쇄된 글, 표시사항 사이의 "°" 조각 때문에 블록들이 실패했다.
"""
from types import SimpleNamespace

import numpy as np

from app.pipeline.processors.common import aggregate_confidence, join_lines, ocr_lines


def _ctx(engines):
    return SimpleNamespace(engines=engines, language="auto", settings=SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8))


def test_single_vertical_line_is_read_upright():
    """블록에 세로 줄이 하나뿐이어도 그 줄을 눕혀 읽는다."""
    seen = []

    class Engines:
        def detect_text_polys(self, crop):
            return [[[10, 5], [150, 5], [150, 1350], [10, 1350]]]  # 폭 140, 높이 1345 세로 줄

        def recognize(self, images, language):
            seen.extend(im.shape[:2] for im in images)
            return [{"text": "더 맛있게 매워진! 진라면 매운맛", "confidence": 0.95} if im.shape[1] > im.shape[0]
                    else {"text": "2", "confidence": 0.31} for im in images]

    lines = ocr_lines(_ctx(Engines()), np.zeros((1377, 181, 3), dtype=np.uint8))
    assert join_lines(lines) == "더 맛있게 매워진! 진라면 매운맛"
    assert seen[0][1] > seen[0][0]  # 가로로 눕힌 이미지로 읽었다


def test_upside_down_line_is_read_flipped():
    """잘 안 읽힌 줄은 180° 뒤집어 한 번 더 읽고, 더 자신 있는 쪽을 쓴다. 잘 읽힌 줄은 다시 읽지 않는다."""
    calls = []

    class Engines:
        def detect_text(self, crop):
            return [[0, 0, 300, 40], [0, 60, 300, 100]]

        def recognize(self, images, language):
            calls.append(len(images))
            out = []
            for im in images:
                upright = im[0, 0, 0] == 255  # 줄 이미지 왼쪽 위가 흰색이면 바로 선 글자
                top_line = im[-1, -1, 1] == 7
                if top_line:
                    out.append({"text": "롱~스틱", "confidence": 0.97})
                else:
                    out.append({"text": "더 2.5 길어진", "confidence": 0.93} if upright else {"text": "Cl", "confidence": 0.6})
            return out

    crop = np.zeros((100, 300, 3), dtype=np.uint8)
    crop[:40, :, 1] = 7  # 위 줄 표시
    crop[99, 299, 0] = 255  # 아래 줄은 거꾸로: 뒤집으면 왼쪽 위가 흰색
    lines = ocr_lines(_ctx(Engines()), crop)
    assert join_lines(lines) == "롱~스틱\n더 2.5 길어진"
    assert lines[1]["flipped"] is True
    assert calls == [2, 1]


def test_symbol_piece_does_not_fail_the_block():
    lines = [
        {"text": "·업체명:주식회사이푸드", "confidence": 0.97},
        {"text": "°", "confidence": 0.27},
        {"text": "02)404-3456", "confidence": 1.0},
    ]
    assert aggregate_confidence(lines, "min") == 0.97
    # 숫자가 든 조각은 값일 수 있어 그대로 센다
    assert aggregate_confidence(lines + [{"text": "12", "confidence": 0.4}], "min") == 0.4
    # 조각뿐이면 그 점수를 쓴다
    assert aggregate_confidence([{"text": "°", "confidence": 0.27}], "min") == 0.27


def test_flipped_read_with_no_letters_is_not_used():
    """뒤집어 읽은 결과가 기호 하나("(")뿐이면 점수가 더 높아도 원래 읽은 글자를 쓴다 (팩스 발주서 '유각볼트(아연도금)' 사례)."""

    class Engines:
        def detect_text(self, crop):
            return [[0, 0, 300, 40]]

        def recognize(self, images, language):
            return [{"text": "유각볼트(아연도금)", "confidence": 0.67} if im[0, 0, 0] == 255
                    else {"text": "(", "confidence": 0.81} for im in images]

    crop = np.zeros((40, 300, 3), dtype=np.uint8)
    crop[0, 0, 0] = 255  # 바로 선 줄: 왼쪽 위가 흰색
    lines = ocr_lines(_ctx(Engines()), crop)
    assert join_lines(lines) == "유각볼트(아연도금)"
    assert not lines[0].get("flipped")
