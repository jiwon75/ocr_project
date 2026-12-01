"""페이지 방향 보정: 모델이 돌리라고 해도 돌린 쪽이 실제로 더 잘 읽힐 때만 돌린다 (engines.rotation_reads_better)"""
import numpy as np

from app.pipeline.engines import rotation_reads_better


class Engines:
    """왼쪽 위 픽셀이 255 인 이미지를 '바로 선' 이미지로 친다."""

    def detect_text(self, image):
        return [[0, 0, 40, 10], [0, 20, 30, 30]]

    def recognize(self, images, language):
        return [{"text": "연령대별", "confidence": 0.98 if im[0, 0, 0] == 255 else 0.4} for im in images]


def _pair():
    upright = np.zeros((40, 60, 3), dtype=np.uint8)
    upright[0, 0, 0] = 255
    return upright, np.ascontiguousarray(np.rot90(upright, 2))


def test_upright_chart_is_not_flipped():
    upright, flipped = _pair()
    assert rotation_reads_better(Engines(), upright, flipped) is False


def test_really_upside_down_page_is_turned():
    upright, flipped = _pair()
    assert rotation_reads_better(Engines(), flipped, upright) is True


def test_no_text_follows_the_model():
    class Blank(Engines):
        def detect_text(self, image):
            return []

    upright, flipped = _pair()
    assert rotation_reads_better(Blank(), upright, flipped) is True
