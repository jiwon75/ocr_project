"""기운 사진 속 글줄 — 기운 방향으로 행을 나눠 줄바꿈이 원래 줄대로 나오는지 (processors/common.py)"""
import math

import numpy as np

from app.pipeline.processors.common import _rotated_box, join_lines, rotate_crop, sort_tilted_lines, text_angle


def _poly(cx, cy, length, height, deg):
    """가운데 (cx, cy), 길이·높이, deg 만큼 기운 사각형 (시계 방향: 왼위, 오른위, 오른아래, 왼아래)."""
    t = math.radians(deg)
    ux, uy = math.cos(t), math.sin(t)  # 글줄 방향
    vx, vy = -math.sin(t), math.cos(t)  # 글줄 아래 방향
    hl, hh = length / 2, height / 2
    return [[cx - ux * hl - vx * hh, cy - uy * hl - vy * hh], [cx + ux * hl - vx * hh, cy + uy * hl - vy * hh],
            [cx + ux * hl + vx * hh, cy + uy * hl + vy * hh], [cx - ux * hl + vx * hh, cy - uy * hl + vy * hh]]


def test_tilted_lines_are_split_into_their_own_rows():
    deg = 37.0
    t = math.radians(deg)
    lines = []
    # 기운 줄 3개, 줄마다 조각 2개 (줄 사이 간격 60, 글자 높이 30). 수평 상자로는 세 줄이 세로로 크게 겹친다
    for r, words in enumerate([("첫째", "줄"), ("둘째", "줄"), ("셋째", "줄")]):
        base_x, base_y = 300 - 60 * math.sin(t) * r, 200 + 60 * math.cos(t) * r
        for k, word in enumerate(words):
            along = -60 + 160 * k
            poly = _poly(base_x + along * math.cos(t), base_y + along * math.sin(t), 140 if k == 0 else 60, 30, deg)
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            lines.append({"text": word, "confidence": 0.99, "box": [min(xs), min(ys), max(xs), max(ys)], "poly": poly})
    polys = [l["poly"] for l in lines]
    angle = text_angle(polys)
    assert abs(angle - deg) < 1
    for l in lines:
        l["_rot_box"] = _rotated_box(l["poly"], angle)
    out = sort_tilted_lines(list(reversed(lines)))
    assert join_lines(out) == "첫째 줄\n둘째 줄\n셋째 줄"
    assert all("_rot_box" not in l for l in out)


def test_level_text_has_no_angle():
    polys = [_poly(100, 50 + 40 * i, 200, 30, 0) for i in range(3)]
    assert text_angle(polys) == 0.0


def test_rotate_crop_makes_tilted_line_level():
    img = np.zeros((200, 200, 3), np.uint8)
    out = rotate_crop(img, _poly(100, 100, 120, 30, 30))
    assert out.shape[1] > out.shape[0]  # 바로 세운 줄은 가로로 길다
