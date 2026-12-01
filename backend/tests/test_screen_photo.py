"""
화면을 찍은 사진: 그림 블록 하나로 잡힌 사진을 글 덩어리마다 text 블록으로 나누는지 (layout.split_screen_photos)
실제 사례(음악 앱 화면 사진)의 줄 배치를 본떠, 원근 때문에 아래로 갈수록 더 기운 글줄을 만든다.
"""
import numpy as np

from app.pipeline.layout import detect_page_blocks, sort_reading_order, split_screen_photos


def _poly(x1, y1, x2, h, deg):
    """왼쪽 위 (x1, y1) 에서 deg 도 기울어 x2 까지 가는 높이 h 짜리 글줄 사각형."""
    dy = (x2 - x1) * np.tan(np.radians(deg))
    return [[x1, y1], [x2, y1 + dy], [x2, y1 + dy + h], [x1, y1 + h]]


# (글자, 사각형, 인식 점수)
LINES = [
    ("재생 중인 트랙 출처", _poly(1310, 1140, 1800, 70, 1), 0.95),
    ("playlist 노을에 물든 그루브", _poly(1300, 1215, 2900, 80, 1), 0.93),
    ("TAMIA - OFFICIALLY MISSING YOU", _poly(1520, 1450, 3200, 75, 1.5), 0.9),
    ("AHDtune · 조회수 2.6만회", _poly(1515, 1535, 2080, 60, 1.5), 0.92),
    ("How'd You Do It", _poly(1505, 1690, 1940, 75, 2), 0.95),
    ("Will Cullen · 조회수 101만회", _poly(1500, 1772, 2130, 65, 2), 0.93),
    ("Einl", _poly(1310, 1935, 1450, 100, 0), 0.82),  # 곡 썸네일
    ("[SUBTHAI] NOVAKANE feat Cindercella", _poly(1500, 1925, 3330, 80, 2.5), 0.85),
    ("etolies · 조회수 135만회", _poly(1495, 2020, 2035, 65, 2.5), 0.9),
    ("자동재생", _poly(1250, 2280, 1455, 75, 3), 0.97),
    ("유사한 콘텐츠를 추가해 끝없이 감상하세요.", _poly(1240, 2370, 2055, 70, 3), 0.9),
    ("전체", _poly(1270, 2540, 1410, 75, 5), 0.97),
    ("친숙한 곡", _poly(1505, 2550, 1800, 75, 5), 0.96),
    ("인기", _poly(1910, 2585, 2045, 75, 5), 0.97),
    ("처음 듣는 곡", _poly(2155, 2600, 2575, 75, 5), 0.95),
    ("Jesse Gold - Airport Song (Visualizer)", _poly(1460, 2770, 2570, 80, 7), 0.86),
    ("Gold · 조회수 60만회", _poly(1640, 2880, 2125, 65, 7), 0.9),
]
BLOB = [[0, 140], [1750, 140], [1750, 2290], [0, 2290]]  # 사진 속 물체를 글자로 잡은 큰 상자
PAGE = (3434, 3600)


def _box(q):
    return [min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)]


class PhotoEngines:
    def __init__(self):
        self.polys = [q for _, q, _ in LINES] + [BLOB]

    def detect_layout(self, page):
        return [{"label": "image", "score": 0.6, "bbox": [0.0, 13.0, 3597.0, 3416.0]}]

    def detect_text_polys(self, crop):
        return self.polys if crop.shape[:2] == PAGE else []

    def detect_text(self, crop):
        return [_box(q) for q in self.polys] if crop.shape[:2] == PAGE else []

    def recognize(self, images, language):
        out = []
        for im in images:
            # 잘라 낸 크기로 어느 줄인지 찾는다
            best = min(LINES + [("4", BLOB, 0.59)],
                       key=lambda l: abs((_box(l[1])[3] - _box(l[1])[1]) - im.shape[0]) + abs((_box(l[1])[2] - _box(l[1])[0]) - im.shape[1]))
            text, conf = best[0], best[2]
            out.append({"text": text, "confidence": conf, "lang": "ko",
                        "candidates": {"ko": {"text": text, "confidence": conf}, "en": {"text": text, "confidence": conf}}})
        return out


def _texts(block):
    return [t for t, q, _ in LINES if (lambda b: block["bbox"][0] <= (b[0] + b[2]) / 2 <= block["bbox"][2]
                                       and block["bbox"][1] <= (b[1] + b[3]) / 2 <= block["bbox"][3])(_box(q))]


def test_screen_photo_is_split_into_text_groups():
    page = np.zeros(PAGE + (3,), dtype=np.uint8)
    blocks = [{"type": "image", "label": "image", "score": 0.6, "bbox": [0.0, 13.0, 3597.0, 3416.0], "source": "ocr"}]
    out = sort_reading_order(split_screen_photos(PhotoEngines(), page, blocks))
    assert all(b["type"] == "text" for b in out)  # 사진 블록은 빠지고 글 블록만
    assert [_texts(b) for b in out] == [
        ["재생 중인 트랙 출처", "playlist 노을에 물든 그루브"],
        ["TAMIA - OFFICIALLY MISSING YOU", "AHDtune · 조회수 2.6만회"],
        ["How'd You Do It", "Will Cullen · 조회수 101만회"],
        ["[SUBTHAI] NOVAKANE feat Cindercella", "etolies · 조회수 135만회"],  # 썸네일 "Einl" 은 빠진다
        ["자동재생", "유사한 콘텐츠를 추가해 끝없이 감상하세요."],
        ["전체"], ["친숙한 곡"], ["인기"], ["처음 듣는 곡"],  # 탭은 하나씩
        ["Jesse Gold - Airport Song (Visualizer)", "Gold · 조회수 60만회"],
    ]


def test_screen_photo_split_is_not_swept_again():
    """1단계 전체: 나눈 뒤 '블록 밖 글자 찾기' 가 일부러 뺀 썸네일·큰 상자를 다시 블록으로 만들지 않는다."""
    page = np.zeros(PAGE + (3,), dtype=np.uint8)
    out = detect_page_blocks(PhotoEngines(), page, {"page": 1, "text_layer": False}, sweep_uncovered=True,
                             sweep_min_height_ratio=0.03)
    assert len(out) == 10
    assert all(b["label"] == "photo_text" for b in out)


def test_small_image_with_text_is_left_alone():
    """페이지 일부만 차지하는 그림은 그대로 둔다 (그림 속 글자로 남는다)."""
    page = np.zeros(PAGE + (3,), dtype=np.uint8)
    blocks = [{"type": "image", "label": "image", "score": 0.6, "bbox": [1200.0, 1100.0, 3400.0, 2200.0], "source": "ocr"}]
    assert split_screen_photos(PhotoEngines(), page, blocks) == blocks
