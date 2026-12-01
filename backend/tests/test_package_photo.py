"""
라면 스틱 포장지 두 개를 나란히 찍은 사진 (실제 사례)
  - 맨 위·맨 아래 글씨가 스틱마다 따로 블록이 되는지 (layout._split_at_columns)
  - 세로로 인쇄된 표시사항 줄이 아이콘으로 빠지지 않고, 모델이 일부만 잡은 표시사항 블록에 합쳐지는지 (_extend_neighbor_block)
  - 로고 속 90° 돌아간 글자를 돌려 읽는지 (processors/common.read_either_way)
"""
from types import SimpleNamespace

import numpy as np

from app.pipeline.layout import uncovered_text_blocks
from app.pipeline.processors.common import read_either_way

# 모델이 찾은 블록: 스틱마다 로고·세로 제목·표시사항 (왼쪽 표시사항은 다섯 줄 중 왼쪽 세 줄만 잡힘)
BLOCKS = [
    {"type": "image", "label": "image", "bbox": [572.0, 810.0, 848.0, 1073.0]},
    {"type": "image", "label": "image", "bbox": [981.0, 811.0, 1260.0, 1076.0]},
    {"type": "title", "label": "doc_title", "bbox": [639.0, 1080.0, 796.0, 2432.0]},
    {"type": "title", "label": "doc_title", "bbox": [1051.0, 1079.0, 1239.0, 2417.0]},
    {"type": "text", "label": "text", "bbox": [603.0, 2461.0, 761.0, 3184.0]},
    {"type": "text", "label": "text", "bbox": [1050.0, 2437.0, 1320.0, 3166.0]},
]
DETECTED = [
    # 맨 위: 큰 글자 "더" 두 개, 두 스틱에 걸친 "2.5 길어진" 상자, "롱~스틱" 두 개 (글자 사이 틈 85px < 글자 높이)
    [560, 520, 700, 790], [960, 520, 1100, 790], [815, 530, 1290, 650],  # "더" 는 140×270
    [557, 680, 870, 826], [955, 680, 1272, 826],
    # 왼쪽 표시사항: 모델 블록 안 세 줄 + 빠진 두 줄(세로 글줄)
    [605, 2467, 675, 2770], [650, 2470, 730, 3200], [690, 2470, 760, 3180],
    [768, 2470, 822, 3150], [826, 2470, 880, 3170],
    # 오른쪽 표시사항 (모델 블록이 다섯 줄을 다 잡음)
    [1060, 2440, 1110, 3150], [1120, 2440, 1170, 3150], [1180, 2440, 1230, 3150], [1240, 2440, 1300, 3150],
    # 맨 아래 거꾸로 된 "롱~스틱" 두 개
    [560, 3200, 900, 3400], [990, 3200, 1330, 3400],
]


class Engines:
    def detect_text(self, crop):
        return [list(map(float, b)) for b in DETECTED] if crop.shape[0] == 4000 else []

    def recognize(self, images, language):
        # 눕히지 않은 세로 글줄은 엉뚱한 한 글자로 읽힌다 (예전엔 이 때문에 아이콘으로 빠졌다)
        def rec(text, conf):
            return {"text": text, "confidence": conf, "candidates": {"ko": {"text": text, "confidence": conf}}}

        # 큰 글자 "더" 는 "C" 로 읽힌다 (예전엔 아이콘으로 빠졌다)
        return [rec("롱~스틱", 0.95) if im.shape[1] > 1.5 * im.shape[0] else rec("C", 0.57) if im.shape[0] == 270
                else rec("I", 0.3) for im in images]


def test_package_photo_blocks():
    page = np.zeros((4000, 1848, 3), dtype=np.uint8)
    blocks = [dict(b) for b in BLOCKS]
    found = uncovered_text_blocks(Engines(), page, blocks, "ocr", 0.03)
    boxes = sorted(b["bbox"] for b in found)
    # 맨 위는 스틱마다 "더 2.5 길어진 / 롱~스틱" 한 블록씩. 두 스틱에 걸친 "2.5 길어진" 상자는 단 사이 틈(914.5)에서 잘려 양쪽에 들어간다
    assert boxes == [[557.0, 520.0, 914.5, 826.0], [560.0, 3200.0, 900.0, 3400.0],
                     [914.5, 520.0, 1290.0, 826.0], [990.0, 3200.0, 1330.0, 3400.0]]
    # 빠졌던 두 줄은 왼쪽 표시사항 블록을 넓혀 합쳐진다 (아래쪽 가로 글씨와는 합치지 않는다)
    assert blocks[4]["bbox"] == [603.0, 2461.0, 880.0, 3184.0]


def test_logo_text_rotated_90_is_read():
    seen = []

    class E:
        def recognize(self, images, language):
            out = []
            for im in images:
                seen.append(im[0, -1, 0])
                # 오른쪽 위 픽셀이 255 이면 바로 선 글자로 친다 (원본은 왼쪽 위가 255 → 시계 반대로 90° 돌려야 바로 선다)
                out.append({"text": "오뚜기", "confidence": 0.9} if im[0, -1, 0] == 255 else {"text": "E", "confidence": 0.44})
            return out

    img = np.zeros((160, 170, 3), dtype=np.uint8)
    img[-1, -1, 0] = 255  # 오른쪽 아래 픽셀: 90° 돌리면(시계 반대) 오른쪽 위로 온다
    ctx = SimpleNamespace(engines=E(), language="auto", settings=SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8))
    recs = read_either_way(ctx, [img])
    assert recs[0]["text"] == "오뚜기"
    assert recs[0].get("rotated") in (90, 270) or recs[0].get("flipped")


def test_vertical_piece_and_lower_text_are_not_nested():
    """표시사항 안 세로 조각은 표시사항 블록에 합쳐지고, 그 아래 가로 글씨는 합쳐지지 않고 따로 블록이 된다 (블록 안 블록 없음)."""
    from app.pipeline.layout import detect_page_blocks

    class E(Engines):
        def detect_layout(self, page):
            return [{"label": b["label"], "score": 0.9, "bbox": b["bbox"]} for b in BLOCKS]

    page = np.zeros((4000, 1848, 3), dtype=np.uint8)
    out = detect_page_blocks(E(), page, {"page": 1, "text_layer": False}, sweep_uncovered=True, sweep_min_height_ratio=0.03)
    boxes = [b["bbox"] for b in out]
    assert [603.0, 2461.0, 880.0, 3184.0] in boxes  # 표시사항 상자
    assert [560.0, 3200.0, 900.0, 3400.0] in boxes  # 그 아래 거꾸로 된 "롱~스틱"
    for a in boxes:
        for b in boxes:
            if a is not b:
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                assert not (iw > 0 and ih > 0 and iw * ih >= 0.8 * (a[2] - a[0]) * (a[3] - a[1])), (a, b)
