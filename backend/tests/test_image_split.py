"""
[1단계] 나란히 놓인 그림 여러 개가 그림 블록 하나로 잡히면 그림마다 블록으로 나누는지 (layout.split_side_by_side_images).
실제 사례: 'TR 심화 STORM-FIT 완전 정복.pdf' 13쪽 p13-b006 — 마름모 택 3개(GORE-TEX / INFINIUM / WINDSTOPPER)가
블록 하나로 잡혀 그림 속 글자가 "BY GUARANTEED COMFORT AND GORE-TEX ..." 처럼 섞여 읽혔다.
아래 좌표는 그 페이지(200 DPI)에서 옮겨 온 것이다.
"""
import numpy as np
import pymupdf

from app.pipeline.layout import sort_reading_order, split_side_by_side_images
from app.pipeline.preprocess import pdf_image_rects

TAGS_BBOX = [186.5, 802.2, 1198.6, 1135.5]  # 레이아웃 모델이 준 블록 하나
TAG_RECTS = [[186.5, 802.2, 519.8, 1135.5], [532.1, 802.2, 865.4, 1135.5], [865.4, 802.2, 1198.6, 1135.5]]


def _block(bbox, label="image"):
    return {"type": "image", "label": label, "score": 0.9, "bbox": bbox, "source": "text-layer"}


def _page_with_diamonds():
    """흰 페이지에 마름모 3개를 나란히 그린다 (가운데·오른쪽은 꼭짓점이 거의 닿는다)."""
    page = np.full((1500, 1400, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:1500, 0:1400]
    for x1, y1, x2, y2 in TAG_RECTS:
        cx, cy, r = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 - 6
        page[(np.abs(xx - cx) + np.abs(yy - cy)) <= r] = (30, 30, 30)
    return page


def test_pdf_images_side_by_side_become_one_block_each():
    page = np.full((1500, 1400, 3), 255, dtype=np.uint8)
    out = split_side_by_side_images([_block(TAGS_BBOX)], page, [TAG_RECTS[2], TAG_RECTS[0], TAG_RECTS[1]], 8)
    assert [b["bbox"] for b in out] == TAG_RECTS  # 왼쪽부터
    assert all(b["type"] == "image" and b["split_from"] == TAGS_BBOX for b in out)


def test_blank_columns_split_when_no_pdf_images():
    out = split_side_by_side_images([_block([170, 790, 1215, 1150])], _page_with_diamonds(), None, 8)
    assert len(out) == 3
    lefts = [b["bbox"][0] for b in sort_reading_order(out)]
    assert lefts == sorted(lefts)
    for b, r in zip(out, TAG_RECTS):  # 조각은 마름모에 맞게 줄어든다
        assert abs(b["bbox"][0] - r[0]) < 15 and abs(b["bbox"][2] - r[2]) < 15


def test_not_split_when_disabled_chart_or_one_picture():
    page = _page_with_diamonds()
    assert len(split_side_by_side_images([_block(TAGS_BBOX)], page, TAG_RECTS, 0)) == 1  # 설정 0 = 끔
    assert len(split_side_by_side_images([_block(TAGS_BBOX, "chart")], page, TAG_RECTS, 8)) == 1  # 차트는 그대로
    one = np.full((1500, 1400, 3), 255, dtype=np.uint8)
    one[810:1130, 200:1190] = (90, 120, 160)  # 그림 한 장
    one[900:930, 300:1000] = 255  # 그림 안의 흰 글자 띠 (세로로 끝까지 이어지지 않음)
    assert len(split_side_by_side_images([_block(TAGS_BBOX)], one, None, 8)) == 1
    # 블록의 일부만 PDF 그림이면(나머지는 글자 등) 나누지 않는다 — 빈 띠도 없으므로 그대로
    assert len(split_side_by_side_images([_block(TAGS_BBOX)], one, [[200, 810, 300, 900], [400, 810, 500, 900]], 8)) == 1


def test_pdf_image_rects(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=960, height=540)
    png = tmp_path / "t.png"
    pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0).save(png)
    for x in (67.1, 191.6, 311.5):
        page.insert_image(pymupdf.Rect(x, 288.8, x + 120, 408.8), filename=str(png))
    doc.save(tmp_path / "t.pdf")
    rects = pdf_image_rects(tmp_path / "t.pdf", 1, 200 / 72)
    assert sorted(r[0] for r in rects) == [186.4, 532.2, 865.3]


def test_image_noise_fragments_are_dropped():
    """p4-b002: 사진의 땋은 머리·후드 끈이 "- 1 S V 8" 로 읽혔다. 한 글자 조각과 신뢰도 낮은 조각은 그림 속 글자에서 뺀다."""
    from app.pipeline.processors.common import join_lines, sort_lines
    from app.pipeline.processors.image import filter_noise_lines

    rows = [("-", 0.91, 100), ("1", 0.95, 150), ("S", 0.88, 200), ("V", 0.62, 250), ("8", 0.97, 300),
            ("NIKE STORM-FIT SWIFT", 0.98, 600), ("흐릿", 0.4, 900)]
    lines = sort_lines([{"text": t, "confidence": c, "box": [x, 1000, x + 30, 1040]} for t, c, x in rows])
    kept, dropped = filter_noise_lines(lines, 2, 0.8)
    assert join_lines(kept) == "NIKE STORM-FIT SWIFT"
    assert [l["text"] for l in dropped] == ["-", "1", "S", "V", "8", "흐릿"]  # 버린 것도 남긴다
    # 차트는 막대 값 "1", "4" 같은 한 글자가 진짜 글자이므로 길이 기준을 쓰지 않는다
    kept, _ = filter_noise_lines(lines, 2, 0.8, keep_short=True)
    assert [l["text"] for l in kept] == ["1", "S", "8", "NIKE STORM-FIT SWIFT"]


def test_stray_stroke_after_hangul_is_removed():
    """표 머리칸 "피. 잉크. 우유" 가 "피I. 잉크.우유" 로 읽혔다: 한글 바로 뒤 세로 막대(I) 한 글자는 지운다."""
    from app.pipeline.processors.common import clean_line, clean_stray_strokes

    assert clean_stray_strokes("피I. 잉크.우유") == "피. 잉크.우유"
    assert clean_stray_strokes("우유l") == "우유"
    # 영문 낱말·한글 뒤 다른 영문은 그대로
    for text in ("IT 기기", "Wi-Fi 연결", "삼성IT", "버전 I.", "LG I 시리즈", "AI. 시대"):
        assert clean_stray_strokes(text) == text
    line = clean_line({"text": "피I. 잉크.우유", "confidence": 0.71})
    assert line["text"] == "피. 잉크.우유" and line["ocr_raw_text"] == "피I. 잉크.우유"
