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
    from app.pipeline.processors.common import filter_noise_lines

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


def _tilted_poly(cx, cy, deg, length=200, thick=20, start=0):
    """가운데 (cx, cy), 기울기 deg 인 글자 줄 꼭짓점 4개. start: 검출 모델이 몇 번째 꼭짓점부터 주는지"""
    import numpy as np

    t = np.radians(deg)
    d, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    c = np.array([cx, cy], float)
    p = np.array([c - d * length / 2 - n * thick / 2, c + d * length / 2 - n * thick / 2,
                  c + d * length / 2 + n * thick / 2, c - d * length / 2 + n * thick / 2])
    return np.roll(p, -start, axis=0)


def test_tilted_lines_are_leveled():
    """태블릿 화면을 비스듬히 찍은 사진: 약 60° 기운 줄을 직사각형으로 자르면 옆 줄이 섞여 거의 못 읽었다. 기운 줄은 펴서 자른다."""
    import numpy as np

    from app.pipeline.processors.common import _page_angle, _tilted_line_image

    crop = np.zeros((800, 800, 3), np.uint8)
    leveled = _tilted_line_image(crop, _tilted_poly(400, 400, 60))
    assert leveled is not None and leveled.shape[1] > 4 * leveled.shape[0]  # 가로로 긴 줄 이미지로 펴졌다
    assert _tilted_line_image(crop, _tilted_poly(400, 400, 0.5)) is None  # 거의 수평이면 예전처럼 직사각형으로 자른다

    # 칩 버튼 "전체": 상자가 글자 방향보다 옆으로 더 넓고, 꼭짓점도 다른 변부터 온다 → 사진 기울기(60°) 기준으로 펴야 한다
    polys = [_tilted_poly(400, 200 + 100 * k, 60) for k in range(3)]
    ref = _page_angle(polys)
    assert abs(ref - 60) < 1
    chip = _tilted_poly(400, 600, 60, length=80, thick=110, start=1)
    out = _tilted_line_image(crop, chip, ref)
    assert out.shape[:2] == (110, 80)  # 글자 방향(80)이 가로로 왔다. 긴 변 기준이면 (80, 110) 으로 누웠다
    assert _page_angle([_tilted_poly(400, 300, 0), _tilted_poly(400, 500, 1)]) is None  # 수평 문서


def test_tilted_lines_reading_order():
    """기울어진 사진은 수평으로 돌린 좌표로 읽기 순서를 정하고, 원근으로 기울기가 조금 다른 윗줄·아랫줄이 한 행으로 섞이지 않는다."""
    import numpy as np

    from app.pipeline.processors.common import _level_sort_box, sort_lines

    center = np.array([400.0, 400.0])
    n = np.array([-np.sin(np.radians(60)), np.cos(np.radians(60))])
    d = np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])
    # 윗줄 조각 2개는 63°(원근), 아랫줄 조각 2개는 60°. 윗줄 오른쪽 조각은 아랫줄 쪽으로 처져 있다
    specs = [("top-left", -40, -150, 63), ("top-right", -30, 120, 63), ("bottom-left", 50, -150, 60), ("bottom-right", 50, 120, 60)]
    lines = []
    for name, off_n, off_d, deg in specs:
        c = center + n * off_n + d * off_d
        p = _tilted_poly(*c, deg, length=200, thick=40)
        lines.append({"text": name, "box": [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()],
                      "sort_box": _level_sort_box(p, 60.0, center)})
    out = sort_lines(list(reversed(lines)))
    assert [l["text"] for l in out] == ["top-left", "top-right", "bottom-left", "bottom-right"]
    assert [l["row"] for l in out] == [0, 0, 1, 1]


def test_tilted_close_lines_keep_their_order():
    """비스듬한 사진: 상자가 두껍게 잡혀 촘촘한 두 줄("재생 중인 트랙 출처" / 바로 아랫줄 "playlist …")이 한 행으로 묶여 순서가 뒤바뀌었다.
    반대로 같은 줄의 작은 조각("-")에 끌려 한 줄("Gold - Airport Song")이 둘로 쪼개져서도 안 된다."""
    from app.pipeline.processors.common import sort_lines

    def l(text, x1, y1, x2, y2):
        return {"text": text, "box": [x1, y1, x2, y2], "sort_box": [x1, y1, x2, y2]}

    lines = [l("playlist 노을에", 558, 931, 2162, 1044), l("재생 중인 트랙 출처", 572, 882, 1061, 983),
             l("Gold", 953, 2535, 1121, 2613), l("-", 1113, 2569, 1166, 2603), l("Airport Song", 1124, 2546, 1553, 2666),
             l("조회수", 1079, 2623, 1280, 2718)]
    out = sort_lines(lines)
    assert [(x["text"], x["row"]) for x in out] == [
        ("재생 중인 트랙 출처", 0), ("playlist 노을에", 1), ("Gold", 2), ("-", 2), ("Airport Song", 2), ("조회수", 3)]


def test_long_slightly_tilted_line_is_leveled():
    """페이지를 돌려 편 뒤에도 원근 때문에 3° 정도 남은 긴 줄("playlist 노을에 …")은 직사각형으로 자르면 윗줄이 섞여 버려졌다.
    짧은 낱말이나 반듯한 줄은 예전처럼 직사각형으로 자른다."""
    from app.pipeline.processors.common import _drifts

    assert _drifts(_tilted_poly(1000, 500, 3, length=1700, thick=110))  # 긴 줄: 끝이 89px 벗어남 → 편다
    assert not _drifts(_tilted_poly(1000, 500, 3, length=150, thick=110))  # 짧은 낱말: 8px → 그대로
    assert not _drifts(_tilted_poly(1000, 500, 0.5, length=1700, thick=110))  # 1° 미만은 그대로
    assert not _drifts(_tilted_poly(1000, 500, 0, length=30, thick=50))  # 세로로 긴 짧은 칸(표의 "10")


def test_perspective_skips_already_square_box():
    """화면 캡처 속 반듯한 창 테두리를 문서로 보고 원근 보정하면 테두리 안쪽만 남아 바깥 글자(탭·주소창)가 잘렸다."""
    import cv2
    import numpy as np

    from app.pipeline.engines import PaddleEngines

    page = np.full((660, 1200, 3), 255, np.uint8)
    cv2.rectangle(page, (130, 120), (1070, 590), (90, 90, 90), 2)
    out, changed = PaddleEngines._correct_perspective(page)
    assert not changed and out is page
    # 비스듬히 찍힌 사각형은 그대로 편다
    tilted = np.full((660, 1200, 3), 255, np.uint8)
    cv2.polylines(tilted, [np.array([[200, 120], [1050, 160], [1000, 600], [150, 560]], np.int32)], True, (90, 90, 90), 3)
    _, changed = PaddleEngines._correct_perspective(tilted)
    assert changed


def test_photo_noise_dropped_from_swept_text_block():
    """나이키 PDF 1쪽: 사진 위 제목 "Styling Her / CONSIDERING FIT" 블록에 사진 무늬가 한 글자 조각 20여 개로 섞여 신뢰도 0.69 → 추출 실패.
    글자 없는 조각과 '짧고 신뢰도 낮은' 조각만 뺀다. 신뢰도 높은 한 글자("S"), 숫자 두 글자("01"), 흐린 긴 줄은 남긴다."""
    from app.pipeline.processors.common import is_photo_noise

    def noise(text, conf):
        return is_photo_noise({"text": text, "confidence": conf}, 2, 0.8)

    assert noise("-", 0.97) and noise(">", 0.37) and noise("A", 0.27) and noise("4", 0.74) and noise("", 0.0)
    assert not noise("S", 0.91)  # 큰 장식 글자 "S" 는 신뢰도가 높다
    assert not noise("01", 0.99)
    assert not noise("흐릿한 진짜 문장", 0.5)  # 긴 줄은 낮아도 남겨서 "추출 실패"로 보이게 한다


def test_split_word_is_reread_as_one():
    """나이키 PDF 1쪽 "Styling Her": 로고가 "ty" 를 덮어 "S" 와 "ling" 으로 쪼개졌다. 합친 영역을 다시 읽어 더 길고 확실하면 바꾼다."""
    from types import SimpleNamespace

    import numpy as np

    from app.pipeline.processors.common import rejoin_split_words

    class Engines:
        def __init__(self, text, conf):
            self.text, self.conf, self.calls = text, conf, 0

        def recognize(self, images, language):
            self.calls += 1
            return [{"text": self.text, "confidence": self.conf, "lang": "en", "candidates": None}]

    settings = SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8, CROP_PADDING_PX=12)
    crop = np.zeros((400, 1300, 3), np.uint8)
    lines = [{"text": "S", "confidence": 0.91, "box": [34, 50, 276, 301], "row": 0},
             {"text": "ling", "confidence": 0.96, "box": [341, 28, 799, 351], "row": 0},
             {"text": "Her", "confidence": 0.99, "box": [761, 77, 1157, 294], "row": 0}]

    ctx = SimpleNamespace(settings=settings, engines=Engines("Styling", 0.99), language="auto")
    out = rejoin_split_words(ctx, crop, lines)
    assert [l["text"] for l in out] == ["Styling", "Her"] and out[0]["reread"] == "split_word"

    # 다시 읽은 결과가 불확실하거나 더 짧으면 그대로 둔다
    for text, conf in (("Styling", 0.5), ("S", 0.99)):
        ctx = SimpleNamespace(settings=settings, engines=Engines(text, conf), language="auto")
        assert [l["text"] for l in rejoin_split_words(ctx, crop, lines)] == ["S", "ling", "Her"]
    # 둘 다 긴 낱말이거나 멀리 떨어진 조각은 다시 읽지 않는다
    far = [{**lines[0], "box": [34, 50, 276, 301]}, {**lines[1], "box": [600, 28, 1058, 351]}]
    ctx = SimpleNamespace(settings=settings, engines=Engines("x", 1.0), language="auto")
    rejoin_split_words(ctx, crop, far + [])
    rejoin_split_words(ctx, crop, lines[1:])
    assert ctx.engines.calls == 0



def _line_image(first_h, n=10, letter_h=23):
    """줄 이미지: 맨 앞 덩어리(높이 first_h, 정사각형) + 글자 n 개(높이 letter_h)"""
    import cv2
    import numpy as np

    img = np.full((56, 320, 3), 255, np.uint8)
    top = 28 - first_h // 2
    cv2.rectangle(img, (6, top), (6 + first_h - 1, top + first_h - 1), (60, 60, 60), -1)
    for k in range(n):
        x = 50 + 26 * k
        cv2.rectangle(img, (x, 40 - letter_h + 1), (x + 18, 40), (60, 60, 60), -1)
    return img


class _ReadEngines:
    """recognize 에 들어온 이미지 순서대로 정해 둔 글자를 돌려준다 ([뒷부분, 앞 덩어리만])"""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def recognize(self, images, language):
        self.calls += 1
        return [{"text": t, "confidence": 0.99, "lang": "ko", "candidates": None} for t in self.answers[:len(images)]]


def test_leading_logo_is_not_read_as_letter():
    """SPRi 꼬리말: 육각형 S 로고가 글자 "S" 로 읽혀 "SSPRi소프트웨어정책연구소". 맨 앞의 큰 그림 덩어리를 빼고 다시 읽는다.
    뒷부분만 읽으면 '앞 글자만 빠진 것'과 같고, 그림만 따로 읽어도 그 글자일 때만 받아들인다. 뺀 글자는 graphic_prefix 로 남긴다."""
    from types import SimpleNamespace

    from app.pipeline.processors.common import _drop_leading_graphic

    settings = SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8)
    rec = {"text": "SSPRi소프트웨어", "confidence": 0.99}
    logo = _line_image(34)

    ctx = SimpleNamespace(engines=_ReadEngines("SPRi소프트웨어", "'S"), language="auto", settings=settings)
    out = _drop_leading_graphic(ctx, logo, rec)
    assert out["text"] == "SPRi소프트웨어" and out["graphic_prefix"] == "S"
    # 그림만 따로 읽었을 때 뺀 글자가 아니면 원래대로 (진짜 글자를 지우지 않는다)
    ctx = SimpleNamespace(engines=_ReadEngines("SPRi소프트웨어", "■"), language="auto", settings=settings)
    assert _drop_leading_graphic(ctx, logo, rec) is rec
    # 뒷부분이 '앞 글자만 빠진 것'이 아니면 원래대로
    ctx = SimpleNamespace(engines=_ReadEngines("SPRi소프트웨", "S"), language="auto", settings=settings)
    assert _drop_leading_graphic(ctx, logo, rec) is rec


def test_leading_capital_is_not_a_logo():
    """지도 범례 "CS mandatory …": 소문자가 많은 영어 줄에서 맨 앞 대문자 C(소문자보다 1.4배 큼)를 로고로 보고 지워
    "S mandatory …" 가 됐다. 뒤 글자 중 큰 글자(대문자) 높이와 비교하므로 대문자는 로고가 아니다 — 다시 읽지도 않는다."""
    import cv2
    import numpy as np
    from types import SimpleNamespace

    from app.pipeline.processors.common import _drop_leading_graphic

    img = np.full((40, 320, 3), 255, np.uint8)
    for k, h in enumerate([13, 13, 9, 9, 9, 9, 13, 9, 9, 9]):  # C S m a n d t o r y — 대문자·키 큰 글자 13, 소문자 9
        x = 6 + 14 * k
        cv2.rectangle(img, (x, 30 - h + 1), (x + 10, 30), (60, 60, 60), -1)
    engines = _ReadEngines("S mandatory", "c")
    ctx = SimpleNamespace(engines=engines, language="auto", settings=SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8))
    rec = {"text": "CS mandatory", "confidence": 0.99}
    assert _drop_leading_graphic(ctx, img, rec) is rec and engines.calls == 0


def test_same_shape_lowercase_after_capital_is_uppercased_by_height():
    """범례 "No CS" 가 "No Cs" 로 읽혔다 (S·s 는 모양이 같고 크기만 다름). 사진에서 s 가 앞의 C 와 키가 같으면 대문자로 바꾼다."""
    import cv2
    import numpy as np

    from app.pipeline.processors.common import _fix_same_shape_case

    def line(heights):
        img = np.full((40, 200, 3), 255, np.uint8)
        for k, h in enumerate(heights):
            x = 6 + 16 * k
            cv2.rectangle(img, (x, 30 - h + 1), (x + 10, 30), (60, 60, 60), -1)
        return img

    rec = {"text": "No Cs", "confidence": 0.99}
    out = _fix_same_shape_case(line([13, 9, 13, 13]), rec)  # N o C S — s 가 C 와 키가 같다
    assert out["text"] == "No CS" and out["case_fixed_from"] == "No Cs"
    assert _fix_same_shape_case(line([13, 9, 13, 9]), rec) is rec  # 진짜 소문자 s 는 그대로
    assert _fix_same_shape_case(line([13, 9, 13]), rec) is rec  # 글자와 덩어리 수가 안 맞으면 재지 않는다


def test_image_text_is_reread_like_text_blocks(monkeypatch):
    """오류 리스트 12·13행: HWP 로고 "교육부" 가 "교육" 으로, "대체불가 대한민국" 은 글자가 아예 안 나왔다.
    그림 블록도 글 블록처럼 작거나 안 읽힌 글자는 2배로 키워 다시 읽고, 더 많이 읽혔을 때만 바꾼다."""
    from types import SimpleNamespace

    import numpy as np

    from app.pipeline.processors import image

    calls = []

    def fake_upscaled(ctx, img, k):
        calls.append(img.shape)
        return [{"text": ctx.bigger, "confidence": 0.95, "box": [5, 5, 60, 25], "row": 0}]

    monkeypatch.setattr(image, "ocr_upscaled", fake_upscaled)
    monkeypatch.setattr(image, "reread_missed_bands", lambda ctx, img, lines, inside_y, max_bands=None: [])
    monkeypatch.setattr(image, "rejoin_split_words", lambda ctx, img, lines: lines)
    monkeypatch.setattr(image, "recheck_short_pieces", lambda ctx, img, lines, c: (lines, []))
    settings = SimpleNamespace(IMAGE_REREAD_SMALL_PX=32, IMAGE_REREAD_MAX_SIDE=1600, IMAGE_OCR_MIN_CONFIDENCE=0.8)
    logo = np.full((60, 200, 3), 255, np.uint8)
    block = {"block_id": "p1-b004", "bbox": None, "source": "hwp"}

    # 아무 글자도 못 읽은 로고 → 키워 읽은 결과를 쓴다
    ctx = SimpleNamespace(settings=settings, bigger="대체불가 대한민국")
    lines, done, _ = image.reread_image_text(ctx, logo, [], block, (0, 0))
    assert [l["text"] for l in lines] == ["대체불가 대한민국"] and done == ["upscaled"]

    # 작은 글자 "교육" → 키워 읽으니 "교육부" (글자가 더 많을 때만 바꾼다)
    small = [{"text": "교육", "confidence": 0.9, "box": [5, 5, 40, 20], "row": 0}]
    ctx = SimpleNamespace(settings=settings, bigger="교육부")
    assert [l["text"] for l in image.reread_image_text(ctx, logo, small, block, (0, 0))[0]] == ["교육부"]
    ctx = SimpleNamespace(settings=settings, bigger="교")
    assert image.reread_image_text(ctx, logo, small, block, (0, 0)) == (small, [], [])
    # 확실한 글자 수로 비교한다: "OPEN"(0.91) 을 키워 읽은 "PEN" + 잡음으로 바꾸지 않는다
    opened = [{"text": "OPEN", "confidence": 0.91, "box": [5, 5, 60, 25], "row": 0}]
    ctx = SimpleNamespace(settings=settings, bigger="PEN")
    assert image.reread_image_text(ctx, logo, opened, block, (0, 0))[0] == opened

    # 글자 없는 줄(" ")만 읽힌 것도 못 읽은 것으로 본다
    blank = [{"text": " ", "confidence": 0.72, "box": [61, 0, 142, 43], "row": 0}]
    ctx = SimpleNamespace(settings=settings, bigger="대한민국")
    assert image.reread_image_text(ctx, logo, blank, block, (0, 0))[1] == ["upscaled"]

    # 글자가 큰 (작지 않은) 그림, 너무 큰 그림은 키워 읽지 않는다 (시간)
    calls.clear()
    big_text = [{"text": "큰 제목", "confidence": 0.99, "box": [0, 0, 300, 80], "row": 0}]
    image.reread_image_text(ctx, np.full((300, 600, 3), 255, np.uint8), big_text, block, (0, 0))
    image.reread_image_text(ctx, np.full((2000, 3000, 3), 255, np.uint8), [], block, (0, 0))
    assert calls == []


def test_picture_pattern_pieces_are_dropped():
    """오류 리스트 A2: 그림 무늬가 글자로 읽힌 조각.
    p1-b037 큰 글자 "안전한" 의 아래 획이 "LLL" 로 따로 읽힘 → 다른 줄 상자 안에 든 짧은 영문 조각이라 뺀다.
    스프링 고리 "111111110111" 은 다시 읽으면 "IIIII"(0.48) → 흔들리는 조각이라 뺀다.
    "Q01" 처럼 다시 읽어도 같은 글자, 한글이 든 줄은 그대로 둔다. "DIE" 가 다시 읽어 "기준"(더 확실) 이면 바꾼다."""
    from types import SimpleNamespace

    import numpy as np

    from app.pipeline.processors.common import drop_inner_fragments, recheck_short_pieces

    big = {"text": "안전한취학을위한 작은 실천입니다!", "confidence": 0.96, "box": [1302, 2406, 2562, 2562]}
    lll = {"text": "LLL", "confidence": 0.98, "box": [1350, 2498, 1532, 2538]}
    keep, drop = drop_inner_fragments([big, lll, {"text": "Q01", "confidence": 1.0, "box": [0, 0, 50, 20]}])
    assert [l["text"] for l in keep] == [big["text"], "Q01"] and drop == [lll]

    rereads = {"111111110111": ("IIIII", 0.48), "Q01": ("Q01", 0.94), "DIE": ("기준", 0.92), "OPEN": ("SPEN", 0.97)}

    class Engines:
        def recognize(self, images, language):
            return [{"text": rereads[t][0], "confidence": rereads[t][1]} for t in self.order]

    lines = [{"text": t, "confidence": c, "box": [10, 10 + 30 * i, 200, 30 + 30 * i]}
             for i, (t, c) in enumerate([("111111110111", 0.83), ("Q01", 1.0), ("DIE", 0.91), ("OPEN", 0.91), ("주민센터", 1.0)])]
    eng = Engines()
    eng.order = ["111111110111", "Q01", "DIE", "OPEN"]  # 한글 줄은 다시 읽지 않는다
    ctx = SimpleNamespace(engines=eng, language="auto")
    keep, drop = recheck_short_pieces(ctx, np.full((300, 300, 3), 255, np.uint8), lines, 0.8)
    assert [l["text"] for l in keep] == ["Q01", "기준", "OPEN", "주민센터"]  # OPEN → SPEN 처럼 한글이 아닌 다른 글자로는 바꾸지 않는다
    assert keep[1]["first_text"] == "DIE" and [l["text"] for l in drop] == ["111111110111"]


def test_misread_bullet_next_to_text_is_dropped():
    """오류 리스트 7행 p3-b010: "• GROUP BY, HAVING 절" 의 "•" 가 "+"(0.59) 로 따로 읽혀 칸 선 표가 포기했고,
    구조 모델 표가 쓰여 "SQL 활용" 과 "관리 구문" 칸이 합쳐졌다. 바로 오른쪽에 글자가 붙은 낮은 신뢰도 기호는 글머리표로 뺀다.
    신뢰도가 높거나 혼자 있는 "+"(표 안 값)는 그대로 둔다."""
    from app.pipeline.processors.table import drop_bullet_marks

    text = {"text": "GROUP BY, HAVING 절", "confidence": 0.95, "box": [270, 221, 502, 251]}
    plus = {"text": "+", "confidence": 0.59, "box": [261, 228, 282, 242]}
    kept, dropped = drop_bullet_marks([plus, text])
    assert [l["text"] for l in kept] == ["GROUP BY, HAVING 절"] and dropped[0]["drop_reason"] == "bullet_mark"

    sure = {**plus, "confidence": 0.97}
    alone = {**plus, "box": [600, 228, 620, 242]}
    assert [l["text"] for l in drop_bullet_marks([sure, text])[0]] == ["+", "GROUP BY, HAVING 절"]
    assert [l["text"] for l in drop_bullet_marks([alone, text])[0]] == ["+", "GROUP BY, HAVING 절"]


def test_uncertain_short_pieces_go_to_check_list():
    """오류 리스트 15행: 취학통지 HWP 그림의 아이들 운동화가 "88"(0.86) 로 읽혀 그림 속 글자 맨 앞에 나왔다.
    그림만으로는 진짜 숫자와 구분이 안 되므로, 짧은 숫자·영문 조각은 0.9 이상일 때만 본문에 넣고
    아니면 "확인 필요"(low_confidence) 로 보여 준다. 0.8 미만 짧은 조각("87" 0.61)은 확인 목록에도 안 보인다."""
    from app.pipeline.processors.common import filter_noise_lines

    rows = [("88", 0.86), ("Q01", 1.0), ("87", 0.61), ("2027학년도초등학교", 1.0), ("센터명", 0.48), ("12", 0.95)]
    lines = [{"text": t, "confidence": c, "box": [0, 30 * i, 100, 30 * i + 20]} for i, (t, c) in enumerate(rows)]
    kept, dropped = filter_noise_lines(lines, 2, 0.8, short_piece_confidence=0.9)
    assert [l["text"] for l in kept] == ["Q01", "2027학년도초등학교", "12"]
    reasons = {l["text"]: l["drop_reason"] for l in dropped}
    assert reasons == {"88": "low_confidence", "87": "short_fragment", "센터명": "low_confidence"}
    # 기준을 안 주면(글 블록 등) 예전처럼 "88"(0.86) 도 본문에 남는다
    assert "88" in [l["text"] for l in filter_noise_lines(lines, 2, 0.8)[0]]


def test_picture_text_reads_box_by_box():
    """모델 테스트5.pdf ERD 그림: 왼쪽 상자 "카드 / 카드번호" 와 오른쪽 상자 "결제 / 카드 결제 / 카드번호 (PK, FK)".
    예전에는 같은 높이 글자가 한 줄로 붙어 "카드 결제 / 카드 결제 / 카드번호 / …" 로 섞였다 (5줄이라 정렬도 건너뜀).
    상자별로 읽고, 나눌 틈이 없는 그림(겹친 큰·작은 글자 배너)은 원래 순서를 그대로 둔다.
    한 줄에 짝지은 항목("제도샤프0.5mm  4,500", 틈이 줄 두께의 약 2배)은 한 줄로 둔다."""
    from app.pipeline.processors.common import join_lines, sort_lines
    from app.pipeline.processors.image import _sort_image_reading_order

    def L(t, x1, y1, x2, y2):
        return {"text": t, "confidence": 1.0, "box": [x1, y1, x2, y2]}

    erd = sort_lines([L("카드", 40, 0, 90, 20), L("결제", 500, 0, 550, 20), L("카드번호", 30, 40, 110, 60),
                      L("카드 결제", 480, 30, 580, 50), L("카드번호 (PK, FK)", 470, 60, 600, 80)])
    assert join_lines(_sort_image_reading_order(erd)) == "카드\n카드번호\n결제\n카드 결제\n카드번호 (PK, FK)"

    banner = [{**L("내삶을", 86, 32, 241, 86), "row": 0}, {**L("지키는 정부", 228, 26, 475, 92), "row": 0},
              {**L("국민안전", 44, 83, 507, 218), "row": 1}, {**L("플러스", 482, 14, 1029, 218), "row": 1}]
    assert join_lines(_sort_image_reading_order(banner)) == "내삶을 지키는 정부\n국민안전 플러스"

    # 한 줄에 짝지은 항목(틈이 줄 두께의 약 2배)은 한 줄로, 아주 멀리(4배 넘게) 떨어진 도형 글자는 다른 줄로
    pairs = [{**L("제도샤프0.5mm", 51, 343, 269, 394), "row": 0}, {**L("4,500", 366, 338, 449, 382), "row": 0},
             {**L("대표성", 600, 340, 680, 390), "row": 0}, {**L("존재성", 1200, 340, 1280, 390), "row": 0}]
    from app.pipeline.processors import image as image_mod
    assert image_mod.FAR_PIECE_GAP == 4
    out = join_lines(_sort_image_reading_order(pairs + [{**L("아래 줄", 0, 500, 1300, 550), "row": 1}]))
    assert out.split("\n")[:3] == ["제도샤프0.5mm 4,500 대표성", "존재성", "아래 줄"]
