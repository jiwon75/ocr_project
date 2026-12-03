"""
[1단계 테스트] 블록 검출 → 읽기 순서 → 번호 부여가 맞는지 확인한다.
"""
import pytest

from app.pipeline.layout import assign_block_ids, label_to_type, sort_reading_order
from app.pipeline.preprocess import preprocess
from app.pipeline.storage import DocStorage, read_json
from app.pipeline.layout import run_layout
from tests import samples
from tests.fakes import FakeEngines


def test_uncovered_text_becomes_text_block():
    """레이아웃 모델이 놓친 글자(예: 영상 자막)는 블록 밖 글자 상자를 묶어 text 블록으로 만든다."""
    from app.pipeline.layout import uncovered_text_blocks

    class _Det:
        @staticmethod
        def detect_text(page):
            return [[10, 10, 90, 40],  # 표 블록 안 → 무시
                    [100, 300, 200, 340], [215, 302, 330, 338],  # 자막 한 줄이 두 조각으로 검출됨 → 한 블록
                    [600, 500, 640, 520]]  # 멀리 떨어진 글자 → 별도 블록
    blocks = [{"type": "table", "bbox": [0, 0, 400, 200]}]
    found = uncovered_text_blocks(_Det(), None, blocks, "ocr")
    assert [b["bbox"] for b in found] == [[100, 300, 330, 340], [600, 500, 640, 520]]
    assert all(b["type"] == "text" and b["label"] == "uncovered_text" for b in found)


def test_uncovered_grid_becomes_one_table_block():
    """레이아웃 모델이 표를 못 잡아도, 블록 밖 글자가 행·열로 가지런하면 낱개 블록이 아니라 표 블록 하나가 된다."""
    import numpy as np
    from app.pipeline.layout import uncovered_text_blocks

    grid = [[100 + c * 100, 100 + r * 50, 130 + c * 100, 130 + r * 50] for r in range(4) for c in range(3)]
    tiny = [[10, 980, 60, 990]]  # 페이지 높이의 1% — 플레이어 재생 시간 같은 작은 글자

    class _Det:
        @staticmethod
        def detect_text(page):
            return grid + tiny + [[300, 700, 600, 760]]  # 큰 자막 한 줄

    found = uncovered_text_blocks(_Det(), np.zeros((1000, 1000, 3), np.uint8), [], "ocr", 0.03)
    assert [(b["type"], b["bbox"]) for b in found] == [("table", [100, 100, 330, 280]), ("text", [300, 700, 600, 760])]


def test_small_line_next_to_big_line_is_kept():
    """SQLD 요약노트 1쪽: "꿈꾸는"(높이 55) 바로 아래 "라이언"(높이 66). 기준 65 에 걸린 "꿈꾸는" 이 버려져 "라이언" 만 남았다.
    큰 줄과 한 문단으로 묶이는 작은 줄은 남기고, 따로 떨어진 작은 글자(재생 시간 등)만 버린다."""
    import numpy as np
    from app.pipeline.layout import uncovered_text_blocks

    class _Det:
        @staticmethod
        def detect_text(page):
            return [[1230, 72, 1390, 127], [1272, 133, 1442, 199],  # 꿈꾸는 / 라이언
                    [10, 2100, 120, 2130]]  # 멀리 떨어진 작은 글자 → 버림

    found = uncovered_text_blocks(_Det(), np.zeros((2167, 1500, 3), np.uint8), [], "ocr", 0.03)
    assert [b["bbox"] for b in found] == [[1230, 72, 1442, 199]]


def test_phone_capture_keeps_tab_names_and_drops_icons():
    """쇼핑앱 캡처(1206×2622): 탭 이름("리뷰 145", "사이즈", 높이 45)은 블록으로 남기고, 홈·검색 아이콘("AQ" 로 읽힘)은 뺀다.
    작은 글자 기준은 페이지의 짧은 변(폭) × 비율이다."""
    import numpy as np
    from app.pipeline.layout import uncovered_text_blocks

    boxes = {"리뷰 145": [380, 360, 525, 405], "사이즈": [700, 360, 805, 405], "문의": [1020, 360, 1090, 405],
             "AQ": [808, 216, 1012, 295], "OK": [500, 1200, 560, 1250],
             "<": [57, 227, 110, 295], "Q": [957, 236, 1025, 288],
             "heart": [79, 2345, 153, 2418], "4.3천": [79, 2425, 170, 2470], "선물하기": [225, 2425, 365, 2470],
             "91": [1050, 60, 1120, 105]}
    reads = {"heart": ("0", 0.16, 0.68), "91": ("91", 0.99, 0.99), "AQ": ("AQ", 0.50, 0.85), "OK": ("OK", 0.65, 0.99), "<": ("<", 0.99, 0.99), "Q": ("Q", 0.99, 0.99)}

    class _Eng:
        def detect_text(self, page):
            if page.shape[0] != 2622:
                return []  # 묶음을 잘라 다시 찾는 경우: 여기서는 찾은 글자가 없다고 본다(묶음 그대로)
            self.order = list(boxes)
            return [list(b) for b in boxes.values()]

        def recognize(self, images, language):
            out = []
            names = [n for n in self.order if (boxes[n][2] - boxes[n][0]) <= 3 * (boxes[n][3] - boxes[n][1])]
            for n in names:
                text, ko, en = reads.get(n, (n, 0.99, 0.5))
                out.append({"text": text, "confidence": max(ko, en), "lang": "en",
                            "candidates": {"ko": {"text": text, "confidence": ko}, "en": {"text": text, "confidence": en}}})
            return out

    found = uncovered_text_blocks(_Eng(), np.zeros((2622, 1206, 3), np.uint8), [], "ocr", 0.03)
    bboxes = [b["bbox"] for b in found]
    for name in ("AQ", "<", "Q", "heart"):  # 아이콘은 빠진다
        assert boxes[name] not in bboxes, name
    # 나란히 놓인 버튼 이름("4.3천", "선물하기")은 글자 높이보다 멀리 떨어져 있으면 따로 블록이 된다
    for name in ("리뷰 145", "사이즈", "문의", "OK", "4.3천", "선물하기", "91"):
        assert boxes[name] in bboxes, name


def test_scattered_boxes_far_apart_are_not_a_table():
    """화면 위 아이콘·탭 줄과 화면 아래 버튼 글자가 열을 맞춘 것처럼 보여도, 행 사이가 멀면 표가 아니다."""
    from app.pipeline.layout import _table_from_boxes

    boxes = [[57, 227, 110, 295], [400, 234, 470, 302], [700, 236, 770, 288], [1000, 236, 1070, 290],
             [60, 361, 200, 420], [380, 356, 520, 426], [690, 357, 800, 430], [1000, 357, 1100, 430],
             [60, 1800, 180, 1840], [700, 1800, 820, 1840], [60, 2400, 180, 2440], [380, 2400, 520, 2440]]
    assert _table_from_boxes(boxes) is None


def test_icon_next_to_text_is_trimmed_from_block():
    """"무료배송 🚚" 배지: 페이지에서는 글자와 트럭 아이콘이 한 상자로 잡히지만, 잘라서 다시 찾으면 나뉜다.
    트럭("tb", 한국어 모델은 못 읽음)은 상자에서 빼고 "무료배송" 만 블록으로 둔다."""
    import numpy as np
    from app.pipeline.layout import uncovered_text_blocks

    page = np.zeros((2622, 1206, 3), np.uint8)
    badge = [923, 2285, 1150, 2360]

    class _Eng:
        def detect_text(self, img):
            if img.shape[0] == 2622:
                return [list(badge)]  # 페이지에서는 한 상자
            return [[30, 27, 174, 79], [166, 37, 217, 73]]  # 잘라서 찾으면 글자 / 트럭 (crop 좌표)

        def recognize(self, images, language):
            out = []
            for im in images:
                if im.shape[1] > 2 * im.shape[0]:
                    out.append({"text": "무료배송", "confidence": 0.99, "lang": "ko",
                                "candidates": {"ko": {"text": "무료배송", "confidence": 0.99}, "en": {"text": "EH", "confidence": 0.2}}})
                else:
                    out.append({"text": "tb", "confidence": 0.57, "lang": "en",
                                "candidates": {"ko": {"text": "", "confidence": 0.0}, "en": {"text": "tb", "confidence": 0.57}}})
            return out

    found = uncovered_text_blocks(_Eng(), page, [], "ocr", 0.03)
    assert len(found) == 1
    x0, y0 = badge[0] - 4, badge[1] - 4
    assert found[0]["bbox"] == [x0 + 30, y0 + 27, x0 + 174, y0 + 79]


def _b(name, x1, y1, x2, y2):
    return {"name": name, "bbox": [x1, y1, x2, y2]}


def _names(blocks):
    return [b["name"] for b in blocks]


def test_single_column_top_to_bottom():
    blocks = [_b("c", 100, 500, 900, 600), _b("a", 100, 100, 900, 200), _b("b", 100, 300, 900, 400)]
    assert _names(sort_reading_order(blocks)) == ["a", "b", "c"]


def test_two_columns_left_then_right():
    """2단 문서: 왼쪽 단을 끝까지 읽은 다음 오른쪽 단을 읽어야 한다 (줄마다 왔다 갔다 하면 안 됨)."""
    blocks = [
        _b("R1", 520, 100, 900, 300), _b("L1", 100, 100, 480, 300),
        _b("R2", 520, 350, 900, 600), _b("L2", 100, 350, 480, 600),
    ]
    assert _names(sort_reading_order(blocks)) == ["L1", "L2", "R1", "R2"]


def test_title_then_two_columns_then_full_width_figure_then_two_columns():
    blocks = [
        _b("title", 100, 50, 900, 90),
        _b("L1", 100, 120, 480, 400), _b("R1", 520, 120, 900, 400),
        _b("figure", 100, 430, 900, 600),
        _b("L2", 100, 630, 480, 900), _b("R2", 520, 630, 900, 900),
    ]
    assert _names(sort_reading_order(blocks)) == ["title", "L1", "R1", "figure", "L2", "R2"]


def test_side_by_side_in_same_row_left_to_right():
    blocks = [_b("text", 100, 100, 900, 200), _b("img2", 520, 250, 900, 400), _b("img1", 100, 250, 480, 400)]
    assert _names(sort_reading_order(blocks)) == ["text", "img1", "img2"]


def test_block_id_format_and_global_order():
    pages = [(1, [{"type": "title"}, {"type": "text"}]), (2, [{"type": "text"}])]
    blocks = assign_block_ids(pages)
    assert [(b["block_id"], b["order"], b["page"]) for b in blocks] == [("p1-b001", 1, 1), ("p1-b002", 2, 1), ("p2-b001", 3, 2)]
    assert all(b["status"] == "pending" for b in blocks)


def test_label_mapping():
    assert label_to_type("doc_title") == "title"
    assert label_to_type("paragraph_title") == "title"
    assert label_to_type("table") == "table"
    assert label_to_type("chart") == "image"
    assert label_to_type("figure_title") == "caption"
    assert label_to_type("abstract") == "text"


def _layout(tmp_path, settings, path, file_type, engines):
    import uuid

    st = DocStorage(settings.STORAGE_DIR, str(uuid.uuid4()))
    prepared = preprocess(path, file_type, st, settings)
    structure = run_layout(prepared, st, engines, {"doc_id": st.doc_id, "file_name": path.name, "language": "auto"})
    return st, structure


def test_run_layout_writes_structure_json(tmp_path, settings):
    """가짜 엔진은 블록을 거꾸로 돌려준다 → 1단계가 직접 읽기 순서를 정해 번호를 붙이는지 확인."""
    st, structure = _layout(tmp_path, settings, samples.make_fake_page(tmp_path / "p.png"), "png", FakeEngines())
    saved = read_json(st.structure_json)
    assert saved == structure
    assert saved["language"] == "auto"
    assert saved["pages"][0]["width"] == 1000
    assert [b["type"] for b in saved["blocks"]] == ["title", "text", "text", "text", "table", "image"]
    assert [b["block_id"] for b in saved["blocks"]] == [f"p1-b00{i}" for i in range(1, 7)]
    assert [b["order"] for b in saved["blocks"]] == [1, 2, 3, 4, 5, 6]
    assert saved["blocks"][0]["bbox"] == [100.0, 80.0, 900.0, 160.0]


def test_no_blocks_detected_falls_back_to_full_page(tmp_path, settings):
    st, structure = _layout(tmp_path, settings, samples.make_document_image(tmp_path / "doc.png"), "png", FakeEngines())
    assert len(structure["blocks"]) == 1
    assert structure["blocks"][0]["bbox"] == [0.0, 0.0, 1240.0, 1754.0]
    assert structure["blocks"][0]["layout_fallback"] is True


def test_hwpx_blocks_have_null_bbox(tmp_path, settings):
    st, structure = _layout(tmp_path, settings, samples.make_hwpx(tmp_path / "d.hwpx"), "hwpx", engines=None)
    assert [b["block_id"] for b in structure["blocks"]][:2] == ["p1-b001", "p1-b002"]
    assert all(b["bbox"] is None for b in structure["blocks"])  # [규칙 3]
    assert st.block_source("p1-b004").exists()  # 표 원문이 source 폴더에 저장됨


# ---------------- 실제 모델 ----------------


@pytest.mark.models
def test_real_layout_finds_title_text_table(tmp_path, settings, real_engines):
    st, structure = _layout(tmp_path, settings, samples.make_document_image(tmp_path / "doc.png"), "png", real_engines)
    types = [b["type"] for b in structure["blocks"]]
    assert types[0] == "title", types  # 맨 위 제목이 첫 블록
    assert "table" in types
    assert types.count("text") >= 2


@pytest.mark.models
def test_real_layout_two_column_reading_order(tmp_path, settings, real_engines):
    """2단 PDF 에서 왼쪽 단 문단들이 오른쪽 단 문단들보다 앞 번호를 받는지 (실제 레이아웃 모델 + 텍스트 레이어)."""
    from app.pipeline.preprocess import pdf_words_in_bbox

    path = samples.make_two_column_pdf(tmp_path / "two.pdf")
    st, structure = _layout(tmp_path, settings, path, "pdf", real_engines)
    page = structure["pages"][0]
    labels = []
    for b in structure["blocks"]:
        words = " ".join(l["text"] for l in pdf_words_in_bbox(path, 1, b["bbox"], page["scale"]))
        for tag in ("LEFT-1", "LEFT-2", "LEFT-3", "RIGHT-1", "RIGHT-2", "RIGHT-3"):
            if tag in words:
                labels.append(tag)
    assert labels == ["LEFT-1", "LEFT-2", "LEFT-3", "RIGHT-1", "RIGHT-2", "RIGHT-3"], labels


# ---------------- 디지털 PDF: 레이아웃 모델이 놓친 글자 / 잘못 묶은 블록 (볼보 사양 PDF 사례) ----------------


def _rows_of(x_starts, y_top, n_rows, h=28, step=52, w=200):
    return [[x, y_top + i * step, x + w, y_top + i * step + h] for i in range(n_rows) for x in x_starts]


def test_uncovered_pdf_lines_become_blocks():
    from app.pipeline.layout import uncovered_pdf_blocks

    title = {"type": "title", "bbox": [120, 200, 300, 260]}
    left_list = [[160, 400 + i * 52, 500, 428 + i * 52] for i in range(5)]  # 놓친 목록 5줄 (한 문단)
    covered = [[130, 210, 280, 250]]  # 제목 안의 줄 → 새 블록이 되면 안 된다
    found = uncovered_pdf_blocks(covered + left_list, [title])
    assert [(b["type"], b["label"]) for b in found] == [("text", "uncovered_text")]
    assert found[0]["bbox"] == [160, 400, 500, 636]


def test_uncovered_pdf_spec_grid_becomes_table_but_two_column_list_does_not():
    from app.pipeline.layout import uncovered_pdf_blocks

    grid = _rows_of([120, 600, 1070], 560, 4, h=25, step=60)  # "이름 / 값" 3열 사양표
    found = uncovered_pdf_blocks(grid, [])
    assert [b["type"] for b in found] == ["table"]
    two_col = _rows_of([160, 870], 400, 6)  # 2단 목록은 표가 아니다
    assert {b["type"] for b in uncovered_pdf_blocks(two_col, [])} == {"text"}


def test_overmerged_text_block_detection():
    from app.pipeline.layout import _overmerged_text_block

    lines = _rows_of([160, 870], 200, 10)
    wide = {"type": "text", "bbox": [120, 180, 1400, 760]}  # 두 단을 한 블록으로 묶음
    left = {"type": "text", "bbox": [120, 180, 400, 760]}
    assert _overmerged_text_block(wide, lines, [wide])
    assert not _overmerged_text_block(left, lines, [left])
    inner = {"type": "title", "bbox": [150, 300, 300, 330]}
    assert _overmerged_text_block(left, lines, [left, inner])  # 다른 블록을 품고 있다


def test_missed_text_band_is_reread():
    """SQLD 요약노트 2쪽 머리말 "꿈꾸는 / 라이언": 블록 전체로는 윗줄만 검출됐다. 상자가 없는 잉크 띠(아랫줄)만 잘라 다시 읽는다."""
    import numpy as np
    from types import SimpleNamespace
    from app.pipeline.processors.common import _ink_bands, reread_missed_bands

    crop = np.full((164, 264, 3), (250, 240, 215), np.uint8)
    for x in range(40, 220, 12):
        crop[30:75, x:x + 5] = (60, 60, 60)   # 윗줄 글자 획 (검출됨)
    crop[80:82, 10:250] = (190, 140, 60)      # 줄 사이 가로 선 (얇아서 무시)
    for x in range(60, 240, 12):
        crop[95:145, x:x + 5] = (60, 60, 60)  # 아랫줄 글자 획 (검출 안 됨)
    upper = [{"text": "꿈꾸는", "confidence": 0.9, "box": [40, 30, 220, 75]}]
    assert _ink_bands(crop, [(30, 75)], 10) == [(95, 145)]

    class _Eng:
        @staticmethod
        def detect_text(img):
            return [[10, 10, img.shape[1] - 10, img.shape[0] - 10]]

        @staticmethod
        def recognize(images, lang):
            return [{"text": "라이언", "confidence": 0.95, "lang": "ko", "candidates": None} for _ in images]

    ctx = SimpleNamespace(engines=_Eng(), language="auto", settings=SimpleNamespace(OCR_CONFIDENCE_THRESHOLD=0.8))
    got = reread_missed_bands(ctx, crop, upper, (12, 152))
    assert [l["text"] for l in got] == ["라이언"] and got[0]["reread"] == "missed_band"
    assert 80 <= got[0]["box"][1] < got[0]["box"][3] <= 160  # 원래 crop 좌표로 돌아온다
    assert reread_missed_bands(ctx, crop, upper, (12, 90)) == []  # 블록 밖(자를 때 둔 여백)의 띠는 읽지 않는다
    filled = crop.copy()
    filled[95:145, 20:250] = (60, 60, 60)  # 색칠된 상자 = 글자 아님
    assert _ink_bands(filled, [(30, 75)], 10) == []


def test_text_layer_pieces_on_same_row_join():
    """SQLD 요약노트 2쪽 목차: PDF 에 "1." 과 "데이터모델링의이해" 가 따로 저장돼 두 줄로 나왔다. 같은 높이면 한 줄."""
    from app.pipeline.processors.common import join_lines, sort_lines

    lines = [{"text": "1.", "confidence": None, "box": [153.7, 811.5, 177.2, 864.7]},
             {"text": "데이터모델링의이해", "confidence": None, "box": [228.7, 811.5, 578.0, 864.7]},
             {"text": "1-1. 데이터모델링의이해…… 4", "confidence": None, "box": [153.7, 891.4, 1303.7, 944.7]}]
    assert join_lines(sort_lines(lines)) == "1. 데이터모델링의이해\n1-1. 데이터모델링의이해…… 4"


def test_duplicate_nested_table_keeps_higher_score():
    """SQLD 요약노트 10쪽: 같은 표를 좁게(0.72)·넓게(0.64, 옆 SQL 상자까지) 두 번 잡았다. 점수 높은 쪽만 남긴다."""
    from app.pipeline.layout import drop_duplicate_tables

    small = {"type": "table", "score": 0.7166, "bbox": [14.9, 1210.5, 265.8, 1371.8]}
    big = {"type": "table", "score": 0.6362, "bbox": [12.8, 1206.5, 714.4, 1379.7]}
    other = {"type": "table", "score": 0.71, "bbox": [383.4, 1397.8, 736.4, 1483.3]}
    text = {"type": "text", "score": 0.5, "bbox": [16, 1177, 450, 1200]}
    assert drop_duplicate_tables([text, big, small, other]) == [text, small, other]
    # 넓은 쪽 점수가 더 높으면 넓은 쪽을 남긴다
    big2 = {**big, "score": 0.9}
    assert drop_duplicate_tables([big2, small]) == [big2]


def test_composite_image_with_table_is_split_into_parts():
    """SQLD 요약노트 10쪽: "SQL 상자 → 결과표" 두 쌍(2×2)이 그림 하나로 잡혔다. 그림 안 표가 있으면 묶음마다 블록으로 나눈다."""
    from app.pipeline.layout import split_composite_images

    boxes = [[35, 895, 253, 929], [37, 923, 142, 959],                       # SELECT 이름, 잔액+대출 / FROM 금융
             [487, 885, 528, 918], [567, 886, 640, 916],                      # 이름 | 잔액+대출
             [483, 928, 533, 956], [633, 922, 716, 954],                      # 김민수 | Null
             [482, 968, 533, 995], [583, 970, 625, 993],                      # 최철수 | -500
             [36, 1032, 321, 1062], [37, 1057, 141, 1093],                    # SELECT 이름, 잔액+NVL(대출, 0) / FROM 금융
             [488, 1030, 527, 1059], [566, 1027, 640, 1060]]                  # 아래 표 (이미 표 블록)

    class Engines:
        def detect_text(self, img):
            return boxes

    img = {"type": "image", "label": "image", "score": 0.8, "bbox": [10.8, 864.4, 701.2, 1132.9], "source": "text-layer"}
    table = {"type": "table", "label": "table", "score": 0.7, "bbox": [453.1, 1010.9, 646.0, 1132.8], "source": "text-layer"}
    out = split_composite_images(Engines(), None, [img, table])
    assert img not in out and table in out
    parts = sorted((b for b in out if b is not table), key=lambda b: (b["bbox"][1], b["bbox"][0]))
    assert [b["type"] for b in parts] == ["table", "text", "text"]  # 위 결과표, 위 SQL, 아래 SQL
    # 표가 안 들어 있는 보통 그림은 그대로
    photo = {**img, "bbox": [0, 0, 300, 300]}
    assert split_composite_images(Engines(), None, [photo]) == [photo]


def test_diagram_text_blocks_are_absorbed_into_image():
    """SQLD 요약노트 9쪽 "트랜젝션의 특징" 도식: 그림 안·그림 아래 가장자리의 설명 글 블록을 그림 하나로 합친다."""
    from app.pipeline.layout import absorb_diagram_text

    img = {"type": "image", "label": "image", "score": 0.8, "bbox": [786.5, 1758.8, 1477.0, 2062.7]}

    def text(b):
        return {"type": "text", "label": "text", "score": 0.5, "bbox": b}

    caption = {"type": "caption", "label": "caption", "score": 0.6, "bbox": [765.5, 1734.1, 925.2, 1757.2]}
    inner, right, left = text([1227.9, 1846.1, 1474.8, 1956.1]), text([1203.9, 2062.6, 1479.0, 2115.8]), text([770.6, 2069.6, 1032.2, 2147.9])
    far = text([20, 2250, 700, 2300])  # 떨어진 본문은 그대로
    out = absorb_diagram_text([caption, img, inner, right, left, far])
    assert out == [caption, img, far]
    assert img["bbox"] == [770.6, 1758.8, 1479.0, 2147.9]

    # 안에 글 블록이 없는 그림은 아래에 붙은 글(그림 설명)도 합치지 않는다
    photo = {"type": "image", "label": "image", "score": 0.8, "bbox": [0, 0, 300, 300]}
    below = text([0, 302, 300, 330])
    assert absorb_diagram_text([photo, below]) == [photo, below]


def test_image_block_keeps_pdf_text_over_ocr():
    from app.pipeline.processors.image import merge_text_layer

    ocr = [{"text": "트랜젝션실행전DB데이터에", "confidence": 0.9, "box": [440, 87, 690, 110]},
           {"text": "원자성", "confidence": 0.99, "box": [130, 40, 190, 65]}]
    stored = [{"text": "트랜젝션 실행전 DB 데이터에", "confidence": None, "box": [1227.9, 1846.1, 1474.8, 1868.0]}]
    out = merge_text_layer(ocr, stored, (786.5, 1758.8))
    assert [l["text"] for l in out] == ["원자성", "트랜젝션 실행전 DB 데이터에"]


def test_stacked_ruled_tables_are_split():
    """오류 리스트 10행: 모델 테스트5.pdf p8-b048 — 위아래로 붙은 선 있는 표 3개가 표 하나(8행)로 잡혔다.
    빈 가로 띠 위아래에 테두리 선이 있으면 표마다 나눈다. 선 없는 표(행 사이만 빈 것)는 나누지 않는다."""
    import numpy as np

    from app.pipeline.layout import split_stacked_tables

    page = np.full((400, 300, 3), 255, np.uint8)

    def ruled(y1, y2, x1=20, x2=280):
        page[y1, x1:x2] = 0
        page[y2, x1:x2] = 0
        page[y1:y2 + 1, x1] = 0
        page[y1:y2 + 1, x2 - 1] = 0
        page[(y1 + y2) // 2, x1:x2] = 0
        page[y1 + 8:y1 + 14, x1 + 20:x1 + 60] = 0  # 글자

    ruled(10, 120)
    ruled(131, 200, 20, 240)  # 폭이 다른 표
    ruled(211, 330)
    block = {"type": "table", "bbox": [15.0, 5.0, 285.0, 335.0]}
    out = split_stacked_tables([block], page)
    assert len(out) == 3 and all(b["split_from"] == block["bbox"] and b["type"] == "table" for b in out)
    assert [round(b["bbox"][1]) for b in out] == [10, 131, 211]

    # 좌우: 표 → 화살표(점선) → 표 → 설명 글. 표는 표로, 화살표는 그림, PDF 글자가 있는 조각은 글 블록으로 (p8-b027, p10-b013)
    side = np.full((140, 700, 3), 255, np.uint8)

    def boxed(x1, x2, y1=10, y2=120):
        side[y1, x1:x2] = 0
        side[y2, x1:x2] = 0
        side[y1:y2 + 1, x1] = 0
        side[y1:y2 + 1, x2 - 1] = 0
        side[y1 + 20:y1 + 30, x1 + 10:x1 + 40] = 0

    boxed(10, 200)
    for x in range(230, 300, 20):
        side[60:70, x:x + 12] = 0  # 점선 화살표
    boxed(330, 500)
    side[60:72, 540:680] = 0  # 설명 글 (선 아님: 높이가 있는 덩어리)
    for x in range(540, 680, 6):
        side[60:72, x] = 255
    out = split_stacked_tables([{"type": "table", "bbox": [5.0, 5.0, 690.0, 130.0]}], side, text_boxes=[[545, 60, 675, 72]])
    assert [b["type"] for b in out] == ["table", "image", "table", "text"]

    # 선 없는 표: 글자 줄 사이가 비어 있어도 나누지 않는다
    plain = np.full((200, 300, 3), 255, np.uint8)
    for y in (20, 70, 120, 170):
        plain[y:y + 12, 30:120] = 0
        plain[y:y + 12, 160:260] = 0
    assert split_stacked_tables([{"type": "table", "bbox": [10.0, 10.0, 290.0, 190.0]}], plain) == \
        [{"type": "table", "bbox": [10.0, 10.0, 290.0, 190.0]}]
