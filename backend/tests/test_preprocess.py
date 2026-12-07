"""
[전처리 테스트] 파일 형식별로 "페이지 목록"이 올바르게 만들어지는지 확인한다.
"""
import struct

import pytest

from app.pipeline.errors import PipelineError
from app.pipeline.hwp import decode_para_text, parse_hwp_records, parse_hwpx
from app.pipeline.preprocess import pdf_words_in_bbox, preprocess
from app.pipeline.storage import DocStorage
from tests import samples


@pytest.fixture
def storage(settings):
    import uuid

    st = DocStorage(settings.STORAGE_DIR, str(uuid.uuid4()))
    st.create_dirs()
    return st


def test_png_becomes_one_page(tmp_path, storage, settings):
    path = samples.make_document_image(tmp_path / "doc.png")
    prepared = preprocess(path, "png", storage, settings)
    assert prepared["kind"] == "image"
    assert prepared["pages"] == [{"page": 1, "width": 1240, "height": 1754, "text_layer": False, "scale": 1.0}]
    assert storage.page_image(1).exists()


def test_jpg_becomes_one_page(tmp_path, storage, settings):
    from PIL import Image

    path = tmp_path / "doc.jpg"
    Image.open(samples.make_document_image(tmp_path / "doc.png")).save(path, "JPEG")
    prepared = preprocess(path, "jpg", storage, settings)
    assert len(prepared["pages"]) == 1


def test_digital_pdf_has_text_layer(tmp_path, storage, settings):
    path = samples.make_digital_pdf(tmp_path / "digital.pdf", pages=2)
    prepared = preprocess(path, "pdf", storage, settings)
    assert [p["page"] for p in prepared["pages"]] == [1, 2]
    assert all(p["text_layer"] for p in prepared["pages"])  # 디지털 원본 → OCR 대신 직접 추출 대상
    assert storage.page_image(2).exists()


def test_text_layer_words_extracted_inside_bbox(tmp_path, storage, settings):
    path = samples.make_digital_pdf(tmp_path / "digital.pdf")
    prepared = preprocess(path, "pdf", storage, settings)
    page = prepared["pages"][0]
    lines = pdf_words_in_bbox(path, 1, [0, 0, page["width"], page["height"]], page["scale"])
    text = "\n".join(l["text"] for l in lines)
    assert "텍스트 레이어에서 직접 추출되는 문장입니다." in text
    assert all(l["confidence"] is None for l in lines)  # OCR 이 아니므로 confidence 없음


def test_scanned_pdf_has_no_text_layer(tmp_path, storage, settings):
    img = samples.make_document_image(tmp_path / "doc.png")
    path = samples.make_scanned_pdf(tmp_path / "scan.pdf", img)
    prepared = preprocess(path, "pdf", storage, settings)
    assert prepared["pages"][0]["text_layer"] is False  # 스캔본 → OCR 대상


def test_corrupted_pdf_fails_in_preprocess(tmp_path, storage, settings):
    path = samples.make_corrupted_pdf(tmp_path / "bad.pdf")
    with pytest.raises(PipelineError) as e:
        preprocess(path, "pdf", storage, settings)
    assert e.value.stage == "preprocess" and e.value.reason == "corrupted_file"


def test_corrupted_image_fails_in_preprocess(tmp_path, storage, settings):
    path = tmp_path / "bad.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 100)
    with pytest.raises(PipelineError) as e:
        preprocess(path, "png", storage, settings)
    assert e.value.reason == "corrupted_file"


def test_too_many_pages(tmp_path, storage, settings):
    settings.MAX_PAGES = 2
    path = samples.make_digital_pdf(tmp_path / "many.pdf", pages=3)
    with pytest.raises(PipelineError) as e:
        preprocess(path, "pdf", storage, settings)
    assert e.value.reason == "too_many_pages"
    assert "2페이지" in e.value.message  # 안내 문장의 숫자도 설정값에서 온다


# ---------------- HWPX / HWP ----------------


def test_hwpx_parse_text_title_table_header(tmp_path):
    blocks = parse_hwpx(samples.make_hwpx(tmp_path / "doc.hwpx"))
    assert [b["type"] for b in blocks] == ["header", "title", "text", "table", "text"]
    assert blocks[1]["text"] == "HWPX 문서 제목"  # "개요 1" 스타일 → title
    assert blocks[2]["text"] == "첫 번째 문단입니다. 이어지는\t글자."
    table = blocks[3]["table"]
    assert (table["n_rows"], table["n_cols"]) == (3, 3)
    first = next(c for c in table["cells"] if c["text"] == "구분")
    assert (first["row"], first["col"], first["colspan"]) == (0, 0, 2)  # 병합 셀 정보 유지
    q1 = next(c for c in table["cells"] if c["text"] == "1분기")
    assert q1["rowspan"] == 2


def test_hwpx_preprocess_has_no_page_size(tmp_path, storage, settings):
    prepared = preprocess(samples.make_hwpx(tmp_path / "doc.hwpx"), "hwpx", storage, settings)
    # [규칙 3] 좌표/페이지 크기를 모르면 추측하지 않고 null
    assert prepared["pages"][0]["width"] is None and prepared["pages"][0]["height"] is None


def test_broken_hwpx_fails(tmp_path, storage, settings):
    path = tmp_path / "bad.hwpx"
    path.write_bytes(b"PK\x03\x04 not really a zip")
    with pytest.raises(PipelineError):
        preprocess(path, "hwpx", storage, settings)


def _record(tag: int, level: int, data: bytes) -> bytes:
    """HWP 레코드 하나를 바이트로 만든다 (헤더 = 태그 10비트 | 깊이 10비트 | 크기 12비트)."""
    return struct.pack("<I", tag | (level << 10) | (len(data) << 20)) + data


def _text(s: str) -> bytes:
    return s.encode("utf-16-le")


def test_hwp_binary_records_paragraph_and_table():
    """
    실제 .hwp 파일은 한글 프로그램 없이 만들 수 없어서, 본문 레코드를 직접 조립해 파서를 검사한다.
    문단 → 표(2x2, 첫 행 병합) → 문단
    """
    table_ctrl = b"tbl "[::-1] + b"\0" * 4
    table_rec = struct.pack("<IHH", 0, 2, 2)

    def cell(col, row, colspan, rowspan):
        return struct.pack("<HHI", 1, 0, 0) + struct.pack("<HHHH", col, row, colspan, rowspan) + b"\0" * 8

    ctrl_char = struct.pack("<H", 11) + b"\0" * 14  # 표 자리의 확장 제어 문자 (8글자 크기) → 건너뛰어야 함
    data = b"".join(
        [
            _record(66, 0, b"\0" * 8),
            _record(67, 1, _text("첫 문단\r")),
            _record(66, 0, b"\0" * 8),
            _record(67, 1, ctrl_char + _text("\r")),
            _record(71, 1, table_ctrl),
            _record(77, 2, table_rec),
            _record(72, 2, cell(0, 0, 2, 1)),
            _record(66, 2, b"\0" * 8),
            _record(67, 3, _text("제목칸")),
            _record(72, 2, cell(0, 1, 1, 1)),
            _record(66, 2, b"\0" * 8),
            _record(67, 3, _text("A")),
            _record(72, 2, cell(1, 1, 1, 1)),
            _record(66, 2, b"\0" * 8),
            _record(67, 3, _text("B")),
            _record(66, 0, b"\0" * 8),
            _record(67, 1, _text("끝 문단\r")),
        ]
    )
    blocks = parse_hwp_records(data)
    assert [b["type"] for b in blocks] == ["text", "table", "text"]
    assert blocks[0]["text"] == "첫 문단"
    cells = blocks[1]["table"]["cells"]
    assert [(c["row"], c["col"], c["colspan"], c["text"]) for c in cells] == [(0, 0, 2, "제목칸"), (1, 0, 1, "A"), (1, 1, 1, "B")]
    assert blocks[2]["text"] == "끝 문단"


def test_hwp_para_text_skips_control_chars():
    data = _text("가") + struct.pack("<H", 11) + b"\0" * 14 + _text("나") + struct.pack("<H", 9) + b"\0" * 14 + _text("다")
    assert decode_para_text(data) == "가나\t다"


def test_text_layer_spaces_from_letter_gaps(tmp_path):
    """SQLD 요약노트: PDF 에 "데이터모델링의이해" 처럼 공백 없이 저장됐지만 글자 위치는 띄어져 있었다 → 띄어쓰기를 살린다."""
    import pymupdf
    from app.pipeline.preprocess import pdf_words_in_bbox

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    x = 20
    for word in ("ABC", "DEF"):
        for ch in word:
            page.insert_text((x, 50), ch, fontsize=16)
            x += 10  # 같은 낱말 안: 글자 폭과 거의 붙음
        x += 3.5  # 낱말 사이: 공백 문자 없이 글자 크기의 0.2 배쯤 벌어짐 (PyMuPDF 기본 단어 나누기는 못 찾는 폭)
    doc.save(tmp_path / "t.pdf")
    lines = pdf_words_in_bbox(tmp_path / "t.pdf", 1, [0, 0, 400, 200], 1.0)
    assert [l["text"] for l in lines] == ["ABC DEF"]


def test_text_hidden_under_opaque_picture_is_skipped(tmp_path):
    """SQLD 요약노트 3쪽: 표 그림 뒤에 숨은 예전 안내문 글자가 블록으로 나왔다. 불투명한 큰 그림에 덮인 글자는 뺀다.
    투명 부분이 있는 그림(테두리 상자 PNG) 안의 글자는 보이므로 그대로 둔다."""
    import pymupdf
    from app.pipeline.preprocess import pdf_words_in_bbox

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((20, 50), "visible", fontsize=12)
    page.insert_text((20, 150), "hidden", fontsize=12)
    page.insert_text((220, 150), "framed", fontsize=12)
    opaque = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), 0)
    opaque.clear_with(255)
    page.insert_image(pymupdf.Rect(10, 100, 110, 200), pixmap=opaque)  # 글자 위에 덮는 불투명 그림
    clear = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), 1)  # 투명 그림
    clear.clear_with(0)
    page.insert_image(pymupdf.Rect(210, 100, 310, 200), pixmap=clear)
    doc.save(tmp_path / "t.pdf")
    texts = [l["text"] for l in pdf_words_in_bbox(tmp_path / "t.pdf", 1, [0, 0, 400, 300], 1.0)]
    assert "visible" in texts and "framed" in texts and "hidden" not in texts


def test_punctuation_only_text_layer_falls_back_to_ocr(tmp_path):
    """SQLD 요약노트 3쪽: 그림으로 된 표 영역에 PDF 글자는 "," 하나뿐이었는데, 그걸 그대로 써서 OCR 을 건너뛰고 칸이 비었다."""
    from types import SimpleNamespace
    import numpy as np
    import pymupdf
    from app.pipeline.processors import common

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((50, 50), ",", fontsize=12)
    page.insert_text((50, 250), "본문 글자", fontsize=12, fontname="korea")
    doc.save(tmp_path / "t.pdf")

    called = []
    ctx = SimpleNamespace(pdf_path=tmp_path / "t.pdf", page_info=lambda n: {"scale": 1.0})
    orig = common.ocr_lines
    common.ocr_lines = lambda c, crop: called.append(1) or [{"text": "표 글자", "confidence": 0.9, "box": [0, 0, 10, 10]}]
    try:
        crop = np.zeros((10, 10, 3), np.uint8)
        lines, source = common.read_lines(ctx, {"source": "text-layer", "page": 1, "bbox": [0, 0, 400, 100]}, crop, (0, 0))
        assert source == "ocr" and called
        lines, source = common.read_lines(ctx, {"source": "text-layer", "page": 1, "bbox": [0, 200, 400, 300]}, crop, (0, 200))
        assert source == "text-layer" and "본문" in lines[0]["text"]
    finally:
        common.ocr_lines = orig


# ---------------- HWP 그림 (표 안의 그림, 그림 파일 연결) ----------------

_JPG = b"\xff\xd8\xff\xe0" + b"jpgdata"


def _picture_rec(level, bin_id):
    """그림 기록(SHAPE_COMPONENT_PICTURE): 71번째 바이트에 그림 번호(UINT16)."""
    return _record(85, level, b"\0" * 71 + struct.pack("<H", bin_id) + b"\0" * 18)


def test_hwp_picture_inside_table_cell():
    """
    실제 사례(정부 보도자료 .hwp): 인포그래픽 그림이 표 칸 안에 들어 있어 그림 블록이 하나도 나오지 않았다.
    표 칸 안의 그림은 표 바로 뒤에 그림 블록으로 꺼내고, 그림 번호로 그림 파일을 찾아 담는다.
    """
    data = b"".join([
        _record(66, 0, b"\0" * 8),
        _record(71, 1, b"tbl "[::-1] + b"\0" * 4),
        _record(77, 2, struct.pack("<IHH", 0, 1, 1)),
        _record(72, 2, struct.pack("<HHI", 1, 0, 0) + struct.pack("<HHHH", 0, 0, 1, 1) + b"\0" * 8),
        _record(66, 2, b"\0" * 8),
        _record(67, 3, _text("칸 글자")),
        _record(71, 3, b"gso "[::-1] + b"\0" * 4),  # 칸 안의 그림 개체
        _picture_rec(5, 1),
        _record(66, 0, b"\0" * 8),
        _record(67, 1, _text("표 다음 문단\r")),
    ])
    blocks = parse_hwp_records(data, {1: (_JPG, "jpg")})
    assert [b["type"] for b in blocks] == ["table", "image", "text"]
    assert blocks[0]["table"]["cells"][0]["text"] == "칸 글자"  # 표 글자는 그대로
    assert blocks[1]["image_bytes"] == _JPG and blocks[1]["image_ext"] == "jpg"


def test_hwp_group_of_pictures_and_missing_file():
    """묶음 개체 안의 그림은 그림마다 블록. 그림 파일을 못 찾으면 이미지 없이 자리만 남긴다 (지금까지와 같은 동작)."""
    data = b"".join([
        _record(66, 0, b"\0" * 8),
        _record(71, 1, b"gso "[::-1] + b"\0" * 4),
        _picture_rec(3, 1),
        _picture_rec(3, 9),  # 없는 번호
    ])
    blocks = parse_hwp_records(data, {1: (_JPG, "jpg")})
    assert [(b["type"], b["image_bytes"]) for b in blocks] == [("image", _JPG), ("image", None)]
    assert parse_hwp_records(data)[0]["image_bytes"] is None  # 그림 목록 없이 부르면 자리만


class _FakeOle:
    def __init__(self, streams):
        self.streams = streams

    def exists(self, name):
        return name in self.streams

    def openstream(self, name):
        import io

        return io.BytesIO(self.streams[name])


def _bin_data(attr, bin_id, ext):
    return _record(18, 0, struct.pack("<HHH", attr, bin_id, len(ext)) + _text(ext))


def test_hwp_bin_items_compression_modes():
    """
    그림 목록(DocInfo BIN_DATA) → {그림 번호: (바이트, 확장자)}. 번호는 나온 순서(1부터), 파일 이름은 16진수 4자리.
    실제 사례: jpg 는 "압축 안 함"(속성 0x21), bmp 는 "문서 설정 따름"(0x01, 문서가 압축이면 압축)으로 섞여 있었다.
    바깥 파일 연결(종류 0)과 벡터 그림(wmf)은 뺀다.
    """
    import zlib

    from app.pipeline.hwp import _bin_items

    bmp = b"BM" + b"\0" * 20
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed_bmp = comp.compress(bmp) + comp.flush()
    doc_info = b"".join([_bin_data(0x21, 1, "jpg"), _bin_data(0x01, 2, "bmp"), _bin_data(0x00, 3, "png"),
                         _bin_data(0x01, 0x0A, "wmf")])
    comp = zlib.compressobj(9, zlib.DEFLATED, -15)
    ole = _FakeOle({"DocInfo": comp.compress(doc_info) + comp.flush(), "BinData/BIN0001.jpg": _JPG,
                    "BinData/BIN0002.bmp": packed_bmp, "BinData/BIN000A.wmf": b"wmf"})
    assert _bin_items(ole, doc_compressed=True) == {1: (_JPG, "jpg"), 2: (bmp, "bmp")}


def test_hwpx_picture_inside_table_cell(tmp_path):
    """HWPX 도 표 칸 안의 그림을 표 바로 뒤에 그림 블록으로 꺼낸다."""
    import zipfile

    hp = "http://www.hancom.co.kr/hwpml/2011/paragraph"
    hc = "http://www.hancom.co.kr/hwpml/2011/core"
    cell = ('<hp:tc><hp:subList><hp:p><hp:run><hp:t>칸</hp:t>'
            f'<hp:pic><hc:img xmlns:hc="{hc}" binaryItemIDRef="image1"/></hp:pic></hp:run></hp:p></hp:subList>'
            '<hp:cellAddr colAddr="0" rowAddr="0"/><hp:cellSpan colSpan="1" rowSpan="1"/></hp:tc>')
    section = (f'<?xml version="1.0" encoding="UTF-8"?><hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section" xmlns:hp="{hp}">'
               f'<hp:p><hp:run><hp:tbl rowCnt="1" colCnt="1"><hp:tr>{cell}</hp:tr></hp:tbl></hp:run></hp:p></hs:sec>')
    path = tmp_path / "pic.hwpx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/hwp+zip")
        zf.writestr("Contents/section0.xml", section)
        zf.writestr("BinData/image1.png", b"\x89PNG\r\n\x1a\nxx")
    blocks = parse_hwpx(path)
    assert [b["type"] for b in blocks] == ["table", "image"]
    assert blocks[1]["image_bytes"].startswith(b"\x89PNG") and blocks[1]["image_ext"] == "png"


def test_hwp_picture_only_table_becomes_picture():
    """그림만 담고 칸 글자가 하나도 없는 표(그림을 놓으려고 쓴 틀)는 빈 표 대신 그림만 남긴다."""
    data = b"".join([
        _record(66, 0, b"\0" * 8),
        _record(71, 1, b"tbl "[::-1] + b"\0" * 4),
        _record(77, 2, struct.pack("<IHH", 0, 1, 1)),
        _record(72, 2, struct.pack("<HHI", 1, 0, 0) + struct.pack("<HHHH", 0, 0, 1, 1) + b"\0" * 8),
        _record(66, 2, b"\0" * 8),
        _record(71, 3, b"gso "[::-1] + b"\0" * 4),
        _picture_rec(5, 1),
    ])
    blocks = parse_hwp_records(data, {1: (_JPG, "jpg")})
    assert [b["type"] for b in blocks] == ["image"]


def test_text_layer_control_chars_are_spaces(tmp_path):
    """한글(HWP)에서 만든 PDF 는 띄어쓰기 자리에 \\x01 이 들어 있어 화면에 "AI⊠ Index⊠" 처럼 네모로 보였다. 공백으로 보고 버린다."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), "\x01 \x01 AI\x01 Index\x01 2025의\x01 주요", fontsize=14, fontname="korea")  # 실제 PDF 모양
    path = tmp_path / "ctrl.pdf"
    doc.save(path)
    lines = pdf_words_in_bbox(path, 1, [0, 0, page.rect.width, page.rect.height], 1.0)
    text = " ".join(l["text"] for l in lines)
    assert "\x01" not in text
    assert text.split() == ["AI", "Index", "2025의", "주요"]


def test_control_chars_cleaned_from_saved_results():
    """이미 처리된 예전 결과에 남은 \\x01 도 화면·결과 파일에서는 띄어쓰기로 보인다 (merge.load_results 에서 정리)."""
    from app.pipeline.merge import clean_result, strip_control_chars

    assert strip_control_chars("AI\x01 Index\x01 2025의\x01 주요") == "AI Index 2025의 주요"
    assert strip_control_chars("\x01 \x01 \x01 AI\x01 Index") == "AI Index"
    assert strip_control_chars("Index\x012025") == "Index 2025"
    assert strip_control_chars("칸1\t칸2\n둘째  줄") == "칸1\t칸2\n둘째  줄"  # 탭·줄바꿈·원래 공백은 그대로
    r = clean_result({"text": "A\x01 B", "lines": [{"text": "\x01 C"}], "confidence": None})
    assert r == {"text": "A B", "lines": [{"text": "C"}], "confidence": None}


def test_transparent_image_flattened_on_white(tmp_path, storage):
    """
    실제 사례(교육부 보도자료 .hwpx 배너 "국민안전 플러스"): 54% 가 투명한 PNG 의 투명 픽셀 값이 (0,0,0) 이라
    RGB 로 바꾸면 검정 바탕이 되어 화면 색이 원본과 달랐고, OCR 이 "플러스" 를 놓쳤다. 투명 부분은 흰 바탕에 얹는다.
    """
    import numpy as np
    from PIL import Image

    from app.pipeline.preprocess import flatten_on_white, preprocess

    rgba = np.zeros((40, 60, 4), np.uint8)  # 전부 투명 + 색 값 (0,0,0)
    rgba[10:30, 10:50] = (250, 200, 60, 255)  # 가운데만 불투명한 노란 글자 자리
    im = Image.fromarray(rgba, "RGBA")
    out = np.asarray(flatten_on_white(im))
    assert out[0, 0].tolist() == [255, 255, 255] and out[20, 20].tolist() == [250, 200, 60]
    assert np.asarray(flatten_on_white(Image.new("RGB", (5, 5), (10, 20, 30))))[0, 0].tolist() == [10, 20, 30]  # 불투명 그림은 그대로

    path = tmp_path / "logo.png"
    im.save(path)
    preprocess(path, "png", storage, None)
    page = np.asarray(Image.open(storage.page_image(1)))
    assert page[0, 0].tolist() == [255, 255, 255]  # 올린 투명 PNG 도 흰 바탕


def test_interleaved_pdf_lines_are_merged_left_to_right():
    """오류 리스트 17행: 모델 테스트5.pdf 꼬리말 "- 10 -" 가 "- - 10" 으로 나왔다.
    PDF 안에 양쪽 "-" 두 개가 한 줄, "10" 이 다른 줄로 저장돼 있었다. 같은 높이에서 가로로 끼어 있으면 한 줄로 합친다.
    같은 높이라도 가로로 떨어진 두 단은 합치지 않는다."""
    from app.pipeline.preprocess import _merge_interleaved_lines

    dashes = [(0, 259.5, 768.5, 262.9, 778.2, "-"), (1, 277.0, 768.5, 280.5, 778.2, "-")]
    ten = [(0, 265.5, 768.7, 274.7, 777.7, "10")]
    assert [" ".join(w[5] for w in g) for g in _merge_interleaved_lines([dashes, ten])] == ["- 10 -"]

    left = [(0, 50, 100, 200, 110, "왼쪽 단")]
    right = [(0, 300, 100, 450, 110, "오른쪽 단")]
    assert [" ".join(w[5] for w in g) for g in _merge_interleaved_lines([left, right])] == ["왼쪽 단", "오른쪽 단"]


def test_footer_box_grows_along_its_row(tmp_path):
    """모델 테스트5.pdf 9쪽: 레이아웃이 쪽번호 상자를 "9" 만 덮게 잡아 양쪽 "-" 가 사라졌다.
    머리말·꼬리말은 같은 줄 바로 옆 단어까지 가져온다. 다른 글 블록 안 단어는 가져오지 않는다."""
    import pymupdf

    from app.pipeline.preprocess import pdf_words_in_bbox

    pdf = tmp_path / "f.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=540, height=800)
    page.insert_text((259.5, 776), "-", fontsize=10)
    page.insert_text((268, 776), "9", fontsize=10)
    page.insert_text((277, 776), "-", fontsize=10)
    page.insert_text((320, 776), "본문", fontname="korea", fontsize=10)
    doc.save(pdf)
    scale = 2.0
    only_nine = [267 * scale, 766 * scale, 273 * scale, 778 * scale]
    texts = lambda ls: " ".join(l["text"] for l in ls)  # noqa: E731
    assert texts(pdf_words_in_bbox(pdf, 1, only_nine, scale)) == "9"
    other = [[315 * scale, 760 * scale, 400 * scale, 780 * scale]]  # "본문" 은 다른 블록 것
    assert texts(pdf_words_in_bbox(pdf, 1, only_nine, scale, grow_row_exclude=other)) == "- 9 -"
