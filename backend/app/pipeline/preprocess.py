"""
[전처리 단계 — 이 파일이 하는 일]
업로드된 파일을 형식에 상관없이 "페이지 목록"이라는 같은 모양으로 바꾼다.
  - png/jpg : 그대로 1페이지 이미지
  - pdf     : 페이지마다 이미지로 변환(PyMuPDF). 글자 정보(텍스트 레이어)가 있는 페이지인지도 표시해 둔다
  - hwp/hwpx: 직접 파싱(hwp.py)해서 문단·표 목록을 얻는다. 페이지 이미지와 좌표는 없다

[왜 이렇게 나눴는지]
1단계(구조 분석)부터는 "페이지 이미지 + 페이지 정보"만 알면 되도록 만들기 위해서다.
새 형식을 지원하려면 이 파일에 변환 함수 하나만 추가하면 되고, 1~3단계 코드는 바꿀 필요가 없다.

PDF 텍스트 레이어: 워드 등에서 "PDF 로 저장"한 디지털 원본에는 글자가 글자 그대로 들어 있다.
이런 페이지는 OCR 보다 직접 꺼내는 편이 빠르고 100% 정확하다. 스캔본(종이를 찍은 사진)에는 글자 정보가 없어서 OCR 해야 한다.
"""
import unicodedata
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

from app.config import Settings
from app.pipeline.errors import PipelineError, user_message
from app.pipeline.hwp import parse_hwp, parse_hwpx
from app.pipeline.storage import DocStorage

IMAGE_TYPES = ("png", "jpg")


def preprocess(file_path: Path, file_type: str, storage: DocStorage, settings: Settings) -> dict:
    """
    받는 값: 원본 파일 경로, 파일 형식(png/jpg/pdf/hwp/hwpx), 저장소, 설정
    돌려주는 값:
      {"kind": "image"|"pdf"|"hwp",
       "pages": [{"page": 1, "width": 1240, "height": 1754, "text_layer": False, "scale": 1.0}],
       "hwp_blocks": [...] 또는 None}
    실패하면 PipelineError(stage="preprocess") 를 던진다.
    """
    storage.create_dirs()
    if file_type in IMAGE_TYPES:
        return _from_image(file_path, storage)
    if file_type == "pdf":
        return _from_pdf(file_path, storage, settings)
    if file_type in ("hwp", "hwpx"):
        blocks = parse_hwpx(file_path) if file_type == "hwpx" else parse_hwp(file_path)
        if not blocks:
            raise PipelineError("preprocess", "empty_document", user_message("empty_document"))
        # [규칙 3] HWP 는 페이지 크기·좌표를 알 수 없으므로 null 로 둔다 (A4 크기 등으로 추측하지 않는다)
        return {"kind": "hwp", "pages": [{"page": 1, "width": None, "height": None, "text_layer": True, "scale": None}], "hwp_blocks": blocks}
    raise PipelineError("preprocess", "corrupted_file", user_message("corrupted_file"))


def flatten_on_white(im: Image.Image) -> Image.Image:
    """
    그림 → RGB. 투명한 부분은 흰 바탕에 얹는다 (문서·화면에서 투명 부분은 흰 종이가 비쳐 보이므로).
    convert("RGB") 만 하면 투명 정보를 버리고 그 자리에 숨어 있던 색 값이 드러난다.
    실제 사례(교육부 보도자료 .hwpx 배너 "국민안전 플러스"): 54% 가 투명한 PNG 인데 투명 픽셀 값이 (0,0,0) 이라 검정 바탕이 되었고,
    검정 바탕에 노란 "플러스" 를 OCR 이 조각내 버렸다. 흰 바탕에 얹으니 "국민안전 플러스" 를 바른 순서로 읽었다.
    """
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        white.alpha_composite(rgba)
        return white.convert("RGB")
    return im.convert("RGB")


def _from_image(file_path: Path, storage: DocStorage) -> dict:
    """이미지 파일 → 1페이지. 깨진 파일은 여기서 걸러낸다."""
    try:
        with Image.open(file_path) as img:
            img.load()  # 실제로 픽셀을 끝까지 읽어 본다. open 만 하면 파일 앞부분만 보고 성공해서, 뒤가 잘린 파일을 못 걸러낸다
            # 휴대폰 사진은 "회전 정보(EXIF)"만 붙어 있고 픽셀은 누워 있는 경우가 많다. 실제로 돌려서 저장해야 좌표가 맞는다
            img = flatten_on_white(ImageOps.exif_transpose(img))  # 투명 PNG 는 흰 바탕에 (검정이 되지 않게)
            img.save(storage.page_image(1))
            width, height = img.size
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise PipelineError("preprocess", "corrupted_file", user_message("corrupted_file")) from e
    return {"kind": "image", "pages": [{"page": 1, "width": width, "height": height, "text_layer": False, "scale": 1.0}], "hwp_blocks": None}


def _from_pdf(file_path: Path, storage: DocStorage, settings: Settings) -> dict:
    """PDF → 페이지마다 PNG. 텍스트 레이어 유무도 함께 기록한다."""
    try:
        doc = pymupdf.open(file_path)
    except Exception as e:  # PyMuPDF 는 손상 종류에 따라 여러 오류를 던져서 넓게 잡는다
        raise PipelineError("preprocess", "corrupted_file", user_message("corrupted_file")) from e

    with doc:
        if doc.needs_pass:
            raise PipelineError("preprocess", "encrypted", user_message("encrypted"))
        if doc.page_count == 0:
            raise PipelineError("preprocess", "corrupted_file", user_message("corrupted_file"))
        if doc.page_count > settings.MAX_PAGES:
            # 업로드 API 에서도 검사하지만, 다른 경로로 들어온 파일도 막기 위해 한 번 더 검사한다
            raise PipelineError("preprocess", "too_many_pages", user_message("too_many_pages", max_pages=settings.MAX_PAGES))

        # PDF 좌표 단위는 1/72인치(포인트). 이미지로 바꾸면 DPI/72 배 커지므로, 나중에 좌표를 맞출 때 이 배율이 필요하다
        scale = settings.PDF_RENDER_DPI / 72
        pages = []
        for page in doc:
            try:
                pix = page.get_pixmap(dpi=settings.PDF_RENDER_DPI)
                pix.save(storage.page_image(page.number + 1))
                text_layer = len(page.get_text().strip()) >= settings.PDF_TEXT_LAYER_MIN_CHARS
            except Exception as e:
                raise PipelineError("preprocess", "corrupted_file", user_message("corrupted_file")) from e
            pages.append({"page": page.number + 1, "width": pix.width, "height": pix.height, "text_layer": text_layer, "scale": scale})
    return {"kind": "pdf", "pages": pages, "hwp_blocks": None}


# 글자 사이 빈칸이 글자 크기의 이 비율보다 넓으면, 공백 문자가 없어도 띄어 쓴 것으로 본다.
# 같은 낱말 안 글자 사이는 -0.03~0.03 정도, 띄어 쓴 자리는 0.2 이상이었다 (SQLD 요약노트 목차, 크기 16pt 에서 -0.4~0.4 / 3.4~3.8pt)
GAP_SPACE_RATIO = 0.12


def _hidden_text_rects(page) -> list[list[float]]:
    """
    나중에 그려진 큰 그림에 덮여 화면에는 안 보이는 글자 위치 목록.
    (실제 사례: SQLD 요약노트 3쪽 — 표 그림 뒤에 예전 안내문 "이 <정처기 실기 요약노트 ...>" 가 글자로 남아 있어,
     화면에 없는 글이 별도 블록 p3-b011 로 나왔다)
    """
    log = page.get_bboxlog()
    # 투명 부분이 있는 그림(PNG 테두리 상자 등, smask 가 있는 그림)은 뒤 글자가 비쳐 보이므로 가리는 그림으로 보지 않는다
    # (같은 PDF 4쪽 "Baker 표기법" 의 "과목 / #과목명" 은 테두리 그림 안에 보이는 글자다)
    smask = {x[0]: x[1] for x in page.get_images(full=True)}
    opaque = [i["bbox"] for i in page.get_image_info(xrefs=True) if i.get("xref") and not smask.get(i["xref"])]

    def is_opaque(r):
        return any(all(abs(a - b) <= 1.0 for a, b in zip(r, o)) for o in opaque)

    images = [(i, r) for i, (kind, r) in enumerate(log) if kind == "fill-image" and is_opaque(r)]
    hidden = []
    for i, (kind, r) in enumerate(log):
        if "text" not in kind:
            continue
        h = max(r[3] - r[1], 1.0)
        cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        for j, im in images:
            if j > i and min(im[2] - im[0], im[3] - im[1]) >= 3 * h and im[0] <= cx <= im[2] and im[1] <= cy <= im[3]:
                hidden.append(list(r))
                break
    return hidden


def _words_with_gap_spaces(page) -> list[tuple]:
    """
    page.get_text("words") 와 같은 모양의 단어 목록을 글자 단위 정보(rawdict)로 만든다.
    공백 문자로 나누는 것에 더해, 공백 문자 없이 글자 사이를 벌려 띄어 쓴 곳도 나눈다.
    나중에 그려진 큰 그림에 덮여 화면에 안 보이는 글자는 뺀다 (_hidden_text_rects).
    (실제 사례: SQLD 요약노트 목차가 PDF 에 "데이터모델링의이해" 처럼 공백 없이 저장돼 있었는데,
     글자 위치로는 "데이터 모델링의 이해" 로 띄어져 있었다)
    """
    hidden = _hidden_text_rects(page)

    def is_hidden(box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in hidden)

    words = []
    for b_no, block in enumerate(page.get_text("rawdict")["blocks"]):
        for l_no, line in enumerate(block.get("lines", [])):
            current, prev, size, w_no = [], None, 0.0, 0
            pieces = []
            for span in line["spans"]:
                for ch in span["chars"]:
                    c, box = ch["c"], ch["bbox"]
                    # 제어 문자(\x01 등)는 공백처럼 단어를 나누고 버린다. 한글(HWP)에서 만든 PDF 는 띄어쓰기 자리에
                    # \x01 을 넣기도 해서, 그대로 두면 화면에 "AI⊠ Index⊠ 2025의⊠" 처럼 네모 상자로 보였다
                    if c.isspace() or unicodedata.category(c) == "Cc" or is_hidden(box):
                        if current:
                            pieces.append(current)
                        current, prev = [], None
                        continue
                    if prev is not None and box[0] - prev[2] > GAP_SPACE_RATIO * max(span["size"], 1.0):
                        pieces.append(current)
                        current = []
                    current.append((c, box))
                    prev = box
            if current:
                pieces.append(current)
            for piece in pieces:
                words.append((min(b[0] for _, b in piece), min(b[1] for _, b in piece), max(b[2] for _, b in piece),
                              max(b[3] for _, b in piece), "".join(c for c, _ in piece), b_no, l_no, w_no))
                w_no += 1
    return words


def pdf_words_in_bbox(pdf_path: Path, page_no: int, bbox_px, scale: float, grow_row_exclude: list | None = None) -> list[dict]:
    """
    디지털 PDF 페이지에서 bbox(픽셀 좌표) 안에 있는 단어를 꺼내 "줄" 목록으로 돌려준다.
    2단계에서 텍스트 레이어 페이지를 처리할 때 쓴다.

    돌려주는 값: [{"text": "한 줄", "confidence": None, "box": [x1,y1,x2,y2](픽셀)}]
      confidence 가 None 인 이유: OCR 로 읽은 게 아니라 파일에 저장된 글자라서 "신뢰도"라는 개념이 없기 때문.

    단어의 "가운데 점"이 bbox 안에 있을 때만 포함한다. 단어가 블록 경계에 걸쳐 있으면
    양쪽 블록에 두 번 들어가는 일을 막기 위해서다.

    grow_row_exclude 를 주면(머리말·꼬리말 블록) bbox 와 같은 줄에서 바로 옆에 붙은 단어도 가져온다.
    레이아웃 모델이 쪽번호 상자를 숫자만 덮게 좁게 잡아 양쪽 "-" 가 어느 블록에도 안 들어가고 사라졌다
    (실제 사례: 모델 테스트5.pdf 2쪽 "- 2 -" → "- 2", 9쪽 "- 9 -" → "9"). 목록의 상자(픽셀, 다른 글 블록) 안 단어는 가져오지 않는다.
    """
    x1, y1, x2, y2 = (v / scale for v in bbox_px)
    with pymupdf.open(pdf_path) as doc:
        words = _words_with_gap_spaces(doc[page_no - 1])  # (x0, y0, x1, y1, 단어, 블록번호, 줄번호, 단어번호)
    inside = [w for w in words if x1 <= (w[0] + w[2]) / 2 <= x2 and y1 <= (w[1] + w[3]) / 2 <= y2]
    if grow_row_exclude is not None and inside:
        others = [[v / scale for v in b] for b in grow_row_exclude]
        gx1, gx2 = min(w[0] for w in inside), max(w[2] for w in inside)
        gy1, gy2 = min(w[1] for w in inside), max(w[3] for w in inside)
        rest = [w for w in words if w not in inside]
        grown = True
        while grown:
            grown = False
            for w in list(rest):
                wh = max(w[3] - w[1], 1e-6)
                cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
                same_row = min(w[3], gy2) - max(w[1], gy1) >= 0.6 * wh
                near = max(gx1 - w[2], w[0] - gx2) <= 1.5 * wh
                taken = any(o[0] <= cx <= o[2] and o[1] <= cy <= o[3] for o in others)
                if same_row and near and not taken:
                    inside.append(w)
                    rest.remove(w)
                    gx1, gx2 = min(gx1, w[0]), max(gx2, w[2])
                    grown = True
    lines: dict[tuple, list] = {}
    for wx0, wy0, wx1, wy1, word, block_no, line_no, word_no in inside:
        lines.setdefault((block_no, line_no), []).append((word_no, wx0, wy0, wx1, wy1, word))
    groups = [sorted(lines[k]) for k in sorted(lines, key=lambda k: (min(w[2] for w in lines[k]), min(w[1] for w in lines[k])))]
    groups = _merge_interleaved_lines(groups)
    result = []
    for ws in groups:
        box = [min(w[1] for w in ws) * scale, min(w[2] for w in ws) * scale, max(w[3] for w in ws) * scale, max(w[4] for w in ws) * scale]
        result.append({"text": " ".join(w[5] for w in ws), "confidence": None, "box": [round(v, 1) for v in box]})
    return result


def _merge_interleaved_lines(groups: list[list[tuple]]) -> list[list[tuple]]:
    """
    PDF 안에서 따로 저장된 두 줄이 화면에서는 같은 높이에 서로 끼어 있으면(가로 범위가 겹치면) 한 줄로 합치고
    단어를 왼→오른쪽으로 다시 놓는다. 단어 = (단어번호, x0, y0, x1, y1, 글자)
    (실제 사례: 모델 테스트5.pdf 10쪽 꼬리말 "- 10 -" — 양쪽 "-" 두 개가 한 줄, "10" 이 다른 줄로 저장돼 "- - 10" 으로 나왔다)
    같은 높이라도 가로로 떨어져 있는 줄(나란한 두 단)은 합치지 않는다.
    """
    out: list[list[tuple]] = []
    for ws in groups:
        y0, y1 = min(w[2] for w in ws), max(w[4] for w in ws)
        x0, x1 = min(w[1] for w in ws), max(w[3] for w in ws)
        for prev in out:
            py0, py1 = min(w[2] for w in prev), max(w[4] for w in prev)
            px0, px1 = min(w[1] for w in prev), max(w[3] for w in prev)
            same_row = min(y1, py1) - max(y0, py0) >= 0.6 * min(y1 - y0, py1 - py0)
            interleaved = min(x1, px1) - max(x0, px0) > 0
            if same_row and interleaved:
                prev[:] = sorted(prev + ws, key=lambda w: w[1])
                break
        else:
            out.append(list(ws))
    return out


def pdf_image_rects(pdf_path: Path, page_no: int, scale: float) -> list[list[float]]:
    """
    디지털 PDF 페이지에 붙어 있는 그림 파일들의 위치(픽셀 좌표) 목록.
    레이아웃 모델이 나란히 놓인 그림 여러 장을 그림 블록 하나로 묶었을 때, 원래 그림 단위로 다시 나누는 데 쓴다.
    """
    with pymupdf.open(pdf_path) as doc:
        infos = doc[page_no - 1].get_image_info()
    rects = []
    for info in infos:
        x1, y1, x2, y2 = info["bbox"]
        if x2 - x1 > 1 and y2 - y1 > 1:
            rects.append([round(x1 * scale, 1), round(y1 * scale, 1), round(x2 * scale, 1), round(y2 * scale, 1)])
    return rects
