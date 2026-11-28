"""
[이 파일이 하는 일]
모델 비교(OCR·LLM 요약·교정·청킹)에 쓸 가상 문서 5개와 정답(answers.json)을 만든다.

  python eval/make_docs.py                     → eval/docs/ 에 문서 5개 + answers.json
  python eval/make_docs.py --out "저장할 폴더"   → 원하는 폴더에 (예: 바탕화면 폴더)

[왜 이렇게 만들었는지]
- 실제 개인 문서(이력서 등)는 공유·캡처하기 곤란하다. 내용은 모두 지어낸 것이다.
- 모델을 비교하려면 "정답"이 있어야 한다. 그래서 문서를 직접 만들고, 문서에 넣은 글자 그대로를 정답으로 저장한다.
- 스캔본은 일부러 흐리게·기울게·잡음을 넣어 OCR 오타가 생기게 한다 → LLM 교정 능력을 비교할 수 있다.
- 글꼴은 PyMuPDF 에 들어 있는 CJK 글꼴을 써서 어느 PC 에서나 똑같이 만들어진다.
"""
import io
import json
import random
import re
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

DEFAULT_OUT = Path(__file__).resolve().parent / "docs"
FONT = pymupdf.Font("cjk")
W, H, MARGIN = 595, 842, 56  # A4 (pt)


# ---------------------------------------------------------------------
# PDF 쓰기 도우미
# ---------------------------------------------------------------------


class Writer:
    """위에서 아래로 글을 쓰고, 넘치면 새 페이지를 만든다. 쓴 글은 정답 텍스트(answer)에도 같은 순서로 모은다."""

    def __init__(self):
        self.doc = pymupdf.open()
        self.answer: list[str] = []
        self._new_page()

    def _new_page(self):
        self.page = self.doc.new_page(width=W, height=H)
        self.page.insert_font(fontname="kr", fontbuffer=FONT.buffer)
        self.y = MARGIN

    def _wrap(self, text: str, size: float, width: float) -> list[str]:
        """공백 기준으로 줄을 나누고, 한 단어가 너무 길면 글자 단위로 자른다."""
        lines, cur = [], ""
        for word in text.split(" "):
            cand = f"{cur} {word}" if cur else word
            if FONT.text_length(cand, size) <= width:
                cur = cand
                continue
            if cur:
                lines.append(cur)
            cur = ""
            for ch in word:
                if FONT.text_length(cur + ch, size) > width:
                    lines.append(cur)
                    cur = ""
                cur += ch
        if cur:
            lines.append(cur)
        return lines

    def _ensure(self, height: float):
        if self.y + height > H - MARGIN:
            self._new_page()

    def text(self, text: str, size: float = 10.5, gap: float = 8, center: bool = False):
        for line in self._wrap(text, size, W - 2 * MARGIN):
            self._ensure(size * 1.6)
            x = (W - FONT.text_length(line, size)) / 2 if center else MARGIN
            self.page.insert_text((x, self.y + size), line, fontname="kr", fontsize=size)
            self.y += size * 1.6
        self.y += gap
        self.answer.append(text)

    def title(self, text: str, size: float = 18):
        self.text(text, size, gap=14, center=True)

    def heading(self, text: str):
        self.y += 4
        self.text(text, 13, gap=6)

    def table(self, rows: list[list[str]], widths: list[float], size: float = 9.5):
        """한 줄짜리 칸으로 된 표. 칸 글자가 넘치지 않게 폭을 잡아 줘야 한다."""
        row_h = size * 2.2
        self._ensure(row_h * len(rows))
        for r, row in enumerate(rows):
            x = MARGIN
            for c, cell in enumerate(row):
                rect = pymupdf.Rect(x, self.y, x + widths[c], self.y + row_h)
                if r == 0:
                    self.page.draw_rect(rect, color=(0, 0, 0), fill=(0.9, 0.9, 0.9), width=0.6)
                else:
                    self.page.draw_rect(rect, color=(0, 0, 0), width=0.6)
                assert FONT.text_length(cell, size) < widths[c] - 6, f"칸 글자가 넘침: {cell}"
                self.page.insert_text((x + 4, self.y + row_h / 2 + size * 0.38), cell, fontname="kr", fontsize=size)
                x += widths[c]
            self.y += row_h
        self.y += 12
        self.answer.append("\n".join("\t".join(r) for r in rows))

    def pdf_bytes(self) -> bytes:
        self.doc.subset_fonts()  # 쓴 글자만 남겨 파일 크기를 줄인다 (한글 글꼴 전체는 수 MB)
        return self.doc.tobytes(garbage=3, deflate=True)


# ---------------------------------------------------------------------
# 스캔본 흉내
# ---------------------------------------------------------------------


def scan_like(page: pymupdf.Page, seed: int, dpi: int = 150, blur: float = 0.7, noise: float = 14, angle: float = 0.6) -> Image.Image:
    """페이지를 이미지로 바꾼 뒤 기울기·흐림·잡음·명암 저하를 넣어 스캔한 것처럼 만든다 (OCR 오타를 일부러 만들기 위해)."""
    rng = np.random.default_rng(seed)
    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img).astype(np.float32)
    arr = arr * 0.88 + 22  # 종이가 약간 회색, 글자가 약간 옅게
    arr += rng.normal(0, noise, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=55)  # JPEG 압축 흔적
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def images_to_pdf(images: list[Image.Image]) -> bytes:
    """이미지만 들어 있는(텍스트 레이어 없는) PDF = 스캔 PDF."""
    doc = pymupdf.open()
    for img in images:
        page = doc.new_page(width=W, height=H)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=70)
        page.insert_image(page.rect, stream=buf.getvalue())
    return doc.tobytes(garbage=3, deflate=True)


# ---------------------------------------------------------------------
# 문서 내용 (모두 가상)
# ---------------------------------------------------------------------


def doc1_notice():
    w = Writer()
    w.title("2026년 하반기 정보보안 교육 안내")
    w.text("샘플정보통신 경영지원본부", 10, center=True, gap=16)
    w.text("임직원 여러분께 하반기 정기 정보보안 교육 일정을 다음과 같이 안내드립니다. 이번 교육은 개인정보보호법 개정 사항과 "
           "최근 증가하고 있는 피싱 메일 대응 방법을 중심으로 진행됩니다.")
    w.heading("1. 교육 일정")
    w.text("일시: 2026년 12월 10일(목) 오후 2시부터 4시까지")
    w.text("장소: 본관 3층 대회의실")
    w.text("대상: 전 직원 (약 120명)")
    w.heading("2. 교육 내용")
    w.text("첫째, 개정된 개인정보보호법의 주요 내용과 위반 시 과태료 기준을 설명합니다. 둘째, 실제 피싱 메일 사례 15건을 함께 "
           "분석하고 의심 메일을 신고하는 절차를 실습합니다. 셋째, 업무용 노트북의 보안 설정을 점검합니다.")
    w.heading("3. 유의 사항")
    w.text("교육에 참석하지 못한 직원은 12월 24일까지 사내 학습 시스템에서 온라인 보충 교육을 반드시 이수해야 합니다. "
           "미이수자는 내년 1월 보안 점검 대상에 포함됩니다. 교육 당일에는 업무용 노트북을 지참해 주시기 바랍니다.")
    w.text("문의: 정보보안팀 (내선 2417)", gap=4)
    img = scan_like(w.doc[0], seed=1, dpi=110, blur=0.85, noise=22, angle=0.8)  # 오타가 생길 만큼 거칠게
    facts = ["12월 10일", "오후 2시", "3층 대회의실", "120명", "피싱", "12월 24일", "온라인 보충 교육", "2417"]
    return "01_보안교육_공지_스캔.png", img, w.answer, facts, "스캔 이미지(흐림·기울기·잡음). OCR 오타 → LLM 교정, 짧은 공지 요약"


def doc2_minutes():
    w = Writer()
    w.title("스마트 물류 시스템 구축 프로젝트 주간 회의록")
    w.table([["항목", "내용"],
             ["일시", "2026년 11월 24일(월) 10:00 ~ 11:30"],
             ["장소", "4층 프로젝트룸"],
             ["참석자", "김민준(PM), 이서연(백엔드), 박도윤(프론트엔드), 최지우(QA)"],
             ["작성자", "최지우"]], [90, 393])
    w.heading("1. 진행 현황")
    w.text("전체 진행률은 68%로 지난주 대비 9%p 상승했다. 입고 관리 모듈은 개발을 마치고 테스트 단계에 들어갔으며, "
           "재고 조회 화면은 디자인 검토가 끝나 이번 주부터 개발을 시작한다. 출고 관리 모듈은 외부 배송사 API 연동 문서가 "
           "늦게 도착해 일정이 약 1주 지연되었다.")
    w.text("백엔드 쪽에서는 재고 수량을 실시간으로 반영하는 과정에서 동시에 같은 품목을 출고할 때 수량이 음수가 되는 오류가 "
           "발견되었다. 이서연 님이 데이터베이스 잠금 방식을 바꾸는 방안을 제안했고, 수요일까지 수정 후 재테스트하기로 했다.")
    w.heading("2. 논의 사항")
    w.text("첫째, 배송사 API 지연에 따른 일정 조정을 논의했다. 출고 모듈의 1차 오픈 범위를 국내 택배 2개 사로 줄이고, "
           "화물 배송은 2차 오픈으로 미루기로 했다. 둘째, QA 인력 부족 문제를 논의했다. 테스트 케이스가 340개로 늘어나 "
           "현재 인원으로는 일정 내 완료가 어렵다는 의견이 있었고, 12월 한 달간 외부 테스트 인력 1명을 추가로 투입하기로 했다.")
    w.text("셋째, 남은 예산을 점검했다. 총예산 1억 2,000만 원 중 현재까지 8,750만 원을 집행했으며, 외부 테스트 인력 "
           "비용으로 1,250만 원을 추가 집행할 예정이다. 집행 후 잔액은 2,000만 원으로 예비비로 남겨 둔다.")
    w.heading("3. 결정 사항")
    w.text("출고 모듈 1차 오픈은 국내 택배 2개 사로 한정한다. 외부 테스트 인력 1명을 12월 1일부터 투입한다. "
           "재고 수량 음수 오류는 11월 26일까지 수정한다.")
    w.heading("4. 다음 일정")
    w.text("통합 테스트는 12월 8일에 시작하고, 1차 오픈 목표일은 12월 19일이다. 다음 회의는 12월 1일(월) 오전 10시에 같은 "
           "장소에서 진행한다.")
    facts = ["68%", "출고", "1주 지연", "음수", "국내 택배 2개", "외부 테스트 인력 1명", "1,250만", "12월 19일"]
    return "02_프로젝트_회의록.pdf", w.pdf_bytes(), w.answer, facts, f"디지털 PDF {len(w.doc)}쪽(텍스트 레이어, OCR 없음). OCR 오류 없는 상태의 요약 품질"


def doc3_quote():
    w = Writer()
    w.title("견  적  서", 22)
    w.table([["견적번호", "Q-2026-1127", "견적일자", "2026-11-27"],
             ["수신", "샘플대학교 정보전산원", "유효기간", "견적일로부터 30일"]], [80, 160, 80, 163])
    w.text("아래와 같이 견적합니다.", gap=10)
    w.table([["번호", "품명", "규격", "수량", "단가", "금액"],
             ["1", "노트북", "15인치 i5 16GB", "3", "1,180,000", "3,540,000"],
             ["2", "모니터", "27인치 QHD", "3", "320,000", "960,000"],
             ["3", "키보드·마우스 세트", "무선", "3", "45,000", "135,000"],
             ["4", "도킹 스테이션", "USB-C", "3", "89,000", "267,000"],
             ["5", "설치 및 설정", "현장 방문", "1식", "150,000", "150,000"]],
            [34, 120, 105, 40, 88, 96])
    w.table([["공급가액", "5,052,000"], ["부가세(10%)", "505,200"], ["합계 금액", "5,557,200"]], [387, 96])
    w.text("납품 기한: 발주 후 14일 이내", 10, gap=4)
    w.text("결제 조건: 납품 완료 후 30일 이내 계좌 이체", 10, gap=4)
    w.text("공급자: 샘플컴퓨터유통 영업팀", 10, gap=4)
    img = scan_like(w.doc[0], seed=3, blur=0.6, noise=10, angle=-0.4)
    facts = ["5,052,000", "505,200", "5,557,200", "노트북", "3", "14일", "30일"]
    return "03_견적서_표_스캔.png", img, w.answer, facts, "표 위주 스캔 이미지. 숫자·금액(쉼표)을 바꾸지 않는지, 표 인식"


def doc4_mixed():
    w = Writer()
    w.title("OCR 파이프라인 성능 점검 보고서")
    w.text("Performance Review of the Document OCR Pipeline", 12, center=True, gap=14)
    w.heading("1. 개요 (Overview)")
    w.text("본 보고서는 문서 OCR 파이프라인의 layout detection, reading order, text recognition 단계별 성능을 점검한 결과를 "
           "정리한 것이다. 평가에는 스캔 문서 50건과 디지털 PDF 30건, 총 80건을 사용했다.")
    w.heading("2. 평가 결과 (Results)")
    w.table([["Metric", "Before", "After", "변화"],
             ["Layout Precision", "0.86", "0.91", "+0.05"],
             ["Layout Recall", "0.82", "0.87", "+0.05"],
             ["Character Error Rate", "6.4%", "3.9%", "-2.5%p"],
             ["Avg. Latency (s/page)", "6.1", "4.8", "-1.3"]], [170, 90, 90, 133])
    w.text("레이아웃 검출의 precision 과 recall 이 모두 0.05 상승했고, 문자 오류율(CER)은 6.4%에서 3.9%로 낮아졌다. "
           "페이지당 평균 처리 시간도 6.1초에서 4.8초로 줄었다.")
    w.text("The main improvement came from lowering the text detection box threshold and enlarging the unclip ratio, "
           "which reduced missed single-digit numbers in tables.")
    w.heading("3. 남은 문제 (Known Issues)")
    w.text("첫째, 2단 편집 문서에서 각주(footnote)가 본문 중간에 끼어드는 reading order 오류가 12건 남아 있다. "
           "둘째, 손글씨가 섞인 문서는 recognition confidence 가 0.6 이하로 떨어져 대부분 추출 실패로 처리된다.")
    w.text("Handwritten notes are out of scope for this release and will be revisited in Q2 2027.")
    w.heading("4. 권고 사항 (Recommendations)")
    w.text("각주 영역을 별도 블록 유형으로 분리하고, 신뢰도 기준값(confidence threshold)은 현재 0.8을 유지할 것을 권고한다. "
           "다음 점검은 2027년 3월에 실시한다.")
    images = [scan_like(p, seed=40 + i, dpi=100, blur=0.9, noise=22, angle=0.7) for i, p in enumerate(w.doc)]
    facts = ["80건", "0.91", "0.87", "3.9%", "4.8", "각주", "손글씨", "0.8", "2027년 3월"]
    return "04_한영혼합_보고서_스캔.pdf", images_to_pdf(images), w.answer, facts, f"스캔 PDF {len(images)}쪽, 한국어+영어 혼합. 언어 자동 인식, 영어 용어 교정"


def doc5_long():
    w = Writer()
    w.title("지역 공공도서관 이용 활성화 방안 연구")
    w.text("(가상 연구 보고서 요약본)", 10, center=True, gap=16)
    w.heading("1. 연구 배경")
    w.text("가상의 도시 샘플시는 인구 42만 명 규모의 중소도시로, 공공도서관 9곳을 운영하고 있다. 최근 5년간 도서관 방문자 수는 "
           "2021년 182만 명에서 2025년 141만 명으로 약 23% 줄었다. 같은 기간 전자책 대출은 3배 가까이 늘었지만, 도서관을 "
           "직접 찾는 이용자는 꾸준히 감소하고 있다. 이에 따라 도서관이 단순히 책을 빌리는 곳에서 벗어나 지역 주민의 학습·문화 "
           "공간으로 역할을 넓혀야 한다는 요구가 커졌다.")
    w.text("본 연구는 샘플시 공공도서관의 이용 현황을 분석하고, 주민 설문과 해외 사례 검토를 바탕으로 이용 활성화 방안을 "
           "제시하는 것을 목적으로 한다.")
    w.heading("2. 이용 현황")
    w.table([["구분", "2021년", "2023년", "2025년"],
             ["연간 방문자 수", "182만 명", "158만 명", "141만 명"],
             ["종이책 대출 권수", "96만 권", "84만 권", "77만 권"],
             ["전자책 대출 건수", "11만 건", "22만 건", "31만 건"],
             ["프로그램 참여자", "3.2만 명", "4.1만 명", "5.6만 명"]], [150, 110, 110, 113])
    w.text("방문자와 종이책 대출은 줄었지만 도서관 프로그램 참여자는 오히려 75% 늘었다. 특히 성인 대상 디지털 교육과 어린이 "
           "독서 프로그램의 대기 인원이 정원의 두 배를 넘는 경우가 많았다. 이는 주민들이 도서관에 기대하는 역할이 대출에서 "
           "체험과 배움으로 옮겨 가고 있음을 보여 준다.")
    w.text("시간대별로 보면 평일 오후 6시 이후 방문자가 전체의 11%에 불과했다. 9곳 중 7곳이 평일 오후 6시에 문을 닫기 때문이다. "
           "직장인 응답자의 64%는 퇴근 후 이용할 수 없다는 점을 도서관을 찾지 않는 가장 큰 이유로 꼽았다.")
    w.heading("3. 주민 설문 결과")
    w.text("2025년 9월 주민 1,200명을 대상으로 설문을 실시했다. 도서관에 바라는 점으로는 운영 시간 연장(38%), 조용한 개인 학습 "
           "공간 확대(24%), 다양한 문화 프로그램(19%), 주차 공간 확보(11%) 순으로 응답이 많았다. 연령대별로는 20~30대가 운영 "
           "시간 연장을, 40대 이상이 문화 프로그램을 가장 많이 원했다.")
    w.text("도서관을 1년 이상 이용하지 않은 응답자에게 다시 이용할 의향을 물었을 때 57%가 운영 시간이 늘어나면 이용하겠다고 "
           "답했다. 반면 전자책만으로 충분하다는 응답은 13%에 그쳤다.")
    w.heading("4. 해외 사례")
    w.text("핀란드 헬싱키의 한 중앙도서관은 3D 프린터, 녹음실, 재봉틀 같은 장비를 갖춘 제작 공간을 운영해 개관 첫해에만 "
           "300만 명이 방문했다. 일본의 한 지방 도시는 도서관과 카페, 서점을 결합한 복합 공간으로 리모델링한 뒤 방문자가 "
           "4배 늘었다. 두 사례 모두 늦은 시간까지 문을 열고, 머무르기 좋은 공간을 만드는 데 투자했다는 공통점이 있다.")
    w.heading("5. 개선 방안")
    w.text("첫째, 운영 시간을 연장한다. 이용자가 많은 거점 도서관 3곳부터 평일 운영 시간을 오후 10시까지 늘리고, 무인 대출·반납기를 "
           "설치해 추가 인력 부담을 줄인다. 연간 추가 운영비는 약 4억 5,000만 원으로 추산된다.")
    w.text("둘째, 공간을 재구성한다. 서가 일부를 줄여 개인 학습석과 소규모 모임 공간을 만든다. 장서는 이용 빈도가 낮은 자료를 "
           "공동 보존 서고로 옮겨 공간을 확보한다.")
    w.text("셋째, 프로그램을 늘린다. 대기 인원이 많은 디지털 교육과 어린이 독서 프로그램의 정원을 두 배로 늘리고, 직장인을 위한 "
           "저녁 강좌를 새로 개설한다.")
    w.text("넷째, 홍보 방식을 바꾼다. 도서관 소식을 지역 커뮤니티 앱과 문자 알림으로 알리고, 전자책 이용자에게 오프라인 프로그램을 "
           "추천하는 기능을 도입한다.")
    w.heading("6. 기대 효과")
    w.text("운영 시간 연장과 공간 재구성을 함께 시행하면 3년 안에 연간 방문자 수를 2021년 수준인 180만 명까지 회복할 수 있을 것으로 "
           "예상된다. 또한 도서관이 주민의 학습과 교류 공간으로 자리 잡아 지역 공동체 활성화에도 기여할 것이다. 다만 추가 예산 확보와 "
           "야간 안전 관리 방안은 시의회 및 관련 부서와 별도로 협의해야 한다.")
    facts = ["23%", "141만", "프로그램 참여자", "오후 6시", "64%", "1,200명", "운영 시간 연장", "오후 10시", "4억 5,000만", "180만"]
    return "05_도서관_연구보고서.pdf", w.pdf_bytes(), w.answer, facts, f"디지털 PDF {len(w.doc)}쪽, 긴 문서. 청크 여러 개, 긴 문서 요약(부분 요약 → 합치기)"


# 숫자 덩어리(숫자·쉼표 + 숫자와 닮은 O, l, I) 안의 O/l/I 만 0/1 로 바꾼다. 숫자가 하나도 없는 덩어리(OCR, OLED, 김OO)는 그대로
LOOKALIKE_TOKEN = re.compile(r"[0-9OlI][0-9OlI,]*")


def fix_lookalikes(text: str) -> str:
    def fix(m):
        token = m.group()
        return token.translate(str.maketrans("OlI", "011")) if re.search(r"\d", token) else token
    return LOOKALIKE_TOKEN.sub(fix, text)


def doc6_lookalike():
    """
    OCR 이 숫자 0·1 을 영문자 O·l 로 잘못 읽은 상태를 그대로 재현한 디지털 PDF.
    스캔본으로 만들면 OCR 이 O 를 0 으로 읽을지 그때그때 달라 시험이 흔들리므로, 잘못 읽힌 글자를 직접 넣는다.
    정답은 숫자 자리만 고친 것. OCR·OLED·ISO·Order 같은 영어 단어와 이름 가림 표시(김OO)는 그대로여야 한다.
    """
    w = Writer()
    w.title("주문 내역 확인서")
    w.text("Order Confirmation (OCR 처리용 사본)", 11, center=True, gap=14)
    w.table([["항목", "내용"],
             ["주문번호", "ORD-2O26-1129"],
             ["주문일", "2O26년 11월 29일"],
             ["주문처", "샘플디스플레이 구매팀 김OO 대리 (O2-555-O1O8)"],
             ["납품 장소", "본사 물류센터 B동 1층"]], [90, 393])
    w.table([["품목", "모델명", "수량", "단가", "금액"],
             ["OLED 모니터 27인치", "OL-27Q", "1O", "45O,OOO", "4,5OO,OOO"],
             ["USB-C 케이블 2m", "UC-200M", "30", "9,000", "270,000"],
             ["무선 마우스", "MX-B8", "2O", "35,OOO", "7OO,OOO"],
             ["모니터 거치대", "ST-9001", "l5", "28,OOO", "42O,OOO"]], [130, 90, 50, 100, 113])
    w.table([["공급가액", "5,89O,OOO"], ["부가세(10%)", "589,OOO"], ["합계 금액", "6,479,OOO"]], [370, 113])
    w.text("납기는 2O26년 l2월 l5일까지입니다. OLED 모니터는 ISO 9001 인증 공장에서 생산된 제품으로, 1O대 모두 개별 검수 후 "
           "출고합니다. USB-C 케이블과 무선 마우스는 재고가 있어 주문 후 3일 이내 먼저 보낼 수 있습니다.")
    w.text("결제는 납품 완료 후 3O일 이내 계좌 이체로 진행합니다. 담당: 구매팀 김OO 대리, 내선 2O4l")
    rendered = "\n\n".join(w.answer)
    fixed = fix_lookalikes(rendered)
    w.answer = [fixed]  # 정답 = 숫자 자리만 고친 글
    changes = sum(1 for a, b in zip(LOOKALIKE_TOKEN.findall(rendered), LOOKALIKE_TOKEN.findall(fixed)) if a != b)
    facts = ["ORD-2026-1129", "10", "4,500,000", "5,890,000", "589,000", "6,479,000", "12월 15일", "30일"]
    extra = {"lookalike": {"wrong_tokens": sorted({a for a, b in zip(LOOKALIKE_TOKEN.findall(rendered), LOOKALIKE_TOKEN.findall(fixed)) if a != b}),
                           "must_keep": ["OCR", "OLED", "김OO", "ISO", "Order", "OL-27Q", "UC-200M", "MX-B8", "B동"]},
             "has_errors": True}
    return ("06_숫자영문혼동_주문서.pdf", w.pdf_bytes(), w.answer, facts,
            f"디지털 PDF. OCR 이 숫자 0·1 을 O·l 로 잘못 읽은 상태를 재현({changes}곳). 숫자 자리만 고치고 OCR·OLED·김OO 같은 진짜 영문자는 그대로 둬야 함", extra)


def doc7_long_plan():
    w = Writer()
    w.title("2027년 사내 업무 자동화 추진 계획")
    w.text("샘플물산 디지털혁신팀 · 2026년 11월", 10, center=True, gap=16)
    w.heading("1. 추진 배경")
    w.text("샘플물산은 임직원 680명 규모의 유통 회사로, 최근 3년간 매출은 연평균 12% 늘었지만 지원 부서 인력은 거의 그대로다. "
           "그 결과 영업지원·재무·인사 부서의 반복 업무가 크게 늘었다. 2026년 상반기 업무 시간 조사에서 지원 부서 직원은 하루 "
           "근무 시간의 평균 41%를 단순 반복 업무에 쓰고 있었다. 특히 거래처 주문서를 받아 시스템에 다시 입력하는 일, 매달 비용 "
           "영수증을 모아 정산하는 일, 각종 보고서 숫자를 여러 시스템에서 옮겨 적는 일이 가장 많은 시간을 차지했다.")
    w.text("반복 업무는 단순히 시간만 잡아먹는 것이 아니라 실수의 원인이 된다. 2026년 1월부터 9월까지 주문 입력 오류로 잘못 출고된 "
           "건수는 214건이었고, 이를 바로잡는 데 든 반품·재배송 비용은 약 3,800만 원이었다. 직원 만족도 조사에서도 '반복 업무가 "
           "많아 본래 업무에 집중하기 어렵다'는 응답이 62%로 가장 많았다.")
    w.heading("2. 목표")
    w.text("2027년 말까지 지원 부서의 반복 업무 시간을 지금의 절반 수준으로 줄이는 것을 최종 목표로 한다. 이를 위해 세 가지 "
           "세부 목표를 둔다. 첫째, 주문서 입력의 80%를 자동화한다. 둘째, 비용 정산 처리 기간을 평균 9일에서 3일로 줄인다. "
           "셋째, 월간 경영 보고서 작성 시간을 부서당 16시간에서 4시간으로 줄인다.")
    w.table([["지표", "현재(2026년)", "목표(2027년 말)"],
             ["반복 업무 비중", "41%", "20% 이하"],
             ["주문서 자동 입력률", "0%", "80%"],
             ["비용 정산 기간", "평균 9일", "평균 3일"],
             ["월간 보고서 작성 시간", "16시간", "4시간"],
             ["주문 입력 오류", "월 24건", "월 5건 이하"]], [180, 150, 153])
    w.heading("3. 추진 과제")
    w.text("과제 1은 문서 인식 기반 주문 자동 입력이다. 거래처가 보내는 주문서는 PDF, 스캔 이미지, 한글 파일 등 형식이 제각각이다. "
           "문서 OCR 로 주문서의 품목·수량·단가를 읽어 주문 시스템에 자동으로 입력하고, 신뢰도가 낮은 항목만 담당자가 확인하게 한다. "
           "1분기에 상위 거래처 30곳의 주문서로 시범 운영하고, 정확도가 95% 이상이면 3분기에 전체 거래처로 확대한다.")
    w.text("과제 2는 비용 정산 자동화다. 법인카드 사용 내역과 영수증 사진을 자동으로 짝지어 정산서를 만든다. 영수증 금액과 카드 "
           "금액이 다르거나 영수증이 없는 건만 담당자에게 알린다. 현재 정산 한 건을 처리하는 데 평균 12분이 걸리는데, 이를 3분 "
           "이내로 줄이는 것이 목표다.")
    w.text("과제 3은 보고서 자동 작성이다. 매출·재고·인력 데이터를 한곳에 모으고, 월간 경영 보고서의 표와 그래프를 자동으로 만든다. "
           "담당자는 숫자를 옮겨 적는 대신 결과를 해석하고 의견을 쓰는 데 집중한다. 요약 문장 초안은 사내에서 운영하는 언어 모델이 "
           "작성하되, 숫자는 반드시 원본 데이터와 대조해 사람이 최종 확인한다.")
    w.text("과제 4는 사내 문서 검색이다. 규정집, 업무 매뉴얼, 과거 회의록 등 약 1만 2,000건의 문서를 검색할 수 있게 만든다. "
           "문서를 일정한 크기의 조각으로 나눠 저장하고, 질문과 관련된 조각을 찾아 언어 모델이 답하게 한다. 답에는 반드시 근거 "
           "문서와 페이지를 함께 표시해 직원이 원문을 확인할 수 있게 한다.")
    w.heading("4. 일정")
    w.table([["기간", "주요 내용"],
             ["2027년 1분기", "주문 자동 입력 시범 운영 (거래처 30곳)"],
             ["2027년 2분기", "비용 정산 자동화 도입, 문서 검색 시범 운영"],
             ["2027년 3분기", "주문 자동 입력 전체 확대, 보고서 자동 작성"],
             ["2027년 4분기", "전체 효과 측정, 2028년 계획 수립"]], [120, 363])
    w.heading("5. 예산")
    w.text("총예산은 7억 2,000만 원이다. 문서 인식과 언어 모델을 돌릴 서버 구입에 2억 6,000만 원, 시스템 개발 외주에 3억 1,000만 원, "
           "직원 교육과 변화 관리에 4,500만 원, 예비비로 1억 500만 원을 배정한다. 언어 모델은 외부 서비스 대신 사내 서버에서 "
           "운영한다. 주문서와 영수증에는 거래처 정보와 개인 정보가 들어 있어 외부로 보내기 어렵기 때문이다.")
    w.heading("6. 기대 효과")
    w.text("계획대로 진행되면 지원 부서 전체에서 연간 약 2만 1,000시간의 반복 업무가 줄어든다. 이는 정규직 약 11명의 근무 시간에 "
           "해당한다. 주문 입력 오류가 줄어 반품·재배송 비용도 연간 4,000만 원 이상 아낄 수 있을 것으로 본다. 투자비는 약 2년 "
           "6개월 안에 회수할 수 있을 것으로 예상한다.")
    w.text("무엇보다 직원들이 반복 업무 대신 거래처 관리, 데이터 분석처럼 판단이 필요한 일에 더 많은 시간을 쓸 수 있게 된다. "
           "자동화로 줄어든 시간은 인력 감축이 아니라 새 업무 배치와 교육에 쓴다는 원칙을 처음부터 분명히 알린다.")
    w.heading("7. 위험 요소와 대응")
    w.text("첫째, 문서 인식 정확도가 기대보다 낮을 수 있다. 이 경우 자동 입력 대상을 정형화된 주문서부터 단계적으로 늘리고, "
           "신뢰도가 낮은 항목은 반드시 사람이 확인하게 한다. 둘째, 언어 모델이 사실과 다른 내용을 그럴듯하게 쓸 수 있다. "
           "모델이 쓴 문장 속 숫자는 원본 데이터와 자동으로 대조하고, 근거가 없는 답은 표시하지 않는다. 셋째, 직원들이 새 시스템에 "
           "익숙해지는 데 시간이 걸린다. 부서마다 담당자 1명을 '자동화 도우미'로 지정해 교육하고, 처음 3개월은 기존 방식과 함께 운영한다.")
    w.heading("8. 부서별 세부 계획")
    w.text("영업지원팀은 주문 자동 입력의 첫 번째 사용 부서다. 현재 팀원 14명이 하루 평균 350건의 주문서를 처리하며, 이 중 약 60%가 "
           "매주 같은 형식으로 들어오는 정기 주문이다. 정기 주문부터 자동 입력을 적용하고, 거래처별 주문서 양식을 모아 인식 규칙을 "
           "만든다. 자동 입력된 주문은 출고 전에 담당자가 목록 화면에서 한 번에 확인하고 승인한다.")
    w.text("재무팀은 비용 정산 자동화와 월간 보고서 자동 작성을 함께 맡는다. 현재 매달 처리하는 법인카드 사용 건수는 약 4,200건이며, "
           "영수증 누락으로 정산이 늦어지는 경우가 전체의 18%를 차지한다. 카드 사용 다음 날 영수증 제출을 알리는 메시지를 자동으로 "
           "보내고, 7일이 지나도 영수증이 없으면 팀장에게 함께 알린다.")
    w.text("인사팀은 사내 문서 검색의 주요 사용자다. 휴가·출장·복리후생 규정에 대한 직원 문의가 한 달 평균 900건에 이르는데, 대부분 "
           "규정집에 답이 있는 질문이다. 문서 검색을 먼저 인사 규정에 적용해 직원이 스스로 답을 찾게 하고, 인사팀은 예외적인 "
           "상황에 대한 상담에 집중한다. 규정이 바뀌면 검색용 문서 조각도 바로 다시 만들어 오래된 답이 나오지 않게 한다.")
    w.text("물류팀은 직접 자동화 대상은 아니지만 주문 입력 오류의 영향을 가장 크게 받는다. 잘못 출고된 건은 물류팀이 회수와 재배송을 "
           "맡기 때문이다. 자동 입력 도입 후 3개월 동안 물류팀이 오출고 건수와 원인을 기록해, 자동 입력의 실제 효과를 검증하는 "
           "자료로 쓴다.")
    w.heading("9. 성과 측정 방법")
    w.text("성과는 분기마다 같은 방법으로 측정한다. 반복 업무 비중은 지원 부서 직원 중 무작위로 고른 50명이 2주 동안 업무 시간을 "
           "기록하는 방식으로 잰다. 주문서 자동 입력률은 전체 주문 중 사람이 고치지 않고 그대로 승인된 주문의 비율로 계산한다. "
           "비용 정산 기간은 카드 사용일부터 정산 완료일까지의 날짜 수 평균이다.")
    w.text("숫자로 잴 수 없는 효과도 함께 본다. 분기마다 직원 만족도 설문을 하고, 자동화 도우미들이 모은 불편 사항을 정리해 다음 "
           "분기 개선 과제로 삼는다. 목표에 크게 못 미치는 과제는 원인을 분석해 범위를 줄이거나 방식을 바꾸고, 그 결과를 "
           "경영위원회에 보고한다.")
    w.text("본 계획은 12월 경영위원회 승인 후 확정하며, 분기마다 진행 상황과 지표를 점검해 필요하면 범위와 일정을 조정한다.")
    facts = ["680명", "41%", "214건", "3,800만", "80%", "3일", "4시간", "95%", "1만 2,000건", "7억 2,000만", "2만 1,000시간",
             "2년 6개월", "자동화 도우미", "350건", "4,200건", "900건"]
    return "07_업무자동화_추진계획.pdf", w.pdf_bytes(), w.answer, facts, f"디지털 PDF {len(w.doc)}쪽, 아주 긴 문서. 청크 여러 개, 요약이 여러 조각으로 나뉘는(부분 요약 → 합치기) 경우"


# ---------------------------------------------------------------------


def main(out: Path = DEFAULT_OUT):
    random.seed(0)
    out.mkdir(parents=True, exist_ok=True)
    answers = []
    for make in (doc1_notice, doc2_minutes, doc3_quote, doc4_mixed, doc5_long, doc6_lookalike, doc7_long_plan):
        name, data, answer, facts, purpose, *more = make()
        extra = more[0] if more else {}
        extra.setdefault("has_errors", "스캔" in name)  # 정답과 다른 글자(OCR 오타 등)가 있어 교정이 필요한 문서인지
        path = out / name
        if isinstance(data, Image.Image):
            data.save(path, "PNG", optimize=True)
        else:
            path.write_bytes(data)
        text = "\n\n".join(answer)
        missing = [f for f in facts if f not in text]
        assert not missing, f"{name}: 정답에 없는 핵심 사실 {missing}"
        answers.append({"file": name, "purpose": purpose, "key_facts": facts, **extra, "text": text})
        print(f"{name:30s} {path.stat().st_size / 1024:7.0f} KB  글자 {len(text):5d}  핵심 사실 {len(facts)}개")
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    import argparse

    # 저장 위치는 PC 마다 다르므로 코드에 쓰지 않고 실행할 때 받는다
    parser = argparse.ArgumentParser(description="모델 비교용 가상 문서 만들기")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="저장할 폴더 (기본: eval/docs)")
    main(parser.parse_args().out)
