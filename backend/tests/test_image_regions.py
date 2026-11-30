"""
그림 속 글자를 영역별로 나눠 읽기 (processors/image.py split_regions / build_regions).
실제 사례: 'TR 심화 STORM-FIT 완전 정복.pdf' 13쪽 p13-b006 — 나란히 놓인 택 3개(GORE-TEX / INFINIUM / WINDSTOPPER).
그림 전체를 위→아래로만 읽으면 "BY GUARANTEED COMFORT AND GORE-TEX TO KEEP YOU DRY PERFORMANCE LABS ..." 처럼 섞였다.
아래 좌표는 그 그림에서 글자 줄 위치를 옮겨 온 것이다.
"""
from app.pipeline.processors.common import join_lines, sort_lines
from app.pipeline.processors.image import build_regions, split_regions

TAGS = [
    ("GUARANTEED", 150, 443, 205, 451), ("TO KEEP YOU DRY", 143, 455, 212, 463), ("GORE-TEX", 120, 472, 232, 494),
    ("PRODUCTS", 198, 496, 232, 501), ("GORE", 160, 517, 200, 530),
    ("COMFORT AND", 320, 443, 378, 451), ("PERFORMANCE", 318, 455, 380, 463), ("GORE-TEX", 293, 472, 404, 494),
    ("INFINIUM", 322, 500, 375, 510), ("PRODUCTS", 342, 512, 358, 516), ("GORE", 338, 527, 358, 535),
    ("BY", 511, 437, 522, 445), ("GORE-TEX", 505, 448, 528, 456), ("LABS", 507, 458, 526, 466),
    ("WINDSTOPPER", 455, 476, 580, 490), ("PRODUCTS", 500, 494, 530, 500), ("GORE", 498, 517, 542, 530),
]


def _lines(rows):
    return sort_lines([{"text": t, "confidence": 0.9, "box": [x1, y1, x2, y2]} for t, x1, y1, x2, y2 in rows])


def test_side_by_side_tags_are_read_one_by_one_left_to_right():
    lines = _lines(TAGS)
    assert join_lines(lines).startswith("BY\nGUARANTEED COMFORT AND")  # 고치기 전: 택끼리 섞임
    regions = build_regions(lines, 2.0, (100.0, 200.0), "mean")
    assert [r["text"].split("\n") for r in regions] == [
        ["GUARANTEED", "TO KEEP YOU DRY", "GORE-TEX", "PRODUCTS", "GORE"],
        ["COMFORT AND", "PERFORMANCE", "GORE-TEX", "INFINIUM", "PRODUCTS", "GORE"],
        ["BY", "GORE-TEX", "LABS", "WINDSTOPPER", "PRODUCTS", "GORE"],
    ]
    assert regions[0]["box"] == [120, 443, 232, 530]
    assert regions[0]["bbox"] == [220.0, 643.0, 332.0, 730.0]  # 페이지 기준 = crop 기준 + crop 위치
    assert {l["region"] for l in lines} == {0, 1, 2}


def test_plain_paragraph_stays_one_region():
    rows = [("첫째 줄 글자", 10, 10, 200, 30), ("둘째", 10, 40, 60, 60), ("줄", 75, 40, 100, 60), ("셋째 줄", 10, 70, 150, 90)]
    assert len(split_regions(_lines(rows), 2.0)) == 1


def test_title_above_two_columns():
    rows = [("제목", 10, 0, 400, 20), ("왼쪽1", 10, 40, 100, 60), ("왼쪽2", 10, 65, 100, 85),
            ("오른쪽1", 300, 40, 400, 60), ("오른쪽2", 300, 65, 400, 85)]
    regions = build_regions(_lines(rows), 2.0, None, "mean")
    assert [r["text"] for r in regions] == ["제목", "왼쪽1\n왼쪽2", "오른쪽1\n오른쪽2"]
    assert regions[0]["bbox"] is None  # HWP 처럼 페이지 위치가 없으면 bbox 없음


def test_ratio_zero_disables_split():
    assert len(split_regions(_lines(TAGS), 0)) == 1
