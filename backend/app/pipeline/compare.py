"""
[이 파일이 하는 일]
변환 결과 게시판에서 고른 두 문서의 변환 텍스트(DB extracted_texts)를 줄 단위로 비교한다.
화면은 왼쪽(A)·오른쪽(B)에 같은 줄끼리 나란히 놓고, 바뀐 줄 안에서는 바뀐 글자만 한 번 더 표시한다.

  compare_texts(text_a, text_b, ignore_space=False) → {"stats": {...}, "rows": [...]}

  rows 한 줄 = {"type": "equal" | "change" | "delete" | "insert",
               "a": {"no": A의 줄 번호(1부터), "text": 줄, "segs": [[op, 글자]...]} 또는 None,
               "b": 같은 모양 또는 None}
    - equal  : 두 문서에 똑같이 있는 줄
    - change : 같은 자리의 줄이 조금 바뀜. segs 의 op 는 "eq"(같음) / "del"(A에만) / "ins"(B에만)
    - delete : A 에만 있는 줄 (b 는 None)
    - insert : B 에만 있는 줄 (a 는 None)

[왜 이렇게 했는지]
- OCR 결과는 줄 단위로 나오므로 먼저 줄로 맞춰 보고(difflib), 바뀐 줄끼리만 글자 단위로 다시 비교한다.
  처음부터 글자 단위로 비교하면 긴 문서에서 느리고, 화면에서도 어디가 달라졌는지 읽기 어렵다.
- 바뀐 덩어리 안에서 줄을 순서대로 짝짓되, 서로 너무 다른 줄(비슷한 정도 < CHANGE_MIN_RATIO)은
  "바뀜"이 아니라 "삭제 + 추가"로 나눈다. 전혀 다른 줄을 글자 단위로 맞추면 알아보기 힘든 표시가 되기 때문이다.
- ignore_space: OCR 은 같은 글자라도 띄어쓰기가 조금씩 달라지는 일이 많아서, 공백 차이를 무시하는 선택지를 둔다.
  이때도 화면에는 원래 줄을 그대로 보여 준다 (비교할 때만 공백을 뺀다).
"""
from difflib import SequenceMatcher

CHANGE_MIN_RATIO = 0.4  # 이보다 덜 비슷하면 "바뀐 줄"이 아니라 "지우고 새로 쓴 줄"로 본다
INLINE_MAX_CHARS = 3000  # 이보다 긴 줄은 글자 단위 비교를 건너뛴다 (줄 전체를 바뀜으로 표시)


def _split(text: str) -> list[str]:
    """줄로 나눈다. 빈 문서는 줄 0개. 윈도우 줄바꿈(\\r\\n)도 같은 줄로 본다."""
    if not text:
        return []
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _key(line: str, ignore_space: bool) -> str:
    return "".join(line.split()) if ignore_space else line


def _inline(la: str, lb: str) -> tuple[list, list, float]:
    """바뀐 두 줄을 글자 단위로 비교한다. 돌려주는 값: (A 쪽 조각들, B 쪽 조각들, 비슷한 정도 0~1)"""
    if len(la) > INLINE_MAX_CHARS or len(lb) > INLINE_MAX_CHARS:
        ratio = SequenceMatcher(None, la, lb, autojunk=False).quick_ratio()
        return [["del", la]] if la else [], [["ins", lb]] if lb else [], ratio
    sm = SequenceMatcher(None, la, lb, autojunk=False)
    a_segs, b_segs = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            a_segs.append(["eq", la[i1:i2]])
            b_segs.append(["eq", lb[j1:j2]])
            continue
        if i2 > i1:
            a_segs.append(["del", la[i1:i2]])
        if j2 > j1:
            b_segs.append(["ins", lb[j1:j2]])
    return a_segs, b_segs, sm.ratio()


def compare_texts(text_a: str, text_b: str, ignore_space: bool = False) -> dict:
    lines_a, lines_b = _split(text_a or ""), _split(text_b or "")
    keys_a = [_key(line, ignore_space) for line in lines_a]
    keys_b = [_key(line, ignore_space) for line in lines_b]

    rows: list[dict] = []
    stats = {"lines_a": len(lines_a), "lines_b": len(lines_b), "equal": 0, "change": 0, "delete": 0, "insert": 0}
    matched = 0.0  # 같은 줄은 1, 바뀐 줄은 비슷한 정도만큼 더한다 (유사도 계산용)

    def side(no: int, text: str, segs=None) -> dict:
        out = {"no": no + 1, "text": text}
        if segs is not None:
            out["segs"] = segs
        return out

    def add_delete(i: int):
        rows.append({"type": "delete", "a": side(i, lines_a[i]), "b": None})
        stats["delete"] += 1

    def add_insert(j: int):
        rows.append({"type": "insert", "a": None, "b": side(j, lines_b[j])})
        stats["insert"] += 1

    sm = SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                i, j = i1 + k, j1 + k
                if lines_a[i] == lines_b[j]:
                    rows.append({"type": "equal", "a": side(i, lines_a[i]), "b": side(j, lines_b[j])})
                else:
                    # 공백 무시로 같다고 본 줄: 같은 줄로 세되, 화면에서 공백 차이는 보이게 글자 비교 결과를 붙인다
                    a_segs, b_segs, _ = _inline(lines_a[i], lines_b[j])
                    rows.append({"type": "equal", "a": side(i, lines_a[i], a_segs), "b": side(j, lines_b[j], b_segs)})
                stats["equal"] += 1
                matched += 1
        elif op == "delete":
            for i in range(i1, i2):
                add_delete(i)
        elif op == "insert":
            for j in range(j1, j2):
                add_insert(j)
        else:  # replace: 순서대로 짝짓고, 남는 줄은 삭제/추가
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                i, j = i1 + k, j1 + k
                a_segs, b_segs, ratio = _inline(lines_a[i], lines_b[j])
                if ratio >= CHANGE_MIN_RATIO:
                    rows.append({"type": "change", "a": side(i, lines_a[i], a_segs), "b": side(j, lines_b[j], b_segs)})
                    stats["change"] += 1
                    matched += ratio
                else:
                    add_delete(i)
                    add_insert(j)
            for i in range(i1 + n, i2):
                add_delete(i)
            for j in range(j1 + n, j2):
                add_insert(j)

    total = len(lines_a) + len(lines_b)
    stats["similarity"] = round(2 * matched / total, 4) if total else 1.0
    stats["identical"] = stats["change"] == stats["delete"] == stats["insert"] == 0
    return {"stats": stats, "rows": rows}
