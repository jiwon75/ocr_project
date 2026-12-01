"""
[3단계 — 이 파일이 하는 일]
표(표 블록, 그래프 값 표, 표 안의 작은 표)를 "줄 하나 = 기록 하나" 로 바꿔 저장한다.
기록마다 열 이름을 붙여 두므로, 기록 하나만 꺼내 봐도 어느 열의 값인지 알 수 있다.

  | 구분 | 매우 낮다 | 낮다 |        →  {"구분": "MBC", "매우 낮다": "26.2", "낮다": "50.0"}
  | MBC  | 26.2     | 50.0 |            text: "MBC — 매우 낮다: 26.2, 낮다: 50.0"

[왜 만들었는지]
- 청크(chunking.py)는 표를 글자로 통째로 넣는다. 큰 표가 여러 청크로 잘리면 뒤 조각에는 열 이름이 없어
  "26.2" 가 무슨 값인지 알 수 없었다. 기록은 줄마다 열 이름이 붙어 있어 이런 일이 없다.
- 값은 숫자로 바꾸지 않고 칸 글자 그대로 둔다 ("1,000", "26.2%" 같은 표기를 바꾸면 원문과 달라진다).

[규칙]
- 칸 글자는 merge._cell_text 를 그대로 쓴다. 그래서 사용자 수정(edited_text), [추출 실패: p1-b003 r2c3] 표시([규칙 2]),
  신뢰도 미달 글자의 (?) 표시가 .txt 결과와 똑같다. 기록에만 다른 글자가 들어가는 일이 없다.
- 열 이름을 짐작하지 않는다([규칙 3]). 머리 행이 없는 표는 "열1, 열2 …", 이름 칸이 비었거나 실패면 "열N" 으로 둔다.
  그래프 범례를 못 읽어 "계열1" 로 나온 이름도 그대로 둔다 (화면 [수정] 으로 고치면 기록에도 반영된다).
- 위아래로 합쳐진 칸(rowspan)은 아래 줄에도 같은 값을 채운다. 줄 하나만 꺼내 봐도 뜻이 통하게 하기 위해서다.
  옆으로 합쳐진 칸(colspan)은 첫 열에만 값을 두고 나머지는 비운다 (같은 값이 여러 열 이름으로 중복되지 않게).
- 블록 전체를 글로 고친 표(edited_text), 실패한 표, 열이 1개뿐인 표(HWP 글상자)는 기록으로 만들지 않는다.
"""
from app.pipeline.merge import _cell_text, _grid, _piece_text, is_dropped


def _column_names(block_id: str, header_row: list | None, n_cols: int) -> list[str]:
    """머리 행 → 열 이름. 빈 이름·실패한 이름은 "열N", 같은 이름이 또 나오면 "이름 (2)" 로 겹치지 않게 한다."""
    names: list[str] = []
    for c in range(n_cols):
        cell = header_row[c] if header_row else None
        name = ""
        if isinstance(cell, dict) and (cell.get("edited_text") is not None or cell.get("status") != "failed"):
            name = " ".join(_cell_text(block_id, cell).split())  # 실패한 이름 칸은 [추출 실패] 대신 "열N" 으로 둔다
        elif cell == "covered" and names:
            name = names[-1].split(" (")[0]  # 옆으로 합쳐진 머리 칸: 왼쪽 이름을 이어 쓴다 ("2024", "2024 (2)")
        name = name or f"열{c + 1}"
        base, k = name, 2
        while name in names:
            name, k = f"{base} ({k})", k + 1
        names.append(name)
    return names


def _search_text(title: str | None, values: dict[str, str], has_header: bool) -> str:
    """검색용 한 줄. 머리 행이 있으면 "첫 칸 — 열: 값, …", 없으면 "값 | 값 | …"."""
    items = [(k, v) for k, v in values.items() if v]
    if not items:
        return ""
    if has_header:
        first_key, first_val = items[0]
        rest = ", ".join(f"{k}: {v}" for k, v in items[1:])
        body = f"{first_val} — {rest}" if rest else f"{first_key}: {first_val}"
    else:
        body = " | ".join(v for _, v in items)
    return f"[{title}] {body}" if title else body


def _table_records(block_id: str, table: dict, title: str | None) -> list[dict]:
    """표 하나(merge 와 같은 cells 형식) → 기록 목록 (아직 문서 정보는 붙이지 않은 것)."""
    if not table.get("cells") or not table.get("n_rows") or table.get("n_cols", 0) < 2:
        return []
    grid = _grid(table)
    start = 0
    # 맨 윗줄이 표 전체 폭 칸 하나뿐이면("변경 전") 열 이름이 아니라 표 제목이다 → 제목에 붙이고 다음 줄을 머리 행으로 본다
    while len(grid) - start >= 3 and isinstance(grid[start][0], dict) and grid[start][0].get("colspan", 1) >= table["n_cols"]:
        band = " ".join(_cell_text(block_id, grid[start][0]).split())
        title = f"{title} {band}".strip() if title else band or None
        start += 1
    has_header = bool(table.get("header_rows", 1)) and len(grid) - start >= 2
    names = _column_names(block_id, grid[start] if has_header else None, table["n_cols"])
    if has_header:
        start += 1
    body = grid[start:]
    out = []
    above: list[str] = [""] * table["n_cols"]  # 위 줄 값 (rowspan 으로 가려진 칸을 채울 때 쓴다)
    span_left = [0] * table["n_cols"]  # 그 열에서 위 칸의 rowspan 이 아직 몇 줄 더 이어지는지
    for i, row in enumerate(body):
        values: dict[str, str] = {}
        failed = 0
        for c, cell in enumerate(row):
            if isinstance(cell, dict):
                text = " ".join(_cell_text(block_id, cell).split())
                failed += cell.get("status") == "failed" and cell.get("edited_text") is None
                above[c], span_left[c] = text, cell.get("rowspan", 1) - 1
            elif cell == "covered" and span_left[c] > 0:
                text = above[c]  # 위에서 합쳐 내려온 칸
                span_left[c] -= 1
            else:
                text = ""  # 옆으로 합쳐진 칸 또는 빈칸
            values[names[c]] = text
        if not any(values.values()):
            continue
        out.append({"row": start + i, "title": title, "columns": names, "values": values, "failed_cells": int(failed),
                    "text": _search_text(title, values, has_header)})
    return out


def _sub_table_records(block_id: str, cell: dict, title: str | None) -> list[dict]:
    """칸 안의 작은 표(processors/table.py 의 cell["sub_tables"]: rows = 글자 2차원 목록) → 기록. 첫 줄을 머리 행으로 본다."""
    out = []
    for k, sub in enumerate(cell.get("sub_tables") or [], start=1):
        rows = sub.get("rows") or []
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue  # 열 1개짜리(테두리 상자)나 머리 행만 있는 표는 기록으로 만들 게 없다
        n_cols = max(len(r) for r in rows)
        cells = [{"row": r, "col": c, "text": v, "status": "done"} for r, row in enumerate(rows) for c, v in enumerate(row)]
        where = f"r{cell['row'] + 1}c{cell['col'] + 1} 표{k}"
        for rec in _table_records(block_id, {"n_rows": len(rows), "n_cols": n_cols, "cells": cells}, title):
            out.append({**rec, "source": where})
    return out


def _title(block_id: str, table: dict) -> str | None:
    """표 위 제목(head_text, 예: 원그래프 질문). 없으면 None."""
    parts = [_piece_text(block_id, p, "제목") for p in table.get("head_text") or []]
    if table.get("caption"):
        parts.insert(0, _piece_text(block_id, table["caption"], "제목"))
    text = " ".join(" ".join(parts).split())
    return text or None


def build_records(structure: dict, results: dict[str, dict], skip_page_furniture: bool) -> list[dict]:
    """
    문서 하나의 표 기록 목록 (블록 order 순서, [규칙 1]).
    기록: {"record_index"(1부터), "block_id", "page", "source"("표" | "그래프" | "r2c3 표1"), "row"(표 안 행 번호, 0부터),
          "title", "columns", "values"(열 이름 → 칸 글자), "failed_cells", "text"(검색용 한 줄)}
    """
    records: list[dict] = []
    for block in sorted(structure["blocks"], key=lambda b: b["order"]):
        block_id = block["block_id"]
        result = results.get(block_id)
        if not result or is_dropped(block, result, skip_page_furniture) or result.get("edited_text") is not None:
            continue
        if block["type"] == "table" and result.get("status") == "done" and result.get("table"):
            table, source = result["table"], "표"
        elif block["type"] == "image" and result.get("chart_table"):
            table, source = result["chart_table"], "그래프"
        else:
            continue
        title = _title(block_id, table)
        found = [{**r, "source": source} for r in _table_records(block_id, table, title)]
        for cell in table.get("cells") or []:
            found += _sub_table_records(block_id, cell, title)
        for r in found:
            records.append({"record_index": len(records) + 1, "block_id": block_id, "page": block["page"],
                            "source": r["source"], "row": r["row"], "title": r["title"], "columns": r["columns"],
                            "values": r["values"], "failed_cells": r["failed_cells"], "text": r["text"]})
    return records


def write_records(storage, settings) -> list[dict]:
    """3단계에서 부른다: 표 기록을 만들어 output/table_rows.json 에 저장하고 돌려준다 (DB 저장은 runner 의 db 단계)."""
    from app.pipeline.merge import load_results
    from app.pipeline.storage import read_json, write_json

    structure = read_json(storage.structure_json)
    records = build_records(structure, load_results(storage, structure), settings.MERGE_SKIP_PAGE_FURNITURE)
    write_json(storage.table_rows_json, {"count": len(records), "records": records})
    return records
