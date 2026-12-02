"""
[이 파일이 하는 일]
폴더 안 PDF 를 모두 변환해 보고, PDF 에서 자주 나는 문제를 쪽·블록 단위로 찾아 요약표로 만든다.
서비스 코드는 고치지 않는다. 결과는 따로 만든 임시 저장소(출력 폴더 안)에만 쓴다.

  python eval/check_pdfs.py --docs "PDF 폴더" [--out 결과폴더] [--only 이름일부 ...]

  결과: 결과폴더/PDF점검_날짜시각/요약표.md, results.json
        (변환 결과 파일·블록 그림은 결과폴더/.../storage/{문서id}/ 에 남아 화면 없이도 열어 볼 수 있다)

[찾는 문제]
  - 디지털/스캔 판단: 쪽마다 PDF 안 글자 수와 판단 결과. 글자가 조금 있는데 스캔으로 본 쪽은 "확인"
  - 디지털 쪽 글자 빠짐: PDF 안 낱말 중 결과 글자에 없는 낱말 비율 (띄어쓰기 차이는 무시하고 비교)
  - 추출 실패 블록 수
  - 표: 표 수, 합친 칸 안에 글자 줄이 여러 개인 칸(서로 다른 칸이 합쳐졌을 수 있음, 예: "SQL활용\\n관리구문"),
        1행짜리 칸인데 상자가 표 높이의 70% 넘게 덮는 칸(행 나누기가 틀렸을 수 있음, 예: 각 행 첫 줄이 마지막 행으로 몰림)
  - 그래프: chart 로 분류된 그림 수와 그중 값 표로 바뀐 수
  - 시간: 문서마다 변환 시간 (PROCESS_TIMEOUT_SEC 와 비교)
"""
import argparse
import json
import re
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import pymupdf  # noqa: E402

from app import db  # noqa: E402
from app.config import Settings  # noqa: E402
from app.pipeline import runner  # noqa: E402
from app.pipeline.engines import load_engines  # noqa: E402
from app.pipeline.merge import load_results, merge_document  # noqa: E402
from app.pipeline.storage import DocStorage, read_json  # noqa: E402

WORD_RE = re.compile(r"[0-9A-Za-z가-힣]+")


def words(text: str) -> list[str]:
    """비교용 낱말. 띄어쓰기 차이를 무시하려고 글자·숫자 덩어리만 소문자로."""
    return [w.lower() for w in WORD_RE.findall(text or "")]


def missing_ratio(pdf_text: str, result_text: str) -> tuple[float, list[str]]:
    """PDF 안 낱말 중 결과 글자(띄어쓰기 없앤 것)에 없는 낱말 비율과 예시."""
    flat = "".join(words(result_text))
    ws = [w for w in words(pdf_text) if len(w) >= 2]
    if not ws:
        return 0.0, []
    miss = [w for w in ws if w not in flat]
    return len(miss) / len(ws), list(dict.fromkeys(miss))[:8]


def check_one(pdf: Path, settings: Settings, engines) -> dict:
    doc_id = str(uuid.uuid4())
    st = DocStorage(settings.STORAGE_DIR, doc_id)
    st.create_dirs()
    dest = st.original("pdf")
    shutil.copy(pdf, dest)
    file_id = db.insert_uploaded_file(settings.DB_PATH, doc_id, pdf.name, str(dest), "pdf")
    t0 = time.time()
    runner.run_document({"doc_id": doc_id, "file_id": file_id, "file_name": pdf.name, "file_type": "pdf",
                         "file_path": str(dest), "language": "auto"}, engines, settings)
    seconds = round(time.time() - t0, 1)
    status = read_json(st.status_json) or {}
    row = {"file": pdf.name, "doc_id": doc_id, "seconds": seconds, "state": status.get("state"),
           "error": (status.get("error") or {}).get("message"), "pages": [], "issues": []}
    structure = read_json(st.structure_json)
    if not structure:
        row["issues"].append(f"구조 없음 ({row['error']})")
        return row
    results = load_results(st, structure)
    pdf_doc = pymupdf.open(dest)
    for page in structure["pages"]:
        no = page["page"]
        blocks = [b for b in structure["blocks"] if b["page"] == no]
        pdf_text = pdf_doc[no - 1].get_text()
        page_text = merge_document({"blocks": blocks}, results, "txt", False, False, settings.MERGE_SKIP_PAGE_FURNITURE)
        info = {"page": no, "digital": bool(page.get("text_layer")), "pdf_chars": len(pdf_text.strip()),
                "blocks": len(blocks), "failed": 0, "tables": 0, "merged_cells": [], "tall_cells": [], "charts": 0, "chart_tables": 0}
        if info["digital"]:
            info["missing_ratio"], info["missing_examples"] = missing_ratio(pdf_text, page_text)
            if info["missing_ratio"] > 0.05:
                row["issues"].append(f"{no}쪽: PDF 낱말 {info['missing_ratio']:.0%} 가 결과에 없음 (예: {', '.join(info['missing_examples'][:4])})")
        elif 0 < info["pdf_chars"] < settings.PDF_TEXT_LAYER_MIN_CHARS:
            row["issues"].append(f"{no}쪽: PDF 글자 {info['pdf_chars']}자 있는데 스캔으로 판단 (디지털 판단 기준 {settings.PDF_TEXT_LAYER_MIN_CHARS}자)")
        for b in blocks:
            r = results.get(b["block_id"]) or {}
            if r.get("status") == "failed":
                info["failed"] += 1
            if b["type"] == "table" and r.get("table"):
                info["tables"] += 1
                cells = r["table"].get("cells", [])
                boxes = [c["box"] for c in cells if c.get("box")]
                if r["table"].get("n_rows", 0) >= 3 and boxes:
                    top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
                    for c in cells:
                        bx = c.get("box")
                        if bx and c.get("rowspan", 1) == 1 and bottom > top and (bx[3] - bx[1]) >= 0.7 * (bottom - top):
                            info["tall_cells"].append(f"{b['block_id']} r{c['row'] + 1}c{c['col'] + 1}: {(c.get('text') or '')[:30]!r}")
                for c in cells:
                    text = (c.get("text") or "").strip()
                    if c.get("rowspan", 1) >= 2 and "\n" in text and len(text.split("\n")) <= 4:
                        info["merged_cells"].append(f"{b['block_id']} r{c['row'] + 1}c{c['col'] + 1} (합친 {c['rowspan']}행): {text!r}")
            if b["type"] == "image" and b.get("label") == "chart":
                info["charts"] += 1
                info["chart_tables"] += bool(r.get("chart_table"))
        for m in info["merged_cells"]:
            row["issues"].append(f"{no}쪽 표: 서로 다른 칸이 합쳐졌을 수 있음 — {m}")
        for m in info["tall_cells"]:
            row["issues"].append(f"{no}쪽 표: 1행 칸 상자가 표 높이를 거의 다 덮음(행 나누기 의심) — {m}")
        if info["failed"]:
            row["issues"].append(f"{no}쪽: 추출 실패 블록 {info['failed']}개")
        row["pages"].append(info)
    if seconds > 0.8 * settings.PROCESS_TIMEOUT_SEC:
        row["issues"].append(f"시간 {seconds}초 — 제한 {settings.PROCESS_TIMEOUT_SEC}초에 가까움")
    return row


def main():
    ap = argparse.ArgumentParser(description="PDF 점검: 쪽·블록 단위로 자주 나는 문제 찾기")
    ap.add_argument("--docs", required=True, help="PDF 가 들어 있는 폴더")
    ap.add_argument("--out", default=None, help="결과 폴더 (생략하면 --docs 폴더)")
    ap.add_argument("--only", nargs="*", help="파일 이름에 이 글자가 들어간 PDF 만")
    args = ap.parse_args()

    docs = Path(args.docs)
    pdfs = sorted(p for p in docs.glob("*.pdf") if not args.only or any(o in p.name for o in args.only))
    if not pdfs:
        sys.exit("PDF 가 없습니다. --docs 폴더를 확인하세요.")
    out = Path(args.out or docs) / f"PDF점검_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    # 서비스 DB·저장소와 섞이지 않게 결과 폴더 안에 따로 만든다. 나머지 설정은 backend/.env 그대로
    settings = Settings(STORAGE_DIR=out / "storage", DB_PATH=out / "check.db")
    db.init_db(settings.DB_PATH)
    print("모델 불러오는 중…", flush=True)
    engines = load_engines(settings)

    rows = []
    for i, pdf in enumerate(pdfs, start=1):
        print(f"[{i}/{len(pdfs)}] {pdf.name} …", flush=True)
        try:
            row = check_one(pdf, settings, engines)
        except Exception as e:  # 한 문서가 터져도 나머지는 계속 본다
            row = {"file": pdf.name, "state": "error", "error": f"{type(e).__name__}: {e}", "pages": [], "issues": [f"점검 중 오류: {e}"]}
        rows.append(row)
        print(f"    {row.get('state')} · {row.get('seconds', '-')}초 · 문제 {len(row['issues'])}건", flush=True)

    (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# PDF 점검", "", f"PDF {len(rows)}개 · {datetime.now():%Y-%m-%d %H:%M}", "",
          "| 파일 | 상태 | 시간(초) | 쪽 (디지털/스캔) | 실패 블록 | 표 | 합쳐진 칸 의심 | 행 나누기 의심 | 그래프 (표로 바뀜) | 문제 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ps = r["pages"]
        md.append(f"| {r['file']} | {r.get('state')} | {r.get('seconds', '-')} | "
                  f"{len(ps)} ({sum(p['digital'] for p in ps)}/{sum(not p['digital'] for p in ps)}) | "
                  f"{sum(p['failed'] for p in ps)} | {sum(p['tables'] for p in ps)} | {sum(len(p['merged_cells']) for p in ps)} | "
                  f"{sum(len(p['tall_cells']) for p in ps)} | "
                  f"{sum(p['charts'] for p in ps)} ({sum(p['chart_tables'] for p in ps)}) | {len(r['issues'])} |")
    md += ["", "## 문제 목록 (오류 리스트 양식에 옮겨 적을 것)", ""]
    for r in rows:
        if r["issues"]:
            md += [f"### {r['file']}", ""] + [f"- {x}" for x in r["issues"]] + [""]
    (out / "요약표.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n결과: {out / '요약표.md'}")


if __name__ == "__main__":
    main()
