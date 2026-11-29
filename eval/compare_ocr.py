"""
[이 파일이 하는 일]
여러 OCR 모델 조합(레이아웃·글자 검출·글자 인식·표 모델)을 같은 문서·같은 조건으로 돌려 정확도와 속도를 표로 만든다.

  python eval/compare_ocr.py --docs "문서 폴더"                          → 기본 조합 전부 비교
  python eval/compare_ocr.py --docs "문서 폴더" --only "현재 설정" "검출 server"   → 고른 조합만
  python eval/compare_ocr.py --docs "문서 폴더" --configs 내조합.json     → 조합 목록을 파일로 주기
  python eval/compare_ocr.py --list                                     → 기본 조합 목록만 보기

  문서 폴더: eval/make_docs.py 로 만든 문서들 + answers.json 이 있는 곳
  결과:      --out 폴더 (안 주면 문서 폴더/OCR비교결과_날짜시각/) 에 요약표.md, 상세.csv, 조합별/<조합>/<문서>.txt

  조합 파일(JSON) 예시 — 바꾸고 싶은 설정만 적는다. 나머지는 backend/.env 값을 그대로 쓴다
    [
      {"name": "현재 설정"},
      {"name": "검출 server", "TEXT_DET_MODEL": "PP-OCRv5_server_det"}
    ]

[왜 이렇게 만들었는지]
- 실제 서비스와 똑같은 파이프라인(runner.run_document)과 같은 합치기 규칙(merge_document)을 쓴다.
  → 여기서 좋은 조합이 실제 서비스에서도 좋다. compare_llm.py 와 같은 방식.
- 조합마다 "새 프로세스"에서 돌린다.
  같은 프로세스에서 모델을 바꿔 가며 불러오면 앞 조합의 모델이 메모리에 남아 메모리·속도 측정이 섞이기 때문이다.
  프로세스를 새로 띄우면 조합마다 빈 상태에서 시작하므로 "모델 로딩 시간"과 "최대 메모리"를 공정하게 잴 수 있다.
- 모델 로딩은 조합마다 한 번만 하고, 그 조합의 모든 문서에 재사용한다 (서버가 시작할 때 한 번 불러 두는 것과 같은 조건).
  로딩 시간은 처리 시간과 따로 잰다. (PaddleEngines 가 불러올 때 빈 이미지로 준비 운동을 하므로 첫 문서가 유난히 느리지 않다)
- 비교 중에는 시간 제한을 넉넉히(600초) 줘서 끝까지 처리한다. 대신 문서별 처리 시간이 .env 의 PROCESS_TIMEOUT_SEC 를
  넘었는지 따로 표시한다. (제한에 걸려 중간에 멈추면 정확도를 비교할 수 없기 때문)
- 실행 결과·중간 파일은 프로젝트 폴더 밖에만 쓴다 (git 에 섞이지 않게). OCR 중간 파일은 임시 폴더에 두고 지운다.

점수
- CER(글자 오류율) = 정답과 다른 글자 수 ÷ 정답 글자 수. 공백·줄바꿈 차이는 세지 않는다. 0 에 가까울수록 좋다.
  [규칙 2] 로 [추출 실패: p1-b003] 가 된 블록은 그 표시 글자가 그대로 비교되므로 오류로 잡힌다 (실패를 숨기면 점수가 좋아지는 일이 없게).
- 핵심 사실 보존: answers.json 의 key_facts(날짜·금액·수량 등)가 OCR 결과에 그대로 들어 있는 개수. 숫자를 잘못 읽으면 줄어든다.
- 실패 블록 / 실패 셀: [규칙 2] 로 "추출 실패" 처리된 블록·표 칸 수. CER 은 좋아도 실패가 많으면 쓰기 불편하다.
- 처리 시간: 문서별 초, 그리고 .env 의 시간 제한을 넘은 문서 수.
"""
import argparse
import csv
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from compare_llm import char_errors, fact_found, squeeze  # noqa: E402  (같은 eval 폴더. 채점 규칙을 LLM 비교와 똑같이 쓰려고 가져온다)

# 기본으로 비교할 조합. 한 번에 "한 칸만" 바꿔야 어느 모델 때문에 좋아졌는지 알 수 있다.
# 모델 이름은 PaddleOCR 3.x 공식 모델 이름. 처음 쓰는 모델은 첫 실행 때 자동으로 내려받는다.
DEFAULT_CONFIGS = [
    {"name": "현재 설정", "note": "backend/.env 그대로 (비교 기준)"},
    {"name": "검출 server", "TEXT_DET_MODEL": "PP-OCRv5_server_det", "note": "글자 위치 검출을 큰 모델로. 더 정확하지만 느림"},
    {"name": "검출 v6 medium", "TEXT_DET_MODEL": "PP-OCRv6_medium_det", "note": "글자 위치 검출 최신 세대 중간 크기"},
    {"name": "영어인식 v6 medium", "TEXT_REC_MODEL_EN": "PP-OCRv6_medium_rec", "note": "영어 인식 모델만 교체 (자동 모드에서 한국어 모델과 경쟁)"},
    {"name": "레이아웃 L", "LAYOUT_MODEL": "PP-DocLayout-L", "note": "plus 가 아닌 이전 레이아웃 모델"},
    {"name": "표 SLANeXt wired", "TABLE_MODEL": "SLANeXt_wired", "note": "선 있는 표 전용 구조 모델"},
]

CHILD_TIMEOUT_SEC = 1800  # 조합 하나가 이보다 오래 걸리면 멈춘다 (모델 다운로드가 멈춘 경우 등)
DOC_TIMEOUT_SEC = 600     # 비교 중 문서 하나의 시간 제한. 끝까지 처리해서 정확도를 재려고 넉넉히 준다


# ---------------------------------------------------------------------
# 조합 하나 실행 (새 프로세스 안에서)
# ---------------------------------------------------------------------


def _max_rss_mb() -> float | None:
    """이 프로세스가 지금까지 쓴 최대 메모리(MB). Windows 에는 resource 모듈이 없어서 None."""
    try:
        import resource
    except ImportError:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS 는 바이트, Linux 는 KB 단위로 알려 준다
    return round(rss / 1024 / 1024 if sys.platform == "darwin" else rss / 1024, 0)


def run_config(config: dict, docs_dir: str, answers: list[dict], work: str, queue) -> None:
    """
    받는 값: 조합(설정 덮어쓰기), 문서 폴더, 정답 목록, 임시 폴더, 결과를 돌려보낼 큐
    하는 일: 그 조합으로 모델을 불러와 모든 문서를 처리하고, 문서별 결과를 큐로 보낸다.
    새 프로세스에서 실행되므로 import 도 여기서 한다 (부모 프로세스는 paddle 을 불러오지 않아도 된다).
    """
    try:
        from app import db
        from app.config import Settings
        from app.pipeline import runner
        from app.pipeline.engines import load_engines
        from app.pipeline.merge import load_results, merge_document
        from app.pipeline.storage import DocStorage, read_json

        overrides = {k: v for k, v in config.items() if k not in ("name", "note")}
        work_dir = Path(work)
        # .env 를 읽은 뒤 조합의 값만 덮어쓴다. 저장 경로는 임시 폴더로 바꿔 실제 storage/·DB 를 더럽히지 않는다
        settings = Settings(STORAGE_DIR=work_dir / "storage", DB_PATH=work_dir / "app.db", LOG_DIR=work_dir / "logs",
                            PROCESS_TIMEOUT_SEC=DOC_TIMEOUT_SEC, **overrides)
        db.init_db(settings.DB_PATH)

        start = time.perf_counter()
        engines = load_engines(settings)
        load_sec = round(time.perf_counter() - start, 1)
        queue.put({"kind": "loaded", "load_sec": load_sec})

        for a in answers:
            src = Path(docs_dir) / a["file"]
            ftype = src.suffix[1:].lower()
            doc_id = str(uuid.uuid4())
            st = DocStorage(settings.STORAGE_DIR, doc_id)
            st.create_dirs()
            shutil.copy(src, st.original(ftype))
            file_id = db.insert_uploaded_file(settings.DB_PATH, doc_id, a["file"], str(st.original(ftype)), ftype)
            job = {"doc_id": doc_id, "file_id": file_id, "file_name": a["file"], "file_type": ftype,
                   "file_path": str(st.original(ftype)), "language": "auto"}

            t = time.perf_counter()
            runner.run_document(job, engines, settings)
            seconds = round(time.perf_counter() - t, 2)

            status = (read_json(st.status_json) or {}).get("state")
            row = {"kind": "doc", "file": a["file"], "status": status, "seconds": seconds,
                   "pages": 0, "blocks": 0, "ocr_blocks": 0, "failed_blocks": 0, "failed_cells": 0, "text": ""}
            if status == "done":
                structure = read_json(st.structure_json)
                results = load_results(st, structure)
                # 화면의 .txt 결과와 같은 규칙으로 합친다. 페이지 구분선은 정답에 없으므로 뺀다
                row["text"] = merge_document(structure, results, "txt", page_separator=False, debug=False,
                                             skip_page_furniture=settings.MERGE_SKIP_PAGE_FURNITURE)
                row["pages"] = len(structure.get("pages") or [])
                row["blocks"] = len(structure["blocks"])
                # 실제로 OCR 을 거친 블록 수. 디지털 PDF 는 텍스트 레이어를 그대로 읽어서(source=text-layer)
                # 글자 검출·인식 모델을 바꿔도 결과가 같다 → OCR 모델 비교에서는 스캔 문서만 따로 봐야 한다
                row["ocr_blocks"] = sum(1 for b in structure["blocks"] if b.get("source") == "ocr")
                row["failed_blocks"] = sum(1 for r in results.values() if r.get("status") != "done")
                row["failed_blocks"] += len(structure["blocks"]) - len(results)  # 결과 파일이 없는 블록도 실패
                row["failed_cells"] = sum(int(r.get("failed_cells") or 0) for r in results.values())
            queue.put(row)
        queue.put({"kind": "end", "max_rss_mb": _max_rss_mb()})
    except Exception as e:  # 모델 이름 오타, 다운로드 실패 등 → 이 조합만 실패로 기록하고 다른 조합은 계속
        queue.put({"kind": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


def run_config_isolated(config: dict, docs_dir: Path, answers: list[dict]) -> dict:
    """조합 하나를 새 프로세스에서 돌리고 결과를 모아 돌려준다. 진행 상황은 화면에 바로 찍는다."""
    ctx = mp.get_context("spawn")  # spawn: 부모의 메모리를 물려받지 않는 깨끗한 새 프로세스 (모든 OS 에서 같은 동작)
    queue = ctx.Queue()
    out = {"config": config, "load_sec": None, "max_rss_mb": None, "docs": [], "error": None}
    with tempfile.TemporaryDirectory(prefix="ocr_compare_") as work:
        proc = ctx.Process(target=run_config, args=(config, str(docs_dir), answers, work, queue))
        proc.start()
        deadline = time.monotonic() + CHILD_TIMEOUT_SEC
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.terminate()
                out["error"] = f"시간 초과 ({CHILD_TIMEOUT_SEC}초)"
                break
            try:
                msg = queue.get(timeout=min(remaining, 5))
            except Exception:  # 5초 동안 소식 없음 → 프로세스가 죽었는지 확인
                if not proc.is_alive():
                    out["error"] = out["error"] or f"프로세스가 비정상 종료됨 (exit {proc.exitcode})"
                    break
                continue
            if msg["kind"] == "loaded":
                out["load_sec"] = msg["load_sec"]
                print(f"    모델 로딩 {msg['load_sec']}s")
            elif msg["kind"] == "doc":
                out["docs"].append(msg)
                print(f"    {msg['file']}: {msg['status']} ({msg['seconds']}s)")
            elif msg["kind"] == "end":
                out["max_rss_mb"] = msg["max_rss_mb"]
                break
            elif msg["kind"] == "error":
                out["error"] = msg["error"]
                print(f"    실패: {msg['error']}")
                break
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
    return out


# ---------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------


def score(run: dict, answers: list[dict], time_limit: int) -> dict:
    """조합 하나의 문서별 결과에 점수를 붙이고, 조합 전체 합계를 계산한다."""
    by_file = {a["file"]: a for a in answers}
    rows = []
    for d in run["docs"]:
        a = by_file[d["file"]]
        ref_len = len(squeeze(a["text"]))
        errors = char_errors(a["text"], d["text"]) if d["status"] == "done" else ref_len
        facts = a.get("key_facts") or []
        rows.append({
            **d,
            "ref_chars": ref_len,
            "char_errors": errors,
            "cer": round(errors / ref_len, 4) if ref_len else 0.0,
            "facts_found": sum(1 for f in facts if fact_found(f, d["text"])),
            "facts_total": len(facts),
            "over_limit": d["seconds"] > time_limit,
        })
    def cer_of(subset):
        ref = sum(r["ref_chars"] for r in subset)
        return round(sum(r["char_errors"] for r in subset) / ref, 4) if ref else None

    scan_rows = [r for r in rows if r["ocr_blocks"] > 0]
    total = {
        "cer": cer_of(rows),
        "scan_cer": cer_of(scan_rows),  # OCR 을 실제로 거친 문서만. OCR 모델 비교의 핵심 숫자
        "scan_docs": len(scan_rows),
        "facts_found": sum(r["facts_found"] for r in rows),
        "facts_total": sum(r["facts_total"] for r in rows),
        "failed_blocks": sum(r["failed_blocks"] for r in rows),
        "blocks": sum(r["blocks"] for r in rows),
        "failed_cells": sum(r["failed_cells"] for r in rows),
        "seconds": round(sum(r["seconds"] for r in rows), 1),
        "slowest": max(rows, key=lambda r: r["seconds"]) if rows else None,
        "over_limit": sum(1 for r in rows if r["over_limit"]),
        "not_done": sum(1 for r in rows if r["status"] != "done"),
    }
    return {"rows": rows, "total": total}


# ---------------------------------------------------------------------
# 결과 저장
# ---------------------------------------------------------------------


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def write_outputs(out_dir: Path, runs: list[dict], scored: list[dict], answers: list[dict], time_limit: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 조합별 OCR 결과 텍스트 — 점수만 보지 말고 실제로 어떤 글자가 틀렸는지 열어 보라고 남긴다
    for run, sc in zip(runs, scored):
        d = out_dir / "조합별" / safe_name(run["config"]["name"])
        d.mkdir(parents=True, exist_ok=True)
        for r in sc["rows"]:
            (d / f"{Path(r['file']).stem}.txt").write_text(r["text"], encoding="utf-8")

    # 2) 상세.csv — 엑셀에서 열 수 있게 utf-8-sig (BOM 이 있어야 엑셀이 한글을 안 깨뜨린다)
    with open(out_dir / "상세.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["조합", "문서", "종류", "상태", "처리(s)", "페이지", "CER", "틀린 글자", "정답 글자", "핵심 사실", "블록", "실패 블록", "실패 셀", "시간 제한 초과"])
        for run, sc in zip(runs, scored):
            for r in sc["rows"]:
                kind = "스캔" if r["ocr_blocks"] > 0 else "디지털"
                w.writerow([run["config"]["name"], r["file"], kind, r["status"], r["seconds"], r["pages"], r["cer"], r["char_errors"],
                            r["ref_chars"], f"{r['facts_found']}/{r['facts_total']}", r["blocks"], r["failed_blocks"],
                            r["failed_cells"], "O" if r["over_limit"] else ""])

    # 3) 요약표.md
    lines = [f"# OCR 모델 비교 결과 ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- 문서 {len(answers)}개, 언어 자동(auto), 시간 제한 기준 {time_limit}초 (backend/.env 의 PROCESS_TIMEOUT_SEC)", ""]
    lines += ["## 한눈에 보기", "",
              "| 조합 | 바꾼 설정 | 스캔 문서 CER | 전체 CER | 핵심 사실 | 실패 블록 | 실패 셀 | 처리 합계(s) | 가장 느린 문서(s) | 제한 초과 | 로딩(s) | 최대 메모리(MB) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run, sc in zip(runs, scored):
        cfg = run["config"]
        changed = ", ".join(f"{k}={v}" for k, v in cfg.items() if k not in ("name", "note")) or "-"
        if run["error"]:
            lines.append(f"| {cfg['name']} | {changed} | 실패: {run['error']} | | | | | | | | | |")
            continue
        t = sc["total"]
        slow = f"{t['slowest']['seconds']} ({Path(t['slowest']['file']).stem[:2]})" if t["slowest"] else "-"
        pct = lambda v: f"{v * 100:.2f}%" if v is not None else "-"  # noqa: E731
        scan = f"**{pct(t['scan_cer'])}** ({t['scan_docs']}개)"
        cer = pct(t["cer"])
        if t["not_done"]:
            cer += f" (미완료 {t['not_done']})"
        lines.append(f"| {cfg['name']} | {changed} | {scan} | {cer} | {t['facts_found']}/{t['facts_total']} | {t['failed_blocks']}/{t['blocks']} | "
                     f"{t['failed_cells']} | {t['seconds']} | {slow} | {t['over_limit']} | {run['load_sec'] or '-'} | {run['max_rss_mb'] or '-'} |")

    lines += ["", "## 문서별 CER", "", "| 문서 | 종류 | " + " | ".join(r["config"]["name"] for r in runs) + " |",
              "|---|---|" + "---|" * len(runs)]
    for a in answers:
        cells, kind = [], "-"
        for sc in scored:
            r = next((x for x in sc["rows"] if x["file"] == a["file"]), None)
            cells.append(f"{r['cer'] * 100:.2f}% ({r['seconds']}s)" if r else "-")
            if r and kind == "-":
                kind = "스캔(OCR)" if r["ocr_blocks"] > 0 else "디지털(텍스트 레이어)"
        lines.append(f"| {a['file']} | {kind} | " + " | ".join(cells) + " |")

    lines += ["", "## 조합 설명", ""]
    for run in runs:
        lines.append(f"- **{run['config']['name']}**: {run['config'].get('note', '')}")
    lines += ["", "읽는 법",
              "- **스캔 문서 CER**: 실제로 OCR 을 거친 문서만 모은 글자 오류율. **OCR 모델 비교는 이 숫자로 판단**",
              "- **전체 CER**: 디지털 PDF 포함. 디지털 PDF 는 텍스트 레이어를 그대로 읽어 글자 모델을 바꿔도 같고, 레이아웃·표 모델만 영향을 줌. "
              "06 문서는 LLM 교정 시험용으로 텍스트 레이어에 0→O, 1→l 오류를 일부러 넣어 둬서 CER 이 높게 나옴",
              "- **CER**: 정답과 다른 글자 비율. 공백·줄바꿈 차이는 세지 않음. 표 칸 순서가 다르면 그만큼 오류로 잡혀서 0 이 되기는 어려움",
              "- **핵심 사실**: 날짜·금액·수량 같은 중요한 글자가 OCR 결과에 그대로 있는 수. 숫자를 하나 잘못 읽어도 줄어듦",
              "- **실패 블록/셀**: [규칙 2] 로 [추출 실패] 처리된 수. 실패 표시도 CER 에서 오류로 셈",
              "- **로딩**: 모델을 불러오는 시간 (서버 시작 때 한 번). 처리 시간에는 들어가지 않음",
              "- **최대 메모리**: 그 조합 프로세스가 쓴 최대 메모리. Windows 에서는 재지 않음 (-)",
              "- 한 조합에 한 칸만 바꿔야 어느 모델 때문에 달라졌는지 알 수 있음. 좋은 것끼리 합친 조합은 따로 한 번 더 돌려 확인"]
    (out_dir / "요약표.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="OCR 모델 조합 비교")
    p.add_argument("--docs", type=Path, help="문서 + answers.json 이 있는 폴더")
    p.add_argument("--configs", type=Path, help="조합 목록 JSON 파일 (안 주면 기본 조합)")
    p.add_argument("--only", nargs="+", help="이 이름의 조합만 실행")
    p.add_argument("--out", type=Path, help="결과 폴더 (기본: 문서 폴더/OCR비교결과_날짜시각)")
    p.add_argument("--list", action="store_true", help="기본 조합 목록만 보여 주고 끝냄")
    args = p.parse_args()

    configs = json.loads(args.configs.read_text(encoding="utf-8")) if args.configs else DEFAULT_CONFIGS
    if args.list:
        for c in configs:
            changed = ", ".join(f"{k}={v}" for k, v in c.items() if k not in ("name", "note")) or "(.env 그대로)"
            print(f"- {c['name']}: {changed}  — {c.get('note', '')}")
        return
    if not args.docs:
        p.error("--docs 가 필요합니다")
    if args.only:
        missing = set(args.only) - {c["name"] for c in configs}
        if missing:
            p.error(f"없는 조합 이름: {', '.join(sorted(missing))}  (--list 로 이름 확인)")
        configs = [c for c in configs if c["name"] in args.only]

    answers = json.loads((args.docs / "answers.json").read_text(encoding="utf-8"))
    missing_docs = [a["file"] for a in answers if not (args.docs / a["file"]).exists()]
    if missing_docs:
        sys.exit(f"answers.json 에 있지만 폴더에 없는 문서: {missing_docs}")

    from app.config import Settings  # 시간 제한 기준값만 읽는다 (모델은 부모 프로세스에서 불러오지 않음)
    time_limit = Settings().PROCESS_TIMEOUT_SEC

    out_dir = args.out or args.docs / f"OCR비교결과_{datetime.now():%Y-%m-%d_%H%M}"
    if ROOT in out_dir.resolve().parents:
        sys.exit("결과 폴더가 프로젝트 안에 있습니다. 실행 결과가 git 에 섞이지 않게 프로젝트 밖 폴더를 지정해 주세요.")

    runs = []
    for i, cfg in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {cfg['name']}")
        runs.append(run_config_isolated(cfg, args.docs, answers))
    scored = [score(r, answers, time_limit) for r in runs]
    write_outputs(out_dir, runs, scored, answers, time_limit)

    print(f"\n결과: {out_dir}")
    print((out_dir / "요약표.md").read_text(encoding="utf-8").split("## 문서별 CER")[0])


if __name__ == "__main__":
    main()
