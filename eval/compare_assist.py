"""
[이 파일이 하는 일]
AI 도우미의 "요약 모델 + 이미지(AI OCR) 모델" 조합을 비교한다.
모델 하나로 통합했을 때(요약·이미지 같은 모델)와 나눴을 때(OLLAMA_VISION_MODEL 따로)를 같은 문서로 재서
품질(요약 핵심 사실, AI OCR 글자 오류율)과 시간(모델을 바꿔 불러오는 시간 포함)을 한 표로 만든다.

  python eval/compare_assist.py --docs "문서 폴더" \\
      --pair "gemma 통합=hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M" \\
      --pair "gemma+vl 나눔=hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M|qwen3-vl:4b" \\
      --only 01 03 04 10

  --pair "이름=요약모델|이미지모델"   이미지모델을 생략하면 요약모델 하나로 통합 (여러 번 줄 수 있음)
  --only 01 03 ...                  문서 이름 앞 번호로 일부만 (생략하면 answers.json 의 문서 전부)
  결과: 문서 폴더/도우미비교_날짜시각/ 에 요약표.md, results.json, 조합별 후보·요약

[왜 이렇게 만들었는지]
- 실제 화면 사용 순서처럼 문서마다 "요약 → AI OCR" 을 차례로 부른다. 나눠 쓰면 이때마다 모델이 바뀌므로,
  모델을 다시 불러오는 시간이 실제처럼 시간에 들어간다 (통합 vs 나눔의 속도 차이가 여기서 드러난다).
- 조합을 시작할 때마다 모든 모델을 메모리에서 내려서 같은 조건(처음 켠 상태)에서 시작한다.
- 화면의 AI 도우미와 같은 함수(core.summarize, jobs._run_ocr, jobs.apply_ocr)를 그대로 부른다.
  디지털 PDF 글자 블록 제외(AI_OCR_SKIP_TEXT_LAYER) 같은 설정도 서비스와 똑같이 적용된다.
- OCR(PaddleOCR)은 모델과 상관없으므로 문서마다 한 번만 하고 모든 조합이 같은 결과를 쓴다.
- 교정 비교는 eval/compare_llm.py 가 따로 한다 (여기서는 통합/나눔에 따라 달라지는 요약·이미지만 잰다).
- [규칙 2] AI OCR 후보는 점수를 매기려고 임시 폴더의 복사본에만 적용하고, 조합마다 원래대로 되돌린다.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

from compare_llm import char_errors, fact_found, invented_numbers, ocr_text, ollama_models, squeeze, unload  # noqa: E402

from app import db  # noqa: E402
from app.assist import core, jobs, ollama  # noqa: E402
from app.config import Settings  # noqa: E402
from app.pipeline import runner  # noqa: E402
from app.pipeline.merge import load_results  # noqa: E402
from app.pipeline.storage import DocStorage, read_json, write_json  # noqa: E402


def parse_pair(text: str) -> dict:
    """'이름=요약모델|이미지모델' → {"name", "text", "vision"}. 이미지모델이 없으면 통합."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"--pair 는 '이름=요약모델|이미지모델' 형식이어야 합니다: {text}")
    name, models = text.split("=", 1)
    text_model, _, vision_model = models.partition("|")
    text_model, vision_model = text_model.strip(), (vision_model.strip() or text_model.strip())
    return {"name": name.strip(), "text": text_model, "vision": vision_model, "split": vision_model != text_model}


def run_ocr(docs_dir: Path, answers: list[dict], settings: Settings) -> list[dict]:
    """문서를 실제 파이프라인으로 한 번씩 처리한다. 블록 이미지·결과 파일이 있는 storage 도 함께 돌려준다."""
    from app.pipeline.engines import load_engines

    db.init_db(settings.DB_PATH)
    print("OCR 모델 불러오는 중...", flush=True)
    engines = load_engines(settings)
    docs = []
    for a in answers:
        src = docs_dir / a["file"]
        ftype = src.suffix[1:].lower()
        doc_id = str(uuid.uuid4())
        st = DocStorage(settings.STORAGE_DIR, doc_id)
        st.create_dirs()
        shutil.copy(src, st.original(ftype))
        file_id = db.insert_uploaded_file(settings.DB_PATH, doc_id, a["file"], str(st.original(ftype)), ftype)
        start = time.perf_counter()
        runner.run_document({"doc_id": doc_id, "file_id": file_id, "file_name": a["file"], "file_type": ftype,
                             "file_path": str(st.original(ftype)), "language": "auto"}, engines, settings)
        structure = read_json(st.structure_json)
        results = load_results(st, structure)
        # AI OCR 을 적용한 뒤 되돌리기 위한 원래 블록 결과
        snapshot = {b["block_id"]: read_json(st.block_result(b["block_id"])) for b in structure["blocks"]}
        docs.append({"answer": a, "st": st, "structure": structure, "results": results, "snapshot": snapshot,
                     "base_text": ocr_text(structure, results, settings)})
        print(f"  OCR {a['file']}: {time.perf_counter() - start:.1f}s, 블록 {len(structure['blocks'])}개", flush=True)
    return docs


def restore(doc: dict) -> None:
    for bid, r in doc["snapshot"].items():
        if r is not None:
            write_json(doc["st"].block_result(bid), r)


def cer(ref: str, hyp: str) -> float:
    r = squeeze(ref)
    return round(char_errors(ref, hyp) / len(r), 4) if r else 0.0


def run_pair(pair: dict, docs: list[dict], base: Settings) -> dict:
    settings = base.model_copy(update={"OLLAMA_MODEL": pair["text"], "OLLAMA_VISION_MODEL": pair["vision"]})
    for m in {pair["text"], pair["vision"]}:  # 같은 조건(처음 켠 상태)에서 시작
        unload(settings, m)

    def chat(system, user, json_mode=False):
        return ollama.chat(settings, system, user, json_mode)

    rows = []
    started = time.perf_counter()
    for i, doc in enumerate(docs, 1):
        a, st = doc["answer"], doc["st"]
        restore(doc)
        row = {"file": a["file"]}
        # 1) 요약 (요약 모델)
        t = time.perf_counter()
        try:
            summary = core.summarize(chat, core.document_text(doc["structure"], doc["results"]), settings.LLM_CHUNK_CHARS)["summary"]
            row["summary_error"] = None
        except ollama.LLMError as e:
            summary, row["summary_error"] = "", str(e)
        row["summary_sec"] = round(time.perf_counter() - t, 1)
        facts = a.get("key_facts") or []
        row["facts_found"] = sum(fact_found(f, summary) for f in facts)
        row["facts_total"] = len(facts)
        row["invented"] = invented_numbers(summary, doc["base_text"], a["text"])
        row["summary"] = summary
        # 2) AI OCR (이미지 모델) — 나눠 쓰면 여기서 모델이 바뀐다
        t = time.perf_counter()
        path = st.assist_json("ocr")
        head = {"kind": "ocr", "model": jobs.model_for(settings, "ocr"), "state": "running"}
        try:
            out = jobs._run_ocr(settings, st, doc["structure"], doc["results"], path, head)
            row["ocr_error"] = None
        except ollama.LLMError as e:
            out, row["ocr_error"] = {"candidates": [], "skipped_text_layer": 0}, str(e)
        row["ocr_sec"] = round(time.perf_counter() - t, 1)
        cands = out["candidates"]
        write_json(path, {**head, **out, "state": "done"})
        jobs.apply_ocr(st, [c["block_id"] for c in cands])
        ai_text = ocr_text(doc["structure"], load_results(st, doc["structure"]), settings)
        restore(doc)
        row.update({"ai_blocks": len(cands), "skipped_text_layer": out.get("skipped_text_layer", 0),
                    "cer_base": cer(a["text"], doc["base_text"]), "cer_ai": cer(a["text"], ai_text),
                    "candidates": cands})
        rows.append(row)
        print(f"  [{pair['name']}] {i}/{len(docs)} {a['file']}: 요약 {row['summary_sec']}s "
              f"(핵심 {row['facts_found']}/{row['facts_total']}, 지어낸 숫자 {len(row['invented'])}) | "
              f"AI OCR {row['ocr_sec']}s 블록 {row['ai_blocks']}개 CER {row['cer_base']:.2%} → {row['cer_ai']:.2%}"
              + (f" | 오류: {row['summary_error'] or row['ocr_error']}" if row['summary_error'] or row['ocr_error'] else ""),
              flush=True)
    for m in {pair["text"], pair["vision"]}:
        unload(settings, m)
    return {**pair, "rows": rows, "total_sec": round(time.perf_counter() - started, 1)}


def write_outputs(out: Path, reports: list[dict], started: datetime, only: list[str] | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# AI 도우미 모델 조합 비교 ({started:%Y-%m-%d %H:%M})", "",
             f"- 문서: {', '.join(only) if only else 'answers.json 전부'} / 순서: 문서마다 요약 → AI OCR (실제 사용 순서)",
             "- 시간에는 모델을 메모리에 불러오는 시간이 포함됨. 나눔(요약·이미지 모델이 다름)은 문서마다 모델이 바뀜",
             "- AI OCR CER: AI 후보를 모두 적용했을 때 정답 대비 글자 오류율 (PaddleOCR만 = 적용 전)", "",
             "| 조합 | 요약 모델 | 이미지 모델 | 요약 핵심 사실 | 지어낸 숫자 | AI OCR CER (전→후) | 요약 시간 | AI OCR 시간 | 전체 시간 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in reports:
        rows = r["rows"]
        ff, ft = sum(x["facts_found"] for x in rows), sum(x["facts_total"] for x in rows)
        inv = sum(len(x["invented"]) for x in rows)
        cb = sum(x["cer_base"] for x in rows) / len(rows) if rows else 0
        ca = sum(x["cer_ai"] for x in rows) / len(rows) if rows else 0
        lines.append(f"| {r['name']} | `{r['text']}` | `{r['vision']}`{' (같음)' if not r['split'] else ''} | "
                     f"{ff}/{ft} ({ff / ft:.0%}) | {inv} | {cb:.2%} → {ca:.2%} | "
                     f"{sum(x['summary_sec'] for x in rows):.0f}s | {sum(x['ocr_sec'] for x in rows):.0f}s | {r['total_sec']:.0f}s |"
                     if ft else f"| {r['name']} | `{r['text']}` | `{r['vision']}` | - | {inv} | {cb:.2%} → {ca:.2%} | - | - | {r['total_sec']:.0f}s |")
    lines += ["", "AI OCR CER 은 문서별 오류율의 평균. 문서별 값과 요약 원문은 results.json 참고", ""]
    for r in reports:
        lines += [f"## {r['name']}", "", "| 문서 | 요약 | 핵심 | 지어낸 숫자 | AI OCR | 블록 (제외) | CER 전→후 |", "|---|---|---|---|---|---|---|"]
        for x in r["rows"]:
            lines.append(f"| {x['file']} | {x['summary_sec']}s | {x['facts_found']}/{x['facts_total']} | "
                         f"{', '.join(x['invented']) or 0} | {x['ocr_sec']}s | {x['ai_blocks']} ({x['skipped_text_layer']}) | "
                         f"{x['cer_base']:.2%} → {x['cer_ai']:.2%} |")
        lines.append("")
    (out / "요약표.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="AI 도우미 요약·이미지 모델 조합(통합/나눔) 비교")
    parser.add_argument("--docs", type=Path, required=True, help="문서 + answers.json 이 있는 폴더")
    parser.add_argument("--pair", type=parse_pair, action="append", required=True,
                        help="'이름=요약모델|이미지모델' (이미지모델 생략 = 통합). 여러 번 줄 수 있음")
    parser.add_argument("--only", nargs="*", help="문서 이름 앞 번호 (예: 01 03 04)")
    parser.add_argument("--out", type=Path, help="결과 폴더 (기본: 문서 폴더/도우미비교_날짜시각)")
    args = parser.parse_args()

    started = datetime.now()
    docs_dir = args.docs.resolve()
    answers = json.loads((docs_dir / "answers.json").read_text(encoding="utf-8"))
    if args.only:
        answers = [a for a in answers if any(a["file"].startswith(p) for p in args.only)]
        if not answers:
            parser.error(f"--only 에 맞는 문서가 없습니다: {args.only}")
    out = (args.out or docs_dir / f"도우미비교_{started:%Y-%m-%d_%H%M}").resolve()
    if out == ROOT or ROOT in out.parents:
        parser.error(f"결과 폴더는 프로젝트 밖이어야 합니다: {out}")

    base = Settings()  # backend/.env [규칙 4]
    installed = ollama_models(base)
    wanted = {m for p in args.pair for m in (p["text"], p["vision"])}
    missing = [m for m in wanted if m not in installed and f"{m}:latest" not in installed]
    if missing:
        parser.error(f"Ollama 에 없는 모델: {missing} (ollama pull 로 받거나 ollama list 로 이름 확인)")
    print(f"문서 {len(answers)}개, 조합 {len(args.pair)}개: " + ", ".join(p["name"] for p in args.pair), flush=True)

    work = Path(tempfile.mkdtemp(prefix="assist-compare-"))
    try:
        settings = base.model_copy(update={"STORAGE_DIR": work / "storage", "DB_PATH": work / "app.db",
                                           "LOG_DIR": work / "logs", "PROCESS_TIMEOUT_SEC": 600})
        docs = run_ocr(docs_dir, answers, settings)
        reports = []
        for pair in args.pair:
            print(f"\n=== {pair['name']}: 요약 {pair['text']} / 이미지 {pair['vision']} ===", flush=True)
            reports.append(run_pair(pair, docs, base))
            write_outputs(out, reports, started, args.only)  # 조합 하나 끝날 때마다 저장 (중간에 멈춰도 남게)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\n결과 → {out}")


if __name__ == "__main__":
    main()
