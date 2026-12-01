"""
[이 파일이 하는 일]
그래프 이미지를 "그래프 → 표" 모델에 넣어 보고, 나온 표의 숫자가 OCR(PaddleOCR)이 읽은 숫자와 맞는지 비교한다.
막대그래프 열 이름이 "계열1, 계열2 …" 로 나오는 문제를 색 규칙 대신 모델로 풀 수 있는지 보기 위한 실험이다.

  # 이미 변환한 문서의 그래프 블록으로 (문서 id 는 backend/storage/ 아래 폴더 이름)
  python eval/compare_chart.py --doc 9382a289-17b3-4f86-95e2-945962864123 \\
      --method chart2table \\
      --method "ollama:hf.co/unsloth/gemma-4-E2B-it-GGUF:Q4_K_M" \\
      --method "ollama:hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M"

  --method chart2table      PaddleOCR 의 그래프 전용 모델 PP-Chart2Table (처음 실행 때 모델을 내려받는다)
  --method "ollama:모델"     Ollama 비전 모델에 JSON 으로 표를 달라고 한다 (여러 번 줄 수 있음)
  --blocks p1-b007 p1-b016  일부 블록만 (생략하면 structure.json 의 image 블록 전부)
  --no-page                 페이지 전체 그림은 빼고 블록만
  결과: backend/storage/{문서id}/chart_compare_날짜시각/ 에 요약표.md, results.json

[왜 이렇게 만들었는지]
- 블록 그림만 넣는 경우와 페이지 전체 그림을 넣는 경우를 둘 다 잰다.
  막대그래프 블록(p1-b007 등)을 잘라 낸 그림에는 범례(p1-b011)가 들어 있지 않아서, 블록만 보면
  모델도 열 이름을 알 수 없다. 페이지 전체를 넣으면 범례까지 보이지만 그래프가 여러 개라 더 어렵다.
- [규칙 3] 모델이 숫자를 지어낼 수 있으므로, 모델이 낸 숫자마다 OCR 결과에도 있는지 확인한다.
  "OCR 에 없는 숫자" 가 많을수록 그 모델은 그대로 믿으면 안 된다.
- 서비스 코드는 고치지 않는다. 결과 파일만 만든다.
"""
import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORAGE = ROOT / "backend" / "storage"
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")

PROMPT = (
    "이 그림의 그래프를 표로 옮겨 주세요. 그림에 실제로 적힌 글자와 숫자만 쓰고, 안 보이는 값은 지어내지 말고 null 로 두세요.\n"
    "막대그래프는 범례(색 네모 옆 이름)를 보고 막대 색에 맞는 이름을 열 이름으로 쓰세요.\n"
    "그래프가 여러 개면 charts 에 하나씩 넣으세요. 아래 JSON 형식으로만 답하세요.\n"
    '{"charts": [{"title": "그래프 제목 또는 null", "type": "bar|pie|line|other",'
    ' "columns": ["구분", "열 이름1", "열 이름2"], "rows": [["항목 이름", 값1, 값2]]}]}'
)


def numbers(text: str) -> list[str]:
    """글 속 숫자들. "11,9" 는 11.9 로 본다. 100 은 원그래프 가운데 표시라 비교에서 뺀다."""
    for n in NUM_RE.findall(text):
        n = n.replace(",", ".")
        try:
            if float(n) != 100:
                out.append(str(float(n)))
        except ValueError:
            pass
    return out


def ocr_numbers(storage: Path, block_ids: list[str]) -> set[str]:
    """results/{블록}.json 에 OCR 이 읽은 글자(text, raw_text 등)에서 숫자를 모은다."""
    found: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("text", "raw_text", "uncertain_text") and isinstance(v, str):
                    found.update(numbers(v))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for bid in block_ids:
        p = storage / "results" / f"{bid}.json"
        if p.exists():
            walk(json.loads(p.read_text(encoding="utf-8")))
    return found


def page_image(storage: Path, page: int) -> Path | None:
    """페이지 전체 그림. 이미지 업로드면 original.*, PDF 면 pages/ 아래 그림."""
    pages = sorted((storage / "pages").glob("*")) if (storage / "pages").exists() else []
    pngs = [p for p in pages if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    if len(pngs) >= page:
        return pngs[page - 1]
    orig = [p for p in storage.glob("original.*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    return orig[0] if orig else None


# ---------- 방법 1: PP-Chart2Table ----------
_chart_model = None


def run_chart2table(image: Path, device: str | None) -> str:
    global _chart_model
    if _chart_model is None:
        from paddleocr import ChartParsing
        _chart_model = ChartParsing(model_name="PP-Chart2Table", **({"device": device} if device else {}))
    out = []
    for r in _chart_model.predict({"image": str(image)}, batch_size=1):
        d = r.json if hasattr(r, "json") else dict(r)
        d = d.get("res", d)
        out.append(str(d.get("result", d)))
    return "\n".join(out)


# ---------- 방법 2: Ollama 비전 모델 ----------
def run_ollama(url: str, model: str, image: Path, timeout: int) -> str:
    body = {
        "model": model, "stream": False, "format": "json", "think": False,
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "user", "content": PROMPT,
                      "images": [base64.b64encode(image.read_bytes()).decode()]}],
    }
    req = urllib.request.Request(f"{url}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["message"]["content"]


def check(output: str, ocr: set[str]) -> dict:
    """모델이 낸 숫자 중 OCR 에도 있는 것 / 없는 것(지어냈거나 잘못 읽은 것)."""
    nums = numbers(output)
    ok = [n for n in nums if n in ocr]
    bad = [n for n in nums if n not in ocr]
    names = sorted(set(re.findall(r"계열\s*\d", output)))
    return {"n_numbers": len(nums), "in_ocr": len(ok), "not_in_ocr": bad, "generic_names": names}


def main():
    ap = argparse.ArgumentParser(description="그래프 → 표 모델 비교")
    ap.add_argument("--doc", required=True, help="backend/storage/ 아래 문서 id")
    ap.add_argument("--method", action="append", required=True, help='chart2table 또는 "ollama:모델이름"')
    ap.add_argument("--blocks", nargs="*", help="일부 블록만 (예: p1-b007 p1-b016)")
    ap.add_argument("--no-page", action="store_true", help="페이지 전체 그림은 빼기")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--device", default=None, help="chart2table 장치 (예: cpu, gpu:0). 생략하면 Paddle 기본값")
    args = ap.parse_args()

    storage = STORAGE / args.doc
    structure = json.loads((storage / "structure.json").read_text(encoding="utf-8"))
    blocks = [b for b in structure["blocks"] if b.get("type") == "image"]
    if args.blocks:
        blocks = [b for b in structure["blocks"] if b["block_id"] in args.blocks]
    all_ids = [b["block_id"] for b in structure["blocks"]]

    # 넣어 볼 그림 목록: (이름, 그림 경로, 비교할 OCR 숫자)
    targets = []
    for b in blocks:
        img = storage / "blocks" / f"{b['block_id']}.png"
        if img.exists():
            targets.append((b["block_id"], img, ocr_numbers(storage, [b["block_id"]])))
    if not args.no_page:
        pages = sorted({int(re.match(r"p(\d+)-", b["block_id"]).group(1)) for b in blocks} or {1})
        for pg in pages:
            img = page_image(storage, pg)
            if img:
                ids = [i for i in all_ids if i.startswith(f"p{pg}-")]
                targets.append((f"페이지{pg} 전체", img, ocr_numbers(storage, ids)))
    if not targets:
        sys.exit("넣어 볼 그림이 없습니다. --doc 과 --blocks 를 확인하세요.")

    out_dir = storage / f"chart_compare_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir()
    results = []
    for method in args.method:
        for name, img, ocr in targets:
            print(f"[{method}] {name} …", flush=True)
            t0 = time.time()
            try:
                if method == "chart2table":
                    text = run_chart2table(img, args.device)
                elif method.startswith("ollama:"):
                    text = run_ollama(args.ollama_url, method[len("ollama:"):], img, args.timeout)
                else:
                    sys.exit(f"모르는 방법: {method}")
                err = None
            except Exception as e:  # 한 그림이 실패해도 나머지는 계속 잰다
                text, err = "", f"{type(e).__name__}: {e}"
            sec = round(time.time() - t0, 1)
            row = {"method": method, "target": name, "image": str(img.relative_to(storage)), "seconds": sec,
                   "error": err, "output": text, **check(text, ocr)}
            results.append(row)
            print(f"    {sec}초 · 숫자 {row['in_ocr']}/{row['n_numbers']} OCR 과 일치"
                  + (f" · OCR 에 없는 숫자 {row['not_in_ocr']}" if row["not_in_ocr"] else "")
                  + (f" · 오류 {err}" if err else ""), flush=True)

    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# 그래프 → 표 비교", "", f"문서: {structure.get('file_name')} ({args.doc})", "",
          "| 방법 | 그림 | 시간(초) | 숫자 일치 | OCR 에 없는 숫자 | 계열N 이름 | 오류 |", "|---|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['method']} | {r['target']} | {r['seconds']} | {r['in_ocr']}/{r['n_numbers']} | "
                  f"{', '.join(r['not_in_ocr']) or '-'} | {', '.join(r['generic_names']) or '-'} | {r['error'] or '-'} |")
    md += ["", "## 모델 출력 원문", ""]
    for r in results:
        md += [f"### {r['method']} · {r['target']}", "", "```", r["output"] or "(출력 없음)", "```", ""]
    (out_dir / "요약표.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n결과: {out_dir / '요약표.md'}")


if __name__ == "__main__":
    main()
