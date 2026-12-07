"""Evaluate retrieval quality, abstention and latency; write results/eval_report.md.

    python -m eval.run_eval --questions eval/questions.jsonl --pdf-dir data/corpus

Runs the pipeline in-process (no HTTP) on a fresh copy of the corpus, offline by default.
"""

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app import db
from app.answer import answer_question
from app.retrieval import Mode, retrieve
from app.state import AppState
from eval.corpus import build_eval_state, library_versions, normalize, seed_everything

CONFIGS: list[tuple[str, Mode, bool]] = [
    ("dense", "dense", False),
    ("bm25", "bm25", False),
    ("hybrid", "hybrid", False),
    ("hybrid + rerank", "hybrid", True),
]
THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(11)]  # 0.20 .. 0.70
MAX_FALSE_ANSWER_RATE = 0.10


@dataclass
class Question:
    question: str
    evidence: str
    doc_name: str
    answerable: bool


def load_questions(path: Path) -> list[Question]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `make questions`, review the drafts, then save as {path}.")
    out = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip():
            d = json.loads(line)
            if d["answerable"] and not d.get("evidence", "").strip():
                raise SystemExit(f"{path}:{line_no}: answerable question has no evidence")
            out.append(Question(d["question"], d.get("evidence", ""), d.get("doc_name", ""), d["answerable"]))
    return out


def is_relevant(chunk_text: str, evidence: str) -> bool:
    """Relevance rule: a chunk is relevant iff it contains the evidence quote (after normalization).

    We label questions with a *quote*, not a chunk id, because chunk ids change whenever chunking
    changes (size, overlap, splitter). A quote stays valid, so the same test set can compare
    chunking strategies fairly. The cost: a quote that straddles two chunks matches neither, which
    is why quotes are kept short (5-20 words) and chunks overlap by one sentence.
    """
    return normalize(evidence) in normalize(chunk_text)


def first_relevant_rank(texts: list[str], evidence: str) -> int | None:
    return next((rank for rank, t in enumerate(texts, start=1) if is_relevant(t, evidence)), None)


def retrieval_metrics(state: AppState, questions: list[Question]) -> dict[str, dict[str, float]]:
    """Recall@k = share of questions with a relevant chunk in the top k.
    MRR@10 = mean of 1/rank of the first relevant chunk (0 if not in the top 10): rewards ranking it high."""
    results = {}
    for name, mode, rerank in CONFIGS:
        ranks = []
        for q in questions:
            res = retrieve(state, q.question, mode=mode, rerank=rerank, top_k=10)
            ranks.append(first_relevant_rank([c.text for c in res.chunks], q.evidence))
        results[name] = {
            "Recall@1": float(np.mean([r is not None and r <= 1 for r in ranks])),
            "Recall@5": float(np.mean([r is not None and r <= 5 for r in ranks])),
            "MRR@10": float(np.mean([1 / r if r is not None and r <= 10 else 0.0 for r in ranks])),
        }
    return results


def abstention_sweep(
    state: AppState, answerable: list[Question], unanswerable: list[Question]
) -> tuple[list[tuple[float, float, float | None]], float | None]:
    """For each threshold: answer rate on answerable Qs, false-answer rate on unanswerable Qs."""

    def best_scores(qs: list[Question]) -> np.ndarray:
        return np.array(
            [retrieve(state, q.question, mode="dense", rerank=False, top_k=1).best_dense for q in qs]
        )

    ans, unans = best_scores(answerable), best_scores(unanswerable)
    rows: list[tuple[float, float, float | None]] = []
    for t in THRESHOLDS:
        answer_rate = float(np.mean(ans >= t)) if len(ans) else 0.0
        false_rate = float(np.mean(unans >= t)) if len(unans) else None
        rows.append((t, answer_rate, false_rate))
    ok = [r for r in rows if r[2] is not None and r[2] <= MAX_FALSE_ANSWER_RATE]
    # Highest answer rate among safe thresholds; ties -> lower false-answer rate, then lower threshold.
    best = max(ok, key=lambda r: (r[1], -(r[2] or 0), -r[0]))[0] if ok else None
    return rows, best


def latency(state: AppState, questions: list[Question]) -> dict[str, tuple[float, float]]:
    # Warm-up: the first call pays one-off costs (lazy torch init, caches) that real traffic doesn't.
    answer_question(state, "warm up", mode="hybrid", rerank=True)
    samples: dict[str, list[float]] = {"retrieve": [], "rerank": [], "generate": [], "total": []}
    for q in questions:
        t = answer_question(state, q.question, mode="hybrid", rerank=True).timings_ms
        for stage in samples:
            samples[stage].append(getattr(t, stage))
    return {k: (float(np.percentile(v, 50)), float(np.percentile(v, 95))) for k, v in samples.items()}


def render_report(ctx: dict) -> str:
    s = ctx["state"].settings
    lines = [
        "# Evaluation report",
        "",
        f"Generated {ctx['when']} in {ctx['elapsed']:.1f}s by `eval/run_eval.py` (questions: `{ctx['qpath']}`).",
        "",
        "## 1. Retrieval quality (answerable questions only)",
        "",
        f"n = {ctx['n_scored']} answerable questions"
        + (
            f" ({ctx['n_missing']} skipped: evidence not found in any chunk, fix these labels)"
            if ctx["n_missing"]
            else ""
        ),
        "",
        "| Config | Recall@1 | Recall@5 | MRR@10 |",
        "|---|---|---|---|",
    ]
    for name, m in ctx["retrieval"].items():
        lines.append(f"| {name} | {m['Recall@1']:.3f} | {m['Recall@5']:.3f} | {m['MRR@10']:.3f} |")
    lines += ["", "## 2. Abstention threshold sweep (best dense cosine similarity)", ""]
    lines += ["| Threshold | Answer rate (answerable) | False-answer rate (unanswerable) |", "|---|---|---|"]
    for t, ar, fr in ctx["sweep"]:
        lines.append(f"| {t:.2f} | {ar:.3f} | {'n/a' if fr is None else f'{fr:.3f}'} |")
    if ctx["best_t"] is not None:
        lines += [
            "",
            f"**Recommended:** `ABSTAIN_THRESHOLD={ctx['best_t']:.2f}` — highest answer rate with "
            f"false-answer rate ≤ {MAX_FALSE_ANSWER_RATE:.0%}. Add that line to `.env`.",
        ]
    elif not ctx["n_unanswerable"]:
        lines += ["", "**No recommendation:** the test set has no unanswerable questions. Add ~20."]
    else:
        lines += [
            "",
            f"**No recommendation:** no threshold keeps false answers ≤ {MAX_FALSE_ANSWER_RATE:.0%}.",
        ]
    lines += [
        "",
        f"## 3. Latency, hybrid + rerank, provider `{ctx['provider']}` (ms, {len(ctx['questions'])} queries)",
        "",
        "| Stage | p50 | p95 |",
        "|---|---|---|",
    ]
    for stage, (p50, p95) in ctx["latency"].items():
        lines.append(f"| {stage} | {p50:.1f} | {p95:.1f} |")
    lines += [
        "",
        "## 4. Dataset and config",
        "",
        f"- PDFs: {ctx['n_docs']} · chunks: {ctx['n_chunks']}",
        f"- Questions: {len(ctx['questions'])} ({ctx['n_answerable']} answerable, {ctx['n_unanswerable']} unanswerable)",
        f"- Embedder: `{s.embed_model}` · reranker: `{s.rerank_model}` · device: `{s.device}`",
        f"- chunk_chars={s.chunk_chars}, overlap_sentences={s.chunk_overlap_sentences}, "
        f"candidate_k={s.candidate_k}, rrf_k={s.rrf_k}, abstain_threshold (used for latency run)={s.abstain_threshold}",
        f"- Seed: {ctx['seed']}",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in library_versions().items()),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--out", type=Path, default=Path("results/eval_report.md"))
    parser.add_argument("--use-llm", action="store_true", help="include the LLM in the latency run")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.perf_counter()
    seed_everything(args.seed)
    questions = load_questions(args.questions)
    with tempfile.TemporaryDirectory() as tmp:
        print("Building a fresh index over the corpus...")
        state = build_eval_state(args.pdf_dir, Path(tmp), use_llm=args.use_llm)
        all_texts = db.load_all_chunks(state.settings.db_path, state.embedder.dim)[2]
        answerable = [q for q in questions if q.answerable]
        # A label whose quote exists in no chunk can never be retrieved: that's a labeling error,
        # not a retrieval miss, so report it separately instead of letting it drag Recall down.
        scored = [q for q in answerable if any(is_relevant(t, q.evidence) for t in all_texts)]
        for q in answerable:
            if q not in scored:
                print(f"  WARNING evidence not found in corpus: {q.evidence[:70]!r}")
        unanswerable = [q for q in questions if not q.answerable]

        print("Retrieval metrics...")
        retrieval = retrieval_metrics(state, scored)
        print("Abstention sweep...")
        sweep, best_t = abstention_sweep(state, answerable, unanswerable)
        print("Latency...")
        lat = latency(state, questions)
        report = render_report(
            {
                "state": state,
                "qpath": args.questions,
                "questions": questions,
                "retrieval": retrieval,
                "sweep": sweep,
                "best_t": best_t,
                "latency": lat,
                "seed": args.seed,
                "n_scored": len(scored),
                "n_missing": len(answerable) - len(scored),
                "n_answerable": len(answerable),
                "n_unanswerable": len(unanswerable),
                "n_docs": sum(d["chunk_count"] > 0 for d in db.list_documents(state.settings.db_path)),
                "n_chunks": len(all_texts),
                "provider": state.llm.name if state.llm else "extractive",
                "when": time.strftime("%Y-%m-%d %H:%M"),
                "elapsed": time.perf_counter() - started,
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print("\n" + report)
    if best_t is not None:
        print(f"Set this in .env:\nABSTAIN_THRESHOLD={best_t:.2f}")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
