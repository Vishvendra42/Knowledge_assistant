"""Draft evaluation questions from random chunks, for a human to review.

    python -m eval.generate_questions --pdf-dir data/corpus --n 40

With an LLM key set, each draft gets a question + an exact evidence quote. Without one, drafts get
only a suggested evidence quote and an empty question for you to write.
"""

import argparse
import json
import random
import re
import tempfile
import time
from pathlib import Path

from app import db
from app.chunking import split_sentences
from app.llm import LLMError
from eval.corpus import build_eval_state, normalize, seed_everything

PROMPT = """Here is a passage from a document:

\"\"\"{chunk}\"\"\"

Write ONE factual question that this passage answers, and copy a short EXACT quote (5 to 20 words)
from the passage that contains the answer. The question must make sense without seeing the passage
(no "according to the passage"). Reply with JSON only: {{"question": "...", "evidence": "..."}}"""

INSTRUCTIONS = """
Next steps (this is the part that makes the evaluation trustworthy):
  1. Open {out} and check EVERY line by hand:
     - Is the question natural, specific and answerable from the evidence?
     - Is `evidence` copied exactly from the document (5-20 words)?
     - Fill in any empty `question` fields; delete drafts that are bad or trivial.
  2. Write about 20 UNANSWERABLE questions yourself: plausible questions on the same topics whose
     answer is NOT in your PDFs. Format:
       {{"question": "...", "evidence": "", "doc_name": "", "answerable": false}}
  3. Save the result as eval/questions.jsonl and run `make eval`.
"""


def _suggest_evidence(chunk: str, rng: random.Random) -> str:
    """Offline mode: pick a mid-length sentence and keep its first 20 words as the evidence."""
    candidates = [s for s in split_sentences(chunk) if 6 <= len(s.split()) <= 40] or [chunk]
    return " ".join(rng.choice(candidates).split()[:20])


def _generate_patiently(state, prompt: str, attempts: int = 5, wait_s: float = 20.0) -> str:
    """Free LLM tiers allow only a few thousand tokens per minute, so a batch script hits HTTP 429
    quickly. Here (unlike in the API, where we fall back immediately) waiting is the right call."""
    for attempt in range(1, attempts + 1):
        try:
            return state.llm.generate(prompt)
        except LLMError as e:
            if "429" not in str(e) or attempt == attempts:
                raise
            print(f"  rate limited, waiting {wait_s:.0f}s (attempt {attempt}/{attempts})")
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def _draft_with_llm(state, chunk: str) -> dict | None:
    assert state.llm is not None
    try:
        raw = _generate_patiently(state, PROMPT.format(chunk=chunk))
        parsed = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))  # type: ignore[union-attr]
        question, evidence = parsed["question"].strip(), parsed["evidence"].strip()
    except Exception as e:  # noqa: BLE001 - skip one bad draft, keep going
        print(f"  skipped a draft: {e!r}")
        return None
    # Reject quotes the model paraphrased instead of copying: they could never match a chunk.
    if normalize(evidence) not in normalize(chunk) or not 5 <= len(evidence.split()) <= 20:
        print(f"  skipped a draft: evidence not an exact 5-20 word quote: {evidence[:60]!r}")
        return None
    return {"question": question, "evidence": evidence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("eval/questions.draft.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    rng = random.Random(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        state = build_eval_state(args.pdf_dir, Path(tmp), use_llm=True)
        with db.connect(state.settings.db_path) as conn:
            rows = conn.execute(
                "SELECT c.text, d.name FROM chunks c JOIN documents d ON d.id = c.doc_id ORDER BY c.id"
            ).fetchall()
        # Very short chunks are usually headers or page furniture: poor question material.
        pool = [(r["text"], r["name"]) for r in rows if len(r["text"]) >= 200]
        picked = rng.sample(pool, min(args.n, len(pool)))
        mode = "LLM" if state.llm else "offline (no LLM key: questions left blank for you)"
        print(f"Drafting {len(picked)} questions from {len(pool)} chunks [{mode}]")

        drafts = []
        for chunk, doc_name in picked:
            draft = _draft_with_llm(state, chunk) if state.llm else None
            if state.llm and draft is None:
                continue
            draft = draft or {"question": "", "evidence": _suggest_evidence(chunk, rng)}
            drafts.append({**draft, "doc_name": doc_name, "answerable": True})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts))
    print(f"\nWrote {len(drafts)} drafts to {args.out}")
    print(INSTRUCTIONS.format(out=args.out))


if __name__ == "__main__":
    main()
