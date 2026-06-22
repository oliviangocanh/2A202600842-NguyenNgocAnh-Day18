from __future__ import annotations

"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import os, sys, json
import re
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from config import TEST_SET_PATH


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON. (Đã implement sẵn)"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation."""
    def _token_set(value: str) -> set[str]:
        return set(re.findall(r"\w+", value.lower(), flags=re.UNICODE))

    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / max(len(a | b), 1)

    fallback = []
    for q, a, ctxs, gt in zip(questions, answers, contexts, ground_truths):
        context_text = " ".join(ctxs)
        q_tokens = _token_set(q)
        a_tokens = _token_set(a)
        ctx_tokens = _token_set(context_text)
        gt_tokens = _token_set(gt)

        faithfulness = _jaccard(a_tokens, ctx_tokens)
        answer_relevancy = _jaccard(q_tokens, a_tokens)
        context_precision = _jaccard(a_tokens, ctx_tokens)
        context_recall = _jaccard(gt_tokens, ctx_tokens)
        fallback.append(
            EvalResult(
                question=q,
                answer=a,
                contexts=ctxs,
                ground_truth=gt,
                faithfulness=faithfulness,
                answer_relevancy=answer_relevancy,
                context_precision=context_precision,
                context_recall=context_recall,
            )
        )

    try:
        if os.getenv("USE_RAGAS", "0") != "1" or not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("RAGAS disabled or OPENAI_API_KEY missing")

        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        df = result.to_pandas()
        per_question = [
            EvalResult(
                question=row["question"],
                answer=row["answer"],
                contexts=row["contexts"],
                ground_truth=row["ground_truth"],
                faithfulness=float(row.get("faithfulness", 0.0)),
                answer_relevancy=float(row.get("answer_relevancy", 0.0)),
                context_precision=float(row.get("context_precision", 0.0)),
                context_recall=float(row.get("context_recall", 0.0)),
            )
            for _, row in df.iterrows()
        ]
        return {
            "faithfulness": float(df["faithfulness"].mean()) if "faithfulness" in df else 0.0,
            "answer_relevancy": float(df["answer_relevancy"].mean()) if "answer_relevancy" in df else 0.0,
            "context_precision": float(df["context_precision"].mean()) if "context_precision" in df else 0.0,
            "context_recall": float(df["context_recall"].mean()) if "context_recall" in df else 0.0,
            "per_question": per_question,
        }
    except Exception as e:
        print(f"  ⚠️  RAGAS evaluation unavailable, using local fallback: {e}")
        return {
            "faithfulness": sum(r.faithfulness for r in fallback) / max(len(fallback), 1),
            "answer_relevancy": sum(r.answer_relevancy for r in fallback) / max(len(fallback), 1),
            "context_precision": sum(r.context_precision for r in fallback) / max(len(fallback), 1),
            "context_recall": sum(r.context_recall for r in fallback) / max(len(fallback), 1),
            "per_question": fallback,
        }


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    if not eval_results:
        return []

    diagnostic_tree = {
        "faithfulness": ("LLM hallucinating", "Tighten prompt, lower temperature"),
        "context_recall": ("Missing relevant chunks", "Improve chunking or add BM25"),
        "context_precision": ("Too many irrelevant chunks", "Add reranking or metadata filter"),
        "answer_relevancy": ("Answer doesn't match question", "Improve prompt template"),
    }

    scored = []
    for item in eval_results:
        metric_values = {
            "faithfulness": item.faithfulness,
            "answer_relevancy": item.answer_relevancy,
            "context_precision": item.context_precision,
            "context_recall": item.context_recall,
        }
        worst_metric = min(metric_values, key=metric_values.get)
        avg_score = sum(metric_values.values()) / 4.0
        diagnosis, fix = diagnostic_tree.get(worst_metric, ("Unknown issue", "Inspect retrieval and prompt"))
        scored.append({
            "question": item.question,
            "worst_metric": worst_metric,
            "score": avg_score,
            "diagnosis": diagnosis,
            "suggested_fix": fix,
        })

    scored.sort(key=lambda row: row["score"])
    return scored[:bottom_n]


def save_report(results: dict, failures: list[dict], path: str = "reports/ragas_report.json"):
    """Save evaluation report to JSON. (Đã implement sẵn)"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
