"""CLI: Quantitative RAG Evaluation (Recall@K, MRR, Answer F1, Citation F1, Hallucination & Refusal)."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import jieba
from tqdm import tqdm

from enterprise_rag.agents.graph import EnterpriseRAGAgentGraph
from enterprise_rag.config import get_settings


def _zh_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", text)
    return [t for t in jieba.cut(text) if t.strip()]


def token_f1(pred: str, ref: str) -> float:
    p_toks = _zh_tokens(pred)
    r_toks = _zh_tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = Counter(p_toks) & Counter(r_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def citation_f1(cited_doc_ids: list[str], gold_doc_ids: list[str]) -> float:
    p_set = set(cited_doc_ids)
    g_set = set(gold_doc_ids)
    if not p_set or not g_set:
        return 0.0
    inter = len(p_set & g_set)
    if inter == 0:
        return 0.0
    prec = inter / len(p_set)
    rec = inter / len(g_set)
    return 2 * prec * rec / (prec + rec)


def estimate_hallucination(answer: str, context_texts: list[str]) -> float:
    """Heuristic faithfulness proxy: fraction of answer tokens unsupported by retrieved context."""
    if not answer.strip() or not context_texts:
        return 1.0
    ans_toks = _zh_tokens(answer)
    ctx_vocab = set(_zh_tokens(" ".join(context_texts)))
    if not ans_toks:
        return 0.0
    unsupported = sum(1 for t in ans_toks if len(t) > 1 and t not in ctx_vocab)
    denom = max(1, sum(1 for t in ans_toks if len(t) > 1))
    return unsupported / denom


def evaluate_config(
    graph: EnterpriseRAGAgentGraph,
    samples: list[dict[str, Any]],
    mode: str,
    use_reranker: bool,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    recall_hits = 0
    mrr_sum = 0.0
    ans_f1_scores: list[float] = []
    cit_f1_scores: list[float] = []
    hallucination_rates: list[float] = []
    ood_total = 0
    ood_refused = 0
    ans_total = 0

    for sample in tqdm(samples, desc=f"Eval [{mode}|rerank={use_reranker}]"):
        q = sample["question"]
        gold_docs = set(sample.get("gold_doc_ids", []))
        answerable = bool(sample.get("answerable", True))

        if retrieval_only:
            hits = graph.retriever.retrieve([q], mode=mode, use_reranker=use_reranker)
            if answerable:
                ans_total += 1
                hit_docs = [h.doc_id for h in hits]
                if any(d in gold_docs for d in hit_docs):
                    recall_hits += 1
                for rank, d in enumerate(hit_docs, start=1):
                    if d in gold_docs:
                        mrr_sum += 1.0 / rank
                        break
            continue

        res = graph.run(
            question=q,
            session_id="eval_temp",
            retrieval_mode=mode,
            use_reranker=use_reranker,
            save_history=False,
        )
        retrieved_docs = [c["doc_id"] for c in res.get("retrieved_chunks", [])]
        cited_docs = [c["doc_id"] for c in res.get("citations", [])]
        refused = bool(res.get("refused", False))

        if not answerable:
            ood_total += 1
            if refused:
                ood_refused += 1
            continue

        ans_total += 1
        if any(d in gold_docs for d in retrieved_docs):
            recall_hits += 1
        for rank, d in enumerate(retrieved_docs, start=1):
            if d in gold_docs:
                mrr_sum += 1.0 / rank
                break

        if not refused:
            ans_f1_scores.append(token_f1(res.get("final_answer", ""), sample.get("reference_answer", "")))
            cit_f1_scores.append(citation_f1(cited_docs, list(gold_docs)))
            ctx_texts = [c["content"] for c in res.get("retrieved_chunks", [])]
            hallucination_rates.append(estimate_hallucination(res.get("final_answer", ""), ctx_texts))
        else:
            ans_f1_scores.append(0.0)
            cit_f1_scores.append(0.0)

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {
        "config": f"{mode} + {'rerank' if use_reranker else 'no-rerank'}",
        "recall@k": round(recall_hits / max(1, ans_total), 4),
        "mrr": round(mrr_sum / max(1, ans_total), 4),
        "answer_f1": _avg(ans_f1_scores),
        "citation_f1": _avg(cit_f1_scores),
        "hallucination_proxy": _avg(hallucination_rates),
        "ood_refusal_rate": round(ood_refused / max(1, ood_total), 4) if ood_total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="量化评测 Baseline vs 混合检索 + 重排 + 多智能体拒答守卫")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/test_set.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eval_report.json"))
    parser.add_argument("--limit", type=int, default=20, help="评测样本数上限")
    parser.add_argument("--retrieval-only", action="store_true", help="仅测检索 Recall@K 与 MRR（不调用 LLM）")
    args = parser.parse_args()

    if not args.eval_file.exists():
        raise FileNotFoundError(f"找不到评测集 {args.eval_file}，请先运行 scripts/prepare_data.py")

    with args.eval_file.open("r", encoding="utf-8") as f:
        all_samples = [json.loads(line) for line in f if line.strip()]

    if args.limit and args.limit < len(all_samples):
        ood = [s for s in all_samples if not s.get("answerable", True)]
        ans = [s for s in all_samples if s.get("answerable", True)]
        keep_ans = max(1, args.limit - len(ood))
        samples = ans[:keep_ans] + ood
    else:
        samples = all_samples

    settings = get_settings()
    graph = EnterpriseRAGAgentGraph(settings=settings)

    configs = [
        ("naive", False),
        ("hybrid", False),
        ("hybrid", True),
    ]
    rows = [
        evaluate_config(graph, samples, mode=m, use_reranker=r, retrieval_only=args.retrieval_only)
        for m, r in configs
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n### 评测结果汇总（可直接粘贴至课程实验报告）\n")
    print("| 方案配置 | Recall@K | MRR | Answer F1 | Citation F1 | 幻觉率(Proxy) | 域外拒答率 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['config']} | {r['recall@k']:.4f} | {r['mrr']:.4f} | "
            f"{r['answer_f1']:.4f} | {r['citation_f1']:.4f} | "
            f"{r['hallucination_proxy']:.4f} | {r['ood_refusal_rate']:.4f} |"
        )
    print(f"\n[已保存] 详细 JSON 结果: {args.output}")


if __name__ == "__main__":
    main()
