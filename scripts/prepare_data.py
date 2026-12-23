"""CLI: Prepare enterprise legal/compliance corpus (>=5k HF or starter pack) and eval set."""

from __future__ import annotations

import argparse
from pathlib import Path

from enterprise_rag.data.dataset_builder import build_dataset_files


def main() -> None:
    parser = argparse.ArgumentParser(description="准备企业法务与合规领域数据集（支持 >=5k 公开法律QA）")
    parser.add_argument(
        "--source",
        choices=["starter", "huggingface"],
        default="starter",
        help="starter: 内置企业合规样例（离线立即可测）; huggingface: 下载 >=5k 公开中文法律数据集",
    )
    parser.add_argument(
        "--hf-dataset",
        default="ShengbinYue/DISC-Law-SFT",
        help="HuggingFace 中文法律数据集名称",
    )
    parser.add_argument("--target-size", type=int, default=5500, help="目标收集条数（作业要求 >=5000）")
    parser.add_argument("--eval-size", type=int, default=100, help="抽取的可回答评测样本数")
    parser.add_argument("--corpus-out", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--eval-out", type=Path, default=Path("data/eval/test_set.jsonl"))
    args = parser.parse_args()

    stats = build_dataset_files(
        output_corpus_path=args.corpus_out,
        output_eval_path=args.eval_out,
        source=args.source,
        hf_dataset=args.hf_dataset,
        target_size=args.target_size,
        eval_size=args.eval_size,
    )
    print(f"[完成] 语料已写入: {args.corpus_out} ({stats['corpus_docs']} 条文档/QA)")
    print(f"[完成] 评测集已写入: {args.eval_out} ({stats['eval_samples']} 条，其中域外拒答 {stats['ood_samples']} 条)")


if __name__ == "__main__":
    main()
