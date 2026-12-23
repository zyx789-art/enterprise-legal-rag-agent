"""Optional QLoRA SFT fine-tuning script for Qwen2.5 on Chinese legal/compliance QA.

Designed for:
- Local RTX 3060 6GB VRAM: `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4, r=8)
- Colab / AutoDL (16GB-24GB VRAM): `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, r=16)

Logs GPU model, peak VRAM, and training duration to `outputs/qlora_metrics.json`
for the course report's compute-resource bonus section.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen2.5 企业法务领域 QLoRA 微调脚本")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen2.5-legal-lora"))
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=8)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    if not args.corpus.exists():
        raise FileNotFoundError(f"找不到训练语料 {args.corpus}，请先运行 scripts/prepare_data.py --source huggingface")

    rows = []
    with args.corpus.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("question") and rec.get("answer"):
                rows.append(
                    {
                        "text": (
                            f"<|im_start|>system\n你是严谨的企业法务与合规专家，请基于中国现行法律法规作答。<|im_end|>\n"
                            f"<|im_start|>user\n{rec['question']}<|im_end|>\n"
                            f"<|im_start|>assistant\n{rec['answer']}<|im_end|>"
                        )
                    }
                )
            if len(rows) >= args.max_samples:
                break

    if not rows:
        raise ValueError("语料中没有包含 question/answer 字段的 QA 训练样本。")

    dataset = Dataset.from_list(rows)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=20,
        save_strategy="epoch",
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        args=train_args,
    )

    start = time.time()
    trainer.train()
    elapsed = round(time.time() - start, 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    metrics = {
        "base_model": args.base_model,
        "train_samples": len(rows),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "elapsed_seconds": elapsed,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0,
    }
    metrics_path = args.output_dir / "qlora_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] QLoRA 权重已保存至 {args.output_dir}，算力日志: {metrics_path}")


if __name__ == "__main__":
    main()
