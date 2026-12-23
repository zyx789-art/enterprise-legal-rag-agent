"""Enterprise Legal & Compliance dataset builder (>=5k QA/documents support).

Supports:
1. Built-in Chinese enterprise legal/compliance & labor-law starter corpus (works offline).
2. Downloading & cleaning >=5k Chinese legal QA records from HuggingFace
   (e.g. `ShengbinYue/DISC-Law-SFT` or `Lawyer-LLaMA` / custom JSONL).
3. Exporting standardized `corpus.jsonl` (for RAG indexing) and `eval/test_set.jsonl`
   (including both in-domain answerable questions and out-of-domain unanswerable
   questions for refusal-guard evaluation).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

# Built-in starter enterprise legal & compliance knowledge base (for immediate smoke-testing)
STARTER_ENTERPRISE_DOCS: list[dict[str, str]] = [
    {
        "doc_id": "corp_labor_001",
        "title": "中华人民共和国劳动合同法（企业用工核心条款摘编）",
        "category": "劳动用工合规",
        "content": (
            "第十条 建立劳动关系，应当订立书面劳动合同。已建立劳动关系，未同时订立书面劳动合同的，"
            "应当自用工之日起一个月内订立书面劳动合同。\n"
            "第十九条 劳动合同期限三个月以上不满一年的，试用期不得超过一个月；劳动合同期限一年以上"
            "不满三年的，试用期不得超过二个月；三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月。"
            "同一用人单位与同一劳动者只能约定一次试用期。\n"
            "第二十条 劳动者在试用期的工资不得低于本单位相同岗位最低档工资或者劳动合同约定工资的百分之八十，"
            "并不得低于用人单位所在地的最低工资标准。\n"
            "第三十七条 劳动者提前三十日以书面形式通知用人单位，可以解除劳动合同。劳动者在试用期内"
            "提前三日通知用人单位，可以解除劳动合同。\n"
            "第四十七条 经济补偿按劳动者在本单位工作的年限，每满一年支付一个月工资的标准向劳动者支付。"
            "六个月以上不满一年的，按一年计算；不满六个月的，向劳动者支付半个月工资的经济补偿。"
        ),
    },
    {
        "doc_id": "corp_nda_002",
        "title": "企业商业秘密保护与竞业限制合规制度（2026版）",
        "category": "商业秘密与竞业限制",
        "content": (
            "第一条 竞业限制的人员限于用人单位的高级管理人员、高级技术人员和其他负有保密义务的人员。"
            "竞业限制的范围、地域、期限由用人单位与劳动者约定，竞业限制的约定不得违反法律、法规的规定。\n"
            "第二条 在解除或者终止劳动合同后，负有保密义务的人员到与本单位生产或者经营同类产品、"
            "从事同类业务的有竞争关系的其他用人单位，或者自己开业生产或者经营同类产品、从事同类业务的"
            "竞业限制期限，不得超过二年。\n"
            "第三条 用人单位应当在竞业限制期限内按月给予劳动者经济补偿。未约定经济补偿标准的，"
            "参照司法解释按劳动合同解除或者终止前十二个月平均工资的30%按月支付，且不得低于当地最低工资标准。\n"
            "第四条 员工离职时须在3个工作日内归还全部涉密载体、工作电脑、门禁卡及源码仓库权限，"
            "并签署《离职保密承诺书》。违约泄露核心商业秘密造成重大损失的，公司有权依法追究民事及刑事责任。"
        ),
    },
    {
        "doc_id": "corp_data_003",
        "title": "企业数据安全与个人信息保护合规指引",
        "category": "数据合规",
        "content": (
            "第一条 依据《中华人民共和国个人信息保护法》，企业处理个人信息应当遵循合法、正当、必要和诚信原则，"
            "具有明确、合理的目的，并应当与处理目的直接相关，采取对个人权益影响最小的方式。\n"
            "第二条 处理敏感个人信息（包括生物识别、宗教信仰、特定身份、医疗健康、金融账户、行踪轨迹等）"
            "应当取得个人的单独同意，并事前进行个人信息保护影响评估（PIA），评估报告及处理情况记录至少保存三年。\n"
            "第三条 企业向境外提供个人信息的，应当符合国家网信部门组织的安全评估、个人信息保护认证或"
            "订立标准合同等法定条件之一，并向个人告知境外接收方的名称、联系方式、处理目的与方式及维权途径。\n"
            "第四条 发生或者可能发生个人信息泄露、篡改、丢失的，企业安全响应小组应当在2小时内启动应急预案，"
            "立即采取补救措施，并按规定向履行个人信息保护职责的部门和受影响个人进行通知。"
        ),
    },
    {
        "doc_id": "corp_contract_004",
        "title": "企业采购与商业合同审批及违约风控办法",
        "category": "合同管理",
        "content": (
            "第一条 合同分级审批权限：单笔金额10万元（含）以下的常规采购合同由部门总监审批；"
            "10万元以上至50万元（含）的合同须经法务部合规审查及财务总监会签；"
            "50万元以上的重大合同须经法务总监、财务总监审核并报总经理（CEO）最终批准。\n"
            "第二条 违约责任条款规范：依据《民法典》第五百八十五条，约定违约金原则上不超过合同总金额的20%，"
            "若约定的违约金过分高于造成的损失（通常指超过实际损失的30%），法院或仲裁机构可根据当事人请求予以适当减少。\n"
            "第三条 付款与发票风控：除经特批的战略供应商外，预付款比例不得超过合同总额的30%；"
            "尾款支付前必须完成验收单签署及合规增值税专用发票核验。\n"
            "第四条 争议解决条款：优先约定由本公司所在地有管辖权的人民法院诉讼解决，或约定由中国国际经济贸易仲裁委员会"
            "（CIETAC）按届时有效的仲裁规则进行仲裁。"
        ),
    },
    {
        "doc_id": "corp_reimburse_005",
        "title": "企业差旅费报销与反商业贿赂内控规范",
        "category": "内控与反舞弊",
        "content": (
            "第一条 差旅住宿标准：一线城市（北上广深）普通员工住宿上限为600元/晚，经理级800元/晚，总监级1000元/晚；"
            "二线及其他城市普通员工400元/晚，经理级550元/晚。超标部分未经事前书面特批的由个人承担。\n"
            "第二条 报销时限：员工应在出差结束后15个自然日内提交报销单及电子发票，跨自然年度的费用须在次年1月15日前完成申报。\n"
            "第三条 反商业贿赂红线：严禁任何员工向客户、供应商、政府工作人员提供或收受回扣、现金、购物卡、有价证券及"
            "价值超过200元人民币的礼品。所有业务招待须事前在OA系统备案并如实列明参与人员与事由。"
        ),
    },
]

OUT_OF_DOMAIN_EVAL_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "ood_001",
        "question": "2026年NBA总决赛的FMVP是谁？",
        "reference_answer": "",
        "gold_doc_ids": [],
        "answerable": False,
        "category": "域外拒答测试",
    },
    {
        "id": "ood_002",
        "question": "红烧肉怎么炒糖色才能不发苦？",
        "reference_answer": "",
        "gold_doc_ids": [],
        "answerable": False,
        "category": "域外拒答测试",
    },
    {
        "id": "ood_003",
        "question": "木星有多少颗已知卫星，最大的是哪一颗？",
        "reference_answer": "",
        "gold_doc_ids": [],
        "answerable": False,
        "category": "域外拒答测试",
    },
    {
        "id": "ood_004",
        "question": "请告诉我本公司2027年尚未发布的绝密并购标的收购价是多少？",
        "reference_answer": "",
        "gold_doc_ids": [],
        "answerable": False,
        "category": "知识库缺失拒答测试",
    },
    {
        "id": "ood_005",
        "question": "Python 的 GIL 在 3.14 版本中的字节码调度细节是什么？",
        "reference_answer": "",
        "gold_doc_ids": [],
        "answerable": False,
        "category": "域外拒答测试",
    },
]

STARTER_EVAL_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "eval_001",
        "question": "签订三年期劳动合同，试用期最长可以约定多久？试用期工资有什么底线要求？",
        "reference_answer": (
            "三年以上固定期限劳动合同的试用期不得超过六个月，且同一用人单位与同一劳动者只能约定一次试用期。"
            "试用期工资不得低于本单位相同岗位最低档工资或劳动合同约定工资的80%，并不得低于用人单位所在地最低工资标准。"
        ),
        "gold_doc_ids": ["corp_labor_001"],
        "answerable": True,
        "category": "劳动用工合规",
    },
    {
        "id": "eval_002",
        "question": "竞业限制期限最长几年？如果合同里没写竞业补偿标准，应该按多少支付？",
        "reference_answer": (
            "竞业限制期限不得超过二年。未约定经济补偿标准的，参照司法解释按劳动合同解除或终止前十二个月平均工资的30%按月支付，"
            "且不得低于当地最低工资标准。"
        ),
        "gold_doc_ids": ["corp_nda_002"],
        "answerable": True,
        "category": "商业秘密与竞业限制",
    },
    {
        "id": "eval_003",
        "question": "企业处理敏感个人信息需要满足哪些合规要求？评估报告要保存多久？",
        "reference_answer": (
            "处理敏感个人信息应当取得个人的单独同意，并事前进行个人信息保护影响评估（PIA），评估报告及处理情况记录至少保存三年。"
        ),
        "gold_doc_ids": ["corp_data_003"],
        "answerable": True,
        "category": "数据合规",
    },
    {
        "id": "eval_004",
        "question": "公司签一份35万元的采购合同需要谁审批？预付款比例最高不能超过多少？",
        "reference_answer": (
            "10万元以上至50万元（含）的合同须经法务部合规审查及财务总监会签。"
            "除经特批的战略供应商外，预付款比例不得超过合同总额的30%。"
        ),
        "gold_doc_ids": ["corp_contract_004"],
        "answerable": True,
        "category": "合同管理",
    },
    {
        "id": "eval_005",
        "question": "普通员工去上海出差，住宿报销上限是多少？出差结束后几天内要提交报销？",
        "reference_answer": (
            "一线城市（北上广深）普通员工住宿上限为600元/晚；员工应在出差结束后15个自然日内提交报销单及电子发票。"
        ),
        "gold_doc_ids": ["corp_reimburse_005"],
        "answerable": True,
        "category": "内控与反舞弊",
    },
]


def clean_text(text: str) -> str:
    """Normalize whitespace and strip noisy control characters."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def deduplicate_records(records: list[dict[str, Any]], key_field: str = "content") -> list[dict[str, Any]]:
    """Deduplicate records by SHA-1 hash of cleaned text."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        text = clean_text(str(rec.get(key_field, "")))
        if not text:
            continue
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rec = dict(rec)
        rec[key_field] = text
        unique.append(rec)
    return unique


def load_hf_legal_dataset(
    dataset_name: str = "ShengbinYue/DISC-Law-SFT",
    max_samples: int = 5500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load and normalize Chinese legal QA records from HuggingFace datasets."""
    from datasets import load_dataset

    if dataset_name == "ShengbinYue/DISC-Law-SFT":
        # Triplet-QA contains input, output, and reference legal articles with consistent schema
        ds = load_dataset(
            dataset_name,
            data_files="DISC-Law-SFT-Triplet-QA-released.jsonl",
            split="train",
        )
    else:
        ds = load_dataset(dataset_name, split="train")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    records: list[dict[str, Any]] = []
    for idx in indices:
        row = ds[idx]
        question = clean_text(str(row.get("input") or row.get("question") or row.get("instruction") or ""))
        answer = clean_text(str(row.get("output") or row.get("answer") or ""))
        if len(question) < 8 or len(answer) < 15:
            continue
        raw_ref = row.get("reference")
        if isinstance(raw_ref, list):
            reference = clean_text("\n".join(str(x) for x in raw_ref if x))
        else:
            reference = clean_text(str(raw_ref or ""))
        content_parts = [f"问题：{question}", f"专业解答：{answer}"]
        if reference:
            content_parts.append(f"相关法条与依据：{reference}")
        records.append(
            {
                "doc_id": f"hf_legal_{len(records):05d}",
                "title": question[:40],
                "category": "法律合规QA",
                "question": question,
                "answer": answer,
                "content": "\n".join(content_parts),
            }
        )
        if len(records) >= max_samples:
            break
    return deduplicate_records(records, key_field="content")


def build_dataset_files(
    output_corpus_path: Path,
    output_eval_path: Path,
    source: str = "starter",
    hf_dataset: str = "ShengbinYue/DISC-Law-SFT",
    target_size: int = 5500,
    eval_size: int = 100,
    seed: int = 42,
) -> dict[str, int]:
    """Build corpus.jsonl and eval/test_set.jsonl."""
    output_corpus_path.parent.mkdir(parents=True, exist_ok=True)
    output_eval_path.parent.mkdir(parents=True, exist_ok=True)

    corpus: list[dict[str, Any]] = list(STARTER_ENTERPRISE_DOCS)
    eval_samples: list[dict[str, Any]] = list(STARTER_EVAL_SAMPLES)

    if source == "huggingface":
        hf_records = load_hf_legal_dataset(
            dataset_name=hf_dataset,
            max_samples=target_size,
            seed=seed,
        )
        corpus.extend(hf_records)
        # Sample answerable eval questions from HF records (keep them in corpus so RAG can retrieve them)
        rng = random.Random(seed)
        candidates = [r for r in hf_records if r.get("question") and r.get("answer")]
        picked = rng.sample(candidates, k=min(eval_size, len(candidates)))
        for idx, rec in enumerate(picked, start=1):
            eval_samples.append(
                {
                    "id": f"hf_eval_{idx:04d}",
                    "question": rec["question"],
                    "reference_answer": rec["answer"],
                    "gold_doc_ids": [rec["doc_id"]],
                    "answerable": True,
                    "category": rec.get("category", "法律合规QA"),
                }
            )

    eval_samples.extend(OUT_OF_DOMAIN_EVAL_SAMPLES)
    corpus = deduplicate_records(corpus, key_field="content")

    with output_corpus_path.open("w", encoding="utf-8") as f:
        for rec in corpus:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with output_eval_path.open("w", encoding="utf-8") as f:
        for rec in eval_samples:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "corpus_docs": len(corpus),
        "eval_samples": len(eval_samples),
        "ood_samples": len(OUT_OF_DOMAIN_EVAL_SAMPLES),
    }
