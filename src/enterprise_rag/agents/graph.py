"""LangGraph Multi-Agent Orchestration:
START -> memory_rewrite -> intent_router
      -> (rag_retrieve_generate -> citation_refusal_guard | chitchat_reply | refuse_reply)
      -> END
"""

from __future__ import annotations

import json
import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from enterprise_rag.agents.memory import SQLiteSessionStore
from enterprise_rag.agents.state import AgentState
from enterprise_rag.config import Settings, get_settings
from enterprise_rag.rag.llm import LLMClient
from enterprise_rag.rag.retriever import HybridRetriever

CITATION_REGEX = re.compile(r"\[(\d+)\]")

GREETING_PATTERNS = re.compile(
    r"^(你好|您好|hi|hello|早上好|下午好|晚上好|谢谢|感谢|你是谁|你能做什么|再见)[！!。.?？\s]*$",
    re.IGNORECASE,
)


def extract_cited_indices(answer: str, max_idx: int) -> list[int]:
    """Extract unique valid 1-based citation numbers [1], [2] referenced in the answer."""
    found = []
    for m in CITATION_REGEX.findall(answer):
        idx = int(m)
        if 1 <= idx <= max_idx and idx not in found:
            found.append(idx)
    return found


class EnterpriseRAGAgentGraph:
    """Orchestrates multi-agent enterprise legal RAG with explainable citations and refusal guard."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        llm: LLMClient | None = None,
        session_store: SQLiteSessionStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.llm = llm or LLMClient(self.settings)
        self.session_store = session_store or SQLiteSessionStore(self.settings.session_db_path)
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("memory_rewrite", self._memory_rewrite_node)
        builder.add_node("intent_router", self._intent_router_node)
        builder.add_node("rag_retrieve_generate", self._rag_retrieve_generate_node)
        builder.add_node("citation_refusal_guard", self._citation_refusal_guard_node)
        builder.add_node("chitchat_reply", self._chitchat_reply_node)

        builder.add_edge(START, "memory_rewrite")
        builder.add_edge("memory_rewrite", "intent_router")
        builder.add_conditional_edges(
            "intent_router",
            self._route_by_intent,
            {
                "legal_qa": "rag_retrieve_generate",
                "chitchat": "chitchat_reply",
            },
        )
        builder.add_edge("rag_retrieve_generate", "citation_refusal_guard")
        builder.add_edge("citation_refusal_guard", END)
        builder.add_edge("chitchat_reply", END)
        return builder.compile()

    def _memory_rewrite_node(self, state: AgentState) -> dict[str, Any]:
        """Agent 1: Summarize multi-turn history & rewrite/decompose complex queries."""
        question = state["question"].strip()
        history = state.get("history", [])
        trace = list(state.get("trace", []))

        if not history:
            rewritten = [question]
            trace.append(
                {
                    "agent": "Memory & Query Rewrite Agent",
                    "action": "单轮直通（无需指代消解）",
                    "rewritten_queries": rewritten,
                }
            )
            return {"history_summary": "", "rewritten_queries": rewritten, "trace": trace}

        # Format recent 6 turns for co-reference resolution
        recent = history[-6:]
        hist_text = "\n".join(f"{m['role']}: {m['content'][:240]}" for m in recent)
        prompt = (
            "你是企业法务检索改写专家。请结合对话历史，把用户当前问题改写为1到2个独立、清晰、适合知识库检索的中文查询。\n"
            "要求：\n"
            "1. 消解“它/这个/上述条款/那如果”等指代词；\n"
            "2. 如果问题包含多个子问题，拆分成2条检索查询；\n"
            "3. 严格输出 JSON 数组，例如 [\"查询1\", \"查询2\"]，不要输出多余说明。\n\n"
            f"对话历史：\n{hist_text}\n\n当前问题：{question}"
        )
        try:
            raw = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
            m = re.search(r"\[[\s\S]*\]", raw)
            parsed = json.loads(m.group(0)) if m else [question]
            rewritten = [str(q).strip() for q in parsed if str(q).strip()][:2] or [question]
        except Exception:
            rewritten = [question]

        if question not in rewritten:
            rewritten = [question] + rewritten[:1]

        trace.append(
            {
                "agent": "Memory & Query Rewrite Agent",
                "action": f"结合最近 {len(recent)} 条历史完成指代消解与查询扩展",
                "rewritten_queries": rewritten,
            }
        )
        return {
            "history_summary": hist_text,
            "rewritten_queries": rewritten,
            "trace": trace,
        }

    def _intent_router_node(self, state: AgentState) -> dict[str, Any]:
        """Agent 2: Route between casual greeting and enterprise legal/policy QA."""
        question = state["question"].strip()
        trace = list(state.get("trace", []))

        if GREETING_PATTERNS.match(question):
            intent = "chitchat"
            reason = "识别为寒暄/系统功能咨询"
        else:
            intent = "legal_qa"
            reason = "路由至企业法务与合规知识库检索问答链路"

        trace.append(
            {
                "agent": "Intent Router Agent",
                "intent": intent,
                "reason": reason,
            }
        )
        return {"intent": intent, "trace": trace}

    @staticmethod
    def _route_by_intent(state: AgentState) -> str:
        return "chitchat" if state.get("intent") == "chitchat" else "legal_qa"

    def _chitchat_reply_node(self, state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        reply = (
            "您好！我是基于 RAG 与多智能体编排的企业级法务与合规 AI 助手。\n\n"
            "我可以协助您查询：**劳动用工合规、商业秘密与竞业限制、数据安全与个人信息保护、采购合同审批风控、差旅报销与反舞弊规范**等企业制度与法律法规。\n"
            "所有专业回答均会附带原文引用来源 `[1][2]`；若知识库中无确切依据，我将明确拒绝编造。"
        )
        trace.append({"agent": "Chitchat Agent", "action": "返回系统引导回复"})
        return {
            "final_answer": reply,
            "citations": [],
            "refused": False,
            "guard_reason": "chitchat",
            "trace": trace,
        }

    def _rag_retrieve_generate_node(self, state: AgentState) -> dict[str, Any]:
        """Agent 3: Hybrid retrieval + rerank + citation-grounded answer generation."""
        queries = state.get("rewritten_queries") or [state["question"]]
        mode = state.get("retrieval_mode", self.settings.retrieval_mode)
        use_reranker = state.get("use_reranker", self.settings.use_reranker)
        threshold = state.get("refusal_threshold", self.settings.refusal_score_threshold)
        trace = list(state.get("trace", []))

        hits = self.retriever.retrieve(
            queries=queries,
            mode=mode,
            use_reranker=use_reranker,
            top_k=self.settings.rerank_top_k,
        )
        chunk_dicts = [h.to_dict() for h in hits]
        top_score = hits[0].final_score if hits else 0.0

        trace.append(
            {
                "agent": "Hybrid RAG Retrieval Agent",
                "mode": f"{mode} + {'rerank' if use_reranker else 'no-rerank'}",
                "hit_count": len(hits),
                "top_score": round(top_score, 4),
                "threshold": threshold,
            }
        )

        # Fast-path refusal before LLM generation if retrieval evidence is missing or below threshold
        if use_reranker:
            effective_threshold = threshold
        elif mode == "hybrid":
            # RRF score range is [0, 2 / (rrf_k + 1)] (~0.0328 when rrf_k=60)
            effective_threshold = 0.015
        else:
            effective_threshold = threshold

        if not hits or top_score < effective_threshold:
            return {
                "retrieved_chunks": chunk_dicts,
                "top_score": top_score,
                "draft_answer": "",
                "refused": True,
                "guard_reason": f"检索最高相关性得分 ({top_score:.4f}) 低于拒答阈值 ({effective_threshold:.3f})，知识库缺乏充分依据。",
                "trace": trace,
            }

        context_lines = []
        for idx, h in enumerate(hits, start=1):
            context_lines.append(
                f"[{idx}] 文档：《{h.title}》 | 章节：{h.section} | 类别：{h.category}\n"
                f"内容：{h.content}"
            )
        context_block = "\n\n".join(context_lines)

        system_prompt = (
            "你是一位严谨的企业法务与合规 AI 助手。请**仅依据**下方提供的【参考知识库片段】回答用户问题。\n"
            "严格规则：\n"
            "1. 每一条关键事实或条款结论后，必须用方括号标注对应来源编号，例如 [1] 或 [1][2]；\n"
            "2. 严禁编造知识库中不存在的数字、法条或制度细节；\n"
            "3. 如果【参考知识库片段】与用户问题无关或不足以得出确定结论，请直接回复："
            "“【拒答】当前企业知识库中未检索到与该问题直接相关的确切依据，无法给出可靠结论。”\n"
            "4. 回答条理清晰，必要时分点列出。"
        )
        user_prompt = f"【参考知识库片段】\n{context_block}\n\n【用户问题】\n{state['question']}"

        messages = [{"role": "system", "content": system_prompt}]
        if state.get("history_summary"):
            messages.append(
                {"role": "system", "content": f"【近期多轮对话背景】\n{state['history_summary']}"}
            )
        messages.append({"role": "user", "content": user_prompt})

        draft = self.llm.chat(messages)
        return {
            "retrieved_chunks": chunk_dicts,
            "top_score": top_score,
            "draft_answer": draft,
            "refused": False,
            "guard_reason": "passed_retrieval_threshold",
            "trace": trace,
        }

    def _citation_refusal_guard_node(self, state: AgentState) -> dict[str, Any]:
        """Agent 4: Verify refusal triggers, bind explainable citations, and guard against hallucination."""
        trace = list(state.get("trace", []))
        chunks = state.get("retrieved_chunks", [])
        draft = (state.get("draft_answer") or "").strip()

        refusal_msg = (
            "抱歉，当前企业法务与合规知识库中未检索到与您问题直接相关的确切依据，为避免产生幻觉或误导性法律建议，本系统拒绝回答该问题。\n\n"
            "建议您：\n"
            "1. 在左侧上传相关的企业规章制度、合同模板或法规文档后重试；\n"
            "2. 尝试补充更具体的法务条款或业务场景关键词。"
        )

        if state.get("refused") or not draft or "【拒答】" in draft or "未检索到" in draft and len(draft) < 90:
            reason = state.get("guard_reason") or "模型判定检索证据不足，触发显式拒答"
            trace.append(
                {
                    "agent": "Citation & Refusal Guard Agent",
                    "decision": "REFUSE",
                    "reason": reason,
                }
            )
            return {
                "final_answer": refusal_msg,
                "citations": [],
                "refused": True,
                "guard_reason": reason,
                "trace": trace,
            }

        cited_indices = extract_cited_indices(draft, max_idx=len(chunks))
        # If the model answered accurately from context but omitted [1] markers, attach top-1 as evidence & flag in trace
        if not cited_indices and chunks:
            cited_indices = [1]
            draft = f"{draft}\n\n（参考依据：[1]）"
            guard_note = "检测到回答缺少显式引用编号，守卫已自动关联最高置信度来源 [1]"
        else:
            guard_note = f"引用校验通过，共绑定 {len(cited_indices)} 条原文证据"

        citations = []
        for idx in cited_indices:
            c = chunks[idx - 1]
            citations.append(
                {
                    "index": idx,
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "section": c["section"],
                    "category": c["category"],
                    "score": c["final_score"],
                    "snippet": c["content"][:220] + ("..." if len(c["content"]) > 220 else ""),
                }
            )

        trace.append(
            {
                "agent": "Citation & Refusal Guard Agent",
                "decision": "APPROVE",
                "reason": guard_note,
                "cited_indices": cited_indices,
            }
        )
        return {
            "final_answer": draft,
            "citations": citations,
            "refused": False,
            "guard_reason": guard_note,
            "trace": trace,
        }

    def run(
        self,
        question: str,
        session_id: str = "default",
        retrieval_mode: str | None = None,
        use_reranker: bool | None = None,
        refusal_threshold: float | None = None,
        save_history: bool = True,
    ) -> dict[str, Any]:
        history = self.session_store.get_history(session_id, limit=10) if save_history else []
        init_state: AgentState = {
            "session_id": session_id,
            "question": question,
            "history": [{"role": m["role"], "content": m["content"]} for m in history],
            "retrieval_mode": retrieval_mode or self.settings.retrieval_mode,  # type: ignore[typeddict-item]
            "use_reranker": self.settings.use_reranker if use_reranker is None else use_reranker,
            "refusal_threshold": (
                self.settings.refusal_score_threshold
                if refusal_threshold is None
                else refusal_threshold
            ),
            "trace": [],
        }
        result = self.graph.invoke(init_state)

        if save_history:
            self.session_store.append(session_id, "user", question)
            self.session_store.append(
                session_id,
                "assistant",
                result.get("final_answer", ""),
                metadata={
                    "citations": result.get("citations", []),
                    "refused": result.get("refused", False),
                    "trace": result.get("trace", []),
                },
            )
        return result
