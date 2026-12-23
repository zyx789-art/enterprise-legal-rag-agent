"""Streamlit Web Demo for Enterprise Legal & Compliance Multi-Agent RAG Assistant."""

from __future__ import annotations

import os
import uuid

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="企业级法务合规多智能体 RAG 助手",
    page_icon="⚖️",
    layout="wide",
)


def init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _http_client(timeout: float = 20.0) -> httpx.Client:
    # Bypass system HTTP_PROXY/HTTPS_PROXY so local 127.0.0.1 calls never get hijacked
    return httpx.Client(trust_env=False, timeout=timeout)


def fetch_health() -> tuple[dict | None, str]:
    try:
        with _http_client(20.0) as client:
            r = client.get(f"{API_BASE}/api/health")
        if r.status_code == 200:
            return r.json(), ""
        return None, f"HTTP {r.status_code}: {r.text[:120]}"
    except Exception as exc:
        return None, str(exc)


def fetch_docs() -> list[dict]:
    try:
        with _http_client(20.0) as client:
            r = client.get(f"{API_BASE}/api/docs/list")
        if r.status_code == 200:
            return r.json().get("documents", [])
    except Exception:
        return []
    return []


init_state()

# ==========================================
# Sidebar: 系统状态、检索策略调参、企业文档上传
# ==========================================
with st.sidebar:
    st.title("⚖️ 企业法务 RAG 控制台")

    health, health_err = fetch_health()
    if health:
        st.success(f"后端在线 | 模型: `{health['llm_model']}`")
        st.caption(
            f"Embedding: `{health['embedding_model']}`\n"
            f"已索引文档数: **{health['indexed_documents']}**"
        )
    else:
        st.error(f"无法连接后端 `{API_BASE}`：{health_err}")

    st.divider()
    st.subheader("🔧 RAG 与多智能体参数")
    retrieval_mode = st.selectbox(
        "检索策略（支持现场消融对比）",
        options=["hybrid", "naive"],
        format_func=lambda x: "混合检索 (Vector + BM25 + RRF)" if x == "hybrid" else "基线检索 (Naive Vector)",
    )
    use_reranker = st.toggle("启用 Cross-Encoder 重排 (Rerank)", value=True)
    refusal_threshold = st.slider(
        "拒答守卫阈值",
        min_value=0.0,
        max_value=0.9,
        value=0.25,
        step=0.05,
        help="最高相关性得分低于此阈值时，Guard Agent 将拒绝回答以避免幻觉。",
    )

    st.divider()
    st.subheader("📄 上传企业制度/合同文档")
    upload_cat = st.text_input("文档类别", value="企业制度")
    uploaded = st.file_uploader("支持 PDF / Markdown / TXT", type=["pdf", "md", "txt"])
    if uploaded is not None and st.button("解析并入库", use_container_width=True):
        with st.spinner("正在分块、向量化并更新 BM25 索引..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
                data = {"category": upload_cat}
                with _http_client(120.0) as client:
                    resp = client.post(f"{API_BASE}/api/docs/upload", files=files, data=data)
                if resp.status_code == 200:
                    info = resp.json()
                    st.success(f"入库成功：《{info['title']}》（{info['chunks_indexed']} 个分块）")
                else:
                    st.error(f"入库失败：{resp.text}")
            except Exception as exc:
                st.error(f"请求失败：{exc}")

    with st.expander("📚 查看当前知识库文档", expanded=False):
        docs = fetch_docs()
        if not docs:
            st.info("暂无已索引文档，请先运行 `scripts/build_index.py` 或上传文档。")
        else:
            for d in docs[:30]:
                st.markdown(f"- **{d['title']}** (`{d['category']}`, {d['chunk_count']} chunks)")
            if len(docs) > 30:
                st.caption(f"... 共 {len(docs)} 篇文档")

    st.divider()
    if st.button("🗑️ 新建会话 / 清空上下文", use_container_width=True):
        try:
            with _http_client(5.0) as client:
                client.delete(f"{API_BASE}/api/sessions/{st.session_state.session_id}")
        except Exception:
            pass
        st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

# ==========================================
# Main Chat Area
# ==========================================
st.header("基于 RAG 与多智能体编排的企业级法务合规 AI 助手")
st.caption("支持多轮指代消解、混合检索重排、句级原文引用溯源与低置信度显式拒答")

# Quick example prompts
example_cols = st.columns(3)
examples = [
    "签订三年期劳动合同，试用期最长多久？工资底线是多少？",
    "签一份35万元采购合同需要谁审批？预付款上限是多少？",
    "2026年NBA总决赛FMVP是谁？（测试拒答守卫）",
]
selected_example = None
for col, ex in zip(example_cols, examples):
    if col.button(ex, use_container_width=True):
        selected_example = ex

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("refused"):
            st.warning("🛡️ 拒答守卫已触发（知识库无充分依据）")
        st.markdown(msg["content"])

        if msg.get("citations"):
            with st.expander(f"📌 可解释引用来源（共 {len(msg['citations'])} 条）", expanded=False):
                for c in msg["citations"]:
                    st.markdown(
                        f"**[{c['index']}] 《{c['title']}》** — `{c['section']}` "
                        f"| 类别：`{c['category']}` | 相关分：`{c['score']:.4f}`\n\n"
                        f"> {c['snippet']}"
                    )
        if msg.get("trace"):
            with st.expander("🤖 多智能体编排执行轨迹 (LangGraph Trace)", expanded=False):
                st.json(msg["trace"])

prompt = st.chat_input("请输入企业法务、合规或制度问题...") or selected_example
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("多智能体编排中（记忆改写 → 意图路由 → 混合检索重排 → 引用与拒答守卫）..."):
            try:
                with _http_client(300.0) as client:
                    resp = client.post(
                        f"{API_BASE}/api/chat",
                        json={
                            "session_id": st.session_state.session_id,
                            "question": prompt,
                            "retrieval_mode": retrieval_mode,
                            "use_reranker": use_reranker,
                            "refusal_threshold": refusal_threshold,
                        },
                    )
                if resp.status_code != 200:
                    st.error(f"后端返回错误：{resp.text}")
                else:
                    payload = resp.json()
                    if payload.get("refused"):
                        st.warning(f"🛡️ 拒答守卫已触发：{payload.get('guard_reason', '')}")
                    st.markdown(payload["answer"])

                    if payload.get("citations"):
                        with st.expander(
                            f"📌 可解释引用来源（共 {len(payload['citations'])} 条）",
                            expanded=True,
                        ):
                            for c in payload["citations"]:
                                st.markdown(
                                    f"**[{c['index']}] 《{c['title']}》** — `{c['section']}` "
                                    f"| 类别：`{c['category']}` | 相关分：`{c['score']:.4f}`\n\n"
                                    f"> {c['snippet']}"
                                )

                    if payload.get("trace"):
                        with st.expander("🤖 多智能体编排执行轨迹 (LangGraph Trace)", expanded=False):
                            st.json(payload["trace"])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": payload["answer"],
                            "citations": payload.get("citations", []),
                            "trace": payload.get("trace", []),
                            "refused": payload.get("refused", False),
                        }
                    )
            except Exception as exc:
                st.error(f"请求失败：{exc}")
